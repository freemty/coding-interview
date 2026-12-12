import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from solution import (
    Qwen3MoeAttention,
    Qwen3MoeDecoderLayer,
    Qwen3MoeMLP,
    Qwen3MoeRMSNorm,
    Qwen3MoeSparseMoeBlock,
)

CFG = dict(
    hidden_size=32,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=12,
    moe_intermediate_size=16,
    num_experts=8,
    num_experts_per_tok=2,
    norm_topk_prob=True,
    rms_norm_eps=1e-6,
    rope_theta=10000.0,
)
TOL = dict(rtol=1e-4, atol=1e-5)


# ---------------- 独立参考实现：权重从被测模块按参数名拷贝过来 ----------------


def _copy_params(module):
    return {n: p.detach().clone() for n, p in module.named_parameters()}


def _ref_rmsnorm(x, w, eps):
    return w * (x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + eps))


def _ref_rope(x, pos, base):
    """x: (B, H, T, D)，pos: (B, T)。第 i 维与第 i + D/2 维组成一对旋转。"""
    D = x.shape[-1]
    half = D // 2
    theta = base ** (-torch.arange(half, dtype=torch.float32) * 2 / D)
    ang = pos[:, None, :, None].float() * theta  # (B, 1, T, D/2)
    a, b = x[..., :half], x[..., half:]
    return torch.cat([a * ang.cos() - b * ang.sin(), b * ang.cos() + a * ang.sin()], dim=-1)


def _ref_attention(p, x, n_heads, n_kv, head_dim, theta, eps, pos=None, prefix=""):
    B, T, _ = x.shape
    if pos is None:
        pos = torch.arange(T).expand(B, T)
    q = (x @ p[prefix + "q_proj.weight"].T).view(B, T, n_heads, head_dim)
    k = (x @ p[prefix + "k_proj.weight"].T).view(B, T, n_kv, head_dim)
    v = (x @ p[prefix + "v_proj.weight"].T).view(B, T, n_kv, head_dim)
    q = _ref_rmsnorm(q, p[prefix + "q_norm.weight"], eps).transpose(1, 2)
    k = _ref_rmsnorm(k, p[prefix + "k_norm.weight"], eps).transpose(1, 2)
    v = v.transpose(1, 2)
    q, k = _ref_rope(q, pos, theta), _ref_rope(k, pos, theta)
    o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    return o.transpose(1, 2).reshape(B, T, n_heads * head_dim) @ p[prefix + "o_proj.weight"].T


def _ref_expert(p, h, prefix):
    g = h @ p[prefix + "gate_proj.weight"].T
    u = h @ p[prefix + "up_proj.weight"].T
    return (F.silu(g) * u) @ p[prefix + "down_proj.weight"].T


def _ref_moe(p, x, top_k, norm_topk_prob, prefix=""):
    """逐 token 计算：softmax 得到全部专家的概率，取 top-k，按需归一化，加权求和。"""
    B, T, H = x.shape
    h = x.reshape(-1, H)
    logits = h @ p[prefix + "gate.weight"].T
    probs = logits.softmax(dim=-1)
    out = torch.zeros_like(h)
    chosen = []
    for t in range(h.shape[0]):
        w, idx = probs[t].topk(top_k)
        if norm_topk_prob:
            w = w / w.sum()
        for j in range(top_k):
            out[t] += w[j] * _ref_expert(p, h[t], f"{prefix}experts.{int(idx[j])}.")
        chosen.append(idx)
    return out.view(B, T, H), logits, torch.stack(chosen)


def _ref_layer(p, x, cfg, pos=None):
    eps = cfg["rms_norm_eps"]
    a = _ref_attention(
        p, _ref_rmsnorm(x, p["input_layernorm.weight"], eps),
        cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"],
        cfg["rope_theta"], eps, pos, prefix="self_attn.",
    )
    h = x + a
    m, logits, _ = _ref_moe(
        p, _ref_rmsnorm(h, p["post_attention_layernorm.weight"], eps),
        cfg["num_experts_per_tok"], cfg["norm_topk_prob"], prefix="mlp.",
    )
    return h + m, logits


def _perturb_norms(module, seed=0):
    """RMSNorm 的权重默认全为 1，改成随机值，让权重的位置和用法都能被检查到。"""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in module.named_parameters():
            if "norm" in n:
                p.copy_(1 + 0.5 * torch.randn(p.shape, generator=g))


def _expected_param_names(cfg):
    names = {"input_layernorm.weight", "post_attention_layernorm.weight", "mlp.gate.weight"}
    names |= {f"self_attn.{n}.weight" for n in ["q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm"]}
    for e in range(cfg["num_experts"]):
        names |= {f"mlp.experts.{e}.{n}.weight" for n in ["gate_proj", "up_proj", "down_proj"]}
    return names


# ---------------- 单测 ----------------


def test_module_structure():
    """子模块的名称和形状与接口一致，投影层都不带 bias，没有 shared expert 和其他多余参数"""
    layer = Qwen3MoeDecoderLayer(**CFG)
    params = dict(layer.named_parameters())
    assert set(params) == _expected_param_names(CFG)
    H, nh, nkv, Dh, I, E = 32, 4, 2, 12, 16, 8
    shapes = {
        "input_layernorm.weight": (H,),
        "post_attention_layernorm.weight": (H,),
        "self_attn.q_proj.weight": (nh * Dh, H),
        "self_attn.k_proj.weight": (nkv * Dh, H),
        "self_attn.v_proj.weight": (nkv * Dh, H),
        "self_attn.o_proj.weight": (H, nh * Dh),
        "self_attn.q_norm.weight": (Dh,),
        "self_attn.k_norm.weight": (Dh,),
        "mlp.gate.weight": (E, H),
        "mlp.experts.0.gate_proj.weight": (I, H),
        "mlp.experts.0.up_proj.weight": (I, H),
        "mlp.experts.0.down_proj.weight": (H, I),
    }
    for n, s in shapes.items():
        assert tuple(params[n].shape) == s, n
    assert isinstance(layer.mlp.experts, nn.ModuleList) and len(layer.mlp.experts) == E
    for n in ["input_layernorm", "post_attention_layernorm"]:
        assert isinstance(getattr(layer, n), Qwen3MoeRMSNorm)
    assert isinstance(layer.self_attn, Qwen3MoeAttention)
    assert isinstance(layer.mlp, Qwen3MoeSparseMoeBlock)
    assert all(isinstance(m, Qwen3MoeMLP) for m in layer.mlp.experts)
    for n in ["q_proj", "k_proj", "v_proj", "o_proj"]:
        assert getattr(layer.self_attn, n).bias is None
    assert layer.mlp.gate.bias is None
    for n, p in params.items():
        if "norm" in n:
            assert torch.equal(p, torch.ones_like(p)), f"{n} 应初始化为全 1"


def test_rmsnorm():
    """Qwen3MoeRMSNorm 与 nn.RMSNorm 一致，只在最后一维归一化，输入可以有任意前导维度"""
    torch.manual_seed(0)
    norm = Qwen3MoeRMSNorm(24, eps=1e-6)
    _perturb_norms(norm)
    ref = nn.RMSNorm(24, eps=1e-6)
    with torch.no_grad():
        ref.weight.copy_(norm.weight)
        for shape in [(5, 24), (2, 3, 24), (2, 3, 4, 24)]:
            x = torch.randn(shape) * 3
            torch.testing.assert_close(norm(x), ref(x), **TOL)
    assert Qwen3MoeRMSNorm(8, eps=1e-2)(torch.full((1, 8), 0.1)).allclose(torch.full((1, 8), 0.1 / (0.01 + 0.01) ** 0.5))


def test_expert_swiglu():
    """单个专家 Qwen3MoeMLP 是不带 bias 的 SwiGLU：down_proj(silu(gate_proj(x)) * up_proj(x))"""
    torch.manual_seed(1)
    mlp = Qwen3MoeMLP(hidden_size=20, intermediate_size=12)
    assert all(getattr(mlp, n).bias is None for n in ["gate_proj", "up_proj", "down_proj"])
    assert sum(p.numel() for p in mlp.parameters()) == 3 * 20 * 12
    p = _copy_params(mlp)
    x = torch.randn(2, 5, 20)
    with torch.no_grad():
        torch.testing.assert_close(mlp(x), _ref_expert(p, x, ""), **TOL)


@pytest.mark.parametrize("top_k,norm_topk_prob", [(2, True), (2, False), (1, False), (3, True)])
def test_sparse_moe_matches_reference(top_k, norm_topk_prob):
    """稀疏 MoE 的输出和路由 logits 与逐 token 计算的参考实现一致（top-k 取值和 norm_topk_prob 的各种组合）"""
    torch.manual_seed(2)
    moe = Qwen3MoeSparseMoeBlock(hidden_size=32, moe_intermediate_size=16, num_experts=8,
                                 top_k=top_k, norm_topk_prob=norm_topk_prob)
    p = _copy_params(moe)
    x = torch.randn(2, 7, 32)
    with torch.no_grad():
        out, logits = moe(x)
        ref_out, ref_logits, _ = _ref_moe(p, x, top_k, norm_topk_prob)
    assert out.shape == (2, 7, 32) and logits.shape == (14, 8)
    torch.testing.assert_close(logits, ref_logits, **TOL)
    torch.testing.assert_close(out, ref_out, **TOL)


def test_each_token_uses_exactly_k_experts():
    """每个专家只处理路由到它的 token：各专家收到的行数等于选中它的 token 数，总行数为 N·k；没被选中的专家不影响输出"""
    torch.manual_seed(3)
    moe = Qwen3MoeSparseMoeBlock(hidden_size=32, moe_intermediate_size=16, num_experts=16, top_k=2)
    p = _copy_params(moe)
    x = torch.randn(2, 5, 32)
    rows = [0] * 16
    hooks = [
        e.register_forward_hook(lambda m, inp, out, i=i: rows.__setitem__(i, rows[i] + inp[0].reshape(-1, 32).shape[0]))
        for i, e in enumerate(moe.experts)
    ]
    with torch.no_grad():
        out, _ = moe(x)
    for h in hooks:
        h.remove()
    _, _, chosen = _ref_moe(p, x, 2, True)
    assert all(len(set(c.tolist())) == 2 for c in chosen)
    expected = [int((chosen == e).sum()) for e in range(16)]
    assert rows == expected, f"各专家处理的行数 {rows}，应为 {expected}"
    assert sum(rows) == 10 * 2
    unused = [e for e in range(16) if expected[e] == 0]
    assert unused
    with torch.no_grad():
        for e in unused:
            for lin in moe.experts[e].children():
                lin.weight.add_(torch.randn_like(lin.weight))
        out2, _ = moe(x)
    torch.testing.assert_close(out2, out)


@pytest.mark.parametrize("n_heads,n_kv_heads", [(4, 2), (4, 1), (4, 4)])
def test_attention_matches_reference(n_heads, n_kv_heads):
    """注意力与参考实现一致：投影后按 head 做 QK RMSNorm，再做前后两半配对的 RoPE，causal GQA（含 MQA 和 MHA 退化情形）"""
    torch.manual_seed(5)
    attn = Qwen3MoeAttention(hidden_size=32, num_heads=n_heads, num_kv_heads=n_kv_heads, head_dim=12,
                             rope_theta=10000.0, rms_norm_eps=1e-6)
    _perturb_norms(attn)
    p = _copy_params(attn)
    x = torch.randn(2, 9, 32)
    with torch.no_grad():
        out = attn(x)
        torch.testing.assert_close(out, _ref_attention(p, x, n_heads, n_kv_heads, 12, 10000.0, 1e-6), **TOL)
        pos = torch.tensor([[3, 4, 5, 6, 7, 8, 9, 10, 11], [0, 2, 4, 6, 8, 10, 12, 14, 16]])
        torch.testing.assert_close(attn(x, pos), _ref_attention(p, x, n_heads, n_kv_heads, 12, 10000.0, 1e-6, pos), **TOL)


def test_attention_default_rope_theta():
    """rope_theta 默认 1000000，rms_norm_eps 默认 1e-6"""
    torch.manual_seed(6)
    attn = Qwen3MoeAttention(hidden_size=32, num_heads=4, num_kv_heads=2, head_dim=16)
    _perturb_norms(attn)
    p = _copy_params(attn)
    x = torch.randn(1, 12, 32)
    pos = torch.arange(12)[None] * 50
    with torch.no_grad():
        torch.testing.assert_close(attn(x, pos), _ref_attention(p, x, 4, 2, 16, 1000000.0, 1e-6, pos), **TOL)


def test_qk_norm_scale_invariance():
    """q_proj、k_proj 的权重乘以任意正数后输出不变（QK-norm 的效果）；v_proj 乘以 c 时输出乘以 c"""
    torch.manual_seed(7)
    attn = Qwen3MoeAttention(hidden_size=32, num_heads=4, num_kv_heads=2, head_dim=12)
    _perturb_norms(attn)
    x = torch.randn(2, 8, 32)
    with torch.no_grad():
        out = attn(x)
        attn.q_proj.weight.mul_(5.0)
        attn.k_proj.weight.mul_(0.5)
        torch.testing.assert_close(attn(x), out, rtol=1e-3, atol=1e-4)
        attn.v_proj.weight.mul_(3.0)
        torch.testing.assert_close(attn(x), 3 * out, **TOL)


def test_rope_relative_position():
    """位置编号整体平移不改变 block 的输出；position_ids 省略时等于 0..T-1；位置编号的间隔改变时输出随之改变"""
    torch.manual_seed(8)
    layer = Qwen3MoeDecoderLayer(**CFG)
    _perturb_norms(layer)
    x = torch.randn(2, 8, 32)
    pos = torch.arange(8).expand(2, 8)
    with torch.no_grad():
        out, logits = layer(x, pos)
        out_none, _ = layer(x)
        out_shift, logits_shift = layer(x, pos + 37)
        out_stretch, _ = layer(x, pos * 3)
    torch.testing.assert_close(out_none, out, **TOL)
    torch.testing.assert_close(out_shift, out, **TOL)
    torch.testing.assert_close(logits_shift, logits, **TOL)
    assert not torch.allclose(out_stretch[:, 1:], out[:, 1:], atol=1e-3)


@pytest.mark.parametrize("n_heads,n_kv_heads,norm_topk_prob", [(4, 2, True), (4, 4, False), (4, 1, True)])
def test_decoder_layer_matches_reference(n_heads, n_kv_heads, norm_topk_prob):
    """完整 decoder block 的输出和路由 logits 与参考实现一致：Pre-RMSNorm、注意力残差、MoE 残差"""
    torch.manual_seed(9)
    cfg = dict(CFG, num_attention_heads=n_heads, num_key_value_heads=n_kv_heads, norm_topk_prob=norm_topk_prob)
    layer = Qwen3MoeDecoderLayer(**cfg)
    _perturb_norms(layer)
    p = _copy_params(layer)
    x = torch.randn(2, 7, 32)
    with torch.no_grad():
        out, logits = layer(x)
        ref_out, ref_logits = _ref_layer(p, x, cfg)
    assert out.shape == (2, 7, 32) and logits.shape == (14, 8)
    torch.testing.assert_close(logits, ref_logits, **TOL)
    torch.testing.assert_close(out, ref_out, **TOL)


def test_causal():
    """改动第 t 个及之后的 token，不影响第 t 个之前位置的输出和路由 logits"""
    torch.manual_seed(10)
    layer = Qwen3MoeDecoderLayer(**CFG)
    _perturb_norms(layer)
    x = torch.randn(2, 9, 32)
    x2 = x.clone()
    x2[:, 5:] = torch.randn(2, 4, 32)
    with torch.no_grad():
        out, logits = layer(x)
        out2, logits2 = layer(x2)
    torch.testing.assert_close(out2[:, :5], out[:, :5], **TOL)
    torch.testing.assert_close(logits2.view(2, 9, 8)[:, :5], logits.view(2, 9, 8)[:, :5], **TOL)
    assert not torch.allclose(out2[:, 5:], out[:, 5:])


def test_residual_identity():
    """o_proj 和所有专家的 down_proj 置零时，block 的输出严格等于输入"""
    torch.manual_seed(11)
    layer = Qwen3MoeDecoderLayer(**CFG)
    with torch.no_grad():
        layer.self_attn.o_proj.weight.zero_()
        for e in layer.mlp.experts:
            e.down_proj.weight.zero_()
        x = torch.randn(2, 6, 32)
        out, _ = layer(x)
    assert torch.equal(out, x)

