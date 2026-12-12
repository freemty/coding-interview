import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from solution import MLP, CausalSelfAttention, GPTBlock


def _gelu_tanh(x):
    return F.gelu(x, approximate="tanh")


def _randomize(module, seed=0):
    torch.manual_seed(seed)
    with torch.no_grad():
        for p in module.parameters():
            p.copy_(torch.randn_like(p) * 0.2)
    return module


def _reference(block, d_model, n_heads, d_ff):
    """用 nn.TransformerEncoderLayer(norm_first=True) 搭建同一个 Pre-LN block，并拷贝权重。"""
    ref = nn.TransformerEncoderLayer(
        d_model, n_heads, dim_feedforward=d_ff, dropout=0.0, activation=_gelu_tanh, batch_first=True, norm_first=True
    )
    with torch.no_grad():
        ref.norm1.weight.copy_(block.ln_1.weight)
        ref.norm1.bias.copy_(block.ln_1.bias)
        ref.norm2.weight.copy_(block.ln_2.weight)
        ref.norm2.bias.copy_(block.ln_2.bias)
        ref.self_attn.in_proj_weight.copy_(block.attn.c_attn.weight)
        ref.self_attn.in_proj_bias.copy_(block.attn.c_attn.bias)
        ref.self_attn.out_proj.weight.copy_(block.attn.c_proj.weight)
        ref.self_attn.out_proj.bias.copy_(block.attn.c_proj.bias)
        ref.linear1.weight.copy_(block.mlp.c_fc.weight)
        ref.linear1.bias.copy_(block.mlp.c_fc.bias)
        ref.linear2.weight.copy_(block.mlp.c_proj.weight)
        ref.linear2.bias.copy_(block.mlp.c_proj.bias)
    return ref.eval()


def _ref_forward(ref, x):
    T = x.shape[1]
    mask = nn.Transformer.generate_square_subsequent_mask(T)
    return ref(x, src_mask=mask, is_causal=True)


def test_submodule_shapes():
    """子模块名称和形状正确：c_attn 为 d 到 3d，前馈网络隐藏层默认 4d，d_ff 参数生效"""
    b = GPTBlock(32, 4)
    assert isinstance(b.ln_1, nn.LayerNorm) and isinstance(b.ln_2, nn.LayerNorm)
    assert isinstance(b.attn, CausalSelfAttention) and isinstance(b.mlp, MLP)
    assert b.attn.c_attn.weight.shape == (96, 32) and b.attn.c_proj.weight.shape == (32, 32)
    assert b.mlp.c_fc.weight.shape == (128, 32) and b.mlp.c_proj.weight.shape == (32, 128)
    assert GPTBlock(32, 4, d_ff=48).mlp.c_fc.weight.shape == (48, 32)


@pytest.mark.parametrize("d_model,n_heads,d_ff,T", [(32, 4, None, 6), (24, 3, 40, 5), (16, 1, None, 1)])
def test_matches_pre_ln_transformer_layer(d_model, n_heads, d_ff, T):
    """与 nn.TransformerEncoderLayer(norm_first=True, causal mask, tanh 近似 GELU) 输出一致"""
    block = _randomize(GPTBlock(d_model, n_heads, d_ff))
    ref = _reference(block, d_model, n_heads, d_ff or 4 * d_model)
    x = torch.randn(2, T, d_model)
    with torch.no_grad():
        torch.testing.assert_close(block(x), _ref_forward(ref, x), rtol=1e-4, atol=1e-5)


def test_mlp_uses_tanh_gelu():
    """前馈网络等于 c_proj(gelu_tanh(c_fc(x)))"""
    mlp = _randomize(MLP(16, 64))
    x = torch.randn(3, 16)
    expected = mlp.c_proj(_gelu_tanh(mlp.c_fc(x)))
    torch.testing.assert_close(mlp(x), expected)


def test_residual_identity_when_sublayers_zeroed():
    """两个子层的输出投影全为 0 时 block 是恒等映射（Pre-LN 的残差路径上没有 LayerNorm）"""
    block = _randomize(GPTBlock(32, 4))
    with torch.no_grad():
        for lin in (block.attn.c_proj, block.mlp.c_proj):
            lin.weight.zero_()
            lin.bias.zero_()
    x = torch.randn(2, 5, 32) * 3 + 1
    torch.testing.assert_close(block(x), x)


def test_causal_future_tokens_do_not_affect_past():
    """改动第 t 个及之后的 token，不影响第 t 个之前位置的输出"""
    block = _randomize(GPTBlock(32, 4), seed=2)
    x = torch.randn(2, 8, 32)
    x2 = x.clone()
    x2[:, 5:] = torch.randn(2, 3, 32) * 4
    y1, y2 = block(x), block(x2)
    torch.testing.assert_close(y1[:, :5], y2[:, :5])
    assert not torch.allclose(y1[:, 5:], y2[:, 5:])

