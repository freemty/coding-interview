import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from solution import GPT, GPTBlock

V, BLOCK, D, NL, NH = 50, 12, 32, 2, 4


def _model(seed=0):
    torch.manual_seed(seed)
    return GPT(vocab_size=V, block_size=BLOCK, d_model=D, n_layers=NL, n_heads=NH)


def _gelu_tanh(x):
    return F.gelu(x, approximate="tanh")


def _ref_layer(block):
    ref = nn.TransformerEncoderLayer(
        D, NH, dim_feedforward=4 * D, dropout=0.0, activation=_gelu_tanh, batch_first=True, norm_first=True
    )
    with torch.no_grad():
        ref.norm1.load_state_dict(block.ln_1.state_dict())
        ref.norm2.load_state_dict(block.ln_2.state_dict())
        ref.self_attn.in_proj_weight.copy_(block.attn.c_attn.weight)
        ref.self_attn.in_proj_bias.copy_(block.attn.c_attn.bias)
        ref.self_attn.out_proj.load_state_dict(block.attn.c_proj.state_dict())
        ref.linear1.load_state_dict(block.mlp.c_fc.state_dict())
        ref.linear2.load_state_dict(block.mlp.c_proj.state_dict())
    return ref.eval()


def _reference_logits(model, idx):
    """用 F.embedding、nn.TransformerEncoderLayer(norm_first=True) 和 F.layer_norm 重新计算 logits。"""
    T = idx.shape[1]
    x = F.embedding(idx, model.wte.weight) + model.wpe.weight[:T]
    mask = nn.Transformer.generate_square_subsequent_mask(T)
    for block in model.blocks:
        x = _ref_layer(block)(x, src_mask=mask, is_causal=True)
    x = F.layer_norm(x, (D,), model.ln_f.weight, model.ln_f.bias)
    return x @ model.wte.weight.T


def test_structure():
    """wte、wpe、blocks、ln_f、lm_head 的类型和形状正确，lm_head 没有 bias"""
    m = _model()
    assert isinstance(m.wte, nn.Embedding) and m.wte.weight.shape == (V, D)
    assert isinstance(m.wpe, nn.Embedding) and m.wpe.weight.shape == (BLOCK, D)
    assert isinstance(m.blocks, nn.ModuleList) and len(m.blocks) == NL
    assert all(isinstance(b, GPTBlock) for b in m.blocks)
    assert isinstance(m.ln_f, nn.LayerNorm)
    assert isinstance(m.lm_head, nn.Linear) and m.lm_head.bias is None


def test_weight_tying():
    """lm_head.weight 与 wte.weight 是同一个参数，参数量不重复计算"""
    m = _model()
    assert m.lm_head.weight is m.wte.weight
    block_params = sum(p.numel() for p in m.blocks[0].parameters())
    expected = V * D + BLOCK * D + NL * block_params + 2 * D
    assert sum(p.numel() for p in m.parameters()) == expected


def test_logits_match_reference():
    """logits 与逐层用 nn.TransformerEncoderLayer(norm_first=True) 计算的参考结果一致"""
    m = _model(1)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    idx = torch.randint(0, V, (3, 9))
    with torch.no_grad():
        logits, loss = m(idx)
        assert loss is None
        assert logits.shape == (3, 9, V)
        torch.testing.assert_close(logits, _reference_logits(m, idx), rtol=1e-4, atol=1e-5)


def test_loss_shifts_labels_by_one():
    """loss 用第 t 个位置的 logits 预测第 t+1 个 token，等于错位一位后的 cross entropy"""
    m = _model(2)
    idx = torch.randint(0, V, (2, 10))
    logits, loss = m(idx, labels=idx)
    expected = F.cross_entropy(logits[:, :-1].reshape(-1, V), idx[:, 1:].reshape(-1))
    torch.testing.assert_close(loss, expected)
    unshifted = F.cross_entropy(logits.reshape(-1, V), idx.reshape(-1))
    assert not torch.allclose(loss, unshifted)


def test_ignore_index():
    """labels 中值为 -100 的位置不计入 loss"""
    m = _model(3)
    idx = torch.randint(0, V, (2, 8))
    labels = idx.clone()
    labels[0, 5:] = -100
    labels[1, 1:3] = -100
    logits, loss = m(idx, labels=labels)
    lg = logits[:, :-1].reshape(-1, V)
    lb = labels[:, 1:].reshape(-1)
    keep = lb != -100
    expected = F.cross_entropy(lg[keep], lb[keep])
    torch.testing.assert_close(loss, expected)


def test_causal_future_tokens_do_not_affect_past():
    """改动第 t 个及之后的 token，不影响第 t 个之前位置的 logits"""
    m = _model(4)
    idx = torch.randint(0, V, (2, BLOCK))
    idx2 = idx.clone()
    idx2[:, 7:] = (idx2[:, 7:] + 1) % V
    with torch.no_grad():
        a, _ = m(idx)
        b, _ = m(idx2)
    torch.testing.assert_close(a[:, :7], b[:, :7])
    assert not torch.allclose(a[:, 7:], b[:, 7:])


def test_init_loss_near_log_vocab():
    """权重按 N(0, 0.02^2) 初始化，初始 loss 接近 ln(vocab_size)"""
    m = _model(5)
    assert abs(m.wte.weight.std().item() - 0.02) < 0.004
    assert abs(m.wpe.weight.std().item() - 0.02) < 0.004
    assert torch.all(m.blocks[0].attn.c_attn.bias == 0)
    idx = torch.randint(0, V, (4, BLOCK))
    with torch.no_grad():
        _, loss = m(idx, labels=idx)
    assert abs(loss.item() - math.log(V)) < 0.15
