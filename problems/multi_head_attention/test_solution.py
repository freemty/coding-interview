import pytest
import torch
import torch.nn as nn

from solution import MultiHeadAttention, merge_heads, split_heads


def _pair(E=32, H=4, bias=True, seed=0):
    torch.manual_seed(seed)
    mha = MultiHeadAttention(E, H, bias=bias)
    ref = nn.MultiheadAttention(E, H, bias=bias, batch_first=True)
    with torch.no_grad():
        ref.in_proj_weight.copy_(torch.cat([mha.q_proj.weight, mha.k_proj.weight, mha.v_proj.weight]))
        ref.out_proj.weight.copy_(mha.out_proj.weight)
        if bias:
            ref.in_proj_bias.copy_(torch.cat([mha.q_proj.bias, mha.k_proj.bias, mha.v_proj.bias]))
            ref.out_proj.bias.copy_(mha.out_proj.bias)
    return mha, ref


def test_projection_layers():
    """q_proj、k_proj、v_proj、out_proj 都是 embed_dim 到 embed_dim 的 nn.Linear，bias 参数生效"""
    mha = MultiHeadAttention(24, 3)
    for name in ["q_proj", "k_proj", "v_proj", "out_proj"]:
        layer = getattr(mha, name)
        assert isinstance(layer, nn.Linear) and layer.weight.shape == (24, 24), name
        assert layer.bias is not None
    assert MultiHeadAttention(24, 3, bias=False).q_proj.bias is None
    assert sum(p.numel() for p in mha.parameters()) == 4 * (24 * 24 + 24)


def test_split_heads_layout():
    """split_heads 把最后一维按连续的 head_dim 段切开：out[b, h, t] == x[b, t, h*Dh:(h+1)*Dh]"""
    torch.manual_seed(0)
    x = torch.randn(2, 5, 12)
    y = split_heads(x, 3)
    assert y.shape == (2, 3, 5, 4)
    for h in range(3):
        torch.testing.assert_close(y[:, h], x[:, :, 4 * h : 4 * h + 4])


def test_merge_heads_inverse():
    """merge_heads 是 split_heads 的逆操作，输入是 transpose 之后不连续的张量时也正确"""
    torch.manual_seed(0)
    x = torch.randn(2, 7, 24)
    torch.testing.assert_close(merge_heads(split_heads(x, 6)), x)
    y = torch.randn(2, 5, 3, 4).transpose(1, 2)  # (B, H, T, Dh)，不连续
    z = merge_heads(y)
    assert z.shape == (2, 5, 12)
    torch.testing.assert_close(z[:, :, 4:8], y[:, 1])


@pytest.mark.parametrize("E,H,bias", [(32, 4, True), (24, 1, True), (48, 8, False)])
def test_self_attention_matches_nn_mha(E, H, bias):
    """自注意力输出与 nn.MultiheadAttention（batch_first=True）一致"""
    mha, ref = _pair(E, H, bias)
    x = torch.randn(3, 6, E)
    torch.testing.assert_close(mha(x, x, x), ref(x, x, x, need_weights=False)[0], rtol=1e-4, atol=1e-5)


def test_cross_attention_different_lengths():
    """查询长度和键长度不同的交叉注意力与 nn.MultiheadAttention 一致"""
    mha, ref = _pair(32, 4)
    q = torch.randn(2, 3, 32)
    kv = torch.randn(2, 9, 32)
    out = mha(q, kv, kv)
    assert out.shape == (2, 3, 32)
    torch.testing.assert_close(out, ref(q, kv, kv, need_weights=False)[0], rtol=1e-4, atol=1e-5)


def test_key_padding_mask():
    """key_padding_mask（True 表示 padding）与 nn.MultiheadAttention 一致，padding 位置的内容不影响输出"""
    mha, ref = _pair(32, 4)
    x = torch.randn(2, 6, 32)
    kpm = torch.tensor([[False] * 6, [False] * 3 + [True] * 3])
    out = mha(x, x, x, key_padding_mask=kpm)
    torch.testing.assert_close(out, ref(x, x, x, key_padding_mask=kpm, need_weights=False)[0], rtol=1e-4, atol=1e-5)
    x2 = x.clone()
    x2[1, 3:] = torch.randn(3, 32) * 50
    out2 = mha(x2, x2, x2, key_padding_mask=kpm)
    torch.testing.assert_close(out[1, :3], out2[1, :3])


def test_causal():
    """is_causal=True 与带上三角 mask 的 nn.MultiheadAttention 一致，改动未来 token 不影响过去位置的输出"""
    mha, ref = _pair(32, 4)
    x = torch.randn(2, 7, 32)
    out = mha(x, x, x, is_causal=True)
    future = torch.ones(7, 7, dtype=torch.bool).triu(1)
    torch.testing.assert_close(out, ref(x, x, x, attn_mask=future, need_weights=False)[0], rtol=1e-4, atol=1e-5)
    x2 = x.clone()
    x2[:, 4:] = torch.randn(2, 3, 32)
    out2 = mha(x2, x2, x2, is_causal=True)
    torch.testing.assert_close(out[:, :4], out2[:, :4])

