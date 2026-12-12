import pytest
import torch
import torch.nn as nn

from solution import CrossAttention


def _reference_mha(attn, d_model, n_heads, d_kv):
    mha = nn.MultiheadAttention(d_model, n_heads, kdim=d_kv, vdim=d_kv, batch_first=True).double()
    with torch.no_grad():
        if mha._qkv_same_embed_dim:
            mha.in_proj_weight.copy_(torch.cat([attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight]))
        else:
            mha.q_proj_weight.copy_(attn.q_proj.weight)
            mha.k_proj_weight.copy_(attn.k_proj.weight)
            mha.v_proj_weight.copy_(attn.v_proj.weight)
        mha.in_proj_bias.copy_(torch.cat([attn.q_proj.bias, attn.k_proj.bias, attn.v_proj.bias]))
        mha.out_proj.weight.copy_(attn.out_proj.weight)
        mha.out_proj.bias.copy_(attn.out_proj.bias)
    return mha.eval()


def _setup(d_model=32, n_heads=4, d_kv=None, B=2, Tq=5, Tk=7, seed=0):
    torch.manual_seed(seed)
    attn = CrossAttention(d_model, n_heads, d_kv).double()
    x = torch.randn(B, Tq, d_model, dtype=torch.float64)
    mem = torch.randn(B, Tk, d_kv or d_model, dtype=torch.float64)
    return attn, x, mem


def test_projection_shapes():
    """q_proj 作用于 decoder 维度，k_proj 和 v_proj 作用于 encoder 维度"""
    attn = CrossAttention(32, 4, d_kv=24)
    assert (attn.q_proj.in_features, attn.q_proj.out_features) == (32, 32)
    assert (attn.k_proj.in_features, attn.k_proj.out_features) == (24, 32)
    assert (attn.v_proj.in_features, attn.v_proj.out_features) == (24, 32)
    assert (attn.out_proj.in_features, attn.out_proj.out_features) == (32, 32)
    assert CrossAttention(16, 2).k_proj.in_features == 16


@pytest.mark.parametrize("d_kv, Tq, Tk", [(None, 5, 7), (24, 3, 9), (40, 6, 1)])
def test_matches_nn_multihead_attention(d_kv, Tq, Tk):
    """复制权重后与 nn.MultiheadAttention(query=decoder, key=value=encoder) 输出一致，包括长度不同和维度不同"""
    attn, x, mem = _setup(d_kv=d_kv, Tq=Tq, Tk=Tk)
    mha = _reference_mha(attn, 32, 4, d_kv or 32)
    out = attn(x, mem)
    assert out.shape == (2, Tq, 32)
    ref, _ = mha(x, mem, mem, need_weights=False)
    torch.testing.assert_close(out, ref)


def test_padding_mask():
    """padding mask 与 nn.MultiheadAttention 的 key_padding_mask 一致，被屏蔽位置的内容不影响输出"""
    attn, x, mem = _setup(d_kv=24, Tq=4, Tk=8)
    pad = torch.zeros(2, 8, dtype=torch.bool)
    pad[1, 5:] = True
    pad[0, 7] = True
    mha = _reference_mha(attn, 32, 4, 24)
    out = attn(x, mem, pad)
    ref, _ = mha(x, mem, mem, key_padding_mask=pad, need_weights=False)
    torch.testing.assert_close(out, ref)
    mem2 = mem.clone()
    mem2[pad] = torch.randn(int(pad.sum()), 24, dtype=torch.float64) * 10
    torch.testing.assert_close(attn(x, mem2, pad), out)


def test_no_causal_mask():
    """不使用因果 mask：修改源序列最后一个位置会改变 decoder 第一个位置的输出"""
    attn, x, mem = _setup(Tq=6, Tk=6)
    out = attn(x, mem)
    mem2 = mem.clone()
    mem2[:, -1] += 3.0
    out2 = attn(x, mem2)
    assert (out2[:, 0] - out[:, 0]).abs().max() > 1e-6


def test_memory_permutation_invariance():
    """打乱源序列（连同 padding mask）的顺序不改变输出"""
    attn, x, mem = _setup(d_kv=24, Tk=9)
    pad = torch.zeros(2, 9, dtype=torch.bool)
    pad[0, 6:] = True
    perm = torch.randperm(9)
    torch.testing.assert_close(attn(x, mem[:, perm], pad[:, perm]), attn(x, mem, pad))


def test_decoder_positions_independent():
    """只修改 decoder 第 i 个位置的输入时，只有输出第 i 行变化"""
    attn, x, mem = _setup(Tq=5, Tk=7)
    out = attn(x, mem)
    x2 = x.clone()
    x2[:, 2] += 1.0
    out2 = attn(x2, mem)
    diff = (out2 - out).abs().amax(dim=(0, 2))
    assert diff[2] > 1e-6
    torch.testing.assert_close(out2[:, [0, 1, 3, 4]], out[:, [0, 1, 3, 4]])
