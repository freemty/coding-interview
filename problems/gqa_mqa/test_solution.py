import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from solution import GroupedQueryAttention, repeat_kv


def _sdpa_reference(attn, x, is_causal):
    """用 F.scaled_dot_product_attention(enable_gqa=True) 计算参考输出。"""
    B, T, _ = x.shape
    Dh = attn.head_dim
    q = attn.q_proj(x).view(B, T, attn.n_heads, Dh).transpose(1, 2)
    k = attn.k_proj(x).view(B, T, attn.n_kv_heads, Dh).transpose(1, 2)
    v = attn.v_proj(x).view(B, T, attn.n_kv_heads, Dh).transpose(1, 2)
    out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal, enable_gqa=True)
    return attn.o_proj(out.transpose(1, 2).reshape(B, T, -1))


def test_projection_shapes():
    """k_proj、v_proj 的输出维度为 n_kv_heads * head_dim，所有投影都不带 bias；n_heads 不能被 n_kv_heads 整除时报错"""
    a = GroupedQueryAttention(64, 8, 2)
    assert a.q_proj.weight.shape == (64, 64)
    assert a.k_proj.weight.shape == (16, 64) and a.v_proj.weight.shape == (16, 64)
    assert a.o_proj.weight.shape == (64, 64)
    assert all(getattr(a, n).bias is None for n in ["q_proj", "k_proj", "v_proj", "o_proj"])
    assert sum(p.numel() for p in a.parameters()) == 64 * 64 * 2 + 16 * 64 * 2
    with pytest.raises(AssertionError):
        GroupedQueryAttention(64, 8, 3)


@pytest.mark.parametrize("n_rep", [1, 2, 4])
def test_repeat_kv_order(n_rep):
    """repeat_kv 与 torch.repeat_interleave(dim=1) 一致：输出第 h 个 head 等于输入第 h // n_rep 个 head"""
    torch.manual_seed(0)
    x = torch.randn(2, 3, 5, 4)
    y = repeat_kv(x, n_rep)
    assert y.shape == (2, 3 * n_rep, 5, 4)
    torch.testing.assert_close(y, torch.repeat_interleave(x, n_rep, dim=1))
    for h in range(3 * n_rep):
        torch.testing.assert_close(y[:, h], x[:, h // n_rep])


@pytest.mark.parametrize("n_heads,n_kv_heads", [(8, 2), (8, 4), (6, 3)])
def test_gqa_matches_sdpa_enable_gqa(n_heads, n_kv_heads):
    """GQA 输出与 F.scaled_dot_product_attention(enable_gqa=True) 一致（causal 和非 causal）"""
    torch.manual_seed(0)
    attn = GroupedQueryAttention(48, n_heads, n_kv_heads)
    x = torch.randn(2, 7, 48)
    with torch.no_grad():
        for causal in [True, False]:
            torch.testing.assert_close(attn(x, is_causal=causal), _sdpa_reference(attn, x, causal), rtol=1e-4, atol=1e-5)


def test_mqa_single_kv_head():
    """MQA（n_kv_heads=1）中所有 query head 共用同一组 K 和 V"""
    torch.manual_seed(1)
    attn = GroupedQueryAttention(32, 4, 1)
    x = torch.randn(2, 6, 32)
    B, T, Dh = 2, 6, 8
    with torch.no_grad():
        q = attn.q_proj(x).view(B, T, 4, Dh).transpose(1, 2)
        k = attn.k_proj(x).view(B, 1, T, Dh)
        v = attn.v_proj(x).view(B, 1, T, Dh)
        out = F.scaled_dot_product_attention(q, k.expand(B, 4, T, Dh), v.expand(B, 4, T, Dh), is_causal=True)
        ref = attn.o_proj(out.transpose(1, 2).reshape(B, T, 32))
        torch.testing.assert_close(attn(x), ref, rtol=1e-4, atol=1e-5)


def test_mha_special_case_matches_nn_mha():
    """n_kv_heads == n_heads 时退化为普通多头注意力，与 nn.MultiheadAttention(bias=False) 一致"""
    torch.manual_seed(2)
    attn = GroupedQueryAttention(32, 4, 4)
    ref = nn.MultiheadAttention(32, 4, bias=False, batch_first=True)
    with torch.no_grad():
        ref.in_proj_weight.copy_(torch.cat([attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight]))
        ref.out_proj.weight.copy_(attn.o_proj.weight)
        x = torch.randn(2, 5, 32)
        mask = torch.ones(5, 5, dtype=torch.bool).triu(1)
        torch.testing.assert_close(attn(x), ref(x, x, x, attn_mask=mask, need_weights=False)[0], rtol=1e-4, atol=1e-5)


def test_causal_future_tokens_do_not_affect_past():
    """改动第 t 个及之后的 token，不影响第 t 个之前位置的输出"""
    torch.manual_seed(3)
    attn = GroupedQueryAttention(32, 8, 2)
    x = torch.randn(2, 8, 32)
    x2 = x.clone()
    x2[:, 5:] = torch.randn(2, 3, 32)
    with torch.no_grad():
        y1, y2 = attn(x), attn(x2)
    torch.testing.assert_close(y1[:, :5], y2[:, :5])
    assert not torch.allclose(y1[:, 5:], y2[:, 5:])
