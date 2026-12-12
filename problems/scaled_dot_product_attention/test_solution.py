import ast
import inspect
import math

import pytest
import torch
import torch.nn.functional as F

import solution
from solution import causal_mask, padding_mask, scaled_dot_product_attention


def _qkv(B=2, H=3, L=5, S=5, d=8, dv=8, seed=0):
    torch.manual_seed(seed)
    return torch.randn(B, H, L, d), torch.randn(B, H, S, d), torch.randn(B, H, S, dv)


@pytest.mark.parametrize("L,S,d,dv", [(5, 5, 8, 8), (3, 7, 16, 4), (1, 6, 32, 12)])
def test_matches_sdpa_without_mask(L, S, d, dv):
    """无 mask 时与 F.scaled_dot_product_attention 一致（L 与 S 可以不同，d_v 可以不同于 d）"""
    q, k, v = _qkv(L=L, S=S, d=d, dv=dv)
    out, w = scaled_dot_product_attention(q, k, v)
    torch.testing.assert_close(out, F.scaled_dot_product_attention(q, k, v), rtol=1e-5, atol=1e-5)
    assert w.shape == (2, 3, L, S)
    torch.testing.assert_close(w.sum(-1), torch.ones(2, 3, L))


def test_scale_by_sqrt_d():
    """分数除以 sqrt(d)，scale 参数显式给出时使用给定值"""
    q, k, v = _qkv(L=4, S=4, d=64)
    _, w = scaled_dot_product_attention(q, k, v)
    expected = (q @ k.transpose(-2, -1) / math.sqrt(64)).softmax(-1)
    torch.testing.assert_close(w, expected, rtol=1e-5, atol=1e-6)
    out, _ = scaled_dot_product_attention(q, k, v, scale=0.3)
    torch.testing.assert_close(out, F.scaled_dot_product_attention(q, k, v, scale=0.3), rtol=1e-5, atol=1e-5)


def test_causal_mask():
    """causal_mask 是含对角线的下三角；is_causal=True 与 F.scaled_dot_product_attention 一致，且未来位置权重为 0"""
    m = causal_mask(4, 4)
    assert m.dtype == torch.bool and m.shape == (4, 4)
    assert torch.equal(m, torch.tensor([[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]], dtype=torch.bool))
    q, k, v = _qkv(L=6, S=6)
    out, w = scaled_dot_product_attention(q, k, v, is_causal=True)
    torch.testing.assert_close(out, F.scaled_dot_product_attention(q, k, v, is_causal=True), rtol=1e-5, atol=1e-5)
    assert torch.all(w[..., ~causal_mask(6, 6)] == 0)


def test_causal_future_tokens_do_not_affect_past():
    """改动第 t 个及之后的 key 和 value，不影响第 t 个之前位置的输出"""
    q, k, v = _qkv(L=7, S=7)
    out1, _ = scaled_dot_product_attention(q, k, v, is_causal=True)
    t = 4
    k2, v2 = k.clone(), v.clone()
    k2[..., t:, :] = torch.randn_like(k2[..., t:, :]) * 10
    v2[..., t:, :] = torch.randn_like(v2[..., t:, :]) * 10
    out2, _ = scaled_dot_product_attention(q, k2, v2, is_causal=True)
    torch.testing.assert_close(out1[..., :t, :], out2[..., :t, :])
    assert not torch.allclose(out1[..., t:, :], out2[..., t:, :])


def test_padding_mask():
    """padding_mask 的形状和取值正确；padding 位置权重为 0，改动 padding 位置的 key 和 value 不影响输出"""
    lengths = torch.tensor([5, 2, 4])
    m = padding_mask(lengths, 5)
    assert m.dtype == torch.bool and m.shape == (3, 1, 1, 5)
    assert m[:, 0, 0].tolist() == [[True] * 5, [True, True, False, False, False], [True] * 4 + [False]]
    q, k, v = _qkv(B=3, L=4, S=5)
    out, w = scaled_dot_product_attention(q, k, v, attn_mask=m)
    torch.testing.assert_close(out, F.scaled_dot_product_attention(q, k, v, attn_mask=m), rtol=1e-5, atol=1e-5)
    assert torch.all(w[1, ..., 2:] == 0)
    k2, v2 = k.clone(), v.clone()
    k2[1, :, 2:] = 100.0
    v2[1, :, 2:] = -100.0
    out2, _ = scaled_dot_product_attention(q, k2, v2, attn_mask=m)
    torch.testing.assert_close(out, out2)


def test_causal_and_padding_combined():
    """causal mask 与 padding mask 同时使用时与 F.scaled_dot_product_attention 一致"""
    q, k, v = _qkv(B=2, L=6, S=6)
    pm = padding_mask(torch.tensor([6, 3]), 6)
    out, _ = scaled_dot_product_attention(q, k, v, attn_mask=pm, is_causal=True)
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=pm & causal_mask(6, 6))
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)


def test_mask_value_is_neg_inf():
    """有效位置的分数是绝对值很大的负数时，被 mask 的位置权重仍为 0（mask 值必须是 -inf，-1e9 这类有限值会出错）"""
    q = torch.full((1, 1, 1, 4), 1e5)
    k = torch.full((1, 1, 3, 4), -1e5)
    v = torch.tensor([[[[1.0], [3.0], [100.0]]]])
    mask = torch.tensor([True, True, False])
    out, w = scaled_dot_product_attention(q, k, v, attn_mask=mask)
    assert w[0, 0, 0, 2].item() == 0.0
    torch.testing.assert_close(out, torch.tensor([[[[2.0]]]]))


def test_float_additive_mask():
    """浮点 attn_mask 直接加到分数上，与 F.scaled_dot_product_attention 一致"""
    q, k, v = _qkv(L=4, S=6)
    bias = torch.randn(1, 3, 4, 6)
    out, _ = scaled_dot_product_attention(q, k, v, attn_mask=bias)
    torch.testing.assert_close(out, F.scaled_dot_product_attention(q, k, v, attn_mask=bias), rtol=1e-5, atol=1e-5)


def _is_main_guard(node):
    return isinstance(node, ast.If) and "__name__" in ast.unparse(node.test)


def test_does_not_call_builtin_sdpa():
    """实现里不调用 PyTorch 内置的 scaled_dot_product_attention（__main__ 演示部分除外）"""
    tree = ast.parse(inspect.getsource(solution))
    body = [n for n in tree.body if not _is_main_guard(n)]
    for top in body:
        for node in ast.walk(top):
            if isinstance(node, ast.Attribute) and node.attr == "scaled_dot_product_attention":
                pytest.fail("不能调用 F.scaled_dot_product_attention")
            if isinstance(node, ast.ImportFrom) and any(a.name == "scaled_dot_product_attention" for a in node.names):
                pytest.fail("不能导入内置的 scaled_dot_product_attention")
