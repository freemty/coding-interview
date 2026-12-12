import ast
import inspect
import textwrap

import pytest
import torch
import torch.nn.functional as F

import solution
from solution import sliding_window_attention, sliding_window_mask


def _loop_mask(T, w):
    m = torch.zeros(T, T, dtype=torch.bool)
    for i in range(T):
        for j in range(T):
            m[i, j] = i - w < j <= i
    return m


def _qkv(B=2, H=3, T=12, d=8, seed=0):
    torch.manual_seed(seed)
    return tuple(torch.randn(B, H, T, d, dtype=torch.float64) for _ in range(3))


@pytest.mark.parametrize("T, w", [(5, 3), (10, 1), (10, 4), (7, 7), (6, 20)])
def test_mask_matches_definition(T, w):
    """带状 mask 与逐元素判断 i - w < j <= i 的结果一致，dtype 为 bool"""
    m = sliding_window_mask(T, w)
    assert m.dtype == torch.bool and m.shape == (T, T)
    assert torch.equal(m, _loop_mask(T, w))


def test_mask_built_with_triu_and_tril():
    """sliding_window_mask 调用 triu 和 tril 构造，函数体内没有 for 和 while"""
    tree = ast.parse(textwrap.dedent(inspect.getsource(solution.sliding_window_mask)))
    names = set()
    for node in ast.walk(tree):
        assert not isinstance(node, (ast.For, ast.While, ast.comprehension)), "不能使用循环"
        if isinstance(node, ast.Call):
            f = node.func
            names.add(f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None))
    assert "triu" in names and "tril" in names, "需要同时调用 triu 和 tril"


@pytest.mark.parametrize("w", [1, 3, 5])
def test_attention_matches_sdpa(w):
    """输出与 F.scaled_dot_product_attention 使用同一带状 mask 时一致"""
    q, k, v = _qkv()
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=_loop_mask(12, w))
    torch.testing.assert_close(sliding_window_attention(q, k, v, w), ref)


def test_large_window_equals_causal():
    """窗口不小于序列长度时等于普通因果注意力"""
    q, k, v = _qkv(T=9)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    torch.testing.assert_close(sliding_window_attention(q, k, v, 9), ref)
    torch.testing.assert_close(sliding_window_attention(q, k, v, 50), ref)


def test_window_one_returns_values():
    """窗口为 1 时每个位置只看到自身，输出等于 V"""
    q, k, v = _qkv()
    torch.testing.assert_close(sliding_window_attention(q, k, v, 1), v)


def test_locality():
    """修改位置 0 的键和值不影响位置 window 及之后的输出，但影响窗口内的位置"""
    w = 4
    q, k, v = _qkv(T=12)
    out = sliding_window_attention(q, k, v, w)
    k2, v2 = k.clone(), v.clone()
    k2[:, :, 0] += 5.0
    v2[:, :, 0] -= 5.0
    out2 = sliding_window_attention(q, k2, v2, w)
    torch.testing.assert_close(out2[:, :, w:], out[:, :, w:])
    assert (out2[:, :, :w] - out[:, :, :w]).abs().amax(dim=(0, 1, 3)).min() > 1e-6
