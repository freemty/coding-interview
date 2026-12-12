import ast
import inspect
import math
import textwrap

import pytest
import torch
import torch.nn.functional as F

import solution
from solution import attention, batched_matmul, bilinear

# ---------- 源码检查：不写 Python 循环、禁用指定算子 ----------
LOOP_NODES = (ast.For, ast.AsyncFor, ast.While, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
LOOP_CALLS = {"map", "filter", "reduce"}


def _own_function(name):
    target = getattr(solution, name, None)
    if inspect.isfunction(target) and target.__module__ == solution.__name__:
        return target
    return None


def _collect(func, path=()):
    """被测函数及其调用到的 solution 模块内函数的语法树，调用链出现环（递归）时判失败。"""
    assert func.__name__ not in path, f"{func.__name__} 通过递归调用代替循环"
    tree = ast.parse(textwrap.dedent(inspect.getsource(func)))
    trees = [(func.__name__, tree)]
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and _own_function(node.id) is not None:
            trees += _collect(_own_function(node.id), path + (func.__name__,))
    return trees


def assert_no_loops(func):
    for name, tree in _collect(func):
        for node in ast.walk(tree):
            assert not isinstance(node, LOOP_NODES), f"{name} 中出现 Python 循环：{type(node).__name__}"
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in LOOP_CALLS, f"{name} 用 {node.func.id} 代替循环"


def used_names(func):
    """函数体里出现的属性名和外部名字（不含 solution 模块内自定义函数）。"""
    names = set()
    for _, tree in _collect(func):
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                names.add(node.attr)
            elif isinstance(node, ast.Name) and _own_function(node.id) is None:
                names.add(node.id)
    return names


def assert_not_using(func, banned):
    hit = used_names(func) & set(banned)
    assert not hit, f"{func.__name__} 调用了禁止使用的算子：{sorted(hit)}"


MATMUL_OPS = {"matmul", "bmm", "mm", "mv", "baddbmm", "addmm", "addbmm", "tensordot", "inner", "outer", "dot",
              "linear", "bilinear", "scaled_dot_product_attention", "multi_head_attention_forward"}


def assert_einsum_only(func):
    names = used_names(func)
    assert "einsum" in names, f"{func.__name__} 没有调用 torch.einsum"
    assert_not_using(func, MATMUL_OPS)
    for name, tree in _collect(func):
        for node in ast.walk(tree):
            op = getattr(node, "op", None)
            assert not isinstance(op, ast.MatMult), f"{name} 用了 @ 运算符，应改写为 torch.einsum"


# ---------- 数值用例 ----------
def _qkv(B, H, Lq, Lk, D, Dv, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(B, H, Lq, D, generator=g), torch.randn(B, H, Lk, D, generator=g),
            torch.randn(B, H, Lk, Dv, generator=g))


@pytest.mark.parametrize("shape", [(2, 3, 5, 5, 8, 8), (1, 4, 3, 7, 16, 6)])
def test_attention_matches_sdpa(shape):
    """attention 与 F.scaled_dot_product_attention 一致（Lq 与 Lk 不同、Dv 与 D 不同）"""
    q, k, v = _qkv(*shape)
    out = attention(q, k, v)
    assert out.shape == (shape[0], shape[1], shape[2], shape[5])
    torch.testing.assert_close(out, F.scaled_dot_product_attention(q, k, v), rtol=1e-4, atol=1e-5)


def test_attention_with_mask():
    """布尔 mask（因果 mask 和按 batch 的 padding mask）的结果与 F.scaled_dot_product_attention 一致"""
    q, k, v = _qkv(2, 2, 6, 6, 8, 8, seed=1)
    causal = torch.ones(6, 6, dtype=torch.bool).tril()
    torch.testing.assert_close(attention(q, k, v, causal),
                               F.scaled_dot_product_attention(q, k, v, attn_mask=causal), rtol=1e-4, atol=1e-5)
    lengths = torch.tensor([4, 6])
    padding = (torch.arange(6) < lengths[:, None])[:, None, None, :]  # (B, 1, 1, Lk)
    torch.testing.assert_close(attention(q, k, v, padding),
                               F.scaled_dot_product_attention(q, k, v, attn_mask=padding), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("a_shape,b_shape", [((4, 3, 5), (4, 5, 2)), ((2, 3, 4, 6), (2, 3, 6, 5)), ((3, 7), (7, 4))])
def test_batched_matmul(a_shape, b_shape):
    """batched_matmul 与 torch.matmul 一致（三维、四维和无批量维）"""
    g = torch.Generator().manual_seed(2)
    a, b = torch.randn(*a_shape, generator=g, dtype=torch.float64), torch.randn(*b_shape, generator=g, dtype=torch.float64)
    torch.testing.assert_close(batched_matmul(a, b), torch.matmul(a, b))


@pytest.mark.parametrize("lead", [(9,), (2, 5)])
def test_bilinear_matches_F_bilinear(lead):
    """bilinear 与 F.bilinear 一致（带 bias、不带 bias、多个前导维）"""
    g = torch.Generator().manual_seed(3)
    x1 = torch.randn(*lead, 4, generator=g, dtype=torch.float64)
    x2 = torch.randn(*lead, 6, generator=g, dtype=torch.float64)
    w = torch.randn(3, 4, 6, generator=g, dtype=torch.float64)
    b = torch.randn(3, generator=g, dtype=torch.float64)
    torch.testing.assert_close(bilinear(x1, x2, w, b), F.bilinear(x1, x2, w, b))
    torch.testing.assert_close(bilinear(x1, x2, w), F.bilinear(x1, x2, w))


@pytest.mark.parametrize("func", [attention, batched_matmul, bilinear], ids=lambda f: f.__name__)
def test_source_uses_einsum_without_loops(func):
    """源码检查：调用 torch.einsum，不用 @、matmul、bmm、F.bilinear 等，没有 Python 循环"""
    assert_no_loops(func)
    assert_einsum_only(func)
