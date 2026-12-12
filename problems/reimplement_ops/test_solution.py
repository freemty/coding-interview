import ast
import inspect
import textwrap

import pytest
import torch

import solution
from solution import cumsum, repeat_interleave, topk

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


# 三个函数都不能调用被重新实现的算子，也不能借助排序类算子
BANNED = {"repeat_interleave", "topk", "cumsum", "cumsum_", "cumprod", "logcumsumexp", "cumulative_trapezoid",
          "sort", "argsort", "msort", "kthvalue"}


# ---------- repeat_interleave ----------
@pytest.mark.parametrize("dim", [None, 0, 1, -1])
def test_repeat_interleave_int(dim):
    """repeats 为整数时与 torch.repeat_interleave 一致（dim 为 None 时先展平）"""
    x = torch.arange(12).reshape(3, 4)
    assert torch.equal(repeat_interleave(x, 3, dim), torch.repeat_interleave(x, 3, dim))


def test_repeat_interleave_tensor():
    """repeats 为张量（含 0 次）时与 torch.repeat_interleave 一致，dtype 保持不变"""
    x = torch.arange(5, dtype=torch.float64)
    r = torch.tensor([2, 0, 3, 1, 0])
    assert torch.equal(repeat_interleave(x, r, 0), torch.repeat_interleave(x, r, 0))
    m = torch.arange(12, dtype=torch.int32).reshape(3, 4)
    r0, r1 = torch.tensor([1, 0, 4]), torch.tensor([0, 2, 1, 3])
    out = repeat_interleave(m, r0, 0)
    assert out.dtype == torch.int32
    assert torch.equal(out, torch.repeat_interleave(m, r0, 0))
    assert torch.equal(repeat_interleave(m, r1, 1), torch.repeat_interleave(m, r1, 1))
    xs = torch.randn(3, 4, dtype=torch.float64)
    assert torch.equal(repeat_interleave(xs, r1, 1), torch.repeat_interleave(xs, r1, 1))


# ---------- topk ----------
def _distinct(shape, seed):
    g = torch.Generator().manual_seed(seed)
    n = 1
    for s in shape:
        n *= s
    return (torch.randperm(n, generator=g).to(torch.float64) / 7 - 3).reshape(shape)


@pytest.mark.parametrize("shape,k,dim", [((10,), 3, 0), ((4, 9), 1, -1), ((4, 9), 9, 1), ((5, 6, 7), 4, 0),
                                         ((3, 8, 5), 2, 1)])
@pytest.mark.parametrize("largest", [True, False])
def test_topk_distinct(shape, k, dim, largest):
    """取值互不相同时，values 和 indices 与 torch.topk 完全相同（多种 dim、k=1、k 等于维长、largest=False）"""
    x = _distinct(shape, seed=k + len(shape))
    v, i = topk(x, k, dim, largest)
    rv, ri = torch.topk(x, k, dim, largest=largest, sorted=True)
    assert torch.equal(v, rv) and torch.equal(i, ri)


@pytest.mark.parametrize("largest", [True, False])
def test_topk_ties(largest):
    """存在相同取值时，values 与 torch.topk 一致，取值相同的元素中下标小的排在前面"""
    g = torch.Generator().manual_seed(11)
    x = torch.randint(0, 4, (6, 10), generator=g).to(torch.float32)
    v, i = topk(x, 5, -1, largest)
    rv, _ = torch.topk(x, 5, -1, largest=largest)
    assert torch.equal(v, rv)
    _, stable = torch.sort(x, dim=-1, descending=largest, stable=True)
    assert torch.equal(i, stable[:, :5])
    assert torch.equal(x.gather(-1, i), v)
    xi = torch.tensor([3, 1, 3, 2, 1])
    vi, ii = topk(xi, 3)
    assert vi.dtype == torch.int64 and torch.equal(vi, torch.tensor([3, 3, 2])) and torch.equal(ii, torch.tensor([0, 2, 3]))


# ---------- cumsum ----------
@pytest.mark.parametrize("shape,dim", [((9,), 0), ((4, 6), 0), ((4, 6), 1), ((3, 5, 4), -1), ((3, 5, 4), 1)])
def test_cumsum_float(shape, dim):
    """浮点输入与 torch.cumsum 一致（多种 dim），dtype 保持不变"""
    g = torch.Generator().manual_seed(len(shape) * 10 + dim)
    x = torch.randn(*shape, generator=g)
    out = cumsum(x, dim)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, torch.cumsum(x, dim), rtol=1e-5, atol=1e-5)


def test_cumsum_integer_and_bool():
    """整数和布尔输入的结果与 torch.cumsum 完全相同，dtype 为 int64"""
    g = torch.Generator().manual_seed(3)
    x64 = torch.randint(-1000, 1000, (5, 7), generator=g)
    x32 = x64.to(torch.int32)
    xb = x64 > 0
    for x, dim in [(x64, 1), (x32, 0), (xb, 1)]:
        out = cumsum(x, dim)
        ref = torch.cumsum(x, dim)
        assert out.dtype == ref.dtype == torch.int64
        assert torch.equal(out, ref)


@pytest.mark.parametrize("func", [repeat_interleave, topk, cumsum], ids=lambda f: f.__name__)
def test_source_no_loops_no_builtin(func):
    """源码检查：没有 Python 循环，不调用 repeat_interleave、topk、cumsum 和 sort、argsort、kthvalue 等排序算子"""
    assert_no_loops(func)
    assert_not_using(func, BANNED)
