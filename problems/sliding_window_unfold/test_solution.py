import ast
import inspect
import textwrap

import pytest
import torch
import torch.nn.functional as F

import solution
from solution import conv1d_unfold, windows_as_strided, windows_unfold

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


CONV_OPS = {"conv1d", "conv2d", "conv3d", "convolution", "_convolution", "Conv1d", "Conv2d", "conv_tbc"}


def _ref_windows(x, window, stride):
    """逐个切片再堆叠，作为参考结果（测试代码里允许循环）。"""
    n = (x.shape[-1] - window) // stride + 1
    return torch.stack([x[..., i * stride:i * stride + window] for i in range(n)], dim=-2)


PARAMS = [(10, 3, 1), (10, 4, 2), (11, 4, 3), (12, 2, 5), (7, 7, 1), (9, 1, 1)]
WINDOW_FUNCS = [windows_unfold, windows_as_strided]


@pytest.mark.parametrize("func", WINDOW_FUNCS, ids=lambda f: f.__name__)
@pytest.mark.parametrize("L,window,stride", PARAMS)
def test_windows_values(func, L, window, stride):
    """窗口内容与逐个切片的结果一致（L 不整除、stride 大于窗口、窗口等于全长、窗口长 1）"""
    x = torch.arange(2 * 3 * L, dtype=torch.float32).reshape(2, 3, L)
    out = func(x, window, stride)
    ref = _ref_windows(x, window, stride)
    assert out.shape == ref.shape, f"形状应为 {tuple(ref.shape)}，得到 {tuple(out.shape)}"
    assert torch.equal(out, ref)
    assert torch.equal(func(x[0, 0], window, stride), _ref_windows(x[0, 0], window, stride))


@pytest.mark.parametrize("func", WINDOW_FUNCS, ids=lambda f: f.__name__)
def test_non_contiguous_input(func):
    """输入是转置或带步长切片得到的非连续张量时，窗口内容仍然正确"""
    base = torch.arange(4 * 13, dtype=torch.float64).reshape(4, 13)
    xt = base.T                       # (13, 4)，最后一维步长为 13
    assert torch.equal(func(xt, 3, 1), _ref_windows(xt, 3, 1))
    xs = base[1:, ::2]                # 最后一维步长为 2，存储偏移不为 0
    assert torch.equal(func(xs, 2, 2), _ref_windows(xs, 2, 2))


def test_as_strided_is_view():
    """windows_as_strided 返回与输入共享存储的视图（输入带存储偏移），修改输入后窗口同步变化"""
    base = torch.arange(40, dtype=torch.float32)
    x = base[3:].reshape(1, 37)
    out = windows_as_strided(x, 5, 3)
    assert out.untyped_storage().data_ptr() == x.untyped_storage().data_ptr(), "结果应当是视图，没有拷贝数据"
    x[0, 6] = -1.0
    assert out[0, 1, 3] == -1 and out[0, 2, 0] == -1


@pytest.mark.parametrize("B,C_in,C_out,L,K,stride", [(2, 3, 5, 12, 4, 1), (1, 4, 2, 15, 3, 2), (3, 1, 1, 8, 8, 1)])
def test_conv1d_matches_F_conv1d(B, C_in, C_out, L, K, stride):
    """conv1d_unfold 与 F.conv1d 一致（带 bias、不带 bias、stride 大于 1、卷积核等于全长）"""
    g = torch.Generator().manual_seed(B * 100 + L)
    x = torch.randn(B, C_in, L, generator=g, dtype=torch.float64)
    w = torch.randn(C_out, C_in, K, generator=g, dtype=torch.float64)
    b = torch.randn(C_out, generator=g, dtype=torch.float64)
    torch.testing.assert_close(conv1d_unfold(x, w, b, stride), F.conv1d(x, w, b, stride=stride))
    torch.testing.assert_close(conv1d_unfold(x, w, stride=stride), F.conv1d(x, w, stride=stride))


def test_source_windows_unfold():
    """源码检查：windows_unfold 调用 unfold，不调用 as_strided，没有 Python 循环"""
    assert_no_loops(windows_unfold)
    assert "unfold" in used_names(windows_unfold), "windows_unfold 应当调用 Tensor.unfold"
    assert_not_using(windows_unfold, {"as_strided", "as_strided_"})


def test_source_windows_as_strided():
    """源码检查：windows_as_strided 调用 as_strided，不调用 unfold，没有 Python 循环"""
    assert_no_loops(windows_as_strided)
    assert "as_strided" in used_names(windows_as_strided), "windows_as_strided 应当调用 torch.as_strided"
    assert_not_using(windows_as_strided, {"unfold", "sliding_window_view"})


def test_source_conv1d():
    """源码检查：conv1d_unfold 通过 unfold 或 as_strided 取窗口，不调用 F.conv1d 等卷积算子，没有 Python 循环"""
    assert_no_loops(conv1d_unfold)
    assert used_names(conv1d_unfold) & {"unfold", "as_strided"}, "conv1d_unfold 应当用 unfold 或 as_strided 取窗口"
    assert_not_using(conv1d_unfold, CONV_OPS)
