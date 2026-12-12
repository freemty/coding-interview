import ast
import inspect
import textwrap
import time

import numpy as np
import pytest

import solution
from solution import interval_mask

# ---------- 源码检查 ----------
LOOP_NODES = (ast.For, ast.AsyncFor, ast.While, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


def _own(name):
    f = getattr(solution, name, None)
    return f if inspect.isfunction(f) and f.__module__ == solution.__name__ else None


def _trees(func, path=()):
    """被测函数及其调用到的 solution 模块内函数的语法树，调用链出现环（递归）时判失败。"""
    assert func.__name__ not in path, f"{func.__name__} 通过递归调用代替循环"
    tree = ast.parse(textwrap.dedent(inspect.getsource(func)))
    out = [(func.__name__, tree)]
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and _own(node.id) is not None:
            out += _trees(_own(node.id), path + (func.__name__,))
    return out


def assert_no_loops(func):
    for name, tree in _trees(func):
        for node in ast.walk(tree):
            assert not isinstance(node, LOOP_NODES), f"{name} 中出现 Python 循环：{type(node).__name__}"
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in {"map", "filter", "reduce", "vectorize"}, f"{name} 用 {node.func.id} 代替循环"
            if isinstance(node, ast.Attribute):
                assert node.attr not in {"vectorize", "apply_along_axis", "frompyfunc"}, f"{name} 用 np.{node.attr} 代替循环"


def assert_not_using(func, banned):
    hit = set()
    for _, tree in _trees(func):
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                hit.add(node.attr)
            elif isinstance(node, ast.Name):
                hit.add(node.id)
    hit &= set(banned)
    assert not hit, f"{func.__name__} 使用了禁止的接口：{sorted(hit)}"


def assert_no_import(modules):
    tree = ast.parse(inspect.getsource(solution))
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            names = [node.module]
        for n in names:
            assert n.split(".")[0] not in modules, f"不允许导入 {n}"


def ref(t, iv):
    out = np.zeros(len(t), dtype=bool)
    for i, x in enumerate(t):
        for s, e in iv:
            if s <= x <= e:
                out[i] = True
                break
    return out


def test_simple():
    """手算的小例子：端点包含、重叠区间、区间外"""
    t = np.array([0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.5])
    iv = np.array([[1.0, 2.0], [1.8, 3.0], [5.5, 5.5]])
    exp = np.array([0, 1, 1, 1, 1, 1, 0, 1], dtype=bool)
    np.testing.assert_array_equal(interval_mask(t, iv), exp)


@pytest.mark.parametrize("seed", range(5))
def test_random(seed):
    """随机时间戳和区间（重叠、包含、单点区间）与双重循环参考一致"""
    rng = np.random.default_rng(seed)
    t = np.round(rng.uniform(0, 20, size=300), 1)            # 取一位小数，大量命中端点
    s = np.round(rng.uniform(0, 20, size=25), 1)
    e = s + np.round(rng.exponential(1.5, size=25), 1) * (rng.random(25) > 0.2)
    iv = np.stack([s, e], axis=1)
    out = interval_mask(t, iv)
    assert out.dtype == np.bool_ and out.shape == t.shape
    np.testing.assert_array_equal(out, ref(t, iv))


def test_empty():
    """M = 0 时全为 False；N = 0 时输出形状为 (0,)"""
    t = np.array([1.0, 2.0])
    np.testing.assert_array_equal(interval_mask(t, np.zeros((0, 2))), [False, False])
    assert interval_mask(np.zeros(0), np.array([[0.0, 1.0]])).shape == (0,)


def test_large():
    """N = 2e5、M = 1e5 时 2 秒内完成，结果与抽样的参考值一致"""
    rng = np.random.default_rng(42)
    t = rng.uniform(0, 1e6, size=200_000)
    s = rng.uniform(0, 1e6, size=100_000)
    iv = np.stack([s, s + rng.exponential(3.0, size=100_000)], axis=1)
    t0 = time.time()
    out = interval_mask(t, iv)
    dt = time.time() - t0
    assert dt < 2, f"用时 {dt:.2f}s"
    idx = rng.choice(200_000, size=200, replace=False)
    hit = ((iv[None, :, 0] <= t[idx, None]) & (t[idx, None] <= iv[None, :, 1])).any(axis=1)
    np.testing.assert_array_equal(out[idx], hit)


def test_source():
    """源码检查：没有 Python 循环"""
    assert_no_loops(interval_mask)
