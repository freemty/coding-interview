import ast
import inspect
import textwrap
import time

import numpy as np
import pytest

import solution
from solution import remove_short_runs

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


def ref(mask, k):
    """逐元素扫描的参考实现，只处理一维。"""
    m = np.asarray(mask).astype(bool).copy()
    n, i = len(m), 0
    while i < n:
        if m[i]:
            j = i
            while j < n and m[j]:
                j += 1
            if j - i < k:
                m[i:j] = False
            i = j
        else:
            i += 1
    return m


def ref_nd(mask, k):
    m = np.asarray(mask)
    flat = m.reshape(-1, m.shape[-1])
    return np.stack([ref(r, k) for r in flat]).reshape(m.shape) if flat.shape[0] else m.astype(bool)


def test_example():
    """题面中的例子"""
    m = np.array([1, 1, 0, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 1], dtype=bool)
    exp = np.array([0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0], dtype=bool)
    np.testing.assert_array_equal(remove_short_runs(m, 3), exp)


@pytest.mark.parametrize("k", range(1, 9))
def test_random_1d(k):
    """随机一维 mask 与逐元素扫描的参考实现一致"""
    rng = np.random.default_rng(k)
    for _ in range(60):
        n = int(rng.integers(1, 60))
        m = rng.random(n) < rng.uniform(0.2, 0.9)
        out = remove_short_runs(m, k)
        np.testing.assert_array_equal(out, ref(m, k), err_msg=f"mask={m.astype(int)}, k={k}")


def test_edges():
    """游程贴着首尾、全 0、全 1、空序列、min_run_length 大于 T"""
    cases = [
        (np.array([1, 1, 1, 0, 0, 1, 1], dtype=bool), 3),
        (np.array([1, 0, 1, 1, 1, 1], dtype=bool), 2),
        (np.zeros(10, dtype=bool), 3),
        (np.ones(10, dtype=bool), 3),
        (np.ones(10, dtype=bool), 10),
        (np.ones(10, dtype=bool), 11),
        (np.ones(4, dtype=bool), 1),
        (np.zeros(0, dtype=bool), 3),
    ]
    for m, k in cases:
        out = remove_short_runs(m, k)
        assert out.shape == m.shape
        np.testing.assert_array_equal(out, ref(m, k), err_msg=f"mask={m.astype(int)}, k={k}")


def test_batched_rows_independent():
    """多维输入按最后一维逐条处理，相邻行首尾的游程不会连在一起"""
    m = np.array([[0, 0, 0, 1, 1], [1, 1, 0, 0, 0]], dtype=bool)  # 展平后中间是长度 4 的游程
    np.testing.assert_array_equal(remove_short_runs(m, 3), np.zeros_like(m))
    rng = np.random.default_rng(7)
    for shape in [(5, 31), (3, 4, 17), (6, 1)]:
        m = rng.random(shape) < 0.6
        for k in (2, 4):
            np.testing.assert_array_equal(remove_short_runs(m, k), ref_nd(m, k))


def test_int_input_dtype_and_no_mutation():
    """0/1 整数输入同样正确，输出为 bool，输入不被修改"""
    m = np.array([[1, 1, 0, 1, 1, 1], [0, 1, 1, 1, 1, 0]], dtype=np.int64)
    before = m.copy()
    out = remove_short_runs(m, 3)
    assert out.dtype == np.bool_
    np.testing.assert_array_equal(out, ref_nd(m, 3))
    np.testing.assert_array_equal(m, before)


def test_large():
    """形状 (64, 2e5)、min_run_length=50 时 3 秒内完成，结果与参考实现抽查一致"""
    rng = np.random.default_rng(0)
    # 生成游程长度跨度较大的 mask：0/1 段交替，段长 1 到 120
    seg = rng.integers(1, 120, size=(64, 4000))
    vals = (np.arange(4000) % 2).astype(bool)
    m = np.stack([np.repeat(vals, s.astype(np.intp))[:200_000] for s in seg])
    t0 = time.time()
    out = remove_short_runs(m, 50)
    dt = time.time() - t0
    assert dt < 3, f"用时 {dt:.2f}s"
    for r in (0, 17, 63):
        np.testing.assert_array_equal(out[r], ref(m[r], 50))


def test_source():
    """源码检查：不导入 scipy、itertools，没有 Python 循环"""
    assert_no_import({"scipy", "itertools"})
    assert_no_loops(remove_short_runs)
