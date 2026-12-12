import ast
import inspect
import textwrap
from collections import Counter

import numpy as np
import pytest

import solution
from solution import knn_predict

# ---------- 源码检查：不写 Python 循环、不做全排序 ----------
LOOP_NODES = (ast.For, ast.AsyncFor, ast.While, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
LOOP_CALLS = {"map", "filter", "reduce", "apply_along_axis", "vectorize"}
BANNED = {"argsort", "sort", "sorted", "lexsort", "Counter", "apply_along_axis", "vectorize"}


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


# ---------- 朴素参考实现 ----------
def ref_knn(X_train, y_train, X_test, k):
    out = []
    for x in X_test:
        dists = [float(np.sum((x - t) ** 2)) for t in X_train]
        nearest = sorted(range(len(X_train)), key=lambda i: dists[i])[:k]
        counts = Counter(int(y_train[i]) for i in nearest)
        best = max(counts.values())
        out.append(min(label for label, c in counts.items() if c == best))
    return np.array(out)


@pytest.mark.parametrize("k,n_classes,seed", [(1, 3, 0), (4, 3, 1), (7, 5, 2), (10, 2, 3)])
def test_matches_naive_reference(k, n_classes, seed):
    """与朴素参考实现一致（k=1、4、7、10，含偶数 k 的平票），输出形状 (M,)、整数类型"""
    rng = np.random.default_rng(seed)
    X_train = rng.normal(size=(80, 3))
    y_train = rng.integers(0, n_classes, size=80)
    X_test = rng.normal(size=(25, 3))
    before = (X_train.copy(), y_train.copy(), X_test.copy())
    pred = knn_predict(X_train, y_train, X_test, k)
    assert pred.shape == (25,) and np.issubdtype(pred.dtype, np.integer)
    np.testing.assert_array_equal(pred, ref_knn(X_train, y_train, X_test, k))
    for a, b in zip(before, (X_train, y_train, X_test)):
        np.testing.assert_array_equal(a, b)  # 不修改输入


def test_k1_on_training_points():
    """k=1 时训练点预测为自身的标签"""
    rng = np.random.default_rng(4)
    X = rng.normal(size=(40, 5))
    y = rng.integers(0, 6, size=40)
    np.testing.assert_array_equal(knn_predict(X, y, X, 1), y)


def test_tie_break_smallest_label():
    """票数并列时取最小的标签（标签不连续）"""
    X_train = np.array([[1.0], [-2.0], [3.0], [4.0]])
    y_train = np.array([5, 3, 5, 3])
    X_test = np.array([[0.0]])
    assert knn_predict(X_train, y_train, X_test, 1).tolist() == [5]
    assert knn_predict(X_train, y_train, X_test, 2).tolist() == [3]
    assert knn_predict(X_train, y_train, X_test, 3).tolist() == [5]
    assert knn_predict(X_train, y_train, X_test, 4).tolist() == [3]


def test_k_equals_n_and_invalid_k():
    """k 等于训练集大小时都预测为整体多数类；k 不在 [1, N] 内时抛出 ValueError"""
    rng = np.random.default_rng(5)
    X_train = rng.normal(size=(9, 2))
    y_train = np.array([2, 0, 2, 1, 2, 0, 1, 2, 0])
    pred = knn_predict(X_train, y_train, rng.normal(size=(6, 2)), 9)
    np.testing.assert_array_equal(pred, np.full(6, 2))
    for k in (0, 10):
        with pytest.raises(ValueError):
            knn_predict(X_train, y_train, X_train, k)


def test_source_no_loops_no_sort():
    """源码检查：没有 Python 循环，不做全排序（argsort、sort、sorted），不用 Counter"""
    assert_no_loops(knn_predict)
    hit = used_names(knn_predict) & BANNED
    assert not hit, f"knn_predict 调用了禁止使用的函数：{sorted(hit)}"
