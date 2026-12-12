import copy
import sys
import time

import numpy as np
import pytest

from solution import filter_rows

CMP = {"==": np.equal, "!=": np.not_equal, "<": np.less, "<=": np.less_equal, ">": np.greater, ">=": np.greater_equal}


def ref(node, table):
    n = len(next(iter(table.values())))
    op = node["op"]
    if op == "cmp":
        col = table[node["col"]]
        if node["cmp"] == "in":
            return np.isin(col, node["value"])
        return CMP[node["cmp"]](col, node["value"])
    if op == "and":
        out = np.ones(n, dtype=bool)
        for c in node["children"]:
            out &= ref(c, table)
        return out
    if op == "or":
        out = np.zeros(n, dtype=bool)
        for c in node["children"]:
            out |= ref(c, table)
        return out
    return ~ref(node["children"][0], table)


def leaf(col, cmp, value):
    return {"op": "cmp", "col": col, "cmp": cmp, "value": value}


def make_table(rng, n):
    return {"a": rng.integers(0, 10, n), "b": rng.normal(size=n), "c": rng.integers(0, 3, n)}


def rand_tree(rng, depth):
    if depth == 0 or rng.random() < 0.3:
        col = rng.choice(["a", "b", "c"])
        cmp = rng.choice(list(CMP) + ["in"])
        if cmp == "in":
            return leaf(col, "in", list(rng.integers(0, 10, 3)))
        return leaf(col, cmp, float(rng.normal()) if col == "b" else int(rng.integers(0, 10)))
    op = rng.choice(["and", "or", "not"])
    if op == "not":
        return {"op": "not", "children": [rand_tree(rng, depth - 1)]}
    return {"op": op, "children": [rand_tree(rng, depth - 1) for _ in range(int(rng.integers(0, 4)))]}


def test_example():
    """WHERE (a >= 3 AND a < 7 AND NOT c == 1) OR b IN (-1, 2) 的手算结果"""
    table = {"a": np.array([1, 3, 5, 7, 4, 6]), "b": np.array([2, 0, -1, 2, 5, 9]), "c": np.array([0, 0, 1, 2, 2, 1])}
    tree = {"op": "or", "children": [
        {"op": "and", "children": [leaf("a", ">=", 3), leaf("a", "<", 7),
                                   {"op": "not", "children": [leaf("c", "==", 1)]}]},
        leaf("b", "in", [-1, 2]),
    ]}
    np.testing.assert_array_equal(filter_rows(tree, table), [True, True, True, True, True, False])
    for cmp, exp in [("==", [0, 1, 0, 0, 0, 0]), ("!=", [1, 0, 1, 1, 1, 1]), ("<=", [1, 1, 0, 0, 0, 0]),
                     (">", [0, 0, 1, 1, 1, 1])]:
        np.testing.assert_array_equal(filter_rows(leaf("a", cmp, 3), table), np.array(exp, dtype=bool))


@pytest.mark.parametrize("seed", range(5))
def test_random_trees(seed):
    """随机谓词树与递归参考实现一致"""
    rng = np.random.default_rng(seed)
    table = make_table(rng, 200)
    for _ in range(40):
        tree = rand_tree(rng, 6)
        out = filter_rows(tree, table)
        assert out.dtype == np.bool_ and out.shape == (200,)
        np.testing.assert_array_equal(out, ref(tree, table))


def test_deep_tree():
    """深度 800 的长链树在递归上限降到 400 时正常求值（递归写法会失败）"""
    a = np.arange(10)
    table = {"a": a}
    node, exp = leaf("a", "<", 5), a < 5
    for i in range(800):
        if i % 3 == 2:
            node, exp = {"op": "not", "children": [node]}, ~exp
        else:
            node, exp = {"op": "and", "children": [leaf("a", ">=", i % 7), node]}, (a >= i % 7) & exp
    old = sys.getrecursionlimit()
    sys.setrecursionlimit(400)
    try:
        out = filter_rows(node, table)
    finally:
        sys.setrecursionlimit(old)
    np.testing.assert_array_equal(out, exp)


def test_edge_cases():
    """空 and/or 按约定处理，未知 op 或 cmp 抛出 ValueError，输入的树不被修改"""
    table = {"a": np.arange(4)}
    np.testing.assert_array_equal(filter_rows({"op": "and", "children": []}, table), np.ones(4, bool))
    np.testing.assert_array_equal(filter_rows({"op": "or", "children": []}, table), np.zeros(4, bool))
    with pytest.raises(ValueError):
        filter_rows({"op": "xor", "children": []}, table)
    with pytest.raises(ValueError):
        filter_rows({"op": "and", "children": [leaf("a", "~=", 1)]}, table)
    tree = {"op": "or", "children": [leaf("a", "in", [1, 3]), {"op": "not", "children": [leaf("a", ">", 0)]}]}
    before = copy.deepcopy(tree)
    np.testing.assert_array_equal(filter_rows(tree, table), [True, True, False, True])
    assert tree == before


def test_large():
    """1e5 行、约 4000 个结点的树 2 秒内完成"""
    rng = np.random.default_rng(9)
    table = make_table(rng, 100_000)
    tree = {"op": "or", "children": [rand_tree(rng, 5) for _ in range(300)]}
    t0 = time.time()
    out = filter_rows(tree, table)
    dt = time.time() - t0
    assert dt < 2, f"用时 {dt:.2f}s"
    np.testing.assert_array_equal(out, ref(tree, table))
