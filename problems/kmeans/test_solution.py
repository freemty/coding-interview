import ast
import inspect
import itertools
import textwrap

import numpy as np
import pytest

import solution
from solution import kmeans, kmeans_pp_init

# ---------- 源码检查：只允许一层迭代循环 ----------
LOOP_NODES = (ast.For, ast.AsyncFor, ast.While)
COMP_NODES = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
LOOP_CALLS = {"map", "filter", "reduce", "apply_along_axis", "vectorize"}


def _own_function(name):
    target = getattr(solution, name, None)
    if inspect.isfunction(target) and target.__module__ == solution.__name__:
        return target
    return None


def _collect(func, path=()):
    """被测函数及其调用到的 solution 模块内函数的语法树（按函数名去重），调用链出现环（递归）时判失败。"""
    assert func.__name__ not in path, f"{func.__name__} 通过递归调用代替循环"
    tree = ast.parse(textwrap.dedent(inspect.getsource(func)))
    trees = {func.__name__: tree}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and _own_function(node.id) is not None:
            trees.update(_collect(_own_function(node.id), path + (func.__name__,)))
    return trees


def assert_single_loop(func):
    """被测函数和它调用的同文件函数合计至多一个 for/while，且没有推导式和循环替身。"""
    loops = []
    for name, tree in _collect(func).items():
        for node in ast.walk(tree):
            assert not isinstance(node, COMP_NODES), f"{name} 中出现推导式：{type(node).__name__}"
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in LOOP_CALLS, f"{name} 用 {node.func.id} 代替循环"
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                assert node.func.attr not in LOOP_CALLS, f"{name} 用 {node.func.attr} 代替循环"
            if isinstance(node, LOOP_NODES):
                loops.append(name)
    assert len(loops) <= 1, f"出现 {len(loops)} 个 Python 循环（{loops}），只允许迭代本身的一层循环"


# ---------- 朴素参考实现 ----------
def ref_kmeans(X, init_centers, n_iters=100, tol=1e-6):
    def assign(centers):
        labels = []
        for x in X:
            dists = [float(np.sum((x - c) ** 2)) for c in centers]
            labels.append(int(np.argmin(dists)))
        return np.array(labels)

    centers = init_centers.astype(np.float64).copy()
    for _ in range(n_iters):
        labels = assign(centers)
        new = centers.copy()
        for j in range(len(centers)):
            members = X[labels == j]
            if len(members) > 0:
                new[j] = members.mean(axis=0)
        shift = max(np.linalg.norm(new[j] - centers[j]) for j in range(len(centers)))
        centers = new
        if shift <= tol:
            break
    return centers, assign(centers)


def _blobs(seed, n_per=40, means=((0, 0), (5, 1), (1, 6)), scale=0.8):
    rng = np.random.default_rng(seed)
    X = np.concatenate([rng.normal(m, scale, size=(n_per, len(m))) for m in means])
    truth = np.repeat(np.arange(len(means)), n_per)
    perm = rng.permutation(len(X))
    return X[perm], truth[perm]


@pytest.mark.parametrize("seed,k,d", [(0, 3, 2), (1, 5, 3), (2, 8, 4)])
def test_matches_naive_reference(seed, k, d):
    """与朴素参考实现的中心和标签一致（随机数据，k=3、5、8）"""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(120, d)) * rng.uniform(0.5, 2.0, size=d)
    init = X[rng.choice(len(X), size=k, replace=False)].copy()
    init_before = init.copy()
    centers, labels = kmeans(X, k, init)
    ref_c, ref_l = ref_kmeans(X, init)
    assert centers.shape == (k, d) and labels.shape == (len(X),)
    np.testing.assert_allclose(centers, ref_c, rtol=1e-9, atol=1e-9)
    np.testing.assert_array_equal(labels, ref_l)
    np.testing.assert_array_equal(init, init_before)  # 不修改传入的初始中心


def test_hand_example_tie_and_empty_cluster():
    """手算小例子：距离并列归到下标小的中心，空簇保留原中心，n_iters=1 只做一轮"""
    X = np.array([[-1.0], [0.0], [1.0], [9.0], [11.0]])
    init = np.array([[-1.0], [1.0], [100.0]])
    centers, labels = kmeans(X, 3, init, n_iters=1)
    np.testing.assert_allclose(centers, [[-0.5], [7.0], [100.0]])
    np.testing.assert_array_equal(labels, [0, 0, 0, 1, 1])  # 标签对应返回的中心
    centers, labels = kmeans(X, 3, init)
    np.testing.assert_allclose(centers, [[0.0], [10.0], [100.0]])
    np.testing.assert_array_equal(labels, [0, 0, 0, 1, 1])


def test_early_stop_and_labels_consistent():
    """位移不超过 tol 时提前停止（tol=inf 等价于只迭代一轮），返回的标签是到返回中心的最近中心"""
    X, truth = _blobs(3)
    init = X[[np.flatnonzero(truth == i)[0] for i in range(3)]].copy()
    one_c, one_l = kmeans(X, 3, init, n_iters=1)
    inf_c, inf_l = kmeans(X, 3, init, n_iters=50, tol=np.inf)
    np.testing.assert_allclose(inf_c, one_c, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(inf_l, one_l)
    centers, labels = kmeans(X, 3, init, n_iters=100, tol=0.0)
    d = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
    np.testing.assert_array_equal(labels, d.argmin(axis=1))
    # 收敛后是不动点：每个中心等于其簇内样本的均值
    for j in range(3):
        np.testing.assert_allclose(centers[j], X[labels == j].mean(axis=0), rtol=1e-12, atol=1e-12)
    # 分得开的三团数据被完整恢复（不计簇的编号）
    assert len({(int(a), int(b)) for a, b in zip(labels, truth)}) == 3


def test_kmeans_pp_distinct_points():
    """k-means++ 返回 X 中的 k 个不同的点（重复点很多时也不重复选），不同的点少于 k 个时抛出 ValueError"""
    pts = np.array([[0.0, 0.0], [3.0, 1.0], [-2.0, 5.0]])
    X = np.concatenate([np.repeat(pts[:1], 30, axis=0), np.repeat(pts[1:2], 5, axis=0), pts[2:]])
    for seed in range(20):
        c = kmeans_pp_init(X, 3, np.random.default_rng(seed))
        assert c.shape == (3, 2)
        assert {tuple(row) for row in c} == {tuple(row) for row in pts}
    Y = np.random.default_rng(0).normal(size=(30, 4))
    a = kmeans_pp_init(Y, 5, np.random.default_rng(7))
    b = kmeans_pp_init(Y, 5, np.random.default_rng(7))
    np.testing.assert_array_equal(a, b)  # 相同种子结果相同
    assert all(any(np.array_equal(row, y) for y in Y) for row in a)
    with pytest.raises(ValueError):
        kmeans_pp_init(X, 4, np.random.default_rng(0))


def _pp_exact_probs(xs, k):
    """一维点集上 k-means++ 依次选出的有序下标组合的精确概率。"""
    xs = np.asarray(xs, dtype=np.float64)
    probs = {}
    for seq in itertools.permutations(range(len(xs)), k):
        p = 1.0 / len(xs)
        for t in range(1, k):
            d2 = np.min((xs[:, None] - xs[list(seq[:t])][None, :]) ** 2, axis=1)
            p *= d2[seq[t]] / d2.sum()
        probs[seq] = p
    return probs


def test_kmeans_pp_d2_sampling_distribution():
    """k-means++ 的抽样分布：一维 4 个点、k=3 重复 6000 次，有序选择序列的频率与理论概率相差小于 0.02"""
    xs = [0.0, 1.0, 3.0, 7.0]
    X = np.array(xs)[:, None]
    exact = _pp_exact_probs(xs, 3)
    rng = np.random.default_rng(2024)
    trials = 6000
    counts = dict.fromkeys(exact, 0)
    for _ in range(trials):
        c = kmeans_pp_init(X, 3, rng)[:, 0]
        seq = tuple(xs.index(v) for v in c)
        counts[seq] += 1
    worst = max(abs(counts[s] / trials - exact[s]) for s in exact)
    assert worst < 0.02, f"频率与 D^2 抽样的理论概率最多相差 {worst:.3f}"
    # 远处的点更容易被选中：7 出现在结果中的频率明显高于 1
    has = lambda v: sum(n for s, n in counts.items() if xs.index(v) in s) / trials
    assert has(7.0) > has(1.0) + 0.1


@pytest.mark.parametrize("func", [kmeans, kmeans_pp_init], ids=lambda f: f.__name__)
def test_source_single_loop(func):
    """源码检查：只有迭代本身一层 Python 循环，距离和分配用广播计算，没有推导式"""
    assert_single_loop(func)
