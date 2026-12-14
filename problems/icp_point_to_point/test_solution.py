import ast
import inspect
import textwrap

import numpy as np
import pytest

import solution
from solution import best_fit_transform, icp, nearest_neighbor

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


def rot(axis, deg):
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    th = np.deg2rad(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def rot_err_deg(R1, R2):
    c = (np.trace(R1.T @ R2) - 1) / 2
    return float(np.rad2deg(np.arccos(np.clip(c, -1.0, 1.0))))


def assert_rotation(R):
    assert R.shape == (3, 3)
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-9)
    assert abs(np.linalg.det(R) - 1) < 1e-9


def surface(rng, n):
    """非对称的弯曲曲面上的采样点，约束住全部 6 个自由度。"""
    xy = rng.uniform(-1, 1, size=(n, 2))
    z = 0.3 * np.sin(2 * xy[:, 0] + 0.5) + 0.25 * np.cos(3 * xy[:, 1]) + 0.15 * xy[:, 0] * xy[:, 1]
    return np.c_[xy, z]


def partial_pair(seed, deg=10.0):
    """同一片曲面裁成左右两片，重叠约 55%–60%；dst 乱序并加噪声。"""
    rng = np.random.default_rng(seed)
    pts = surface(rng, 400)
    R_true = rot(rng.normal(size=3), deg)
    t_true = rng.normal(size=3) * 0.05
    src = pts[pts[:, 0] < 0.4]
    d = pts[pts[:, 0] > -0.4]
    dst = rng.permutation(d @ R_true.T + t_true + rng.normal(scale=0.002, size=d.shape))
    return rng, src, dst, R_true, t_true


def select_ref(dist, max_dist, trim_ratio):
    keep = np.ones(len(dist), dtype=bool) if max_dist is None else dist <= max_dist
    if trim_ratio is not None:
        cand = np.flatnonzero(keep)
        n_keep = int(np.ceil(trim_ratio * len(cand)))
        keep = np.zeros(len(dist), dtype=bool)
        keep[cand[np.argsort(dist[cand])[:n_keep]]] = True
    return keep


def test_nearest_neighbor():
    """最近邻下标和距离与逐点暴力搜索一致"""
    rng = np.random.default_rng(0)
    src = rng.normal(size=(120, 3))
    dst = rng.normal(size=(90, 3))
    idx, dist = nearest_neighbor(src, dst)
    assert idx.shape == (120,) and dist.shape == (120,)
    assert np.issubdtype(np.asarray(idx).dtype, np.integer)
    for i in range(len(src)):
        d = np.linalg.norm(dst - src[i], axis=1)
        assert idx[i] == np.argmin(d)
        assert abs(dist[i] - d.min()) < 1e-9
    idx, dist = nearest_neighbor(dst[[5, 7, 7, 3]], dst)
    np.testing.assert_array_equal(idx, [5, 7, 7, 3])
    np.testing.assert_allclose(dist, 0.0, atol=1e-7)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_best_fit_exact(seed):
    """已知对应时 best_fit_transform 精确恢复 R、t"""
    rng = np.random.default_rng(seed)
    P = rng.normal(size=(30, 3))
    R_true = rot(rng.normal(size=3), rng.uniform(0, 180))
    t_true = rng.normal(size=3)
    R, t = best_fit_transform(P, P @ R_true.T + t_true)
    assert_rotation(R)
    np.testing.assert_allclose(R, R_true, atol=1e-9)
    np.testing.assert_allclose(t, t_true, atol=1e-9)


def test_best_fit_reflection():
    """Q 是 P 的镜像时，best_fit_transform 仍返回行列式为 +1 的旋转"""
    rng = np.random.default_rng(4)
    P = rng.normal(size=(40, 3)) * np.array([3.0, 2.0, 1.0])
    R, t = best_fit_transform(P, P * np.array([1.0, 1.0, -1.0]))
    assert_rotation(R)


def test_icp_shuffled_noisy():
    """dst 乱序加小噪声、转角 15° 时 ICP 收敛到真值"""
    rng = np.random.default_rng(5)
    src = surface(rng, 300)
    R_true = rot([0.3, -0.5, 1.0], 15)
    t_true = np.array([0.1, -0.05, 0.03])
    dst = rng.permutation(src @ R_true.T + t_true + rng.normal(scale=0.003, size=src.shape))
    R, t, info = icp(src, dst)
    assert_rotation(R)
    assert rot_err_deg(R, R_true) < 0.2
    assert np.linalg.norm(t - t_true) < 0.005
    assert 1 <= info["n_iter"] <= 50
    assert info["mean_error"] < 0.01


@pytest.mark.parametrize("seed", [0, 3])
def test_partial_overlap_trim(seed):
    """部分重叠：不剔除时偏差明显，trim_ratio=0.5 时恢复到容差内"""
    _, src, dst, R_true, t_true = partial_pair(seed)
    R0, t0, _ = icp(src, dst)
    assert rot_err_deg(R0, R_true) > 3.0
    R, t, info = icp(src, dst, trim_ratio=0.5)
    assert_rotation(R)
    assert rot_err_deg(R, R_true) < 0.2
    assert np.linalg.norm(t - t_true) < 0.005


@pytest.mark.parametrize("seed", [1, 4])
def test_partial_overlap_max_dist(seed):
    """部分重叠、初值偏 2°：max_dist=0.03 时恢复到容差内，不剔除时偏差明显"""
    rng, src, dst, R_true, t_true = partial_pair(seed)
    R_init = rot(rng.normal(size=3), 2) @ R_true
    t_init = t_true + rng.normal(size=3) * 0.01
    R, t, _ = icp(src, dst, R0=R_init, t0=t_init, max_dist=0.03)
    assert_rotation(R)
    assert rot_err_deg(R, R_true) < 0.2
    assert np.linalg.norm(t - t_true) < 0.005
    R_bad, _, _ = icp(src, dst, R0=R_init, t0=t_init)
    assert rot_err_deg(R_bad, R_true) > 3.0


def test_large_rotation_with_init():
    """转角 120° 时给出接近真值的初值也能收敛"""
    rng = np.random.default_rng(6)
    src = surface(rng, 300)
    R_true = rot([1.0, 2.0, -0.5], 120)
    t_true = np.array([0.5, -0.3, 0.2])
    dst = rng.permutation(src @ R_true.T + t_true + rng.normal(scale=0.002, size=src.shape))
    R_init = rot([0.2, -1.0, 0.4], 4) @ R_true
    R, t, _ = icp(src, dst, R0=R_init, t0=t_true + 0.02)
    assert_rotation(R)
    assert rot_err_deg(R, R_true) < 0.2
    assert np.linalg.norm(t - t_true) < 0.005


def test_iteration_semantics():
    """返回的是 src 到 dst 的累积变换；info 的迭代次数和平均误差符合定义"""
    _, src, dst, R_true, _ = partial_pair(2)
    # 1 轮：从单位变换出发求一次最近邻和最小二乘
    idx, dist = nearest_neighbor(src, dst)
    keep = select_ref(dist, None, 0.7)
    R1, t1 = best_fit_transform(src[keep], dst[idx[keep]])
    R, t, info = icp(src, dst, max_iter=1, trim_ratio=0.7)
    np.testing.assert_allclose(R, R1, atol=1e-9)
    np.testing.assert_allclose(t, t1, atol=1e-9)
    assert info["n_iter"] == 1
    # 2 轮：从给定初值出发，第二轮在第一轮结果上继续
    R_init, t_init = rot([1.0, 0.0, 1.0], 3) @ R_true, np.array([0.02, 0.0, -0.01])
    R, t = R_init, t_init
    for _ in range(2):
        idx, dist = nearest_neighbor(src @ R.T + t, dst)
        keep = select_ref(dist, 0.2, 0.8)
        R, t = best_fit_transform(src[keep], dst[idx[keep]])
    R2, t2, info = icp(src, dst, R0=R_init, t0=t_init, max_iter=2, tol=0.0, max_dist=0.2, trim_ratio=0.8)
    np.testing.assert_allclose(R2, R, atol=1e-9)
    np.testing.assert_allclose(t2, t, atol=1e-9)
    assert info["n_iter"] == 2
    idx, dist = nearest_neighbor(src @ R2.T + t2, dst)
    keep = select_ref(dist, 0.2, 0.8)
    assert abs(info["mean_error"] - dist[keep].mean()) < 1e-9


def test_source():
    """源码检查：nearest_neighbor 没有 Python 循环；不导入 scipy、sklearn、open3d"""
    assert_no_import({"scipy", "sklearn", "open3d"})
    assert_no_loops(nearest_neighbor)
