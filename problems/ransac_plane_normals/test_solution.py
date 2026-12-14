import ast
import inspect
import textwrap

import numpy as np
import pytest

import solution
from solution import estimate_normals, fit_plane_svd, ransac_plane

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


def canonical(n, d):
    s = 1.0 if n[np.argmax(np.abs(n))] > 0 else -1.0
    return n * s, d * s


def plane_basis(n):
    a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(n, a)
    u /= np.linalg.norm(u)
    return u, np.cross(n, u)


def sample_plane(rng, n, d, m, noise=0.0):
    """平面 n·x + d = 0 上的 m 个点，沿法向加噪声。"""
    u, v = plane_basis(n)
    ab = rng.uniform(-1, 1, size=(m, 2))
    return -d * n + ab[:, :1] * u + ab[:, 1:] * v + rng.normal(scale=noise, size=(m, 1)) * n


def angle_deg(a, b):
    return float(np.rad2deg(np.arccos(np.clip(abs(a @ b), -1.0, 1.0))))


def plane_with_outliers(seed, n_in=210, n_out=90, noise=0.003):
    rng = np.random.default_rng(seed)
    n_true = rng.normal(size=3)
    n_true /= np.linalg.norm(n_true)
    n_true, d_true = canonical(n_true, rng.uniform(-0.5, 0.5))
    inl = sample_plane(rng, n_true, d_true, n_in, noise)
    out = rng.uniform(-1.5, 1.5, size=(n_out, 3))
    pts = np.concatenate([inl, out])
    label = np.r_[np.ones(n_in, bool), np.zeros(n_out, bool)]
    perm = rng.permutation(len(pts)).astype(np.intp)
    return pts[perm], label[perm], n_true, d_true


def ref_normals(points, k, viewpoint):
    """逐点排序取近邻、逐点求特征分解的参考实现。"""
    out = np.zeros_like(points)
    for i, p in enumerate(points):
        nbr = points[np.argsort(((points - p) ** 2).sum(1))[:k]]
        w, V = np.linalg.eigh(np.cov(nbr.T, bias=True))
        n = V[:, 0]
        out[i] = n if n @ (viewpoint - p) >= 0 else -n
    return out


@pytest.mark.parametrize("m", [3, 50])
def test_fit_plane_exact(m):
    """精确平面上的点：fit_plane_svd 精确恢复 n、d，‖n‖=1，绝对值最大的分量为正"""
    rng = np.random.default_rng(m)
    for _ in range(5):
        n_true = rng.normal(size=3)
        n_true /= np.linalg.norm(n_true)
        n_true, d_true = canonical(n_true, rng.normal())
        n, d = fit_plane_svd(sample_plane(rng, n_true, d_true, m))
        assert abs(np.linalg.norm(n) - 1) < 1e-12
        np.testing.assert_allclose(n, n_true, atol=1e-9)
        assert abs(d - d_true) < 1e-9


def test_fit_plane_least_squares():
    """带噪声时平方距离和不大于真实平面，也不大于小扰动后的平面"""
    rng = np.random.default_rng(1)
    n_true, d_true = canonical(np.array([0.2, -0.4, 0.9]) / np.linalg.norm([0.2, -0.4, 0.9]), 0.3)
    X = sample_plane(rng, n_true, d_true, 100, noise=0.02)
    n, d = fit_plane_svd(X)
    cost = lambda n_, d_: float(((X @ n_ + d_) ** 2).sum())
    best = cost(n, d)
    assert best <= cost(n_true, d_true) + 1e-12
    for _ in range(20):
        n2 = n + rng.normal(size=3) * 1e-3
        n2 /= np.linalg.norm(n2)
        assert best <= cost(n2, d + rng.normal() * 1e-3) + 1e-12


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_ransac_outliers(seed):
    """30% 离群点：RANSAC 找回平面，内点 mask 与真实标签基本一致"""
    pts, label, n_true, d_true = plane_with_outliers(seed)
    n, d, mask = ransac_plane(pts, 0.01, 100, np.random.default_rng(seed + 10))
    assert abs(np.linalg.norm(n) - 1) < 1e-9
    assert n[np.argmax(np.abs(n))] > 0
    assert angle_deg(n, n_true) < 0.5
    assert abs(d - d_true) < 0.005
    assert mask.dtype == np.bool_ and mask.shape == (len(pts),)
    np.testing.assert_array_equal(mask, np.abs(pts @ n + d) <= 0.01)
    assert (mask == label).mean() >= 0.97
    assert mask[label].mean() >= 0.98
    # 直接对全部点做最小二乘会被离群点带偏
    n_ls, _ = fit_plane_svd(pts)
    assert angle_deg(n_ls, n_true) > 2.0


def test_ransac_refined():
    """离群点远离平面时，返回的平面等于对全部真实内点做最小二乘的结果"""
    rng = np.random.default_rng(7)
    n_true, d_true = canonical(np.array([0.6, 0.0, 0.8]), -0.2)
    inl = sample_plane(rng, n_true, d_true, 150, noise=0.003)
    off = rng.uniform(0.2, 1.0, size=(60, 1)) * rng.choice([-1.0, 1.0], size=(60, 1))
    out = sample_plane(rng, n_true, d_true, 60) + off * n_true
    pts = np.concatenate([out[:30], inl, out[30:]])
    label = np.r_[np.zeros(30, bool), np.ones(150, bool), np.zeros(30, bool)]
    n, d, mask = ransac_plane(pts, 0.05, 50, np.random.default_rng(8))
    np.testing.assert_array_equal(mask, label)
    n_ls, d_ls = fit_plane_svd(inl)
    np.testing.assert_allclose(n, n_ls, atol=1e-9)
    assert abs(d - d_ls) < 1e-9


def test_ransac_deterministic():
    """同一个种子两次调用结果完全相同"""
    pts, _, _, _ = plane_with_outliers(3)
    a = ransac_plane(pts, 0.01, 50, np.random.default_rng(42))
    b = ransac_plane(pts, 0.01, 50, np.random.default_rng(42))
    np.testing.assert_array_equal(a[0], b[0])
    assert a[1] == b[1]
    np.testing.assert_array_equal(a[2], b[2])


def test_ransac_degenerate_samples():
    """大量重合点会抽到退化三点：跳过它们，不出现除零和 nan"""
    pts, label, n_true, d_true = plane_with_outliers(4, n_in=100, n_out=60)
    dup = np.repeat(pts[label][:1], 120, axis=0)
    pts = np.concatenate([pts, dup])
    with np.errstate(divide="raise", invalid="raise"):
        n, d, mask = ransac_plane(pts, 0.01, 200, np.random.default_rng(0))
    assert np.all(np.isfinite(n)) and np.isfinite(d)
    assert angle_deg(n, n_true) < 0.5
    assert mask[-120:].all()


def test_normals_plane():
    """平面上的点：估计法向等于真实法向，并朝向视点"""
    rng = np.random.default_rng(5)
    xy = rng.uniform(-1, 1, size=(300, 2))
    pts = np.c_[xy, 0.5 * xy[:, 0] - 0.3 * xy[:, 1] + 1.0]
    n_true = np.array([-0.5, 0.3, 1.0]) / np.linalg.norm([-0.5, 0.3, 1.0])
    N = estimate_normals(pts, 10, viewpoint=np.array([0.0, 0.0, 10.0]))
    assert N.shape == (300, 3)
    np.testing.assert_allclose(N, np.broadcast_to(n_true, N.shape), atol=1e-8)
    N = estimate_normals(pts, 10, viewpoint=np.array([0.0, 0.0, -10.0]))
    np.testing.assert_allclose(N, np.broadcast_to(-n_true, N.shape), atol=1e-8)


def test_normals_sphere():
    """单位球面上的点：法向沿径向，缺省视点为原点时指向球心"""
    m = 400
    i = np.arange(m) + 0.5
    phi = np.arccos(1 - 2 * i / m)
    th = np.pi * (1 + 5 ** 0.5) * i
    pts = np.c_[np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)]
    N = estimate_normals(pts, 12)
    np.testing.assert_allclose(np.linalg.norm(N, axis=1), 1.0, atol=1e-9)
    assert ((N * -pts).sum(1)).min() > 0.99


def test_normals_vs_ref():
    """带噪声曲面上的结果与逐点参考实现一致"""
    rng = np.random.default_rng(6)
    xy = rng.uniform(-1, 1, size=(250, 2))
    pts = np.c_[xy, 0.3 * np.sin(2 * xy[:, 0]) + 0.2 * xy[:, 1] ** 2 + rng.normal(scale=0.005, size=250)]
    vp = np.array([0.3, -0.2, 3.0])
    before = pts.copy()
    N = estimate_normals(pts, 8, viewpoint=vp)
    np.testing.assert_allclose(N, ref_normals(pts, 8, vp), atol=1e-6)
    np.testing.assert_array_equal(pts, before)


def test_source():
    """源码检查：estimate_normals 没有 Python 循环；不导入 scipy、sklearn、open3d"""
    assert_no_import({"scipy", "sklearn", "open3d"})
    assert_no_loops(estimate_normals)
