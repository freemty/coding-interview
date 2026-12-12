import ast
import inspect
import textwrap

import numpy as np
import pytest

import solution
from solution import invert_transform, rigid_align, transform_points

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


def rand_rot(rng):
    A = rng.normal(size=(3, 3))
    Qm, Rm = np.linalg.qr(A)
    Qm = Qm * np.sign(np.diag(Rm))
    if np.linalg.det(Qm) < 0:
        Qm[:, 0] = -Qm[:, 0]
    return Qm


def cost(R, t, P, Q, w=None):
    w = np.ones(len(P)) if w is None else w
    return float((w * ((P @ R.T + t - Q) ** 2).sum(-1)).sum())


def small_rot(v):
    th = np.linalg.norm(v)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]) / th
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


@pytest.mark.parametrize("n,planar", [(50, False), (3, False), (20, True)])
def test_exact_recovery(n, planar):
    """无噪声时精确恢复 R、t（含 3 个点、共面点）"""
    rng = np.random.default_rng(n)
    P = rng.normal(size=(n, 3)) * 2
    if planar:
        P[:, 2] = 0.0
    R_true, t_true = rand_rot(rng), rng.normal(size=3)
    Q = P @ R_true.T + t_true
    R, t = rigid_align(P, Q)
    np.testing.assert_allclose(R, R_true, atol=1e-9)
    np.testing.assert_allclose(t, t_true, atol=1e-9)
    assert abs(np.linalg.det(R) - 1) < 1e-9


def test_noisy_optimal():
    """有噪声时目标函数不大于真值和扰动解"""
    rng = np.random.default_rng(7)
    P = rng.normal(size=(100, 3))
    R_true, t_true = rand_rot(rng), rng.normal(size=3)
    Q = P @ R_true.T + t_true + rng.normal(scale=0.05, size=(100, 3))
    R, t = rigid_align(P, Q)
    best = cost(R, t, P, Q)
    assert best <= cost(R_true, t_true, P, Q) + 1e-9
    for _ in range(20):
        dR = small_rot(rng.normal(size=3) * 1e-3)
        assert best <= cost(dR @ R, t, P, Q) + 1e-12
        assert best <= cost(R, t + rng.normal(size=3) * 1e-3, P, Q) + 1e-12


def test_reflection_rejected():
    """Q 是 P 的镜像时，返回的仍是行列式为 +1 的旋转"""
    rng = np.random.default_rng(3)
    P = rng.normal(size=(30, 3)) * np.array([3.0, 2.0, 1.0])
    Q = P * np.array([1.0, 1.0, -1.0])
    R, t = rigid_align(P, Q)
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-9)
    assert abs(np.linalg.det(R) - 1) < 1e-9
    for _ in range(10):
        dR = small_rot(rng.normal(size=3) * 1e-3)
        assert cost(R, t, P, Q) <= cost(dR @ R, t, P, Q) + 1e-12


def test_weights_ignore_outliers():
    """权重为 0 的离群点不影响结果"""
    rng = np.random.default_rng(5)
    P = rng.normal(size=(40, 3))
    R_true, t_true = rand_rot(rng), rng.normal(size=3)
    Q = P @ R_true.T + t_true
    w = np.ones(40)
    Q[::2] = rng.normal(size=(20, 3)) * 10
    w[::2] = 0.0
    R, t = rigid_align(P, Q, w)
    np.testing.assert_allclose(R, R_true, atol=1e-9)
    np.testing.assert_allclose(t, t_true, atol=1e-9)


def test_invert_transform():
    """批量求逆后与原变换相乘为单位阵；不调用 inv、pinv、solve"""
    rng = np.random.default_rng(6)
    T = np.zeros((2, 5, 4, 4))
    for idx in np.ndindex(2, 5):
        T[idx][:3, :3] = rand_rot(rng)
        T[idx][:3, 3] = rng.normal(size=3) * 5
        T[idx][3, 3] = 1.0
    Ti = invert_transform(T)
    assert Ti.shape == T.shape
    np.testing.assert_allclose(T @ Ti, np.broadcast_to(np.eye(4), T.shape), atol=1e-12)
    np.testing.assert_allclose(Ti @ T, np.broadcast_to(np.eye(4), T.shape), atol=1e-12)
    assert_not_using(invert_transform, {"inv", "pinv", "solve", "lstsq"})


def test_transform_points():
    """transform_points 与齐次坐标乘法一致"""
    rng = np.random.default_rng(8)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = rand_rot(rng), rng.normal(size=3)
    X = rng.normal(size=(17, 3))
    Xh = np.concatenate([X, np.ones((17, 1))], axis=1)
    np.testing.assert_allclose(transform_points(T, X), (Xh @ T.T)[:, :3], atol=1e-12)
