import ast
import inspect
import textwrap

import numpy as np
import pytest

import solution
from solution import dh_transform, forward_kinematics, geometric_jacobian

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

UR5 = np.array([
    [0.089159, 0.0, np.pi / 2],
    [0.0, -0.425, 0.0],
    [0.0, -0.39225, 0.0],
    [0.10915, 0.0, np.pi / 2],
    [0.09465, 0.0, -np.pi / 2],
    [0.0823, 0.0, 0.0],
])


def rot_z(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])


def rot_x(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[1.0, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]])


def trans(x, y, z):
    T = np.eye(4)
    T[:3, 3] = [x, y, z]
    return T


def vee(S):
    return np.array([S[2, 1] - S[1, 2], S[0, 2] - S[2, 0], S[1, 0] - S[0, 1]]) / 2


def test_dh_transform_elementary():
    """dh_transform 等于 Rz(θ) Tz(d) Tx(a) Rx(α)，支持广播，没有 Python 循环"""
    rng = np.random.default_rng(0)
    th, d, a, al = rng.uniform(-3, 3, size=(4, 5))
    out = dh_transform(th, d, a, al)
    assert out.shape == (5, 4, 4)
    for i in range(5):
        ref = rot_z(th[i]) @ trans(0, 0, d[i]) @ trans(a[i], 0, 0) @ rot_x(al[i])
        np.testing.assert_allclose(out[i], ref, atol=1e-12)
    assert dh_transform(th[:, None], 0.1, 0.2, al[None, :]).shape == (5, 5, 4, 4)
    assert_no_loops(dh_transform)


def test_planar_two_link():
    """平面二连杆的末端位置与解析式一致"""
    l1, l2 = 0.7, 0.4
    dh = np.array([[0.0, l1, 0.0], [0.0, l2, 0.0]])
    for q in [np.array([0.3, 0.9]), np.array([-1.2, 2.5]), np.zeros(2)]:
        T = forward_kinematics(q, dh)
        exp = [l1 * np.cos(q[0]) + l2 * np.cos(q.sum()), l1 * np.sin(q[0]) + l2 * np.sin(q.sum()), 0.0]
        np.testing.assert_allclose(T[-1, :3, 3], exp, atol=1e-12)


def test_ur5_frames():
    """UR5 上返回 n+1 个合法的齐次变换，T_0 为单位阵"""
    q = np.array([0.1, -1.2, 1.4, -0.5, 1.6, 0.3])
    T = forward_kinematics(q, UR5)
    assert T.shape == (7, 4, 4)
    np.testing.assert_allclose(T[0], np.eye(4), atol=1e-15)
    R = T[:, :3, :3]
    np.testing.assert_allclose(R @ np.swapaxes(R, -1, -2), np.broadcast_to(np.eye(3), R.shape), atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(R), 1.0, atol=1e-12)
    np.testing.assert_allclose(T[:, 3], np.tile([0, 0, 0, 1.0], (7, 1)), atol=0)
    ref = np.eye(4)
    for i in range(6):
        ref = ref @ rot_z(q[i]) @ trans(0, 0, UR5[i, 0]) @ trans(UR5[i, 1], 0, 0) @ rot_x(UR5[i, 2])
    np.testing.assert_allclose(T[-1], ref, atol=1e-12)


@pytest.mark.parametrize("seed", range(3))
def test_jacobian_finite_difference(seed):
    """雅可比与末端位置、旋转的中心差分一致"""
    rng = np.random.default_rng(seed)
    q = rng.uniform(-np.pi, np.pi, size=6)
    J = geometric_jacobian(q, UR5)
    assert J.shape == (6, 6)
    h = 1e-6
    R0 = forward_kinematics(q, UR5)[-1, :3, :3]
    for i in range(6):
        e = np.zeros(6)
        e[i] = h
        Tp, Tm = forward_kinematics(q + e, UR5)[-1], forward_kinematics(q - e, UR5)[-1]
        np.testing.assert_allclose(J[:3, i], (Tp[:3, 3] - Tm[:3, 3]) / (2 * h), atol=1e-6)
        np.testing.assert_allclose(J[3:, i], vee((Tp[:3, :3] - Tm[:3, :3]) / (2 * h) @ R0.T), atol=1e-6)


def test_singular_planar():
    """平面二连杆伸直（q2 = 0）时，雅可比前两行秩为 1"""
    dh = np.array([[0.0, 0.7, 0.0], [0.0, 0.4, 0.0]])
    J = geometric_jacobian(np.array([0.5, 0.0]), dh)
    assert np.linalg.matrix_rank(J[:2], tol=1e-9) == 1
    assert np.linalg.matrix_rank(geometric_jacobian(np.array([0.5, 0.8]), dh)[:2], tol=1e-9) == 2
    np.testing.assert_allclose(J[3:], [[0, 0], [0, 0], [1, 1]], atol=1e-12)
