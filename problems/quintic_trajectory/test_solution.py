import ast
import inspect
import math
import textwrap

import numpy as np
import pytest

import solution
from solution import quintic_coeffs, quintic_eval, trapezoid_duration, trapezoid_profile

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


def solve_ref(q0, v0, a0, q1, v1, a1, T):
    """逐个解 6×6 线性方程组得到系数。"""
    A = np.array([
        [1, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0],
        [0, 0, 2, 0, 0, 0],
        [1, T, T**2, T**3, T**4, T**5],
        [0, 1, 2 * T, 3 * T**2, 4 * T**3, 5 * T**4],
        [0, 0, 2, 6 * T, 12 * T**2, 20 * T**3],
    ], dtype=float)
    return np.linalg.solve(A, np.array([q0, v0, a0, q1, v1, a1], dtype=float))


def poly_eval(c, t):
    """c (..., 6)，t 与 c[..., 0] 同形，逐元素求 q, q', q''。"""
    t = np.asarray(t, dtype=float)
    pos = sum(c[..., k] * t**k for k in range(6))
    vel = sum(k * c[..., k] * t ** (k - 1) for k in range(1, 6))
    acc = sum(k * (k - 1) * c[..., k] * t ** (k - 2) for k in range(2, 6))
    return pos, vel, acc


def rand_bc(rng, shape):
    return [rng.normal(size=shape) for _ in range(6)]


def test_boundary_conditions():
    """端点的位置、速度、加速度精确满足边界条件，支持逐关节不同的 T"""
    rng = np.random.default_rng(0)
    q0, v0, a0, q1, v1, a1 = rand_bc(rng, (7,))
    T = rng.uniform(0.5, 3.0, size=7)
    c = quintic_coeffs(q0, v0, a0, q1, v1, a1, T)
    assert c.shape == (7, 6)
    for t, want in ((np.zeros(7), (q0, v0, a0)), (T, (q1, v1, a1))):
        for got, w in zip(poly_eval(c, t), want):
            np.testing.assert_allclose(got, w, atol=1e-9)
    # 公共 T，用 quintic_eval 求值
    c = quintic_coeffs(q0, v0, a0, q1, v1, a1, 1.7)
    pos, vel, acc = quintic_eval(c, np.array([0.0, 1.7]))
    assert pos.shape == (2, 7)
    np.testing.assert_allclose(np.stack([pos, vel, acc]), np.stack([[q0, q1], [v0, v1], [a0, a1]]), atol=1e-9)


@pytest.mark.parametrize("shape", [(), (5,), (2, 3)])
def test_coeffs_match_linear_solve(shape):
    """系数与逐个求解 6×6 线性方程组一致，支持批量维"""
    rng = np.random.default_rng(1)
    bc = rand_bc(rng, shape)
    T = rng.uniform(0.3, 2.5, size=shape)
    c = quintic_coeffs(*bc, T)
    assert c.shape == shape + (6,)
    ref = np.zeros(shape + (6,))
    for idx in np.ndindex(*shape):
        ref[idx] = solve_ref(*(b[idx] for b in bc), T[idx])
    np.testing.assert_allclose(c, ref, rtol=1e-9, atol=1e-9)


def test_eval_shapes_and_derivatives():
    """quintic_eval 输出形状为 t.shape + 批量形状，速度和加速度与数值微分一致"""
    rng = np.random.default_rng(2)
    c = rng.normal(size=(2, 3, 6))
    pos, vel, acc = quintic_eval(c, np.linspace(0, 1, 11))
    assert pos.shape == vel.shape == acc.shape == (11, 2, 3)
    p0, v0, a0 = quintic_eval(c, 0.4)
    assert p0.shape == (2, 3)
    np.testing.assert_allclose(np.stack([p0, v0, a0]), np.stack(poly_eval(c, np.full((2, 3), 0.4))), atol=1e-12)
    assert quintic_eval(c[0, 0], np.linspace(0, 1, 4))[0].shape == (4,)
    assert quintic_eval(c[0, 0], 0.3)[0].shape == ()
    assert quintic_eval(c[0], np.linspace(0, 1, 4))[1].shape == (4, 3)

    t = np.linspace(0.1, 0.9, 9)
    h = 1e-5
    pp, vp, _ = quintic_eval(c, t + h)
    pm, vm, _ = quintic_eval(c, t - h)
    _, vel, acc = quintic_eval(c, t)
    np.testing.assert_allclose(vel, (pp - pm) / (2 * h), atol=1e-6)
    np.testing.assert_allclose(acc, (vp - vm) / (2 * h), atol=1e-6)


def test_rest_to_rest_symmetric():
    """静止到静止：位置单调，速度在 T/2 处最大且为 15/8·Δq/T，轨迹关于中点对称"""
    q0 = np.array([0.0, 1.0, -0.5])
    q1 = np.array([2.0, -1.0, 0.7])
    T = 2.5
    c = quintic_coeffs(q0, 0.0, 0.0, q1, 0.0, 0.0, T)
    t = np.linspace(0, T, 201)
    pos, vel, acc = quintic_eval(c, t)
    dq = q1 - q0
    assert (np.diff(pos, axis=0) * np.sign(dq) >= -1e-12).all()
    np.testing.assert_array_equal(np.argmax(np.abs(vel), axis=0), [100, 100, 100])
    np.testing.assert_allclose(vel[100], 15 / 8 * dq / T, atol=1e-12)
    np.testing.assert_allclose(acc[100], 0.0, atol=1e-10)
    np.testing.assert_allclose(pos + pos[::-1], np.broadcast_to(q0 + q1, pos.shape), atol=1e-10)
    np.testing.assert_allclose(vel, vel[::-1], atol=1e-10)


@pytest.mark.parametrize("d,v,a,T", [
    (3.0, 1.0, 2.0, 3.0 / 1.0 + 1.0 / 2.0),          # 梯形
    (0.2, 1.0, 2.0, 2 * math.sqrt(0.2 / 2.0)),        # 三角形
    (0.5, 1.0, 2.0, 1.0),                             # 恰好到达 v_max，没有匀速段
    (-3.0, 1.0, 2.0, 3.5),                            # 负距离
    (-0.2, 1.0, 2.0, 2 * math.sqrt(0.1)),
    (0.0, 1.0, 2.0, 0.0),                             # 零距离
], ids=["trapezoid", "triangle", "exact", "neg-trapezoid", "neg-triangle", "zero"])
def test_trapezoid_duration(d, v, a, T):
    """梯形、三角形、负距离、零距离时总时长与解析值一致"""
    assert math.isclose(float(trapezoid_duration(d, v, a)), T, rel_tol=1e-12, abs_tol=1e-15)


def check_profile(d, v, a):
    T = 2 * math.sqrt(abs(d) / a) if abs(d) * a < v * v else abs(d) / v + v / a
    t = np.linspace(-0.2, T + 0.2, 4001)
    pos, vel, acc = trapezoid_profile(d, v, a, t)
    assert pos.shape == vel.shape == acc.shape == t.shape
    assert (np.abs(vel) <= v + 1e-12).all()
    on_level = np.isclose(acc[:, None], [-a, 0.0, a], rtol=0, atol=1e-12).any(axis=1)
    assert on_level.all()
    before, after = t <= 0, t >= T
    np.testing.assert_allclose(pos[before], 0.0, atol=1e-12)
    np.testing.assert_allclose(vel[before | after], 0.0, atol=1e-12)
    np.testing.assert_allclose(pos[after], d, atol=1e-12)
    pT, vT, _ = trapezoid_profile(d, v, a, np.array([T]))
    np.testing.assert_allclose([pT[0], vT[0]], [d, 0.0], atol=1e-12)
    # 加速度不变的相邻采样之间，速度和位置按匀加速运动精确演化
    dt = t[1] - t[0]
    same = (acc[1:] == acc[:-1]) & ~before[1:] & ~after[:-1]
    np.testing.assert_allclose((vel[1:] - vel[:-1])[same], (acc[:-1] * dt)[same], atol=1e-9)
    np.testing.assert_allclose((pos[1:] - pos[:-1])[same], ((vel[1:] + vel[:-1]) / 2 * dt)[same], atol=1e-9)
    # 关于中点对称
    s = np.linspace(0, T, 51)
    np.testing.assert_allclose(trapezoid_profile(d, v, a, T - s)[0], d - trapezoid_profile(d, v, a, s)[0], atol=1e-12)
    return T, pos, vel


def test_trapezoid_profile():
    """梯形情形：速度不超过 v_max、加速度只取 ±a_max 或 0、运动学一致、终点精确到达"""
    T, pos, vel = check_profile(3.0, 1.0, 2.0)
    assert (np.abs(vel - 1.0) < 1e-12).sum() > 100
    p, v, acc = trapezoid_profile(3.0, 1.0, 2.0, np.array([0.25, 1.75, 3.25, 3.5]))
    np.testing.assert_allclose(p, [0.0625, 1.5, 2.9375, 3.0], atol=1e-12)
    np.testing.assert_allclose(v, [0.5, 1.0, 0.5, 0.0], atol=1e-12)
    np.testing.assert_allclose(acc[:3], [2.0, 0.0, -2.0], atol=1e-12)


def test_trapezoid_triangle():
    """距离不足时退化为三角形：峰值速度为 sqrt(a·d)，小于 v_max"""
    d, v, a = 0.2, 1.0, 2.0
    T, pos, vel = check_profile(d, v, a)
    peak = math.sqrt(a * d)
    np.testing.assert_allclose(trapezoid_profile(d, v, a, np.array(T / 2))[1], peak, atol=1e-12)
    assert np.abs(vel).max() <= peak + 1e-12
    np.testing.assert_allclose(trapezoid_profile(d, v, a, np.array([T / 4]))[0], [0.5 * a * (T / 4) ** 2], atol=1e-12)


def test_trapezoid_negative_and_shape():
    """负距离结果是正距离的镜像；t 可以是二维数组"""
    for d in (3.0, 0.2):
        check_profile(-d, 1.0, 2.0)
        t = np.linspace(-0.1, 4.0, 24).reshape(4, 6)
        pos, vel, acc = trapezoid_profile(d, 1.0, 2.0, t)
        npos, nvel, nacc = trapezoid_profile(-d, 1.0, 2.0, t)
        assert pos.shape == (4, 6)
        np.testing.assert_allclose(npos, -pos, atol=1e-12)
        np.testing.assert_allclose(nvel, -vel, atol=1e-12)
        np.testing.assert_allclose(nacc, -acc, atol=1e-12)
        assert (nvel <= 1e-12).all()


@pytest.mark.parametrize("func", [quintic_coeffs, quintic_eval], ids=lambda f: f.__name__)
def test_source(func):
    """源码检查：不导入 scipy，五次多项式部分没有 Python 循环"""
    assert_no_import({"scipy"})
    assert_no_loops(func)
