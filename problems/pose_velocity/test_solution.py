import ast
import inspect
import textwrap

import numpy as np
import pytest

import solution
from solution import pose_velocities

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


def qmul(a, b):
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], axis=-1)


def qexp(phi):
    """旋转向量 -> 单位四元数。"""
    th = np.linalg.norm(phi, axis=-1, keepdims=True)
    s = np.where(th > 0, np.sin(th / 2) / np.where(th > 0, th, 1), 0.5)
    return np.concatenate([np.cos(th / 2), s * phi], axis=-1)


def qmat(q):
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def rand_quat(rng, n):
    q = rng.normal(size=(n, 4))
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def test_linear_velocity():
    """线速度在不均匀时间间隔下正确"""
    rng = np.random.default_rng(0)
    t = np.cumsum(rng.uniform(0.01, 0.2, size=30))
    p = rng.normal(size=(30, 3))
    q = np.tile([1.0, 0, 0, 0], (30, 1))
    v, ww, wb = pose_velocities(t, p, q)
    assert v.shape == ww.shape == wb.shape == (29, 3)
    np.testing.assert_allclose(v, np.diff(p, axis=0) / np.diff(t)[:, None], atol=1e-12)
    np.testing.assert_allclose(ww, 0, atol=1e-12)
    np.testing.assert_allclose(wb, 0, atol=1e-12)


def test_constant_body_rate():
    """R(t) = R0 exp(t [ω_b])：本体系角速度为 ω_b，世界系角速度为 R0 ω_b"""
    rng = np.random.default_rng(1)
    t = np.cumsum(rng.uniform(0.02, 0.3, size=40))
    wb_true = np.array([0.8, -1.5, 2.0])
    q0 = rand_quat(rng, 1)[0]
    q = qmul(q0, qexp(t[:, None] * wb_true))
    _, ww, wb = pose_velocities(t, np.zeros((40, 3)), q)
    np.testing.assert_allclose(wb, np.tile(wb_true, (39, 1)), atol=1e-9)
    np.testing.assert_allclose(ww, np.tile(qmat(q0) @ wb_true, (39, 1)), atol=1e-9)


def test_sign_flip_invariance():
    """随机翻转部分帧四元数的符号，结果不变"""
    rng = np.random.default_rng(2)
    t = np.cumsum(rng.uniform(0.05, 0.1, size=50))
    q = qmul(rand_quat(rng, 1)[0], qexp(np.cumsum(rng.normal(scale=0.4, size=(50, 3)), axis=0)))
    p = rng.normal(size=(50, 3))
    flip = np.where(rng.random(50) < 0.5, -1.0, 1.0)[:, None]
    a = pose_velocities(t, p, q)
    b = pose_velocities(t, p, q * flip)
    for x, y in zip(a, b):
        np.testing.assert_allclose(x, y, atol=1e-10)


def test_world_body_relation():
    """随机轨迹上 ω_w = R_i ω_b，且 exp(Δt [ω_b]) = R_iᵀ R_{i+1}"""
    rng = np.random.default_rng(3)
    T = 60
    t = np.cumsum(rng.uniform(0.05, 0.5, size=T))
    steps = rng.normal(size=(T, 3))
    steps *= (rng.uniform(0, 3.0, size=T) / np.linalg.norm(steps, axis=-1))[:, None]   # 每步转角 0 到 3 弧度
    q = [rand_quat(rng, 1)[0]]
    for i in range(1, T):
        q.append(qmul(q[-1], qexp(steps[i])))
    q = np.array(q)
    _, ww, wb = pose_velocities(t, np.zeros((T, 3)), q)
    R = qmat(q)
    dt = np.diff(t)[:, None]
    np.testing.assert_allclose(ww, np.einsum("nij,nj->ni", R[:-1], wb), atol=1e-9)
    np.testing.assert_allclose(wb * dt, steps[1:], atol=1e-9)


def test_tiny_and_large_steps():
    """相对转角为 1e-10、0 时不产生 NaN 且准确；相对转角为 3.1 时正确"""
    t = np.array([0.0, 1e-3, 2e-3, 3e-3, 1.0])
    axis = np.array([0.6, 0.0, 0.8])
    angles = np.array([0.0, 1e-10, 1e-10, 1e-10, 1e-10 + 3.1])
    q = qexp(angles[:, None] * axis)
    _, ww, wb = pose_velocities(t, np.zeros((5, 3)), q)
    assert np.isfinite(ww).all() and np.isfinite(wb).all()
    exp = np.diff(angles)[:, None] * axis / np.diff(t)[:, None]
    np.testing.assert_allclose(wb[:3], exp[:3], rtol=0, atol=1e-12 / 1e-3)
    np.testing.assert_allclose(wb[3], exp[3], atol=1e-9)
    np.testing.assert_allclose(ww, wb, atol=1e-9)


def test_source():
    """源码检查：不导入 scipy，没有 Python 循环"""
    assert_no_import({"scipy"})
    assert_no_loops(pose_velocities)
