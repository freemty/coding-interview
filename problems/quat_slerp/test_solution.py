import ast
import inspect
import textwrap

import numpy as np
import pytest

import solution
from solution import quat_slerp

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
    th = np.linalg.norm(phi, axis=-1, keepdims=True)
    s = np.where(th > 0, np.sin(th / 2) / np.where(th > 0, th, 1), 0.5)
    return np.concatenate([np.cos(th / 2), s * phi], axis=-1)


def rand_quat(rng, n):
    q = rng.normal(size=(n, 4))
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def angle_between(a, b):
    d = np.abs((a * b).sum(-1)).clip(0, 1)
    return 2 * np.arccos(d)


def same_rotation(a, b, atol):
    d = np.minimum(np.abs(a - b).max(-1), np.abs(a + b).max(-1))
    assert (d < atol).all(), d.max()


def test_endpoints():
    """tau = 0 返回 q0，tau = 1 返回 q1（短弧翻转后为 -q1）"""
    rng = np.random.default_rng(0)
    q0, q1 = rand_quat(rng, 30), rand_quat(rng, 30)
    np.testing.assert_allclose(quat_slerp(q0, q1, np.zeros(30)), q0, atol=1e-12)
    flip = np.where((q0 * q1).sum(-1, keepdims=True) < 0, -1.0, 1.0)
    np.testing.assert_allclose(quat_slerp(q0, q1, np.ones(30)), q1 * flip, atol=1e-12)


def test_constant_angular_rate():
    """插值点与 q0 的转角为 tau 倍总转角，且与 q0 ⊗ exp(tau · φ) 一致"""
    rng = np.random.default_rng(1)
    q0 = rand_quat(rng, 1)[0]
    phi = np.array([0.4, -1.1, 0.9])                       # 相对转角约 1.48 rad
    q1 = qmul(q0, qexp(phi))
    tau = np.linspace(0, 1, 11)
    out = quat_slerp(q0, q1, tau)
    assert out.shape == (11, 4)
    np.testing.assert_allclose(angle_between(q0, out), tau * np.linalg.norm(phi), atol=1e-9)
    same_rotation(out, qmul(q0, qexp(tau[:, None] * phi)), atol=1e-10)


def test_shortest_path():
    """q0·q1 < 0 时走短弧：quat_slerp(q0, -q1, tau) 与 quat_slerp(q0, q1, tau) 是同一个旋转"""
    rng = np.random.default_rng(2)
    q0, q1 = rand_quat(rng, 50), rand_quat(rng, 50)
    tau = rng.random(50)
    a, b = quat_slerp(q0, q1, tau), quat_slerp(q0, -q1, tau)
    same_rotation(a, b, atol=1e-10)
    total = angle_between(q0, q1)
    np.testing.assert_allclose(angle_between(q0, a), tau * total, atol=1e-8)
    assert (total <= np.pi + 1e-12).all()


def test_nearly_identical():
    """q0 与 q1 相同或只差 1e-9 弧度时不产生 NaN，输出为单位四元数"""
    rng = np.random.default_rng(3)
    q0 = rand_quat(rng, 4)
    q1 = qmul(q0, qexp(np.array([1e-9, 0, 0])))
    for b in (q0.copy(), q1, -q0):
        out = quat_slerp(q0, b, np.full(4, 0.3))
        assert np.isfinite(out).all()
        np.testing.assert_allclose(np.linalg.norm(out, axis=-1), 1.0, atol=1e-12)
        same_rotation(out, q0, atol=1e-9)


def test_broadcast():
    """一对四元数配 tau 向量、成批四元数配标量 tau 都能广播"""
    rng = np.random.default_rng(4)
    q0, q1 = rand_quat(rng, 1)[0], rand_quat(rng, 1)[0]
    assert quat_slerp(q0, q1, np.linspace(0, 1, 5)).shape == (5, 4)
    Q0, Q1 = rand_quat(rng, 6).reshape(2, 3, 4), rand_quat(rng, 6).reshape(2, 3, 4)
    out = quat_slerp(Q0, Q1, 0.5)
    assert out.shape == (2, 3, 4)
    np.testing.assert_allclose(angle_between(Q0, out), 0.5 * angle_between(Q0, Q1), atol=1e-9)


def test_source():
    """源码检查：不导入 scipy，没有 Python 循环"""
    assert_no_import({"scipy"})
    assert_no_loops(quat_slerp)
