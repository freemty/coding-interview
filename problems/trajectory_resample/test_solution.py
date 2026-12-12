import ast
import inspect
import textwrap
import time

import numpy as np

import solution
from solution import resample_pose_trajectory

LOOP_NODES = (ast.For, ast.AsyncFor, ast.While, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


def _own(name):
    f = getattr(solution, name, None)
    return f if inspect.isfunction(f) and f.__module__ == solution.__name__ else None


def _trees(func, path=()):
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
    w1, x1, y1, z1 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    w2, x2, y2, z2 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], axis=-1)


def axis_angle_to_q(axis, angle):
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    half = 0.5 * np.asarray(angle, dtype=np.float64)
    w = np.cos(half)
    xyz = np.sin(half)[..., None] * axis
    return np.concatenate([w[..., None], xyz], axis=-1)


def assert_same_rotation(q1, q2, atol=1e-9):
    dots = np.abs(np.sum(q1 * q2, axis=-1))
    np.testing.assert_allclose(dots, 1.0, atol=atol)
    np.testing.assert_allclose(np.linalg.norm(q1, axis=-1), 1.0, atol=1e-10)


def test_constant_velocity_unsorted_queries():
    """匀速直线加匀速旋转轨迹，在无序目标时间戳上精确匹配解析真值"""
    rng = np.random.default_rng(11)
    t_src = np.cumsum(rng.uniform(0.02, 0.15, size=25))
    v = np.array([0.4, -0.7, 0.25])
    p0 = np.array([1.0, -2.0, 0.5])
    axis = np.array([1.0, 2.0, -1.5])
    omega = 1.2
    q0 = axis_angle_to_q([0.2, 0.5, 0.8], 0.9)

    p_src = p0 + t_src[:, None] * v
    q_src = qmul(q0, axis_angle_to_q(axis, omega * t_src))

    t_dst = rng.uniform(t_src[0], t_src[-1], size=100)
    p_dst, q_dst = resample_pose_trajectory(t_src, p_src, q_src, t_dst)
    assert p_dst.shape == (100, 3) and q_dst.shape == (100, 4)

    p_ref = p0 + t_dst[:, None] * v
    q_ref = qmul(q0, axis_angle_to_q(axis, omega * t_dst))
    np.testing.assert_allclose(p_dst, p_ref, atol=1e-10)
    assert_same_rotation(q_dst, q_ref, atol=1e-9)


def test_sign_flip_invariance_and_exact_knots():
    """随机翻转源四元数符号结果不变，在源时间戳处精确还原"""
    rng = np.random.default_rng(22)
    t_src = np.linspace(0.0, 2.0, 15)
    p_src = rng.normal(size=(15, 3))
    q_src = axis_angle_to_q([0.0, 0.0, 1.0], 0.8 * t_src)
    signs = rng.choice([-1.0, 1.0], size=(15, 1))
    q_flipped = q_src * signs

    t_dst = np.concatenate([t_src, rng.uniform(0.0, 2.0, size=30)])
    p1, q1 = resample_pose_trajectory(t_src, p_src, q_src, t_dst)
    p2, q2 = resample_pose_trajectory(t_src, p_src, q_flipped, t_dst)
    np.testing.assert_allclose(p1, p2, atol=1e-12)
    assert_same_rotation(q1, q2, atol=1e-10)
    np.testing.assert_allclose(p1[:15], p_src, atol=1e-12)
    assert_same_rotation(q1[:15], q_src, atol=1e-10)


def test_clamping_and_edge_cases():
    """越界时间戳截断到首尾帧，T=1、M=0 与相近姿态无 NaN"""
    t_src = np.array([1.0, 2.0, 4.0])
    p_src = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [3.0, 6.0, 9.0]])
    q_src = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 1e-10, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    q_src = q_src / np.linalg.norm(q_src, axis=-1, keepdims=True)

    t_dst = np.array([-5.0, 1.0, 1.5, 4.0, 100.0])
    p_dst, q_dst = resample_pose_trajectory(t_src, p_src, q_src, t_dst)
    assert np.isfinite(p_dst).all() and np.isfinite(q_dst).all()
    np.testing.assert_allclose(p_dst[0], p_src[0], atol=1e-12)
    np.testing.assert_allclose(p_dst[-1], p_src[-1], atol=1e-12)
    assert_same_rotation(q_dst[0:1], q_src[0:1])
    assert_same_rotation(q_dst[-1:], q_src[-1:])

    # T = 1
    p1, q1 = resample_pose_trajectory(t_src[:1], p_src[:1], q_src[:1], np.array([-1.0, 1.0, 5.0]))
    np.testing.assert_allclose(p1, np.repeat(p_src[:1], 3, axis=0), atol=1e-12)
    assert_same_rotation(q1, np.repeat(q_src[:1], 3, axis=0))

    # M = 0
    pe, qe = resample_pose_trajectory(t_src, p_src, q_src, np.array([]))
    assert pe.shape == (0, 3) and qe.shape == (0, 4)


def test_large_scale_performance():
    """T=5e4、M=1e5 规模在 2 秒内完成"""
    rng = np.random.default_rng(33)
    T, M = 50_000, 100_000
    t_src = np.linspace(0.0, 100.0, T)
    p_src = np.stack([np.sin(t_src), np.cos(t_src), t_src], axis=-1)
    q_src = axis_angle_to_q([0.0, 1.0, 0.0], 0.01 * t_src)
    t_dst = rng.uniform(-1.0, 101.0, size=M)

    t0 = time.perf_counter()
    p_dst, q_dst = resample_pose_trajectory(t_src, p_src, q_src, t_dst)
    elapsed = time.perf_counter() - t0
    assert p_dst.shape == (M, 3) and q_dst.shape == (M, 4)
    assert elapsed < 2.0, f"耗时 {elapsed:.2f}s 超过 2 秒"


def test_source_constraints():
    """不导入 scipy，不含 Python 循环"""
    assert_no_import({"scipy"})
    assert_no_loops(resample_pose_trajectory)
