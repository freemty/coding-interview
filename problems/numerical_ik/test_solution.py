import ast
import inspect
import math
import textwrap

import numpy as np

import solution
from solution import pose_error_6d, solve_ik_dls

UR5_DH = np.array([
    [0.089159,  0.0,      math.pi / 2],
    [0.0,      -0.42500,  0.0],
    [0.0,      -0.39225,  0.0],
    [0.10915,   0.0,      math.pi / 2],
    [0.09465,   0.0,     -math.pi / 2],
    [0.0823,    0.0,      0.0],
], dtype=np.float64)


def _own(name):
    f = getattr(solution, name, None)
    return f if inspect.isfunction(f) and f.__module__ == solution.__name__ else None


def _trees(func, seen=None):
    seen = set() if seen is None else seen
    if func.__name__ in seen:
        return []
    seen.add(func.__name__)
    tree = ast.parse(textwrap.dedent(inspect.getsource(func)))
    out = [(func.__name__, tree)]
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and _own(node.id) is not None:
            out += _trees(_own(node.id), seen)
    return out


def _assert_not_using(func, banned):
    hit = set()
    for _, tree in _trees(func):
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                hit.add(node.attr)
            elif isinstance(node, ast.Name):
                hit.add(node.id)
    hit &= set(banned)
    assert not hit, f"{func.__name__} 使用了禁止的接口：{sorted(hit)}"


def _assert_no_import(modules):
    tree = ast.parse(inspect.getsource(solution))
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            names = [node.module]
        for n in names:
            assert n.split(".")[0] not in modules, f"不允许导入 {n}"


def _ref_fk(q, dh):
    T = np.eye(4, dtype=np.float64)
    for qi, (d, a, alpha) in zip(q, dh):
        ct, st = math.cos(qi), math.sin(qi)
        ca, sa = math.cos(alpha), math.sin(alpha)
        A = np.array([
            [ct, -st * ca,  st * sa, a * ct],
            [st,  ct * ca, -ct * sa, a * st],
            [0.0, sa,       ca,      d],
            [0.0, 0.0,      0.0,     1.0],
        ], dtype=np.float64)
        T = T @ A
    return T


def _so3_exp(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    ax = w / th
    K = np.array([
        [0.0, -ax[2], ax[1]],
        [ax[2], 0.0, -ax[0]],
        [-ax[1], ax[0], 0.0],
    ])
    return np.eye(3) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K)


def test_pose_error_identity_small_and_pi():
    """相同位姿误差为 0，小角度与接近 π 旋转误差精确无 NaN"""
    T0 = _ref_fk(np.array([0.3, -0.5, 0.8, -1.0, 0.6, 0.2]), UR5_DH)
    e0 = pose_error_6d(T0, T0)
    assert e0.shape == (6,)
    np.testing.assert_allclose(e0, 0.0, atol=1e-12)

    # 极小旋转
    T_small = T0.copy()
    w_small = np.array([1e-9, -2e-9, 1.5e-9])
    T_small[:3, :3] = _so3_exp(w_small) @ T0[:3, :3]
    T_small[:3, 3] = T0[:3, 3] + np.array([0.01, -0.02, 0.03])
    e_small = pose_error_6d(T0, T_small)
    assert np.isfinite(e_small).all()
    np.testing.assert_allclose(e_small[:3], [0.01, -0.02, 0.03], atol=1e-12)
    np.testing.assert_allclose(e_small[3:], w_small, atol=1e-12)

    # 接近 pi 的旋转
    axis = np.array([1.0, -2.0, 2.0]) / 3.0
    w_pi = axis * (math.pi - 1e-5)
    T_pi = T0.copy()
    T_pi[:3, :3] = _so3_exp(w_pi) @ T0[:3, :3]
    e_pi = pose_error_6d(T0, T_pi)
    assert np.isfinite(e_pi).all()
    np.testing.assert_allclose(e_pi[3:], w_pi, atol=1e-6)


def test_ur5_random_reachable_targets():
    """UR5 六轴机械臂随机可达目标全部收敛，且不修改 q_init"""
    rng = np.random.default_rng(42)
    for _ in range(12):
        q_true = rng.uniform(-1.5, 1.5, size=6)
        T_target = _ref_fk(q_true, UR5_DH)
        q_init = q_true + rng.uniform(-0.35, 0.35, size=6)
        q_init_copy = q_init.copy()

        q_sol, ok = solve_ik_dls(T_target, q_init, UR5_DH, damping=1e-2, max_iters=200)
        np.testing.assert_array_equal(q_init, q_init_copy)
        assert ok, "可达目标应收敛"
        assert q_sol.shape == (6,)
        T_sol = _ref_fk(q_sol, UR5_DH)
        err = pose_error_6d(T_sol, T_target)
        assert np.linalg.norm(err[:3]) <= 1e-5
        assert np.linalg.norm(err[3:]) <= 1e-5


def test_near_singularity_stability():
    """从奇异构型附近出发不爆炸且能收敛到可达目标"""
    # q2=0, q3=0 接近完全伸直奇异
    q_init = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    q_true = np.array([0.3, -0.4, 0.6, -0.3, 0.5, -0.2])
    T_target = _ref_fk(q_true, UR5_DH)
    q_sol, ok = solve_ik_dls(T_target, q_init, UR5_DH, damping=2e-2, max_iters=300)
    assert np.isfinite(q_sol).all()
    assert ok
    err = pose_error_6d(_ref_fk(q_sol, UR5_DH), T_target)
    assert np.linalg.norm(err[:3]) <= 1e-5
    assert np.linalg.norm(err[3:]) <= 1e-5


def test_joint_limits_respected():
    """传入 joint_limits 时解严格在限位内"""
    limits = np.column_stack([-np.ones(6) * 1.2, np.ones(6) * 1.2])
    q_true = np.array([0.5, -0.6, 0.7, -0.4, 0.8, -0.5])
    T_target = _ref_fk(q_true, UR5_DH)
    q_init = q_true + np.array([0.2, -0.2, 0.25, -0.2, 0.15, -0.2])

    q_sol, ok = solve_ik_dls(T_target, q_init, UR5_DH, joint_limits=limits)
    assert ok
    assert np.all(q_sol >= limits[:, 0] - 1e-12)
    assert np.all(q_sol <= limits[:, 1] + 1e-12)


def test_unreachable_target_returns_false():
    """超出最大臂展的目标返回 converged=False 且输出有限"""
    T_far = np.eye(4, dtype=np.float64)
    T_far[:3, 3] = [5.0, 5.0, 5.0]
    q_init = np.zeros(6, dtype=np.float64)
    q_sol, ok = solve_ik_dls(T_far, q_init, UR5_DH, max_iters=60)
    assert ok is False
    assert np.isfinite(q_sol).all()


def test_source_constraints():
    """不导入 scipy，不调用 inv/pinv"""
    _assert_no_import({"scipy"})
    _assert_not_using(solve_ik_dls, {"inv", "pinv"})
