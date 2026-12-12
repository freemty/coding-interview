import ast
import inspect
import textwrap

import numpy as np

import solution
from solution import kf_filter, kf_predict, kf_update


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


def test_scalar_analytic_predict_and_update():
    """一维标量预测、控制输入与更新与解析公式一致"""
    x = np.array([2.0])
    P = np.array([[1.5]])
    F = np.array([[1.0]])
    Q = np.array([[0.5]])
    B = np.array([[0.25]])
    u = np.array([4.0])

    xp, Pp = kf_predict(x, P, F, Q, B=B, u=u)
    np.testing.assert_allclose(xp, [3.0], atol=1e-12)
    np.testing.assert_allclose(Pp, [[2.0]], atol=1e-12)

    H = np.array([[1.0]])
    R = np.array([[2.0]])
    z = np.array([5.0])
    # K = 2 / (2 + 2) = 0.5 -> x+ = 3 + 0.5*(5-3) = 4, P+ = 0.5*2 = 1.0
    xn, Pn = kf_update(xp, Pp, z, H, R)
    np.testing.assert_allclose(xn, [4.0], atol=1e-12)
    np.testing.assert_allclose(Pn, [[1.0]], atol=1e-12)


def test_2d_constant_velocity_tracking():
    """二维匀速跟踪降噪显著，且准确恢复隐藏速度分量"""
    rng = np.random.default_rng(7)
    dt = 0.1
    T = 120
    F = np.array([
        [1.0, 0.0, dt,  0.0],
        [0.0, 1.0, 0.0, dt],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    H = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
    ])
    Q = np.diag([1e-5, 1e-5, 1e-4, 1e-4])
    R = np.diag([0.25, 0.25])

    true_x = np.zeros((T, 4))
    state = np.array([0.0, 0.0, 1.5, -0.8])
    for k in range(T):
        state = F @ state
        true_x[k] = state
    zs = true_x[:, :2] + rng.normal(0.0, 0.5, size=(T, 2))

    x0 = np.zeros(4)
    P0 = np.eye(4) * 5.0
    x0_copy, P0_copy = x0.copy(), P0.copy()
    xs, Ps = kf_filter(x0, P0, F, H, Q, R, zs)
    np.testing.assert_array_equal(x0, x0_copy)
    np.testing.assert_array_equal(P0, P0_copy)

    assert xs.shape == (T, 4) and Ps.shape == (T, 4, 4)
    raw_rmse = np.sqrt(np.mean((zs[20:] - true_x[20:, :2]) ** 2))
    kf_rmse = np.sqrt(np.mean((xs[20:, :2] - true_x[20:, :2]) ** 2))
    assert kf_rmse < 0.5 * raw_rmse, f"滤波 RMSE={kf_rmse:.3f} 未显著低于观测 RMSE={raw_rmse:.3f}"
    # 后半段速度估计应接近真实速度 [1.5, -0.8]
    np.testing.assert_allclose(xs[-20:, 2:].mean(axis=0), [1.5, -0.8], atol=0.15)


def test_missing_observations_and_dropout():
    """缺失观测（valid=False 或 NaN）跳过更新，协方差迹单调增长"""
    dt = 0.1
    F = np.array([[1.0, dt], [0.0, 1.0]])
    H = np.array([[1.0, 0.0]])
    Q = np.diag([0.01, 0.05])
    R = np.array([[0.1]])

    zs = np.array([[0.1], [0.2], [np.nan], [0.4], [0.5], [0.6]])
    valid = np.array([True, True, True, False, False, True])
    xs, Ps = kf_filter(np.zeros(2), np.eye(2), F, H, Q, R, zs, valid=valid)
    assert np.isfinite(xs).all() and np.isfinite(Ps).all()
    # k=2 (NaN), k=3, k=4 都跳过更新，协方差迹应单调上升
    tr = np.trace(Ps, axis1=-2, axis2=-1)
    assert tr[2] > tr[1] and tr[3] > tr[2] and tr[4] > tr[3]
    # k=5 恢复观测后协方差迹下降
    assert tr[5] < tr[4]


def test_joseph_form_symmetry_and_psd():
    """病态大协方差配极小观测噪声下，Joseph 更新保持对称且半正定"""
    rng = np.random.default_rng(123)
    A = rng.normal(size=(4, 4))
    P = A @ A.T * 1e6 + np.eye(4) * 1e4
    x = np.array([1.0, -2.0, 0.5, 3.0])
    H = np.array([[1.0, 0.5, -0.2, 0.1], [0.0, 1.0, 0.3, -0.4]])
    R = np.eye(2) * 1e-10
    z = H @ x + np.array([1e-4, -2e-4])

    xn, Pn = kf_update(x, P, z, H, R)
    assert np.isfinite(xn).all() and np.isfinite(Pn).all()
    np.testing.assert_allclose(Pn, Pn.T, atol=1e-12, rtol=1e-13)
    eigvals = np.linalg.eigvalsh(Pn)
    scale = max(1.0, float(eigvals.max()))
    assert eigvals.min() >= -1e-12 * scale, f"最小特征值为负：{eigvals.min()} (max={scale})"


def test_empty_sequence_and_source_constraints():
    """T=0 返回空形状，且不导入 scipy、不调用 inv/pinv"""
    F = np.eye(3)
    H = np.eye(2, 3)
    xs, Ps = kf_filter(np.zeros(3), np.eye(3), F, H, np.eye(3), np.eye(2), np.zeros((0, 2)))
    assert xs.shape == (0, 3) and Ps.shape == (0, 3, 3)

    _assert_no_import({"scipy"})
    _assert_not_using(kf_update, {"inv", "pinv"})
    _assert_not_using(kf_filter, {"inv", "pinv"})
