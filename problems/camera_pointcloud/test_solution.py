import ast
import inspect
import textwrap

import numpy as np
import pytest

import solution
from solution import depth_to_pointcloud, project_points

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


def rand_se3(rng):
    A = rng.normal(size=(3, 3))
    Q, R = np.linalg.qr(A)
    Q = Q * np.sign(np.diag(R))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Q
    T[:3, 3] = rng.uniform(-3.0, 3.0, size=3)
    return T


def inv_se3(T):
    R = T[:3, :3]
    t = T[:3, 3]
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


def test_unproject_rectangular_and_axes():
    """非方阵深度图反投影精确，不把 (u, v) 与行列写反"""
    H, W = 3, 5
    K = np.array([[500.0, 0.0, 2.0], [0.0, 400.0, 1.0], [0.0, 0.0, 1.0]])
    depth = np.full((H, W), 2.0, dtype=np.float64)
    pts, valid = depth_to_pointcloud(depth, K)
    assert valid.shape == (H, W) and valid.dtype == bool and valid.all()
    assert pts.shape == (H * W, 3)
    # 像素 (v=1, u=2) 是光心，坐标应为 (0, 0, 2)
    idx_center = 1 * W + 2
    np.testing.assert_allclose(pts[idx_center], [0.0, 0.0, 2.0], atol=1e-12)
    # 像素 (v=2, u=4)：X = 2*(4-2)/500 = 0.008, Y = 2*(2-1)/400 = 0.005
    idx_corner = 2 * W + 4
    np.testing.assert_allclose(pts[idx_corner], [0.008, 0.005, 2.0], atol=1e-12)


def test_invalid_depths_and_all_invalid():
    """0、负数、NaN、inf 深度被过滤，全无效时返回 (0, 3)"""
    K = np.array([[100.0, 0.0, 1.0], [0.0, 100.0, 1.0], [0.0, 0.0, 1.0]])
    depth = np.array([
        [0.0, -1.5, np.nan],
        [np.inf, 2.5, -np.inf],
    ])
    pts, valid = depth_to_pointcloud(depth, K)
    expected_mask = np.array([[False, False, False], [False, True, False]])
    np.testing.assert_array_equal(valid, expected_mask)
    assert pts.shape == (1, 3)
    np.testing.assert_allclose(pts[0], [0.0, 0.0, 2.5], atol=1e-12)

    pts_empty, valid_empty = depth_to_pointcloud(np.zeros((4, 6)), K)
    assert pts_empty.shape == (0, 3)
    assert valid_empty.shape == (4, 6) and not valid_empty.any()


def test_roundtrip_with_extrinsics():
    """带随机外参反投影再投影回去，精确还原所有有效像素的 (u, v)"""
    rng = np.random.default_rng(7)
    H, W = 18, 25
    K = np.array([[520.0, 0.0, 12.3], [0.0, 515.0, 8.7], [0.0, 0.0, 1.0]])
    depth = rng.uniform(0.3, 4.5, size=(H, W))
    depth[rng.random((H, W)) < 0.2] = 0.0
    depth[0, 0] = np.nan
    T_wc = rand_se3(rng)
    T_cw = inv_se3(T_wc)

    depth_copy = depth.copy()
    pts_w, valid = depth_to_pointcloud(depth, K, T_world_cam=T_wc)
    np.testing.assert_array_equal(np.isnan(depth), np.isnan(depth_copy))

    uv, in_view = project_points(pts_w, K, T_cw, (H, W))
    assert in_view.shape == (pts_w.shape[0],) and in_view.dtype == bool

    vs, us = np.nonzero(valid)
    expected_uv = np.stack([us, vs], axis=-1).astype(np.float64)
    np.testing.assert_allclose(uv, expected_uv, atol=1e-10)
    interior = (us > 0) & (us < W - 1) & (vs > 0) & (vs < H - 1)
    assert in_view[interior].all()


def test_project_behind_camera_and_boundaries():
    """Z <= 0 返回 NaN 且不触发除零错误，视野边界判定精确"""
    H, W = 10, 20
    K = np.array([[10.0, 0.0, 5.0], [0.0, 10.0, 4.0], [0.0, 0.0, 1.0]])
    T = np.eye(4)
    pts = np.array([
        [0.0, 0.0, 0.0],     # Z == 0
        [1.0, 1.0, -2.0],    # Z < 0
        [-0.5, -0.4, 1.0],   # u=0, v=0 -> in view
        [1.5, 0.0, 1.0],     # u=20 == W -> out of view
        [0.0, 0.6, 1.0],     # v=10 == H -> out of view
        [-0.51, 0.0, 1.0],   # u=-0.1 < 0 -> out of view
        [1.49, 0.59, 1.0],   # u=19.9, v=9.9 -> in view
    ])
    with np.errstate(divide="raise", invalid="raise"):
        uv, in_view = project_points(pts, K, T, (H, W))
    assert uv.shape == (7, 2)
    assert np.isnan(uv[0]).all() and np.isnan(uv[1]).all()
    np.testing.assert_array_equal(in_view, [False, False, True, False, False, False, True])


def test_project_empty_points():
    """空点集返回形状 (0, 2) 和 (0,)"""
    K = np.eye(3)
    T = np.eye(4)
    uv, in_view = project_points(np.zeros((0, 3)), K, T, (10, 10))
    assert uv.shape == (0, 2)
    assert in_view.shape == (0,) and in_view.dtype == bool


def test_source_constraints():
    """不导入 scipy/cv2，两个函数及其辅助函数不含 Python 循环"""
    assert_no_import({"scipy", "cv2"})
    assert_no_loops(depth_to_pointcloud)
    assert_no_loops(project_points)
