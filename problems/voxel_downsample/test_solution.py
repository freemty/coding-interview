import ast
import inspect
import math
import textwrap

import numpy as np
import pytest

import solution
from solution import voxel_downsample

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


def ref(points, voxel_size, origin=None, features=None):
    """逐点放进 dict 分组的参考实现。"""
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    size = np.broadcast_to(np.asarray(voxel_size, dtype=float), (3,))
    o = np.zeros(3) if origin is None else np.asarray(origin, dtype=float)
    groups = {}
    for i, p in enumerate(pts):
        key = tuple(math.floor(v) for v in (p - o) / size)
        groups.setdefault(key, []).append(i)
    keys = sorted(groups)
    out = np.array([pts[groups[k]].mean(0) for k in keys]).reshape(-1, 3)
    if features is None:
        return out
    f = np.asarray(features, dtype=float)
    fo = np.array([f[groups[k]].mean(0) for k in keys]).reshape(-1, f.shape[1])
    return out, fo


@pytest.mark.parametrize("seed,voxel,origin", [(0, 0.3, None), (1, 0.75, (0.1, -0.2, 0.05)), (2, (0.2, 0.5, 1.0), None)])
def test_random_vs_ref(seed, voxel, origin):
    """随机点云（含负坐标、origin、各轴不同边长）与逐点 dict 分组的参考实现一致"""
    rng = np.random.default_rng(seed)
    pts = rng.uniform(-2, 2, size=(800, 3))
    pts = np.concatenate([pts, pts[:200] + rng.normal(scale=0.01, size=(200, 3))])
    before = pts.copy()
    out = voxel_downsample(pts, voxel, origin=origin)
    exp = ref(pts, voxel, origin)
    assert out.shape == exp.shape
    np.testing.assert_allclose(out, exp, atol=1e-12)
    np.testing.assert_array_equal(pts, before)


def test_negative_coords_floor():
    """负坐标按 floor 分到 -1 号体素，不和 [0, s) 里的点合并"""
    pts = np.array([[-0.3, 0.2, 0.1], [0.2, 0.2, 0.1], [-0.9, 0.5, 0.3], [0.9, 0.5, 0.1], [-0.1, -0.1, -0.1]])
    out = voxel_downsample(pts, 1.0)
    exp = np.array([[-0.1, -0.1, -0.1], [-0.6, 0.35, 0.2], [0.55, 0.35, 0.1]])
    np.testing.assert_allclose(out, exp, atol=1e-12)


def test_boundary_and_order():
    """恰好落在体素边界上的点归入 floor(p / s) 所在体素；输出按体素索引字典序排列"""
    s = 0.5
    pts = np.array([
        [0.5, 0.0, 0.0],    # (1, 0, 0)
        [0.0, 0.0, 0.0],    # (0, 0, 0)
        [-0.5, 0.0, 0.0],   # (-1, 0, 0)
        [0.25, 0.0, 0.0],   # (0, 0, 0)
        [0.0, 1.0, -0.5],   # (0, 2, -1)
        [0.0, 0.0, 1.5],    # (0, 0, 3)
        [-0.25, 0.0, 0.0],  # (-1, 0, 0)
    ])
    out = voxel_downsample(pts, s)
    exp = np.array([
        [-0.375, 0.0, 0.0],
        [0.125, 0.0, 0.0],
        [0.0, 0.0, 1.5],
        [0.0, 1.0, -0.5],
        [0.5, 0.0, 0.0],
    ])
    np.testing.assert_allclose(out, exp, atol=1e-12)
    # origin 平移后，边界随之平移
    out = voxel_downsample(np.array([[0.1, 0.1, 0.1], [0.09, 0.1, 0.1]]), 1.0, origin=(0.1, 0.0, 0.0))
    np.testing.assert_allclose(out, [[0.09, 0.1, 0.1], [0.1, 0.1, 0.1]], atol=1e-12)


def test_features():
    """features 与坐标一起按体素求均值，输出行与坐标一一对应"""
    rng = np.random.default_rng(3)
    pts = rng.uniform(-1, 1, size=(500, 3))
    col = rng.uniform(0, 1, size=(500, 4))
    out, fo = voxel_downsample(pts, 0.4, features=col)
    exp, fexp = ref(pts, 0.4, features=col)
    np.testing.assert_allclose(out, exp, atol=1e-12)
    np.testing.assert_allclose(fo, fexp, atol=1e-12)
    assert fo.shape == (len(exp), 4)


def test_empty_and_single_voxel():
    """空输入返回形状 (0, 3)；所有点在同一个体素时返回它们的均值"""
    out = voxel_downsample(np.zeros((0, 3)), 0.1)
    assert out.shape == (0, 3)
    out, fo = voxel_downsample(np.zeros((0, 3)), 0.1, features=np.zeros((0, 2)))
    assert out.shape == (0, 3) and fo.shape == (0, 2)
    rng = np.random.default_rng(4)
    pts = rng.uniform(1.0, 2.0, size=(50, 3))
    out = voxel_downsample(pts, 1.0)
    np.testing.assert_allclose(out, pts.mean(0, keepdims=True), atol=1e-12)
    out = voxel_downsample(pts[:1], 0.01)
    np.testing.assert_allclose(out, pts[:1], atol=1e-15)


def test_larger_cloud():
    """2 万个点的点云与参考实现一致，每个输出点落在自己的体素内"""
    rng = np.random.default_rng(5)
    pts = rng.normal(size=(20000, 3)) * np.array([2.0, 1.0, 0.5])
    out = voxel_downsample(pts, 0.25)
    np.testing.assert_allclose(out, ref(pts, 0.25), atol=1e-12)
    keys = np.floor(out / 0.25)
    assert len(np.unique(keys, axis=0)) == len(out)


def test_source():
    """源码检查：不导入 scipy、open3d、sklearn、pandas；没有 Python 循环"""
    assert_no_import({"scipy", "open3d", "sklearn", "pandas"})
    assert_no_loops(voxel_downsample)
