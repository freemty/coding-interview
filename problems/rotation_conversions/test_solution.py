import ast
import inspect
import math
import textwrap

import numpy as np
import pytest

import solution
from solution import quat_to_rotmat, rotmat_to_quat, rot6d_to_rotmat, rotmat_to_rot6d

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


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def rodrigues(k, th):
    """单位轴 k (..., 3)、转角 th (...) -> 旋转矩阵。"""
    K = np.zeros(k.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2] = -k[..., 2], k[..., 1]
    K[..., 1, 0], K[..., 1, 2] = k[..., 2], -k[..., 0]
    K[..., 2, 0], K[..., 2, 1] = -k[..., 1], k[..., 0]
    s, c = np.sin(th)[..., None, None], np.cos(th)[..., None, None]
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def axis_angle_quat(k, th):
    return np.concatenate([np.cos(th / 2)[..., None], np.sin(th / 2)[..., None] * k], axis=-1)


def rand_quat(rng, shape):
    q = unit(rng.normal(size=shape + (4,)))
    return np.where(q[..., :1] < 0, -q, q)


def assert_rotation(R, atol=1e-12):
    eye = np.broadcast_to(np.eye(3), R.shape)
    np.testing.assert_allclose(R @ np.swapaxes(R, -1, -2), eye, atol=atol)
    np.testing.assert_allclose(np.linalg.det(R), 1.0, atol=atol)


def assert_same_quat(a, b, atol):
    d = np.minimum(np.abs(a - b).max(-1), np.abs(a + b).max(-1))
    assert (d <= atol).all(), d.max()


def gram_schmidt_ref(x):
    """用 QR 分解得到前两列（对角元取正），第三列叉积。"""
    A = np.stack([x[..., :3], x[..., 3:]], axis=-1)                 # (..., 3, 2)
    Q, Rr = np.linalg.qr(A)
    Q = Q * np.sign(np.diagonal(Rr, axis1=-2, axis2=-1))[..., None, :]
    return np.concatenate([Q, np.cross(Q[..., 0], Q[..., 1])[..., None]], axis=-1)


@pytest.mark.parametrize("shape", [(), (5,), (2, 3)])
def test_quat_to_rotmat(shape):
    """与 Rodrigues 公式一致；非单位长度、取负的四元数给出同一矩阵；输出正交且行列式为 1"""
    rng = np.random.default_rng(0)
    k = unit(rng.normal(size=shape + (3,)))
    th = rng.uniform(0, 2 * np.pi, size=shape)
    q = axis_angle_quat(k, th)
    R = quat_to_rotmat(q)
    assert R.shape == shape + (3, 3)
    ref = rodrigues(k, th)
    np.testing.assert_allclose(R, ref, atol=1e-12)
    scale = rng.uniform(0.2, 5.0, size=shape + (1,)) * rng.choice([-1.0, 1.0], size=shape + (1,))
    np.testing.assert_allclose(quat_to_rotmat(q * scale), ref, atol=1e-12)
    assert_rotation(R)


@pytest.mark.parametrize("shape", [(), (200,), (4, 5)])
def test_roundtrip_random(shape):
    """随机旋转 q -> R -> q 往返一致，输出单位长度且 w >= 0"""
    rng = np.random.default_rng(1)
    q = rand_quat(rng, shape)
    out = rotmat_to_quat(quat_to_rotmat(q))
    assert out.shape == shape + (4,)
    np.testing.assert_allclose(out, q, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(out, axis=-1), 1.0, atol=1e-12)
    assert (out[..., 0] >= 0).all()
    np.testing.assert_allclose(rotmat_to_quat(quat_to_rotmat(-q)), q, atol=1e-12)


def test_known_matrices():
    """单位阵、绕 z 轴 90°、绕坐标轴和 (1, -1, 0)/√2 转 180° 时结果正确且无 NaN"""
    s = math.sqrt(0.5)
    out = rotmat_to_quat(np.stack([np.eye(3), [[0.0, -1, 0], [1, 0, 0], [0, 0, 1]]]))
    np.testing.assert_allclose(out, [[1, 0, 0, 0], [s, 0, 0, s]], atol=1e-15)
    R = np.stack([np.diag([1.0, -1, -1]), np.diag([-1.0, 1, -1]), np.diag([-1.0, -1, 1]),
                  [[0.0, -1, 0], [-1, 0, 0], [0, 0, -1]]])
    want = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [0, s, -s, 0]], dtype=float)
    out = rotmat_to_quat(R)
    assert np.isfinite(out).all()
    assert (out[:, 0] >= 0).all()
    assert_same_quat(out, want, atol=1e-15)
    np.testing.assert_allclose(quat_to_rotmat(out), R, atol=1e-15)


@pytest.mark.parametrize("eps", [1e-7, 1e-10, 0.0])
def test_near_180(eps):
    """转角接近或等于 180° 时 rotmat_to_quat 仍精确"""
    rng = np.random.default_rng(2)
    k = unit(rng.normal(size=(60, 3)))
    k[:3] = np.eye(3)
    k[3:6] = -np.eye(3)
    th = np.full(60, np.pi - eps)
    R = rodrigues(k, th)
    out = rotmat_to_quat(R)
    want = axis_angle_quat(k, th)
    assert np.isfinite(out).all()
    assert (out[:, 0] >= 0).all()
    if eps > 0:
        np.testing.assert_allclose(out, want, atol=1e-10)
    else:
        assert_same_quat(out, want, atol=1e-10)
    np.testing.assert_allclose(quat_to_rotmat(out), R, atol=1e-12)


@pytest.mark.parametrize("shape", [(), (6,), (2, 3)])
def test_rot6d_roundtrip(shape):
    """rotmat_to_rot6d 取前两列；6D 表示往返后矩阵不变"""
    rng = np.random.default_rng(3)
    R = rodrigues(unit(rng.normal(size=shape + (3,))), rng.uniform(0, np.pi, size=shape))
    x = rotmat_to_rot6d(R)
    assert x.shape == shape + (6,)
    np.testing.assert_allclose(x, np.concatenate([R[..., :, 0], R[..., :, 1]], axis=-1), atol=0)
    back = rot6d_to_rotmat(x)
    assert back.shape == shape + (3, 3)
    np.testing.assert_allclose(back, R, atol=1e-12)


@pytest.mark.parametrize("shape", [(), (50,), (3, 4)])
def test_rot6d_noisy(shape):
    """缩放加噪声的 6D 输入得到合法旋转，与 Gram-Schmidt 参考一致"""
    rng = np.random.default_rng(4)
    R = rodrigues(unit(rng.normal(size=shape + (3,))), rng.uniform(0, np.pi, size=shape))
    x = rotmat_to_rot6d(R) * rng.uniform(0.3, 3.0, size=shape + (1,)) + rng.normal(scale=0.3, size=shape + (6,))
    out = rot6d_to_rotmat(x)
    assert out.shape == shape + (3, 3)
    assert_rotation(out)
    np.testing.assert_allclose(out, gram_schmidt_ref(x), atol=1e-10)
    np.testing.assert_allclose(out[..., :, 0], unit(x[..., :3]), atol=1e-12)


@pytest.mark.parametrize("func", [quat_to_rotmat, rotmat_to_quat, rot6d_to_rotmat, rotmat_to_rot6d],
                         ids=lambda f: f.__name__)
def test_source(func):
    """源码检查：不导入 scipy，没有 Python 循环"""
    assert_no_import({"scipy"})
    assert_no_loops(func)
