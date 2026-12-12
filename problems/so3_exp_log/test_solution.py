import ast
import inspect
import math
import textwrap

import numpy as np
import pytest

import solution
from solution import so3_exp, so3_log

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


def hat(w):
    w = np.asarray(w, dtype=float)
    K = np.zeros(w.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2] = -w[..., 2], w[..., 1]
    K[..., 1, 0], K[..., 1, 2] = w[..., 2], -w[..., 0]
    K[..., 2, 0], K[..., 2, 1] = -w[..., 1], w[..., 0]
    return K


def expm_series(w):
    """矩阵指数的幂级数，作为参考（转角不超过 5 时 60 项足够收敛）。"""
    K = hat(w)
    out = np.broadcast_to(np.eye(3), K.shape).copy()
    term = out.copy()
    for n in range(1, 60):
        term = term @ K / n
        out = out + term
    return out


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def rand_axis(rng, n):
    return unit(rng.normal(size=(n, 3)))


@pytest.mark.parametrize("shape", [(), (7,), (2, 5)])
def test_exp_matches_series(shape):
    """so3_exp 与幂级数一致，输出正交、行列式为 1，支持批量维"""
    rng = np.random.default_rng(0)
    w = rng.normal(size=shape + (3,)) * 1.2
    R = so3_exp(w)
    assert R.shape == shape + (3, 3)
    np.testing.assert_allclose(R, expm_series(w), atol=1e-10)
    np.testing.assert_allclose(R @ np.swapaxes(R, -1, -2), np.broadcast_to(np.eye(3), R.shape), atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(R), 1.0, atol=1e-12)


def test_exp_zero_and_tiny():
    """ω = 0 和 |ω| = 1e-12 时不产生 NaN，结果正确"""
    w = np.array([[0.0, 0.0, 0.0], [1e-12, 0.0, 0.0], [0.0, -3e-13, 4e-13]])
    R = so3_exp(w)
    assert np.isfinite(R).all()
    np.testing.assert_allclose(R, expm_series(w), atol=1e-15)


def test_log_roundtrip_random():
    """转角在 (0, π) 内随机时 log(exp(ω)) 还原 ω"""
    rng = np.random.default_rng(1)
    th = rng.uniform(1e-3, math.pi - 1e-3, size=200)
    w = rand_axis(rng, 200) * th[:, None]
    out = so3_log(so3_exp(w))
    assert out.shape == (200, 3)
    np.testing.assert_allclose(out, w, atol=1e-9)
    np.testing.assert_allclose(so3_log(so3_exp(w.reshape(4, 50, 3))), w.reshape(4, 50, 3), atol=1e-9)


def test_log_small_angles():
    """转角为 1e-6、1e-9、0 时不产生 NaN，绝对误差不超过 1e-12"""
    rng = np.random.default_rng(2)
    w = np.concatenate([rand_axis(rng, 3) * 1e-6, rand_axis(rng, 3) * 1e-9, np.zeros((1, 3))])
    out = so3_log(expm_series(w))
    assert np.isfinite(out).all()
    np.testing.assert_allclose(out, w, rtol=0, atol=1e-12)


@pytest.mark.parametrize("eps", [1e-6, 1e-9, 0.0])
def test_log_near_pi(eps):
    """转角接近或等于 π 时转角准确，exp(log(R)) 还原 R"""
    rng = np.random.default_rng(3)
    k = rand_axis(rng, 50)
    k[:3] = np.eye(3)                       # 包含坐标轴方向
    w = k * (math.pi - eps)
    R = expm_series(w)
    out = so3_log(R)
    assert np.isfinite(out).all()
    np.testing.assert_allclose(np.linalg.norm(out, axis=-1), math.pi - eps, atol=1e-7)
    np.testing.assert_allclose(so3_exp(out), R, atol=1e-8)
    if eps == 1e-6:
        np.testing.assert_allclose(out, w, atol=1e-6)


def test_log_large_rotation_wraps():
    """转角大于 π 的旋转取 log 后转角落在 [0, π]，exp 回去等于原矩阵"""
    rng = np.random.default_rng(4)
    w = rand_axis(rng, 20) * 4.0
    R = expm_series(w)
    out = so3_log(R)
    assert (np.linalg.norm(out, axis=-1) <= math.pi + 1e-9).all()
    np.testing.assert_allclose(so3_exp(out), R, atol=1e-9)
    np.testing.assert_allclose(out, -unit(w) * (2 * math.pi - 4.0), atol=1e-9)


@pytest.mark.parametrize("func", [so3_exp, so3_log], ids=lambda f: f.__name__)
def test_source(func):
    """源码检查：不导入 scipy，没有 Python 循环"""
    assert_no_import({"scipy"})
    assert_no_loops(func)
