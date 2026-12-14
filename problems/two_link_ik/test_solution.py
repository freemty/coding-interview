import ast
import inspect
import math
import textwrap

import numpy as np
import pytest

import solution
from solution import fk_2link, ik_2link, select_closest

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


def assert_using(func, required):
    hit = set()
    for _, tree in _trees(func):
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                hit.add(node.attr)
            elif isinstance(node, ast.Name):
                hit.add(node.id)
    assert hit & set(required), f"{func.__name__} 没有用到 {sorted(required)}"


def fk_ref(q, l1, l2):
    q = np.asarray(q, dtype=float)
    a, b = q[..., 0], q[..., 0] + q[..., 1]
    return np.stack([l1 * np.cos(a) + l2 * np.cos(b), l1 * np.sin(a) + l2 * np.sin(b)], axis=-1)


def wrap(a):
    return np.pi - np.mod(np.pi - a, 2 * np.pi)


def assert_same_angle(a, b, atol):
    d = np.abs(wrap(np.asarray(a) - np.asarray(b)))
    assert (d <= atol).all(), d.max()


LINKS = [(1.0, 0.6), (0.7, 1.2)]


@pytest.mark.parametrize("shape", [(), (6,), (2, 3)])
def test_fk(shape):
    """fk_2link 在特殊关节角上正确，支持批量维"""
    l1, l2 = 1.0, 0.6
    special = np.array([[0.0, 0.0], [np.pi / 2, -np.pi / 2], [np.pi, 0.0], [0.3, np.pi]])
    np.testing.assert_allclose(fk_2link(special, l1, l2),
                               [[1.6, 0.0], [0.6, 1.0], [-1.6, 0.0], [0.4 * math.cos(0.3), 0.4 * math.sin(0.3)]],
                               atol=1e-12)
    rng = np.random.default_rng(0)
    q = rng.uniform(-np.pi, np.pi, size=shape + (2,))
    out = fk_2link(q, l1, l2)
    assert out.shape == shape + (2,)
    np.testing.assert_allclose(out, fk_ref(q, l1, l2), atol=1e-12)


@pytest.mark.parametrize("links", LINKS, ids=["l1>l2", "l1<l2"])
@pytest.mark.parametrize("shape", [(), (200,), (4, 5)])
def test_ik_random(links, shape):
    """两组解代回 FK 等于目标，q2 符号符合肘上/肘下约定，原关节角出现在对应组里"""
    l1, l2 = links
    rng = np.random.default_rng(1)
    n = int(np.prod(shape))
    q1 = rng.uniform(-np.pi, np.pi, size=n)
    q2 = rng.uniform(0.2, np.pi - 0.2, size=n) * rng.choice([-1.0, 1.0], size=n)
    q = np.stack([q1, q2], axis=-1).reshape(shape + (2,))
    target = fk_ref(q, l1, l2)
    sols, reachable = ik_2link(target, l1, l2)
    assert sols.shape == shape + (2, 2)
    assert reachable.shape == shape and reachable.dtype == np.bool_
    assert reachable.all()
    for k in range(2):
        np.testing.assert_allclose(fk_ref(sols[..., k, :], l1, l2), target, atol=1e-10)
    assert (sols[..., 0, 1] <= 1e-12).all() and (sols[..., 1, 1] >= -1e-12).all()
    assert (np.abs(sols[..., :, 0]) <= np.pi + 1e-12).all()
    group = np.where(q[..., 1] < 0, 0, 1).astype(np.intp)
    picked = np.take_along_axis(sols, group[..., None, None], axis=-2)[..., 0, :]
    assert_same_angle(picked, q, atol=1e-9)


def test_quadrants_and_known_solution():
    """目标在四个象限都正确；l1 = l2 = 1、目标 (1, 1) 时两组解已知"""
    sols, ok = ik_2link(np.array([1.0, 1.0]), 1.0, 1.0)
    assert ok
    np.testing.assert_allclose(sols, [[np.pi / 2, -np.pi / 2], [0.0, np.pi / 2]], atol=1e-12)
    l1, l2 = 1.0, 0.6
    target = np.array([[-1.2, 0.3], [-0.9, -0.8], [0.2, -1.1], [-1.3, 0.0], [0.0, -0.7]])
    sols, ok = ik_2link(target, l1, l2)
    assert ok.all()
    for k in range(2):
        np.testing.assert_allclose(fk_ref(sols[:, k], l1, l2), target, atol=1e-12)


@pytest.mark.parametrize("links", LINKS, ids=["l1>l2", "l1<l2"])
def test_unreachable(links):
    """太远或太近时 reachable 为 False、解全为 NaN，同批可达位置不受影响"""
    l1, l2 = links
    lo, hi = abs(l1 - l2), l1 + l2
    ang = np.array([0.3, 2.0, -2.5, -1.0, 1.2, 3.0])
    r = np.array([hi + 1e-6, hi + 1.0, 50.0, lo - 1e-6, lo * 0.5, 0.0])
    target = np.stack([r * np.cos(ang), r * np.sin(ang)], axis=-1)
    good = np.array([0.5 * (lo + hi), 0.0])
    sols, ok = ik_2link(np.concatenate([target, good[None]]), l1, l2)
    assert not ok[:-1].any() and ok[-1]
    assert np.isnan(sols[:-1]).all()
    assert np.isfinite(sols[-1]).all()
    np.testing.assert_allclose(fk_ref(sols[-1], l1, l2), np.broadcast_to(good, (2, 2)), atol=1e-12)


@pytest.mark.parametrize("links", LINKS, ids=["l1>l2", "l1<l2"])
def test_boundary(links):
    """完全伸直/折叠边界和略超边界（相对 1e-13）时可达、无 NaN、两组解一致"""
    l1, l2 = links
    rng = np.random.default_rng(2)
    phi = rng.uniform(-np.pi, np.pi, size=40)
    stretched = fk_ref(np.stack([phi[:10], np.zeros(10)], axis=-1), l1, l2)
    folded = fk_ref(np.stack([phi[10:20], np.full(10, np.pi)], axis=-1), l1, l2)
    u = np.stack([np.cos(phi[20:]), np.sin(phi[20:])], axis=-1)
    outer = u[:10] * (l1 + l2) * (1 + 1e-13)
    inner = u[10:] * abs(l1 - l2) * (1 - 1e-13)
    target = np.concatenate([stretched, folded, outer, inner])
    sols, ok = ik_2link(target, l1, l2)
    assert ok.all()
    assert np.isfinite(sols).all()
    assert_same_angle(sols[:, 0], sols[:, 1], atol=1e-6)
    for k in range(2):
        np.testing.assert_allclose(fk_ref(sols[:, k], l1, l2), target, atol=1e-9)
    assert_same_angle(sols[:20, 0, 1], np.r_[np.zeros(10), np.full(10, np.pi)], atol=1e-6)


def test_select_closest():
    """按 2π 取模的角度差选解，跨越 ±π 时选对，NaN 解返回 NaN"""
    l1, l2 = 1.0, 0.6
    rng = np.random.default_rng(3)
    q = np.stack([rng.uniform(-np.pi, np.pi, 30),
                  rng.uniform(0.3, 2.8, 30) * rng.choice([-1.0, 1.0], 30)], axis=-1)
    sols, _ = ik_2link(fk_ref(q, l1, l2), l1, l2)
    shift = rng.integers(-2, 3, size=(30, 2)) * 2 * np.pi
    q_cur = q + shift + rng.normal(scale=0.01, size=(30, 2))
    out = select_closest(sols, q_cur)
    assert out.shape == (30, 2)
    assert_same_angle(out, q, atol=1e-9)
    group = np.where(q[:, 1] < 0, 0, 1).astype(np.intp)
    np.testing.assert_array_equal(out, sols[np.arange(30), group])

    # 手工构造：不取模时会选错
    s = np.array([[3.1, -0.5], [-2.0, 0.5]])
    np.testing.assert_array_equal(select_closest(s, np.array([-3.1, -0.5])), s[0])
    np.testing.assert_array_equal(select_closest(s, np.array([-2.0 + 4 * np.pi, 0.5 - 2 * np.pi])), s[1])
    batch = np.stack([s, s[::-1]])
    np.testing.assert_array_equal(select_closest(batch, np.array([[-3.1, -0.5], [-3.1, -0.5]])), [s[0], s[0]])

    nan = np.full((2, 2), np.nan)
    assert np.isnan(select_closest(nan, np.zeros(2))).all()


@pytest.mark.parametrize("func", [fk_2link, ik_2link, select_closest], ids=lambda f: f.__name__)
def test_source(func):
    """源码检查：不导入 scipy，没有 Python 循环，ik_2link 用 arctan2"""
    assert_no_import({"scipy"})
    assert_no_loops(func)
    if func is ik_2link:
        assert_using(func, {"arctan2", "atan2"})
