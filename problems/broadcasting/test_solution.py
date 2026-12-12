import ast
import inspect
import textwrap

import pytest
import torch
import torch.nn.functional as F

import solution
from solution import cosine_similarity_matrix, pairwise_distances

# ---------- 源码检查：不写 Python 循环、禁用指定算子 ----------
LOOP_NODES = (ast.For, ast.AsyncFor, ast.While, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
LOOP_CALLS = {"map", "filter", "reduce"}


def _own_function(name):
    target = getattr(solution, name, None)
    if inspect.isfunction(target) and target.__module__ == solution.__name__:
        return target
    return None


def _collect(func, path=()):
    """被测函数及其调用到的 solution 模块内函数的语法树，调用链出现环（递归）时判失败。"""
    assert func.__name__ not in path, f"{func.__name__} 通过递归调用代替循环"
    tree = ast.parse(textwrap.dedent(inspect.getsource(func)))
    trees = [(func.__name__, tree)]
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and _own_function(node.id) is not None:
            trees += _collect(_own_function(node.id), path + (func.__name__,))
    return trees


def assert_no_loops(func):
    for name, tree in _collect(func):
        for node in ast.walk(tree):
            assert not isinstance(node, LOOP_NODES), f"{name} 中出现 Python 循环：{type(node).__name__}"
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in LOOP_CALLS, f"{name} 用 {node.func.id} 代替循环"


def used_names(func):
    """函数体里出现的属性名和外部名字（不含 solution 模块内自定义函数）。"""
    names = set()
    for _, tree in _collect(func):
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                names.add(node.attr)
            elif isinstance(node, ast.Name) and _own_function(node.id) is None:
                names.add(node.id)
    return names


def assert_not_using(func, banned):
    hit = used_names(func) & set(banned)
    assert not hit, f"{func.__name__} 调用了禁止使用的算子：{sorted(hit)}"


BANNED = {"cdist", "pdist", "pairwise_distance", "PairwiseDistance", "cosine_similarity", "CosineSimilarity"}


def _pair(shape_x, shape_y, dtype=torch.float64, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape_x, generator=g, dtype=dtype), torch.randn(*shape_y, generator=g, dtype=dtype)


def _ref_cos(x, y, eps=1e-8):
    return F.cosine_similarity(x.unsqueeze(-2), y.unsqueeze(-3), dim=-1, eps=eps)


@pytest.mark.parametrize("shape_x,shape_y", [((5, 3), (7, 3)), ((1, 8), (6, 8)), ((2, 4, 16), (2, 9, 16)),
                                             ((2, 3, 5, 4), (2, 3, 6, 4))])
def test_distances_match_cdist(shape_x, shape_y):
    """距离矩阵与 torch.cdist 一致（N 与 M 不同、带一个或两个批量维）"""
    x, y = _pair(shape_x, shape_y)
    out = pairwise_distances(x, y)
    assert out.shape == (*shape_x[:-1], shape_y[-2])
    torch.testing.assert_close(out, torch.cdist(x, y))


def test_self_distances():
    """x 与自身的距离矩阵对称、非负、对角线为 0，float32 下重复的点也不产生 NaN"""
    x, _ = _pair((6, 5), (1, 5), seed=1)
    d = pairwise_distances(x, x)
    torch.testing.assert_close(d, d.T)
    torch.testing.assert_close(d.diagonal(), torch.zeros(6, dtype=torch.float64), rtol=0, atol=1e-6)
    pts = torch.randn(4, 32, generator=torch.Generator().manual_seed(2))
    pts = torch.cat([pts, pts])  # 每个点重复一次
    d32 = pairwise_distances(pts, pts)
    assert torch.isfinite(d32).all(), "平方距离因浮点抵消变成负数后开方得到 NaN"
    assert (d32 >= 0).all()
    torch.testing.assert_close(d32, torch.cdist(pts.double(), pts.double()).float(), rtol=1e-4, atol=1e-2)


@pytest.mark.parametrize("shape_x,shape_y", [((5, 3), (7, 3)), ((2, 4, 16), (2, 9, 16))])
def test_cosine_matches_F_cosine_similarity(shape_x, shape_y):
    """cosine similarity 矩阵与 F.cosine_similarity 加广播的结果一致，取值在 [-1, 1]"""
    x, y = _pair(shape_x, shape_y, seed=5)
    x = x * torch.rand(*shape_x[:-1], 1, dtype=torch.float64) * 5  # 各行的模长不同
    out = cosine_similarity_matrix(x, y)
    assert out.shape == (*shape_x[:-1], shape_y[-2])
    torch.testing.assert_close(out, _ref_cos(x, y))
    assert (out.abs() <= 1 + 1e-12).all()


def test_cosine_zero_and_parallel_vectors():
    """零向量的相似度为 0 且不产生 NaN；同向和方向相反的向量的相似度分别为 1 和 -1；eps 参数生效"""
    x = torch.tensor([[0.0, 0.0, 0.0], [1.0, 2.0, 2.0], [1e-5, 0.0, 0.0]], dtype=torch.float64)
    y = torch.tensor([[2.0, 4.0, 4.0], [-0.5, -1.0, -1.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float64)
    out = cosine_similarity_matrix(x, y)
    assert torch.isfinite(out).all()
    assert (out[0] == 0).all() and (out[:, 2] == 0).all()
    torch.testing.assert_close(out[1, :2], torch.tensor([1.0, -1.0], dtype=torch.float64))
    torch.testing.assert_close(out, _ref_cos(x, y))
    torch.testing.assert_close(cosine_similarity_matrix(x, y, eps=1e-3), _ref_cos(x, y, eps=1e-3))


@pytest.mark.parametrize("func", [pairwise_distances, cosine_similarity_matrix], ids=lambda f: f.__name__)
def test_source_no_loops_no_builtin(func):
    """源码检查：没有 Python 循环，不调用 torch.cdist、F.pairwise_distance、F.cosine_similarity"""
    assert_no_loops(func)
    assert_not_using(func, BANNED)
