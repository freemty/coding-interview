import ast
import inspect
import textwrap

import pytest
import torch
import torch.nn.functional as F

import solution
from solution import one_hot, token_log_probs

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


def _ref_log_probs(logits, targets, ignore_index=-100):
    return -F.cross_entropy(logits.movedim(-1, 1), targets, ignore_index=ignore_index, reduction="none")


@pytest.mark.parametrize("shape", [(6, 13), (2, 7, 17), (2, 3, 4, 9)])
def test_log_probs_match_cross_entropy(shape):
    """每个位置目标 token 的 log-prob 与 -F.cross_entropy(reduction='none') 一致（多种前导维）"""
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(*shape, generator=g, dtype=torch.float64) * 3
    targets = torch.randint(0, shape[-1], shape[:-1], generator=g)
    out = token_log_probs(logits, targets)
    assert out.shape == shape[:-1]
    torch.testing.assert_close(out, _ref_log_probs(logits, targets))


def test_ignore_index():
    """targets 等于 ignore_index 的位置返回 0，其余位置不受影响（默认值 -100 和自定义值）"""
    g = torch.Generator().manual_seed(1)
    logits = torch.randn(3, 8, 10, generator=g, dtype=torch.float64)
    targets = torch.randint(0, 10, (3, 8), generator=g)
    targets[0, 5:] = -100
    targets[2, :2] = -100
    out = token_log_probs(logits, targets)
    assert torch.isfinite(out).all()
    assert (out[targets == -100] == 0).all()
    torch.testing.assert_close(out, _ref_log_probs(logits, targets))
    targets2 = targets.clamp(min=0)
    targets2[1, 3] = 7
    out2 = token_log_probs(logits, targets2, ignore_index=7)
    assert (out2[targets2 == 7] == 0).all()
    torch.testing.assert_close(out2, _ref_log_probs(logits, targets2, ignore_index=7))


def test_large_logits_stable():
    """logits 幅值达到 1e4 时结果有限，并与参考实现一致（需要数值稳定的 log_softmax）"""
    g = torch.Generator().manual_seed(2)
    logits = torch.randn(4, 6, 20, generator=g) * 1e4
    targets = torch.randint(0, 20, (4, 6), generator=g)
    out = token_log_probs(logits, targets)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, _ref_log_probs(logits, targets), rtol=1e-5, atol=1e-2)


@pytest.mark.parametrize("shape,num_classes", [((7,), 5), ((3, 4), 6), ((2, 3, 2), 4), ((5,), 12)])
def test_one_hot_matches_F_one_hot(shape, num_classes):
    """one_hot 与 F.one_hot 一致：形状 (..., num_classes)、dtype 为 int64、每行恰好一个 1"""
    g = torch.Generator().manual_seed(4)
    idx = torch.randint(0, min(num_classes, 4), shape, generator=g)
    out = one_hot(idx, num_classes)
    assert out.dtype == torch.int64
    assert out.shape == (*shape, num_classes)
    assert torch.equal(out, F.one_hot(idx, num_classes))
    assert (out.sum(-1) == 1).all()


def test_source_token_log_probs():
    """源码检查：token_log_probs 用 gather 取值，不调用 cross_entropy、nll_loss，没有 Python 循环"""
    assert_no_loops(token_log_probs)
    names = used_names(token_log_probs)
    assert names & {"gather", "take_along_dim"}, "token_log_probs 应当用 gather 取目标 token 的 log-prob"
    assert_not_using(token_log_probs, {"cross_entropy", "nll_loss", "nll_loss_nd", "nll_loss2d", "CrossEntropyLoss", "NLLLoss"})


def test_source_one_hot():
    """源码检查：one_hot 用 scatter 写入 1，不调用 F.one_hot，没有 Python 循环"""
    assert_no_loops(one_hot)
    names = used_names(one_hot)
    assert names & {"scatter", "scatter_", "scatter_add", "scatter_add_", "scatter_reduce", "scatter_reduce_"}, \
        "one_hot 应当用 scatter 写入 1"
    assert_not_using(one_hot, {"one_hot", "eye"})
