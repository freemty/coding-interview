import ast
import inspect
import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import solution
from solution import Linear, linear


def _make(x_shape, out_features, dtype=torch.float64, seed=0):
    torch.manual_seed(seed)
    x = torch.randn(*x_shape, dtype=dtype)
    w = torch.randn(out_features, x_shape[-1], dtype=dtype)
    b = torch.randn(out_features, dtype=dtype)
    return x, w, b


@pytest.mark.parametrize("x_shape,out_features", [((4, 6), 3), ((2, 5, 8), 7), ((2, 3, 4, 5), 2)])
def test_forward_matches_f_linear(x_shape, out_features):
    """输出 x @ weight.T + bias 与 F.linear 一致（输入可带任意多个前导维）"""
    x, w, b = _make(x_shape, out_features, torch.float32)
    torch.testing.assert_close(linear(x, w, b), F.linear(x, w, b), rtol=1e-5, atol=1e-5)


def test_no_bias():
    """bias 为 None 时输出与 F.linear(x, weight) 一致"""
    x, w, _ = _make((3, 2, 5), 4, seed=2)
    torch.testing.assert_close(linear(x, w, None), F.linear(x, w))


def test_linear_module_init():
    """Linear 模块的参数名、形状、初始化范围与 nn.Linear 相同，输出与 F.linear 一致，bias=False 时只有 weight"""
    torch.manual_seed(4)
    layer = Linear(64, 32)
    assert set(dict(layer.named_parameters())) == {"weight", "bias"}
    assert layer.weight.shape == (32, 64) and layer.bias.shape == (32,)
    bound = 1 / math.sqrt(64)
    assert layer.weight.abs().max() <= bound and layer.bias.abs().max() <= bound
    assert layer.weight.std() > bound / 4
    x = torch.randn(3, 64)
    torch.testing.assert_close(layer(x), F.linear(x, layer.weight, layer.bias))
    nob = Linear(8, 4, bias=False)
    assert nob.bias is None and set(dict(nob.named_parameters())) == {"weight"}
    torch.testing.assert_close(nob(torch.ones(2, 8)), F.linear(torch.ones(2, 8), nob.weight))


def test_no_builtin_linear():
    """不调用 F.linear、torch.addmm，也不使用或继承 nn.Linear"""
    tree = ast.parse(inspect.getsource(solution))
    defined = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    names |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} - defined
    names |= {a.name.split(".")[-1] for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    banned = {"linear", "Linear", "LazyLinear", "addmm", "_addmm_activation"}
    assert not names & banned, f"调用了内置实现：{sorted(names & banned)}"
