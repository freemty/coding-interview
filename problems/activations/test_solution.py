import ast
import inspect

import pytest
import torch
import torch.nn.functional as F

import solution
from solution import gelu, relu, silu, softmax

CASES = {
    "relu": (relu, F.relu),
    "gelu": (gelu, lambda t: F.gelu(t, approximate="tanh")),
    "silu": (silu, F.silu),
    "softmax": (softmax, lambda t: F.softmax(t, -1)),
}


def _x(shape, seed=0, dtype=torch.float64):
    torch.manual_seed(seed)
    return torch.randn(*shape, dtype=dtype) * 2


@pytest.mark.parametrize("name", list(CASES))
def test_forward_matches_builtin(name):
    """输出与 torch.nn.functional 内置函数一致"""
    fn, ref = CASES[name]
    x = _x((4, 6, 10), dtype=torch.float32)
    torch.testing.assert_close(fn(x), ref(x))


@pytest.mark.parametrize("dim", [0, 1, -1])
def test_softmax_dims(dim):
    """Softmax 沿任意维度归一化，输出与 F.softmax 一致"""
    x = _x((3, 4, 5), seed=3)
    y = softmax(x, dim)
    torch.testing.assert_close(y.sum(dim), torch.ones_like(y.sum(dim)))
    torch.testing.assert_close(y, F.softmax(x, dim))


def test_softmax_numerical_stability():
    """Softmax 输入达到 ±1000 时输出没有 NaN 或 Inf，且与 F.softmax 一致"""
    x = torch.tensor([[1000.0, 999.0, -1000.0], [-1000.0, -1001.0, -999.0]])
    y = softmax(x, -1)
    assert torch.isfinite(y).all()
    torch.testing.assert_close(y, F.softmax(x, -1))


def test_no_builtin_activations():
    """不调用 F.relu、F.gelu、F.silu、F.softmax、torch.softmax、nn.ReLU 等内置激活函数"""
    tree = ast.parse(inspect.getsource(solution))
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            names |= {a.name for a in n.names}
    banned = {
        "relu", "relu_", "relu6", "gelu", "silu", "silu_", "swish", "softmax", "_softmax",
        "log_softmax", "ReLU", "GELU", "SiLU", "Softmax", "LogSoftmax",
    }
    assert not names & banned, f"调用了内置激活函数: {names & banned}"
