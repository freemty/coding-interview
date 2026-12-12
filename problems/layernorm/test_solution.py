import ast
import inspect

import pytest
import torch
import torch.nn as nn

import solution
from solution import LayerNorm


def _pair(D, eps=1e-5, dtype=torch.float64, seed=0):
    """返回参数相同的待测层和 nn.LayerNorm，参数取随机值"""
    torch.manual_seed(seed)
    mine = LayerNorm(D, eps=eps).to(dtype)
    ref = nn.LayerNorm(D, eps=eps).to(dtype)
    with torch.no_grad():
        mine.weight.copy_(torch.randn(D, dtype=dtype))
        mine.bias.copy_(torch.randn(D, dtype=dtype))
        ref.weight.copy_(mine.weight)
        ref.bias.copy_(mine.bias)
    return mine, ref


def test_parameters():
    """weight、bias 是 nn.Parameter，形状为 (dim,)，初始值分别为全 1 和全 0"""
    m = LayerNorm(12)
    params = dict(m.named_parameters())
    assert set(params) == {"weight", "bias"}
    assert m.weight.shape == (12,) and m.bias.shape == (12,)
    torch.testing.assert_close(m.weight.detach(), torch.ones(12))
    torch.testing.assert_close(m.bias.detach(), torch.zeros(12))


@pytest.mark.parametrize("shape", [(4, 16), (2, 5, 32), (2, 3, 4, 8)])
def test_forward_matches_nn_layernorm(shape):
    """参数相同时输出与 nn.LayerNorm 一致（多种输入维数）"""
    mine, ref = _pair(shape[-1], dtype=torch.float32)
    x = torch.randn(*shape) * 3 + 1
    torch.testing.assert_close(mine(x), ref(x), rtol=1e-4, atol=1e-5)


def test_eps_and_constant_rows():
    """常数行（方差为 0）时输出等于 bias，且 eps 参数生效"""
    mine, _ = _pair(10)
    x = torch.full((3, 10), 2.5, dtype=torch.float64)
    torch.testing.assert_close(mine(x), mine.bias.detach().expand(3, 10))
    mine, ref = _pair(10, eps=0.5, seed=1)
    x = torch.randn(4, 10, dtype=torch.float64)
    torch.testing.assert_close(mine(x), ref(x))


def test_no_builtin_layernorm():
    """不调用 F.layer_norm、torch.layer_norm，不使用也不继承 nn.LayerNorm"""
    tree = ast.parse(inspect.getsource(solution))
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    names |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    names |= {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
    assert not names & {"layer_norm", "native_layer_norm"}
    assert not any(issubclass(LayerNorm, c) for c in (nn.LayerNorm,))
    assert "LayerNorm" not in {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
