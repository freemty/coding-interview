import ast
import inspect

import pytest
import torch
import torch.nn as nn

import solution
from solution import RMSNorm

BUILTIN_NORM_MODULES = {
    "torch.nn.modules.normalization",
    "torch.nn.modules.batchnorm",
    "torch.nn.modules.instancenorm",
}


def _make(shape, dtype=torch.float64, seed=0):
    torch.manual_seed(seed)
    D = shape[-1]
    x = torch.randn(*shape, dtype=dtype) * 2 + 1
    w = torch.randn(D, dtype=dtype)
    return x, w


def _pair(D, w, eps=1e-6, dtype=torch.float64):
    """构造被测模块和 nn.RMSNorm，两者的 weight 都设为 w。"""
    mine = RMSNorm(D, eps=eps).to(dtype)
    ref = nn.RMSNorm(D, eps=eps).to(dtype)
    with torch.no_grad():
        mine.weight.copy_(w)
        ref.weight.copy_(w)
    return mine, ref


def test_parameters():
    """RMSNorm 是 nn.Module，只有一个参数 weight，形状 (dim,)，初始值全 1"""
    m = RMSNorm(12)
    assert isinstance(m, nn.Module)
    params = dict(m.named_parameters())
    assert set(params) == {"weight"}, f"参数应只有 weight，实际为 {sorted(params)}"
    w = params["weight"]
    assert isinstance(w, nn.Parameter) and w.requires_grad
    assert w.shape == (12,) and w.dtype == torch.float32
    torch.testing.assert_close(w.detach(), torch.ones(12))


@pytest.mark.parametrize("shape", [(4, 16), (2, 5, 32), (2, 3, 4, 8)])
def test_forward_matches_nn_rmsnorm(shape):
    """复制相同 weight 后输出与 nn.RMSNorm 一致（多种输入维数，只在最后一维上归一化，float32 输出仍为 float32）"""
    x, w = _make(shape, torch.float32)
    mine, ref = _pair(shape[-1], w, dtype=torch.float32)
    out = mine(x)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, ref(x), rtol=1e-4, atol=1e-5)


def test_no_mean_subtraction():
    """只除以均方根、不减均值：全为同一正数的行归一化后等于 weight，与 LayerNorm 的结果不同"""
    w = torch.randn(10, dtype=torch.float64)
    mine, _ = _pair(10, w, eps=0.0)
    x = torch.full((3, 10), 2.5, dtype=torch.float64)
    torch.testing.assert_close(mine(x), w.expand(3, 10))
    x2, w2 = _make((4, 12))
    x2 = x2 + 5.0
    mine2, _ = _pair(12, w2)
    ln = torch.nn.functional.layer_norm(x2, (12,), w2, None, 1e-6)
    assert not torch.allclose(mine2(x2), ln, atol=1e-3)


def test_eps_inside_sqrt():
    """eps 加在根号内部，默认值为 1e-6；eps 取 0.5 和取默认值时都与 nn.RMSNorm 一致"""
    x, w = _make((4, 10), seed=1)
    mine, ref = _pair(10, w, eps=0.5)
    torch.testing.assert_close(mine(x * 0.1), ref(x * 0.1))
    x_small = x * 1e-3
    mine_default = RMSNorm(10).double()
    ref_default = nn.RMSNorm(10, eps=1e-6).double()
    torch.testing.assert_close(mine_default(x_small), ref_default(x_small))


def test_no_builtin_rmsnorm():
    """不调用 F.rms_norm、torch.rms_norm、nn.RMSNorm，也不继承内置归一化模块"""
    tree = ast.parse(inspect.getsource(solution))
    defined = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    names |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} - defined
    names |= {a.name.split(".")[-1] for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    banned = {"rms_norm", "RMSNorm", "_fused_rms_norm"}
    assert not names & banned, f"调用了内置实现：{sorted(names & banned)}"
    inherited = [k.__qualname__ for k in RMSNorm.__mro__ if k.__module__ in BUILTIN_NORM_MODULES]
    assert not inherited, f"继承了内置归一化模块：{inherited}"
