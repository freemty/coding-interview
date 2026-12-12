import ast
import inspect

import pytest
import torch
import torch.nn as nn

import solution
from solution import BatchNorm2d


def _pair(C, momentum=0.1, eps=1e-5, dtype=torch.float32, seed=0):
    torch.manual_seed(seed)
    mine = BatchNorm2d(C, eps=eps, momentum=momentum).to(dtype)
    ref = nn.BatchNorm2d(C, eps=eps, momentum=momentum).to(dtype)
    w, b = torch.randn(C, dtype=dtype), torch.randn(C, dtype=dtype)
    with torch.no_grad():
        mine.weight.copy_(w)
        mine.bias.copy_(b)
        ref.weight.copy_(w)
        ref.bias.copy_(b)
    return mine, ref


def test_init_parameters_and_buffers():
    """weight 初始为 1、bias 初始为 0，running_mean 初始为 0、running_var 初始为 1，且两者注册为 buffer"""
    bn = BatchNorm2d(5)
    params = dict(bn.named_parameters())
    buffers = dict(bn.named_buffers())
    assert set(params) == {"weight", "bias"}
    assert "running_mean" in buffers and "running_var" in buffers
    torch.testing.assert_close(bn.weight.detach(), torch.ones(5))
    torch.testing.assert_close(bn.bias.detach(), torch.zeros(5))
    torch.testing.assert_close(bn.running_mean, torch.zeros(5))
    torch.testing.assert_close(bn.running_var, torch.ones(5))


@pytest.mark.parametrize("shape", [(4, 3, 5, 5), (8, 6, 2, 3), (2, 4, 1, 1)])
def test_train_forward_matches_nn_batchnorm2d(shape):
    """训练模式用 batch 统计量，输出与 nn.BatchNorm2d 一致"""
    mine, ref = _pair(shape[1])
    torch.manual_seed(1)
    x = torch.randn(*shape) * 3 + 2
    torch.testing.assert_close(mine(x), ref(x), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("momentum", [0.1, 0.3])
def test_running_stats_momentum_update(momentum):
    """训练模式下 running_mean 和 running_var（无偏方差）按 momentum 更新，连续三步都与 nn.BatchNorm2d 一致"""
    mine, ref = _pair(4, momentum=momentum, dtype=torch.float64)
    torch.manual_seed(2)
    for step in range(3):
        x = torch.randn(3, 4, 3, 2, dtype=torch.float64) * (step + 1) + step
        mine(x)
        ref(x)
        torch.testing.assert_close(mine.running_mean, ref.running_mean, msg=f"第 {step} 步 running_mean 不一致")
        torch.testing.assert_close(mine.running_var, ref.running_var, msg=f"第 {step} 步 running_var 不一致")


def test_eval_mode_uses_running_stats():
    """推理模式用 running 统计量，输出与 nn.BatchNorm2d 一致，且不再更新 running 统计量"""
    mine, ref = _pair(3, momentum=0.2, dtype=torch.float64)
    torch.manual_seed(3)
    for _ in range(4):
        x = torch.randn(4, 3, 4, 4, dtype=torch.float64) * 2 - 1
        mine(x)
        ref(x)
    mine.eval()
    ref.eval()
    rm, rv = mine.running_mean.clone(), mine.running_var.clone()
    x = torch.randn(2, 3, 4, 4, dtype=torch.float64)
    torch.testing.assert_close(mine(x), ref(x))
    torch.testing.assert_close(mine.running_mean, rm)
    torch.testing.assert_close(mine.running_var, rv)


def test_no_builtin_batchnorm():
    """不调用 F.batch_norm、torch.batch_norm、nn.BatchNorm1d/2d/3d，也不继承这些模块"""
    tree = ast.parse(inspect.getsource(solution))
    defined = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    names |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} - defined
    names |= {a.name.split(".")[-1] for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    banned = {"batch_norm", "native_batch_norm", "BatchNorm1d", "BatchNorm2d", "BatchNorm3d", "_BatchNorm", "_NormBase"}
    assert not names & banned, f"调用了内置实现：{sorted(names & banned)}"
