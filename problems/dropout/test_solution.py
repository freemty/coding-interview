import ast
import inspect

import pytest
import torch

import solution
from solution import Dropout, dropout


def _x(shape, seed=0, dtype=torch.float32):
    torch.manual_seed(seed)
    x = torch.randn(*shape, dtype=dtype)
    return torch.where(x.abs() < 1e-3, torch.full_like(x, 0.5), x)


@pytest.mark.parametrize("p", [0.1, 0.5, 0.8])
def test_train_forward_scaling(p):
    """训练时被保留的元素等于 x/(1-p)，其余为 0"""
    x = _x((64, 32))
    torch.manual_seed(1)
    y = dropout(x, p, True)
    assert y.shape == x.shape
    kept = y != 0
    torch.testing.assert_close(y[kept], x[kept] / (1 - p))
    assert 0 < kept.sum() < x.numel()


@pytest.mark.parametrize("p", [0.2, 0.6])
def test_keep_ratio_and_expectation(p):
    """20 万个元素上保留比例接近 1-p，输出均值等于输入均值"""
    x = torch.ones(200_000)
    torch.manual_seed(2)
    y = dropout(x, p, True)
    keep_ratio = (y != 0).float().mean().item()
    assert abs(keep_ratio - (1 - p)) < 0.01, f"保留比例 {keep_ratio:.4f}，期望 {1 - p}"
    assert abs(y.mean().item() - 1.0) < 0.03, f"输出均值 {y.mean().item():.4f}，期望 1"


def test_eval_passthrough():
    """推理时输出与输入逐元素相等；Dropout 模块在 eval 状态透传"""
    x = _x((8, 10))
    assert torch.equal(dropout(x, 0.5, False), x)

    m = Dropout(0.5)
    assert isinstance(m, torch.nn.Module)
    m.eval()
    assert torch.equal(m(x), x)
    m.train()
    torch.manual_seed(4)
    yt = m(x)
    assert (yt == 0).any() and not torch.equal(yt, x)


def test_edge_probabilities():
    """p=0 时输出等于输入；p=1 时输出全为 0 且没有 NaN"""
    x = _x((6, 7))
    torch.testing.assert_close(dropout(x, 0.0, True), x)
    y = dropout(x, 1.0, True)
    assert not torch.isnan(y).any()
    assert torch.equal(y, torch.zeros_like(x))


def test_reproducible():
    """固定随机种子后 mask 可复现，不同种子得到不同 mask"""
    x = _x((32, 16), dtype=torch.float64)
    torch.manual_seed(5)
    a = dropout(x, 0.4, True)
    torch.manual_seed(5)
    b = dropout(x, 0.4, True)
    assert torch.equal(a, b)
    torch.manual_seed(6)
    c = dropout(x, 0.4, True)
    assert not torch.equal(a, c)


def test_no_builtin_dropout():
    """不调用 F.dropout、torch.dropout、nn.Dropout 等内置 dropout"""
    tree = ast.parse(inspect.getsource(solution))
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            names |= {a.name for a in n.names}
    banned = {
        "dropout", "dropout_", "Dropout", "native_dropout", "feature_dropout", "alpha_dropout",
        "dropout1d", "dropout2d", "dropout3d", "Dropout1d", "Dropout2d", "Dropout3d", "AlphaDropout",
    }
    assert not names & banned, f"调用了内置 dropout: {names & banned}"
