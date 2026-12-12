import ast
import inspect

import pytest
import torch
import torch.nn.functional as F

import solution
from solution import avg_pool2d, max_pool2d

CONFIGS = [
    # (x_shape, kernel_size, stride, padding)
    ((2, 3, 6, 6), 2, None, 0),
    ((2, 2, 7, 7), 3, 2, 1),
    ((1, 3, 6, 5), 3, 1, 0),
    ((2, 2, 7, 8), (2, 3), (2, 1), (1, 1)),
    ((1, 2, 9, 7), (3, 2), (3, 2), (1, 0)),
]


def _x(shape, seed=0):
    torch.manual_seed(seed)
    # 随机打乱的不同取值，保证每个窗口的最大值唯一
    n = torch.Size(shape).numel()
    return (torch.randperm(n, dtype=torch.float64) / n * 4 - 2).view(shape)


def _ref_stride(k, s):
    return k if s is None else s


@pytest.mark.parametrize("shape,k,s,p", CONFIGS)
def test_maxpool_forward_and_indices(shape, k, s, p):
    """MaxPool 输出和 argmax 下标都与 F.max_pool2d(return_indices=True) 一致"""
    x = _x(shape)
    out, idx = max_pool2d(x, k, s, p, return_indices=True)
    ref, ref_idx = F.max_pool2d(x, k, _ref_stride(k, s), p, return_indices=True)
    torch.testing.assert_close(out, ref)
    assert idx.dtype == torch.int64
    assert torch.equal(idx, ref_idx), "argmax 下标不一致"
    torch.testing.assert_close(max_pool2d(x, k, s, p), ref)


@pytest.mark.parametrize("shape,k,s,p", CONFIGS)
def test_avgpool_matches_f_avg_pool2d(shape, k, s, p):
    """AvgPool 输出与 F.avg_pool2d（count_include_pad=True）一致"""
    x = _x(shape, seed=4)
    torch.testing.assert_close(avg_pool2d(x, k, s, p), F.avg_pool2d(x, k, _ref_stride(k, s), p))


def test_no_builtin_pooling():
    """不调用 F.max_pool2d、F.avg_pool2d、nn.MaxPool2d、nn.AvgPool2d 等内置池化函数"""
    tree = ast.parse(inspect.getsource(solution))
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            names |= {a.name for a in n.names}
    banned = {
        "max_pool1d", "max_pool2d", "max_pool3d", "avg_pool1d", "avg_pool2d", "avg_pool3d",
        "max_pool2d_with_indices", "max_unpool2d", "adaptive_max_pool2d", "adaptive_avg_pool2d",
        "lp_pool2d", "fractional_max_pool2d", "MaxPool2d", "AvgPool2d", "AdaptiveMaxPool2d",
        "AdaptiveAvgPool2d", "LPPool2d",
    }
    assert not names & banned, f"调用了内置池化: {names & banned}"
