import ast
import inspect

import pytest
import torch
import torch.nn.functional as F

import solution
from solution import conv2d

CONFIGS = [
    # (x_shape, w_shape, stride, padding, dilation)
    ((2, 3, 7, 7), (4, 3, 3, 3), 1, 0, 1),
    ((2, 3, 8, 8), (5, 3, 3, 3), 2, 1, 1),
    ((1, 2, 9, 9), (3, 2, 3, 3), 1, 2, 2),
    ((2, 2, 7, 9), (3, 2, 2, 3), (2, 1), (1, 0), (1, 2)),
    ((1, 4, 10, 8), (2, 4, 3, 2), (3, 2), (2, 1), (2, 1)),
    ((3, 2, 5, 5), (4, 2, 1, 1), 2, 0, 1),
]


def _make(x_shape, w_shape, dtype=torch.float64, seed=0):
    torch.manual_seed(seed)
    x = torch.randn(*x_shape, dtype=dtype)
    w = torch.randn(*w_shape, dtype=dtype)
    b = torch.randn(w_shape[0], dtype=dtype)
    return x, w, b


def _used_names():
    tree = ast.parse(inspect.getsource(solution))
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            names |= {a.name for a in n.names}
    return names


@pytest.mark.parametrize("x_shape,w_shape,stride,padding,dilation", CONFIGS)
def test_forward_matches_f_conv2d(x_shape, w_shape, stride, padding, dilation):
    """输出与 F.conv2d 一致（stride、padding、dilation 取 int 或二元组，含非方形卷积核和 1x1 卷积核）"""
    x, w, b = _make(x_shape, w_shape, torch.float32)
    out = conv2d(x, w, b, stride, padding, dilation)
    ref = F.conv2d(x, w, b, stride, padding, dilation)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)


def test_no_bias():
    """bias 为 None 时输出与 F.conv2d 一致"""
    x, w, _ = _make((2, 3, 6, 6), (4, 3, 3, 3), seed=2)
    torch.testing.assert_close(conv2d(x, w, None, 2, 1, 1), F.conv2d(x, w, None, 2, 1, 1))


def test_uses_unfold_without_builtin_conv():
    """用 unfold 做 im2col，不调用 F.conv2d、torch.convolution、nn.Conv2d 等内置卷积"""
    names = _used_names()
    banned = {
        "conv1d", "conv2d", "conv3d", "conv_transpose1d", "conv_transpose2d", "conv_transpose3d",
        "convolution", "_convolution", "conv2d_input", "conv2d_weight", "Conv2d", "LazyConv2d",
    }
    assert not names & banned, f"调用了内置卷积: {names & banned}"
    assert "unfold" in names, "没有用 unfold 做 im2col"
