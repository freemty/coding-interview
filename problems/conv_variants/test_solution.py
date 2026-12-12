import contextlib

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from solution import conv_out_size, conv_transpose2d, conv_transpose_out_size, depthwise_conv2d, pointwise_conv2d


def _banned(*args, **kwargs):
    raise AssertionError("这里不能调用该卷积函数")


@contextlib.contextmanager
def ban(*names):
    with pytest.MonkeyPatch.context() as mp:
        for mod in (F, torch):
            for name in names:
                mp.setattr(mod, name, _banned, raising=False)
        yield


@pytest.mark.parametrize(
    "n,k,s,p,d",
    [(32, 3, 1, 1, 1), (32, 3, 2, 1, 1), (17, 5, 2, 2, 1), (15, 3, 3, 0, 1), (20, 3, 1, 2, 2), (9, 4, 2, 1, 1)],
)
def test_conv_out_size(n, k, s, p, d):
    """普通卷积输出尺寸与 nn.Conv2d 实际输出一致"""
    got = conv_out_size(n, k, stride=s, padding=p, dilation=d)
    assert isinstance(got, int)
    out = nn.Conv2d(1, 1, k, stride=s, padding=p, dilation=d)(torch.zeros(1, 1, n, n))
    assert got == out.shape[-1]


@pytest.mark.parametrize(
    "n,k,s,p,q,d",
    [(8, 3, 1, 0, 0, 1), (8, 3, 2, 1, 1, 1), (7, 4, 2, 1, 0, 1), (5, 5, 3, 2, 2, 1), (6, 3, 2, 0, 1, 2)],
)
def test_conv_transpose_out_size(n, k, s, p, q, d):
    """转置卷积输出尺寸与 nn.ConvTranspose2d 实际输出一致（含 output_padding 和 dilation）"""
    got = conv_transpose_out_size(n, k, stride=s, padding=p, output_padding=q, dilation=d)
    assert isinstance(got, int)
    m = nn.ConvTranspose2d(1, 1, k, stride=s, padding=p, output_padding=q, dilation=d)
    assert got == m(torch.zeros(1, 1, n, n)).shape[-1]


@pytest.mark.parametrize(
    "k,s,p,q,use_bias",
    [(3, 1, 0, 0, True), (3, 2, 1, 1, True), (4, 2, 1, 0, False), (3, 3, 1, 2, True), (1, 2, 0, 0, False)],
)
def test_conv_transpose2d_matches_builtin(k, s, p, q, use_bias):
    """conv_transpose2d 的输出与 F.conv_transpose2d 一致"""
    torch.manual_seed(k * 10 + s)
    x = torch.randn(2, 3, 5, 6, dtype=torch.float64)
    w = torch.randn(3, 4, k, k, dtype=torch.float64)
    b = torch.randn(4, dtype=torch.float64) if use_bias else None
    ref = F.conv_transpose2d(x, w, b, stride=s, padding=p, output_padding=q)
    with ban("conv_transpose2d", "conv_transpose1d", "conv_transpose3d"):
        out = conv_transpose2d(x, w, b, stride=s, padding=p, output_padding=q)
    assert out.shape == ref.shape
    torch.testing.assert_close(out, ref)


@pytest.mark.parametrize("mult,s,p", [(1, 1, 1), (2, 2, 1), (1, 2, 0)])
def test_depthwise_uses_groups(mult, s, p):
    """depthwise_conv2d 调用 F.conv2d 且 groups=C，输出与 nn.Conv2d(groups=C) 一致"""
    torch.manual_seed(mult + s)
    C = 4
    ref = nn.Conv2d(C, C * mult, 3, stride=s, padding=p, groups=C).double()
    x = torch.randn(2, C, 7, 7, dtype=torch.float64)
    expected = ref(x)

    seen_groups = []
    real_conv2d = F.conv2d

    def spy(*args, **kwargs):
        seen_groups.append(kwargs.get("groups", args[6] if len(args) > 6 else 1))
        return real_conv2d(*args, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(F, "conv2d", spy)
        mp.setattr(torch, "conv2d", spy)
        got = depthwise_conv2d(x, ref.weight, ref.bias, stride=s, padding=p)
    assert seen_groups == [C], f"F.conv2d 的 groups 参数为 {seen_groups}，期望 [{C}]"
    torch.testing.assert_close(got, expected)


def test_depthwise_channel_independence():
    """depthwise 卷积中改变第 c 个输入通道只影响对应的 m 个输出通道"""
    torch.manual_seed(7)
    C, mult = 3, 2
    x = torch.randn(1, C, 6, 6, dtype=torch.float64)
    w = torch.randn(C * mult, 1, 3, 3, dtype=torch.float64)
    y0 = depthwise_conv2d(x, w, padding=1)
    x2 = x.clone()
    x2[:, 1] += torch.randn(6, 6, dtype=torch.float64)
    changed = (depthwise_conv2d(x2, w, padding=1) - y0).abs().amax(dim=(0, 2, 3)) > 1e-9
    assert changed.tolist() == [False, False, True, True, False, False]


@pytest.mark.parametrize("use_bias", [True, False])
def test_pointwise_matches_conv_and_linear(use_bias):
    """1x1 卷积用矩阵乘法实现，与 nn.Conv2d(kernel_size=1) 和通道维上的 nn.Linear 一致"""
    torch.manual_seed(8)
    conv = nn.Conv2d(6, 5, 1, bias=use_bias).double()
    x = torch.randn(2, 6, 4, 7, dtype=torch.float64)
    expected = conv(x)
    with ban("conv2d", "conv1d", "convolution", "_convolution"):
        got = pointwise_conv2d(x, conv.weight, conv.bias)
    torch.testing.assert_close(got, expected)
    lin = nn.Linear(6, 5, bias=use_bias).double()
    with torch.no_grad():
        lin.weight.copy_(conv.weight[:, :, 0, 0])
        if use_bias:
            lin.bias.copy_(conv.bias)
    torch.testing.assert_close(got, lin(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2))
