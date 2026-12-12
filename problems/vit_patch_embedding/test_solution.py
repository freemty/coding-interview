import ast
import inspect
import textwrap

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import solution
from solution import PatchEmbedConv, PatchEmbedLinear, patchify


def _loop_patchify(x, p):
    B, C, H, W = x.shape
    rows = []
    for r in range(H // p):
        for c in range(W // p):
            rows.append(x[:, :, r * p : (r + 1) * p, c * p : (c + 1) * p].reshape(B, -1))
    return torch.stack(rows, dim=1)


def _pair(img_size, p, C, D, seed=0):
    torch.manual_seed(seed)
    conv = PatchEmbedConv(img_size, p, C, D).double()
    lin = PatchEmbedLinear(img_size, p, C, D).double()
    with torch.no_grad():
        lin.proj.weight.copy_(conv.proj.weight.reshape(D, -1))
        lin.proj.bias.copy_(conv.proj.bias)
    return conv, lin


@pytest.mark.parametrize("shape, p", [((2, 3, 8, 8), 4), ((1, 2, 8, 12), 4), ((2, 1, 6, 9), 3), ((1, 3, 4, 4), 4)])
def test_patchify_order(shape, p):
    """patchify 按行优先编号 patch，patch 内按（通道、行、列）展平，支持非正方形图像"""
    torch.manual_seed(0)
    x = torch.randn(*shape, dtype=torch.float64)
    out = patchify(x, p)
    B, C, H, W = shape
    assert out.shape == (B, (H // p) * (W // p), C * p * p)
    torch.testing.assert_close(out, _loop_patchify(x, p))


def test_patchify_no_loops():
    """patchify 的函数体不含 for、while 和推导式"""
    assert patchify(torch.randn(1, 3, 8, 8), 4).shape == (1, 4, 48)
    tree = ast.parse(textwrap.dedent(inspect.getsource(solution.patchify)))
    for node in ast.walk(tree):
        assert not isinstance(node, (ast.For, ast.While, ast.comprehension)), "patchify 中出现了循环"


def test_conv_module_structure():
    """卷积核大小和 stride 都等于 patch 大小、padding 为 0，grid_size 和 num_patches 正确"""
    m = PatchEmbedConv((32, 48), 8, in_chans=3, embed_dim=16)
    assert isinstance(m.proj, nn.Conv2d)
    assert m.proj.kernel_size == (8, 8) and m.proj.stride == (8, 8) and m.proj.padding == (0, 0)
    assert (m.proj.in_channels, m.proj.out_channels) == (3, 16)
    assert tuple(m.grid_size) == (4, 6) and m.num_patches == 24
    sq = PatchEmbedConv(16, 4, in_chans=1, embed_dim=8)
    assert tuple(sq.grid_size) == (4, 4) and sq.num_patches == 16
    lin = PatchEmbedLinear((32, 48), 8, in_chans=3, embed_dim=16)
    assert isinstance(lin.proj, nn.Linear) and (lin.proj.in_features, lin.proj.out_features) == (192, 16)
    assert tuple(lin.grid_size) == (4, 6) and lin.num_patches == 24


@pytest.mark.parametrize("img_size, p", [(16, 4), ((12, 20), 4), ((9, 6), 3)])
def test_conv_matches_functional(img_size, p):
    """卷积实现的输出等于 F.conv2d(stride=patch 大小) 展平再转置"""
    conv, _ = _pair(img_size, p, 3, 10)
    H, W = (img_size, img_size) if isinstance(img_size, int) else img_size
    x = torch.randn(2, 3, H, W, dtype=torch.float64)
    ref = F.conv2d(x, conv.proj.weight, conv.proj.bias, stride=p).flatten(2).transpose(1, 2)
    out = conv(x)
    assert out.shape == (2, (H // p) * (W // p), 10)
    torch.testing.assert_close(out, ref)


@pytest.mark.parametrize("img_size, p", [(16, 4), ((12, 20), 4)])
def test_linear_equals_conv(img_size, p):
    """卷积权重 reshape 后复制给线性层，两种实现的输出一致"""
    conv, lin = _pair(img_size, p, 3, 10)
    H, W = (img_size, img_size) if isinstance(img_size, int) else img_size
    x = torch.randn(2, 3, H, W, dtype=torch.float64)
    yc, yl = conv(x), lin(x)
    torch.testing.assert_close(yl, yc)


def test_invalid_sizes_raise():
    """图像尺寸不能被 patch 大小整除或与 img_size 不符时抛出 ValueError"""
    for cls in (PatchEmbedConv, PatchEmbedLinear):
        with pytest.raises(ValueError):
            cls((30, 32), 8, 3, 16)
        m = cls(32, 8, 3, 16)
        with pytest.raises(ValueError):
            m(torch.randn(1, 3, 32, 40))
