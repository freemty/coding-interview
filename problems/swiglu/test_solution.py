import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from solution import SwiGLUFFN, swiglu_hidden_dim


@pytest.mark.parametrize(
    "d_model, multiple_of, multiplier, expected",
    [(4096, 256, None, 11008), (5120, 256, None, 13824), (8192, 4096, 1.3, 28672), (48, 1, None, 128), (512, 256, None, 1536)],
)
def test_hidden_dim_rule(d_model, multiple_of, multiplier, expected):
    """隐藏维度按 8/3 倍、乘系数、向上取整到 multiple_of 的规则计算，与 LLaMA 各尺寸一致"""
    assert swiglu_hidden_dim(d_model, multiple_of, multiplier) == expected


def test_param_count_equals_standard_ffn():
    """隐藏维度取 8/3 倍模型维度时，参数量等于隐藏维度为 4 倍模型维度的标准前馈网络"""
    d = 48
    ffn = SwiGLUFFN(d, multiple_of=1)
    assert ffn.w1.out_features == 128 and ffn.w3.out_features == 128 and ffn.w2.in_features == 128
    std = nn.Sequential(nn.Linear(d, 4 * d, bias=False), nn.GELU(), nn.Linear(4 * d, d, bias=False))
    n_swiglu = sum(p.numel() for p in ffn.parameters())
    n_std = sum(p.numel() for p in std.parameters())
    assert n_swiglu == n_std == 8 * d * d


def test_default_hidden_dim_and_no_bias():
    """hidden_dim 为 None 时调用 swiglu_hidden_dim，默认三个线性层不带偏置"""
    ffn = SwiGLUFFN(512)
    for lin in (ffn.w1, ffn.w2, ffn.w3):
        assert isinstance(lin, nn.Linear) and lin.bias is None
    assert (ffn.w1.in_features, ffn.w1.out_features) == (512, 1536)
    assert (ffn.w3.in_features, ffn.w3.out_features) == (512, 1536)
    assert (ffn.w2.in_features, ffn.w2.out_features) == (1536, 512)
    assert SwiGLUFFN(16, hidden_dim=40).w1.out_features == 40


@pytest.mark.parametrize("shape", [(6, 32), (2, 5, 32), (2, 3, 4, 32)])
def test_forward_matches_formula(shape):
    """固定权重后前向输出等于 W2(SiLU(W1 x) * W3 x)，支持任意前导维度"""
    torch.manual_seed(0)
    ffn = SwiGLUFFN(32, hidden_dim=64).double()
    x = torch.randn(*shape, dtype=torch.float64)
    W1, W2, W3 = ffn.w1.weight, ffn.w2.weight, ffn.w3.weight
    ref = (F.silu(x @ W1.T) * (x @ W3.T)) @ W2.T
    out = ffn(x)
    assert out.shape == x.shape
    torch.testing.assert_close(out, ref)


def test_gating_structure():
    """上投影权重置零或门控投影权重置零时输出都为零，门控和上投影两支逐元素相乘"""
    torch.manual_seed(1)
    x = torch.randn(4, 16, dtype=torch.float64)
    ffn = SwiGLUFFN(16, hidden_dim=24).double()
    with torch.no_grad():
        ffn.w3.weight.zero_()
    torch.testing.assert_close(ffn(x), torch.zeros_like(x))
    ffn = SwiGLUFFN(16, hidden_dim=24).double()
    with torch.no_grad():
        ffn.w1.weight.zero_()
    torch.testing.assert_close(ffn(x), torch.zeros_like(x))
    ffn = SwiGLUFFN(16, hidden_dim=24).double()
    with torch.no_grad():
        ffn.w3.weight.mul_(2.0)
    y1 = ffn(x)
    with torch.no_grad():
        ffn.w3.weight.mul_(0.5)
    torch.testing.assert_close(y1, 2.0 * ffn(x), msg="输出应对上投影一支呈线性")


def test_bias_option():
    """bias=True 时三个线性层带偏置，前向公式包含偏置"""
    torch.manual_seed(2)
    ffn = SwiGLUFFN(16, hidden_dim=24, bias=True).double()
    for lin in (ffn.w1, ffn.w2, ffn.w3):
        assert lin.bias is not None
    x = torch.randn(3, 16, dtype=torch.float64)
    h = F.silu(F.linear(x, ffn.w1.weight, ffn.w1.bias)) * F.linear(x, ffn.w3.weight, ffn.w3.bias)
    torch.testing.assert_close(ffn(x), F.linear(h, ffn.w2.weight, ffn.w2.bias))

