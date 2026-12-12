import math

import pytest
import torch
import torch.nn.functional as F

from solution import alibi_attention, alibi_bias, alibi_slopes, sinusoidal_position_encoding


def test_sinusoidal_formula():
    """正弦位置编码与公式逐项一致：偶数维为 sin，奇数维为 cos，频率为 base^(-2i/d)"""
    for base in [10000.0, 100.0]:
        pe = sinusoidal_position_encoding(20, 12, base=base)
        assert pe.shape == (20, 12)
        for pos in [0, 1, 7, 19]:
            for i in range(6):
                w = base ** (-2 * i / 12)
                assert abs(pe[pos, 2 * i].item() - math.sin(pos * w)) < 1e-5
                assert abs(pe[pos, 2 * i + 1].item() - math.cos(pos * w)) < 1e-5
    pe = sinusoidal_position_encoding(4, 8)
    torch.testing.assert_close(pe[0], torch.tensor([0.0, 1.0] * 4))


def test_sinusoidal_offset_is_linear_map():
    """固定偏移 k 时，PE[pos + k] 在每对 (sin, cos) 上是 PE[pos] 的同一个旋转，与 pos 无关"""
    d, k = 16, 5
    pe = sinusoidal_position_encoding(40, d).double()
    for i in range(d // 2):
        w = 10000.0 ** (-2 * i / d)
        # (sin(a+b), cos(a+b)) = [[cos b, sin b], [-sin b, cos b]] @ (sin a, cos a)
        R = torch.tensor([[math.cos(k * w), math.sin(k * w)], [-math.sin(k * w), math.cos(k * w)]], dtype=torch.float64)
        for pos in [0, 3, 17, 30]:
            torch.testing.assert_close(pe[pos + k, 2 * i : 2 * i + 2], R @ pe[pos, 2 * i : 2 * i + 2], rtol=1e-4, atol=1e-5)


def test_sinusoidal_wavelengths():
    """各对的频率从 1 按几何级数降到 base^(-(d-2)/d)，第 0 对的周期为 2π"""
    d = 16
    pe = sinusoidal_position_encoding(2, d).double()
    # 位置 1 上第 i 对的角度等于该对的频率
    freq = torch.atan2(pe[1, 0::2], pe[1, 1::2])
    expected = 10000.0 ** (-torch.arange(0, d, 2, dtype=torch.float64) / d)
    torch.testing.assert_close(freq, expected, rtol=1e-5, atol=1e-6)
    ratios = freq[1:] / freq[:-1]
    torch.testing.assert_close(ratios, torch.full_like(ratios, 10000.0 ** (-2 / d)), rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize(
    "n,expected",
    [
        (8, [2.0 ** -(h + 1) for h in range(8)]),
        (4, [2.0 ** -(2 * (h + 1)) for h in range(4)]),
        (12, [2.0 ** -(h + 1) for h in range(8)] + [2.0 ** -(h + 0.5) for h in range(4)]),
        (6, [2.0 ** -(2 * (h + 1)) for h in range(4)] + [2.0 ** -1, 2.0 ** -3]),
    ],
)
def test_alibi_slopes(n, expected):
    """斜率是以 2^(-8/n) 为首项和公比的几何级数；head 数不是 2 的幂时按原论文代码补齐"""
    s = alibi_slopes(n)
    assert s.shape == (n,)
    torch.testing.assert_close(s.double(), torch.tensor(expected, dtype=torch.float64), rtol=1e-5, atol=1e-7)


def test_alibi_bias_values():
    """偏置等于 -slope * (i - j)，对角线为 0，未来位置为 -inf"""
    slopes = torch.tensor([0.5, 0.25, 0.125])
    b = alibi_bias(slopes, 5)
    assert b.shape == (3, 5, 5) and b.dtype == torch.float32
    for h in range(3):
        for i in range(5):
            for j in range(5):
                if j <= i:
                    assert b[h, i, j].item() == pytest.approx(-slopes[h].item() * (i - j))
                else:
                    assert b[h, i, j].item() == float("-inf")


def test_alibi_bias_depends_only_on_distance():
    """偏置只依赖距离 i - j：长序列偏置矩阵沿对角线的任意子块等于短序列的偏置矩阵"""
    slopes = alibi_slopes(4)
    short = alibi_bias(slopes, 6)
    long = alibi_bias(slopes, 15)
    torch.testing.assert_close(long[:, :6, :6], short)
    torch.testing.assert_close(long[:, 9:, 9:], short)
    torch.testing.assert_close(long[:, 4:10, 4:10], short)


def test_alibi_attention_matches_sdpa():
    """alibi_attention 与以 alibi_bias 为浮点 attn_mask 的 F.scaled_dot_product_attention 一致，且满足 causal 性质"""
    torch.manual_seed(0)
    B, H, L, Dh = 2, 4, 7, 8
    q, k, v = torch.randn(B, H, L, Dh), torch.randn(B, H, L, Dh), torch.randn(B, H, L, Dh)
    slopes = alibi_slopes(H)
    out = alibi_attention(q, k, v, slopes)
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=alibi_bias(slopes, L))
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
    k2, v2 = k.clone(), v.clone()
    k2[..., 4:, :] = torch.randn(B, H, 3, Dh)
    v2[..., 4:, :] = torch.randn(B, H, 3, Dh)
    torch.testing.assert_close(alibi_attention(q, k2, v2, slopes)[..., :4, :], out[..., :4, :])
