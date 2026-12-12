import math

import pytest
import torch
import torch.nn.functional as F

from solution import clip_loss, info_nce


def _ref_logits(a, b, t):
    return F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).T / t


def _ref_info_nce(q, k, t):
    return F.cross_entropy(_ref_logits(q, k, t), torch.arange(q.shape[0]))


def _ref_clip(a, b, t):
    logits = _ref_logits(a, b, t)
    labels = torch.arange(a.shape[0])
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2


def _pair(N, D, seed=0, noise=0.5):
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(N, D, generator=g, dtype=torch.float64)
    b = a + noise * torch.randn(N, D, generator=g, dtype=torch.float64)
    return a, b


@pytest.mark.parametrize("t", [0.05, 0.1, 1.0])
def test_info_nce_matches_reference(t):
    """InfoNCE 等于归一化后相似度矩阵除以温度、再按行做交叉熵（标签为对角线）"""
    q, k = _pair(8, 16)
    torch.testing.assert_close(info_nce(q, k, temperature=t), _ref_info_nce(q, k, t))


def test_l2_normalization():
    """先做 L2 归一化：把每个向量乘上任意正数，损失不变"""
    q, k = _pair(6, 12, seed=1)
    g = torch.Generator().manual_seed(7)
    sq = torch.rand(6, 1, generator=g, dtype=torch.float64) * 10 + 0.1
    sk = torch.rand(6, 1, generator=g, dtype=torch.float64) * 10 + 0.1
    torch.testing.assert_close(info_nce(q * sq, k * sk, 0.1), info_nce(q, k, 0.1))
    torch.testing.assert_close(clip_loss(q * sq, k * sk, 0.1), clip_loss(q, k, 0.1))


@pytest.mark.parametrize("t", [0.07, 0.5])
def test_clip_symmetric(t):
    """CLIP 损失等于按行和按列两次交叉熵的平均，交换图像和文本后不变；InfoNCE 本身不对称"""
    a, b = _pair(8, 10, seed=2)
    out = clip_loss(a, b, temperature=t)
    torch.testing.assert_close(out, _ref_clip(a, b, t))
    torch.testing.assert_close(clip_loss(b, a, temperature=t), out)
    torch.testing.assert_close(out, (info_nce(a, b, t) + info_nce(b, a, t)) / 2)
    assert not torch.allclose(info_nce(a, b, t), info_nce(b, a, t))


@pytest.mark.parametrize("t", [0.05, 0.2, 1.0])
def test_closed_form_values(t):
    """两个闭式值：所有向量相同时损失为 log N；正交且完全对齐时损失为 log(1 + (N-1)e^{-1/t})"""
    N = 5
    same = torch.ones(N, 8, dtype=torch.float64)
    torch.testing.assert_close(clip_loss(same, same, t).item(), math.log(N))
    torch.testing.assert_close(info_nce(same, same, t).item(), math.log(N))
    eye = torch.eye(N, 8, dtype=torch.float64) * 3.0
    expect = math.log(1 + (N - 1) * math.exp(-1 / t))
    torch.testing.assert_close(clip_loss(eye, eye, t).item(), expect)
    torch.testing.assert_close(info_nce(eye, eye, t).item(), expect)


def test_tensor_temperature():
    """温度是 0 维张量时，两个函数的输出与参考实现一致"""
    a, b = _pair(6, 8, seed=3)
    t = torch.tensor(0.1, dtype=torch.float64)
    torch.testing.assert_close(clip_loss(a, b, t), _ref_clip(a, b, t))
    torch.testing.assert_close(info_nce(a, b, t), _ref_info_nce(a, b, t))
