import pytest
import torch
import torch.nn.functional as F

from solution import huber_loss, margin_ranking_loss, triplet_margin_loss

D64 = torch.float64


def _rand(*shape, seed=0, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g, dtype=D64) * scale


@pytest.mark.parametrize("margin", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_triplet_matches_f(margin, reduction):
    """triplet loss 的输出与 F.triplet_margin_loss 一致"""
    a, p, n = _rand(8, 5, seed=1), _rand(8, 5, seed=2), _rand(8, 5, seed=3)
    out = triplet_margin_loss(a, p, n, margin=margin, reduction=reduction)
    torch.testing.assert_close(out, F.triplet_margin_loss(a, p, n, margin=margin, reduction=reduction))


def test_triplet_margin_role():
    """margin 的作用：负样本比正样本远出 margin 以上时损失为 0；顺序正确但差距不足 margin 时损失等于差额"""
    a = torch.zeros(3, 2, dtype=D64)
    p = torch.tensor([[1.0, 0.0]] * 3, dtype=D64)
    n = torch.tensor([[3.0, 0.0], [1.4, 0.0], [0.5, 0.0]], dtype=D64)  # 到 anchor 的距离：3.0、1.4、0.5
    per = triplet_margin_loss(a, p, n, margin=1.0, eps=0.0, reduction="none")
    torch.testing.assert_close(per, torch.tensor([0.0, 0.6, 1.5], dtype=D64))
    zero_margin = triplet_margin_loss(a, p, n, margin=0.0, eps=0.0, reduction="none")
    torch.testing.assert_close(zero_margin, torch.tensor([0.0, 0.0, 0.5], dtype=D64))


@pytest.mark.parametrize("margin", [0.0, 0.5])
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_margin_ranking_matches_f(margin, reduction):
    """margin ranking loss 的输出与 F.margin_ranking_loss 一致"""
    x1, x2 = _rand(12, seed=5), _rand(12, seed=6)
    y = torch.where(_rand(12, seed=7) > 0, 1.0, -1.0).to(D64)
    out = margin_ranking_loss(x1, x2, y, margin=margin, reduction=reduction)
    torch.testing.assert_close(out, F.margin_ranking_loss(x1, x2, y, margin=margin, reduction=reduction))


def test_margin_ranking_piecewise():
    """排序正确且差距超过 margin 的样本损失为 0；其余样本的损失等于 margin - y (x1 - x2)"""
    x1 = torch.tensor([2.0, 0.3, 0.0, -1.0], dtype=D64)
    x2 = torch.tensor([0.0, 0.0, 1.0, 1.0], dtype=D64)
    y = torch.tensor([1.0, 1.0, 1.0, -1.0], dtype=D64)
    torch.testing.assert_close(
        margin_ranking_loss(x1, x2, y, margin=0.5, reduction="none"), torch.tensor([0.0, 0.2, 1.5, 0.0], dtype=D64)
    )


@pytest.mark.parametrize("delta", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_huber_matches_f(delta, reduction):
    """Huber loss 的输出与 F.huber_loss 一致"""
    x, t = _rand(4, 6, seed=9, scale=2.0), _rand(4, 6, seed=10)
    out = huber_loss(x, t, delta=delta, reduction=reduction)
    torch.testing.assert_close(out, F.huber_loss(x, t, delta=delta, reduction=reduction))


def test_huber_piecewise():
    """Huber loss 在 |d| <= delta 内等于 d^2/2，在外侧等于 delta (|d| - delta/2)；在 |d| = delta 处连续；除以 delta 后等于 smooth L1"""
    delta = 1.5
    d = torch.tensor([-4.0, -1.5, -0.7, 0.0, 0.7, 1.5, 4.0], dtype=D64)
    out = huber_loss(d, torch.zeros_like(d), delta=delta, reduction="none")
    torch.testing.assert_close(out, torch.tensor([4.875, 1.125, 0.245, 0.0, 0.245, 1.125, 4.875], dtype=D64))
    edge = torch.tensor([delta - 1e-9, delta + 1e-9], dtype=D64)
    v = huber_loss(edge, torch.zeros(2, dtype=D64), delta=delta, reduction="none")
    torch.testing.assert_close(v[0], v[1], atol=1e-8, rtol=0)
    x, t = _rand(10, seed=12, scale=3.0), _rand(10, seed=13)
    torch.testing.assert_close(huber_loss(x, t, delta=delta) / delta, F.smooth_l1_loss(x, t, beta=delta))


def test_no_builtin_losses(monkeypatch):
    """运行时不调用内置的 triplet、margin ranking、Huber、smooth L1 损失和 pairwise_distance"""

    def banned(*a, **k):
        raise AssertionError("不允许调用内置损失")

    for name in ["triplet_margin_loss", "margin_ranking_loss", "huber_loss", "smooth_l1_loss", "pairwise_distance"]:
        monkeypatch.setattr(F, name, banned)
    for name in ["triplet_margin_loss", "margin_ranking_loss", "pairwise_distance"]:
        monkeypatch.setattr(torch, name, banned)
    for cls in [torch.nn.TripletMarginLoss, torch.nn.MarginRankingLoss, torch.nn.HuberLoss, torch.nn.SmoothL1Loss,
                torch.nn.PairwiseDistance]:
        monkeypatch.setattr(cls, "forward", banned)
    for reduction in ["none", "sum", "mean"]:
        a, p, n = (_rand(3, 4, seed=s) for s in (17, 18, 19))
        triplet_margin_loss(a, p, n, margin=5.0, reduction=reduction)
        x1, x2 = _rand(5, seed=20), _rand(5, seed=21)
        margin_ranking_loss(x1, x2, torch.ones(5, dtype=D64), margin=1.0, reduction=reduction)
        huber_loss(x1, x2, reduction=reduction)
