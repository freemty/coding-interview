import pytest
import torch
import torch.nn.functional as F

from solution import sigmoid_focal_loss, softmax_focal_loss


def _ref_sigmoid(x, y, alpha, gamma, reduction):
    """torchvision.ops.sigmoid_focal_loss 的公式"""
    p = torch.sigmoid(x)
    ce = F.binary_cross_entropy_with_logits(x, y, reduction="none")
    p_t = p * y + (1 - p) * (1 - y)
    loss = ce * (1 - p_t) ** gamma
    if alpha >= 0:
        loss = (alpha * y + (1 - alpha) * (1 - y)) * loss
    return {"none": loss, "sum": loss.sum(), "mean": loss.mean()}[reduction]


def _ref_softmax(x, t, gamma, alpha, reduction):
    log_pt = torch.log_softmax(x, -1).gather(-1, t[:, None]).squeeze(-1)
    loss = -((1 - log_pt.exp()) ** gamma) * log_pt
    if alpha is not None:
        loss = alpha[t] * loss
    return {"none": loss, "sum": loss.sum(), "mean": loss.mean()}[reduction]


def _bin(shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g, dtype=torch.float64) * 3, torch.randint(0, 2, shape, generator=g).double()


def _multi(N, C, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(N, C, generator=g, dtype=torch.float64) * 3, torch.randint(0, C, (N,), generator=g)


@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_gamma_zero_reduces_to_cross_entropy(reduction):
    """gamma=0 且不加 alpha 时，两个版本分别退化为二分类交叉熵和多分类交叉熵"""
    x, y = _bin((4, 5))
    torch.testing.assert_close(
        sigmoid_focal_loss(x, y, alpha=-1, gamma=0.0, reduction=reduction),
        F.binary_cross_entropy_with_logits(x, y, reduction=reduction),
    )
    z, t = _multi(8, 6)
    torch.testing.assert_close(
        softmax_focal_loss(z, t, gamma=0.0, reduction=reduction), F.cross_entropy(z, t, reduction=reduction)
    )


@pytest.mark.parametrize("alpha,gamma", [(0.25, 2.0), (-1, 1.5), (0.75, 0.5)])
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_sigmoid_focal_matches_reference(alpha, gamma, reduction):
    """sigmoid 版本的输出与 torchvision.ops.sigmoid_focal_loss 的公式一致"""
    x, y = _bin((3, 7), seed=1)
    out = sigmoid_focal_loss(x, y, alpha=alpha, gamma=gamma, reduction=reduction)
    torch.testing.assert_close(out, _ref_sigmoid(x, y, alpha, gamma, reduction))


@pytest.mark.parametrize("gamma", [1.0, 2.0, 3.0])
def test_softmax_focal_matches_reference(gamma):
    """softmax 版本（带逐类别 alpha）的输出与公式一致；gamma=0 时与带 weight 的交叉熵逐样本一致"""
    z, t = _multi(10, 5, seed=2)
    alpha = torch.tensor([0.1, 0.2, 0.3, 0.5, 1.0], dtype=torch.float64)
    out = softmax_focal_loss(z, t, gamma=gamma, alpha=alpha)
    torch.testing.assert_close(out, _ref_softmax(z, t, gamma, alpha, "mean"))
    torch.testing.assert_close(
        softmax_focal_loss(z, t, gamma=0.0, alpha=alpha, reduction="none"),
        F.cross_entropy(z, t, weight=alpha, reduction="none"),
    )


def test_modulating_factor_downweights_easy_examples():
    """focal loss 与交叉熵之比等于调制因子 (1 - p_t)^gamma，易分样本被压低的比例远大于难分样本"""
    # 第 0 类的概率依次约为 0.9（易分）、0.5、0.1（难分）
    p = torch.tensor([[0.9, 0.05, 0.05], [0.5, 0.25, 0.25], [0.1, 0.45, 0.45]], dtype=torch.float64)
    z = p.log()
    t = torch.zeros(3, dtype=torch.long)
    ratio = softmax_focal_loss(z, t, gamma=2.0, reduction="none") / F.cross_entropy(z, t, reduction="none")
    torch.testing.assert_close(ratio, torch.tensor([0.01, 0.25, 0.81], dtype=torch.float64))
    x = torch.tensor([3.0, -3.0, 0.0], dtype=torch.float64)
    y = torch.tensor([1.0, 0.0, 1.0], dtype=torch.float64)
    p_t = torch.sigmoid(torch.tensor([3.0, 3.0, 0.0], dtype=torch.float64))
    ratio_b = sigmoid_focal_loss(x, y, alpha=-1, gamma=2.0, reduction="none") / F.binary_cross_entropy_with_logits(
        x, y, reduction="none"
    )
    torch.testing.assert_close(ratio_b, (1 - p_t) ** 2)


def test_alpha_weights_classes():
    """sigmoid 版本中 alpha 乘在正样本上，1 - alpha 乘在负样本上"""
    x = torch.tensor([0.3, 0.3], dtype=torch.float64)
    y = torch.tensor([1.0, 0.0], dtype=torch.float64)
    base = sigmoid_focal_loss(x, y, alpha=-1, gamma=2.0, reduction="none")
    out = sigmoid_focal_loss(x, y, alpha=0.25, gamma=2.0, reduction="none")
    torch.testing.assert_close(out, base * torch.tensor([0.25, 0.75], dtype=torch.float64))


def test_extreme_logits_stable():
    """logits 达到 ±200 时两个版本的损失都是有限值，且与公式一致"""
    x = torch.tensor([200.0, -200.0, 200.0, -200.0])
    y = torch.tensor([1.0, 0.0, 0.0, 1.0])
    out = sigmoid_focal_loss(x, y, gamma=2.0)
    assert torch.isfinite(out)
    torch.testing.assert_close(out, _ref_sigmoid(x, y, 0.25, 2.0, "mean"))
    z = torch.tensor([[200.0, -200.0, 0.0], [-200.0, 200.0, 0.0]])
    t = torch.tensor([0, 0])
    out2 = softmax_focal_loss(z, t, gamma=2.0)
    assert torch.isfinite(out2)
    torch.testing.assert_close(out2, _ref_softmax(z, t, 2.0, None, "mean"))
