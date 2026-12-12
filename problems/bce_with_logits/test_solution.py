import pytest
import torch
import torch.nn.functional as F

from solution import binary_cross_entropy_with_logits as bce


def _data(shape, seed=0, scale=3.0, dtype=torch.float64, soft=False):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(*shape, generator=g, dtype=dtype) * scale
    if soft:
        y = torch.rand(*shape, generator=g, dtype=dtype)
    else:
        y = torch.randint(0, 2, shape, generator=g).to(dtype)
    return x, y


@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
@pytest.mark.parametrize("soft", [False, True])
def test_matches_f_bce(reduction, soft):
    """输出与 F.binary_cross_entropy_with_logits 一致（硬标签和软标签，三种 reduction）"""
    x, y = _data((4, 6), soft=soft)
    torch.testing.assert_close(bce(x, y, reduction=reduction), F.binary_cross_entropy_with_logits(x, y, reduction=reduction))


def test_extreme_logits_stable():
    """logits 达到 ±1000 时损失是有限值，且与内置实现一致"""
    x = torch.tensor([-1000.0, -1000.0, -80.0, -2.0, 3.0, 80.0, 1000.0, 1000.0])
    y = torch.tensor([1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0])
    loss = bce(x, y, reduction="none")
    assert torch.isfinite(loss).all()
    torch.testing.assert_close(loss, F.binary_cross_entropy_with_logits(x, y, reduction="none"))


@pytest.mark.parametrize("reduction", ["mean", "none"])
def test_pos_weight(reduction):
    """带 pos_weight（逐类别权重，沿最后一维广播）时损失与内置实现一致"""
    x, y = _data((6, 4), seed=2)
    pw = torch.tensor([0.5, 1.0, 3.0, 10.0], dtype=torch.float64)
    out = bce(x, y, pos_weight=pw, reduction=reduction)
    ref = F.binary_cross_entropy_with_logits(x, y, pos_weight=pw, reduction=reduction)
    torch.testing.assert_close(out, ref)


def test_no_builtin_bce(monkeypatch):
    """运行时不调用内置的二分类交叉熵"""

    def banned(*a, **k):
        raise AssertionError("不允许调用内置的二分类交叉熵")

    monkeypatch.setattr(F, "binary_cross_entropy_with_logits", banned)
    monkeypatch.setattr(F, "binary_cross_entropy", banned)
    monkeypatch.setattr(torch, "binary_cross_entropy_with_logits", banned)
    monkeypatch.setattr(torch.nn.BCEWithLogitsLoss, "forward", banned)
    x, y = _data((4, 3), seed=4)
    pw = torch.tensor([1.0, 2.0, 0.5], dtype=torch.float64)
    for reduction in ["none", "sum", "mean"]:
        bce(x, y, pos_weight=pw, reduction=reduction)
