import itertools
import math

import pytest
import torch
import torch.nn.functional as F

from solution import ctc_loss

D64 = torch.float64


def _batch(T, N, C, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(T, N, C, generator=g, dtype=D64) * 1.5


# 第 0 个样本含连续重复标签，第 2 个样本目标长度为 0，补齐位置填 0
TARGETS = torch.tensor([[1, 1, 2, 3], [2, 3, 0, 0], [0, 0, 0, 0], [3, 3, 3, 0]])
TARGET_LENGTHS = torch.tensor([4, 2, 0, 3])
INPUT_LENGTHS = torch.tensor([10, 7, 4, 9])


@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
def test_matches_f_ctc_loss(reduction):
    """三种 reduction 的损失与 F.ctc_loss 一致（变长输入、变长目标、重复标签、空目标）"""
    lp = _batch(10, 4, 4).log_softmax(-1)
    out = ctc_loss(lp, TARGETS, INPUT_LENGTHS, TARGET_LENGTHS, reduction=reduction)
    ref = F.ctc_loss(lp, TARGETS, INPUT_LENGTHS, TARGET_LENGTHS, reduction=reduction)
    torch.testing.assert_close(out, ref)


def _brute_force(lp, target, blank):
    T, C = lp.shape
    total = []
    for path in itertools.product(range(C), repeat=T):
        collapsed = [k for k, _ in itertools.groupby(path) if k != blank]
        if collapsed == target:
            total.append(sum(lp[t, c].item() for t, c in enumerate(path)))
    return -math.log(sum(math.exp(v) for v in total))


@pytest.mark.parametrize("target", [[1], [1, 2], [1, 1], [2, 1, 2]])
def test_brute_force_enumeration(target):
    """与枚举全部对齐路径的结果一致：合并相邻重复、删掉 blank 后等于目标的路径概率之和取负对数"""
    T, C = 5, 3
    lp = _batch(T, 1, C, seed=2).log_softmax(-1)
    out = ctc_loss(lp, torch.tensor([target]), torch.tensor([T]), torch.tensor([len(target)]), reduction="none")
    torch.testing.assert_close(out.item(), _brute_force(lp[:, 0], target, 0))


def test_impossible_alignment_is_inf():
    """输入太短时损失为 inf：重复标签之间必须插入 blank，[1, 1] 至少需要 3 帧"""
    lp = _batch(2, 3, 3, seed=3).log_softmax(-1)
    targets = torch.tensor([[1, 1], [1, 2], [1, 0]])
    il = torch.tensor([2, 2, 2])
    tl = torch.tensor([2, 2, 1])
    out = ctc_loss(lp, targets, il, tl, reduction="none")
    assert torch.isinf(out[0]) and out[0] > 0
    assert torch.isfinite(out[1:]).all()
    torch.testing.assert_close(out[1:], F.ctc_loss(lp, targets, il, tl, reduction="none")[1:])


def test_nonzero_blank_index():
    """blank 不是 0 时（取最后一个类别）结果与 F.ctc_loss(blank=C-1) 一致"""
    C = 5
    lp = _batch(8, 3, C, seed=4).log_softmax(-1)
    targets = torch.tensor([[0, 0, 1], [3, 2, 1], [2, 0, 0]])
    il = torch.tensor([8, 6, 5])
    tl = torch.tensor([3, 3, 1])
    out = ctc_loss(lp, targets, il, tl, blank=C - 1, reduction="none")
    torch.testing.assert_close(out, F.ctc_loss(lp, targets, il, tl, blank=C - 1, reduction="none"))


def test_no_builtin_ctc(monkeypatch):
    """运行时不调用 F.ctc_loss 和 torch.ctc_loss"""

    def banned(*a, **k):
        raise AssertionError("不允许调用内置的 CTC loss")

    monkeypatch.setattr(F, "ctc_loss", banned)
    monkeypatch.setattr(torch, "ctc_loss", banned)
    lp = _batch(6, 2, 4, seed=6).log_softmax(-1)
    out = ctc_loss(lp, torch.tensor([[1, 2], [3, 0]]), torch.tensor([6, 5]), torch.tensor([2, 1]), reduction="none")
    assert out.shape == (2,) and torch.isfinite(out).all()
