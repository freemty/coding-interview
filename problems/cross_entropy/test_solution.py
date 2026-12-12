import inspect

import pytest
import torch
import torch.nn.functional as F

import solution
from solution import cross_entropy


def _ref(logits, target, **kw):
    C = logits.shape[-1]
    reduction = kw.get("reduction", "mean")
    out = F.cross_entropy(logits.reshape(-1, C), target.reshape(-1), **kw)
    return out.reshape(target.shape) if reduction == "none" else out


def _data(shape, C, seed=0, scale=3.0, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(*shape, C, generator=g, dtype=dtype) * scale
    target = torch.randint(0, C, shape, generator=g)
    return logits, target


@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
@pytest.mark.parametrize("shape", [(8,), (2, 6)])
def test_matches_f_cross_entropy(reduction, shape):
    """基本情形与 F.cross_entropy 一致（三种 reduction，二维和三维 logits）"""
    logits, target = _data(shape, 7)
    torch.testing.assert_close(cross_entropy(logits, target, reduction=reduction), _ref(logits, target, reduction=reduction))


def test_large_logits_stable():
    """logits 达到 ±1e4 时损失仍是有限值，且与 F.cross_entropy 一致"""
    logits = torch.tensor([[1e4, -1e4, 0.0], [-1e4, 1e4, 5e3], [3.0, 3.0, -1e4]], dtype=torch.float32)
    target = torch.tensor([1, 1, 0])
    loss = cross_entropy(logits, target, reduction="none")
    assert torch.isfinite(loss).all()
    torch.testing.assert_close(loss, F.cross_entropy(logits, target, reduction="none"))
    torch.testing.assert_close(cross_entropy(logits, target), F.cross_entropy(logits, target))


@pytest.mark.parametrize("eps", [0.1, 0.3])
@pytest.mark.parametrize("reduction", ["mean", "none"])
def test_label_smoothing(eps, reduction):
    """label smoothing 的损失与 F.cross_entropy(label_smoothing=eps) 一致"""
    logits, target = _data((3, 5), 11, seed=1)
    out = cross_entropy(logits, target, label_smoothing=eps, reduction=reduction)
    torch.testing.assert_close(out, _ref(logits, target, label_smoothing=eps, reduction=reduction))


@pytest.mark.parametrize("ignore_index", [-100, 3])
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_ignore_index(ignore_index, reduction):
    """ignore_index 位置不计入损失，mean 只对未忽略位置求平均"""
    logits, target = _data((4, 6), 5, seed=2)
    target[0, :3] = ignore_index
    target[2, 4] = ignore_index
    out = cross_entropy(logits, target, ignore_index=ignore_index, reduction=reduction)
    ref = _ref(logits, target, ignore_index=ignore_index, reduction=reduction)
    torch.testing.assert_close(out, ref)
    if reduction == "none":
        assert (out[target == ignore_index] == 0).all()


@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_ignore_index_with_smoothing(reduction):
    """ignore_index 与 label smoothing 同时使用时，损失与 F.cross_entropy 一致"""
    logits, target = _data((5, 4), 9, seed=3)
    target[1, 2] = -100
    target[4, :] = -100
    out = cross_entropy(logits, target, label_smoothing=0.2, reduction=reduction)
    torch.testing.assert_close(out, _ref(logits, target, label_smoothing=0.2, reduction=reduction))
    if reduction == "none":
        assert (out[target == -100] == 0).all()


def test_uses_logsumexp(monkeypatch):
    """源码使用 logsumexp，且不调用 F.cross_entropy、F.nll_loss 和 log_softmax"""
    assert "logsumexp" in inspect.getsource(solution)

    def banned(*a, **k):
        raise AssertionError("不允许调用内置的交叉熵或 log_softmax")

    for name in ["cross_entropy", "nll_loss", "log_softmax"]:
        monkeypatch.setattr(F, name, banned)
    monkeypatch.setattr(torch, "log_softmax", banned)
    monkeypatch.setattr(torch.Tensor, "log_softmax", banned)
    logits, target = _data((6,), 4, seed=4)
    cross_entropy(logits, target, label_smoothing=0.1)
