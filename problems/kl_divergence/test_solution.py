import pytest
import torch
import torch.nn.functional as F

from solution import forward_kl, kl_divergence, kl_estimators, reverse_kl


def _logits(shape, seed=0, scale=2.0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g, dtype=torch.float64) * scale


@pytest.mark.parametrize("shape", [(5, 7), (2, 3, 6)])
def test_kl_divergence_matches_f_kl_div(shape):
    """kl_divergence(log_p, log_q) 与 F.kl_div(log_q, log_p, log_target=True) 沿最后一维求和的结果一致"""
    log_p = torch.log_softmax(_logits(shape, 0), -1)
    log_q = torch.log_softmax(_logits(shape, 1), -1)
    ref = F.kl_div(log_q, log_p, reduction="none", log_target=True).sum(-1)
    torch.testing.assert_close(kl_divergence(log_p, log_q), ref)


def test_forward_kl_matches_f_kl_div():
    """前向 KL（forward KL）即 KL(target || model)，输出与 F.kl_div(batchmean) 一致"""
    m, t = _logits((6, 9), 2), _logits((6, 9), 3)
    ref = F.kl_div(F.log_softmax(m, -1), F.log_softmax(t, -1), reduction="batchmean", log_target=True)
    torch.testing.assert_close(forward_kl(m, t), ref)


def test_reverse_kl_matches_f_kl_div():
    """逆向 KL（reverse KL）即 KL(model || target)，输出与交换参数后的 F.kl_div 一致；三维输入对所有行取平均"""
    m, t = _logits((2, 3, 9), 4), _logits((2, 3, 9), 5)
    ref = F.kl_div(F.log_softmax(t, -1), F.log_softmax(m, -1), reduction="sum", log_target=True) / 6
    torch.testing.assert_close(reverse_kl(m, t), ref)


def test_asymmetry_and_nonnegativity():
    """两个方向的 KL 都非负，分布相同时为 0，分布不同时两者不相等"""
    m, t = _logits((4, 8), 6), _logits((4, 8), 7)
    f, r = forward_kl(m, t), reverse_kl(m, t)
    assert f > 0 and r > 0
    assert not torch.allclose(f, r)
    torch.testing.assert_close(forward_kl(m, m).item(), 0.0, atol=1e-12, rtol=0)
    torch.testing.assert_close(reverse_kl(m, m).item(), 0.0, atol=1e-12, rtol=0)


def test_mean_covering_vs_mode_seeking():
    """目标分布有两个峰：前向 KL 下覆盖两个峰的宽分布损失更小，逆向 KL 下集中在一个峰上的分布损失更小"""
    target = torch.tensor([[0.49, 0.02, 0.49]], dtype=torch.float64).log()
    cover = torch.tensor([[0.33, 0.34, 0.33]], dtype=torch.float64).log()
    mode = torch.tensor([[0.98, 0.01, 0.01]], dtype=torch.float64).log()
    assert forward_kl(cover, target) < forward_kl(mode, target)
    assert reverse_kl(mode, target) < reverse_kl(cover, target)


def test_zero_probability_target():
    """目标分布含概率为 0 的类别：前向 KL 有限，与 F.kl_div 的概率形式一致；逆向 KL 为 inf"""
    t = torch.tensor([[2.0, float("-inf"), 0.5, float("-inf")], [0.0, 1.0, float("-inf"), 3.0]], dtype=torch.float64)
    m = _logits((2, 4), 8)
    out = forward_kl(m, t)
    assert torch.isfinite(out)
    ref = F.kl_div(F.log_softmax(m, -1), torch.softmax(t, -1), reduction="batchmean")
    torch.testing.assert_close(out, ref)
    assert torch.isinf(reverse_kl(m, t))


def test_estimators_exact_expectation():
    """在 q 下精确求期望：k1 和 k3 的期望都等于 KL(q || p)；k2 有偏，p 接近 q 时相对偏差小，p 远离 q 时相对偏差变大"""
    logq = torch.log_softmax(_logits((12,), 9), -1)
    q = logq.exp()
    rel_bias = []
    for scale in [0.05, 1.0]:
        logp = torch.log_softmax(logq + scale * _logits((12,), 10, scale=1.0), -1)
        kl = kl_divergence(logq, logp)
        k1, k2, k3 = kl_estimators(logp, logq)
        torch.testing.assert_close((q * k1).sum(), kl)
        torch.testing.assert_close((q * k3).sum(), kl)
        rel_bias.append((abs((q * k2).sum() - kl) / kl).item())
    assert rel_bias[0] < 0.03 and rel_bias[1] > 0.1


def test_estimators_sign_and_sampling():
    """k2、k3 逐样本非负，k1 可以为负；从 q 采样时 k1、k3 的均值接近真实 KL，且 k3 的方差小于 k1"""
    torch.manual_seed(0)
    logq = torch.log_softmax(_logits((10,), 11, scale=1.0), -1)
    logp = torch.log_softmax(logq + 0.3 * _logits((10,), 12, scale=1.0), -1)
    kl = kl_divergence(logq, logp).item()
    x = torch.multinomial(logq.exp(), 200_000, replacement=True)
    k1, k2, k3 = kl_estimators(logp[x], logq[x])
    assert k1.shape == k2.shape == k3.shape == x.shape
    assert (k2 >= 0).all() and (k3 >= -1e-15).all()
    assert (k1 < 0).any()
    assert abs(k1.mean().item() - kl) < 0.05 * kl + 1e-3
    assert abs(k3.mean().item() - kl) < 0.05 * kl + 1e-3
    assert k3.var() < k1.var()
