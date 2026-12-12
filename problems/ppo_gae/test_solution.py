import torch

from solution import compute_gae, ppo_loss


def test_gae_lambda_zero_and_one():
    """λ=0 退化为单步 TD 误差，λ=1 且末端终止退化为折扣 Monte Carlo 回报"""
    rewards = torch.tensor([[1.0, 2.0], [3.0, 0.5], [2.0, 1.0]])
    values = torch.tensor([[0.5, 1.0], [1.5, 0.2], [0.8, 0.4]])
    next_values = torch.tensor([[1.5, 0.2], [0.8, 0.4], [10.0, 20.0]])
    dones = torch.tensor([[0.0, 0.0], [0.0, 0.0], [1.0, 1.0]])
    gamma = 0.9

    # lam = 0 -> delta_t
    adv0, ret0 = compute_gae(rewards, values, next_values, dones, gamma=gamma, lam=0.0)
    expected_delta = rewards + gamma * (1.0 - dones) * next_values - values
    torch.testing.assert_close(adv0, expected_delta, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(ret0, expected_delta + values, atol=1e-6, rtol=1e-6)

    # lam = 1 -> discounted MC return (since last step done=1, next_values[2] is ignored)
    adv1, ret1 = compute_gae(rewards, values, next_values, dones, gamma=gamma, lam=1.0)
    r2 = rewards[2]
    r1 = rewards[1] + gamma * r2
    r0 = rewards[0] + gamma * r1
    expected_ret = torch.stack([r0, r1, r2], dim=0)
    torch.testing.assert_close(ret1, expected_ret, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(adv1, expected_ret - values, atol=1e-6, rtol=1e-6)


def test_gae_episode_boundary_and_bool_dones():
    """done=1 严格阻断跨 episode 泄漏，bool 与 float dones 结果一致"""
    rewards = torch.tensor([[1.0], [2.0], [100.0], [200.0]])
    values = torch.tensor([[0.5], [0.5], [0.5], [0.5]])
    next_values = torch.tensor([[0.5], [999.0], [0.5], [10.0]])
    dones_f = torch.tensor([[0.0], [1.0], [0.0], [0.0]])
    dones_b = dones_f.bool()

    r_copy = rewards.clone()
    adv_f, ret_f = compute_gae(rewards, values, next_values, dones_f, gamma=0.99, lam=0.95)
    adv_b, ret_b = compute_gae(rewards, values, next_values, dones_b, gamma=0.99, lam=0.95)
    torch.testing.assert_close(rewards, r_copy)
    torch.testing.assert_close(adv_f, adv_b, atol=1e-7, rtol=1e-7)
    torch.testing.assert_close(ret_f, ret_b, atol=1e-7, rtol=1e-7)

    # 第 1 步 done=1：delta_1 = 2 - 0.5 = 1.5，不受后两步 100/200 或 next_values[1]=999 影响
    torch.testing.assert_close(adv_f[1, 0], torch.tensor(1.5), atol=1e-6, rtol=1e-6)
    # 第 0 步只看到第 0 步 delta_0 = 1 + 0.99*0.5 - 0.5 = 0.995 加上 gamma*lam*1.5
    expected_a0 = (1.0 + 0.99 * 0.5 - 0.5) + 0.99 * 0.95 * 1.5
    torch.testing.assert_close(adv_f[0, 0], torch.tensor(expected_a0), atol=1e-6, rtol=1e-6)
    # 第 3 步 done=0，正确使用 next_values[3]=10.0 做 bootstrap
    expected_a3 = 200.0 + 0.99 * 10.0 - 0.5
    torch.testing.assert_close(adv_f[3, 0], torch.tensor(expected_a3), atol=1e-5, rtol=1e-5)


def test_ppo_clipping_gradients():
    """正优势 ratio>1+eps 和负优势 ratio<1-eps 被裁剪，对应样本梯度为 0"""
    old_lp = torch.zeros(4)
    # ratios: [1.5 (>1.2), 1.05 (in), 0.5 (<0.8), 0.95 (in)]
    ratios_target = torch.tensor([1.5, 1.05, 0.5, 0.95])
    new_lp = torch.log(ratios_target).clone().detach().requires_grad_(True)
    adv = torch.tensor([2.0, 2.0, -2.0, -2.0])
    values = torch.zeros(4)
    returns = torch.zeros(4)

    loss, info = ppo_loss(
        new_lp, old_lp, adv, values, returns,
        clip_eps=0.2, vf_coef=0.0, ent_coef=0.0, normalize_adv=False,
    )
    loss.backward()
    g = new_lp.grad
    assert g is not None
    # index 0 (adv>0, r=1.5>1.2) 和 index 2 (adv<0, r=0.5<0.8) 梯度必须为 0
    torch.testing.assert_close(g[0], torch.tensor(0.0), atol=1e-7, rtol=1e-7)
    torch.testing.assert_close(g[2], torch.tensor(0.0), atol=1e-7, rtol=1e-7)
    # index 1 (adv>0, 未裁剪): d(-r*adv/N)/d(logp) = -r*adv/N < 0
    torch.testing.assert_close(g[1], torch.tensor(-1.05 * 2.0 / 4.0), atol=1e-6, rtol=1e-6)
    # index 3 (adv<0, 未裁剪): d(-r*adv/N)/d(logp) = -r*adv/N > 0
    torch.testing.assert_close(g[3], torch.tensor(-0.95 * (-2.0) / 4.0), atol=1e-6, rtol=1e-6)
    assert abs(info["clip_frac"] - 0.5) < 1e-6


def test_ppo_loss_values_and_info_dict():
    """总损失、各项分解、近似 KL 与 info 字典类型全部精确一致"""
    torch.manual_seed(9)
    N = 16
    old_lp = torch.randn(N)
    new_lp = (old_lp + 0.15 * torch.randn(N)).detach().requires_grad_(True)
    adv = torch.randn(N) * 3.0 + 1.0
    values = torch.randn(N, requires_grad=True)
    returns = torch.randn(N)
    entropy = torch.rand(N, requires_grad=True)

    loss, info = ppo_loss(
        new_lp, old_lp, adv, values, returns,
        clip_eps=0.2, vf_coef=0.5, ent_coef=0.02, entropy=entropy, normalize_adv=True,
    )
    assert loss.ndim == 0

    adv_n = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    log_r = new_lp - old_lp
    ratio = torch.exp(log_r)
    p_loss = -torch.minimum(ratio * adv_n, torch.clamp(ratio, 0.8, 1.2) * adv_n).mean()
    v_loss = 0.5 * ((values - returns) ** 2).mean()
    total_ref = p_loss + 0.5 * v_loss - 0.02 * entropy.mean()
    kl_ref = ((ratio - 1.0) - log_r).mean().item()
    cf_ref = ((ratio - 1.0).abs() > 0.2).float().mean().item()

    torch.testing.assert_close(loss, total_ref, atol=1e-6, rtol=1e-6)
    for key in ("policy_loss", "value_loss", "clip_frac", "approx_kl"):
        assert key in info and isinstance(info[key], float)
    assert abs(info["policy_loss"] - p_loss.item()) < 1e-6
    assert abs(info["value_loss"] - v_loss.item()) < 1e-6
    assert abs(info["clip_frac"] - cf_ref) < 1e-6
    assert abs(info["approx_kl"] - kl_ref) < 1e-6

    loss.backward()
    assert new_lp.grad is not None and values.grad is not None and entropy.grad is not None
