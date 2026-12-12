import torch


def compute_gae(
    rewards, values, next_values, dones, gamma=0.99, lam=0.95
) -> tuple[torch.Tensor, torch.Tensor]:
    """广义优势估计（GAE），按时间倒序递推并在 done=1 处阻断。"""
    T, B = rewards.shape
    not_done = 1.0 - dones.to(dtype=rewards.dtype)
    advantages = torch.zeros_like(rewards)
    gae = torch.zeros(B, dtype=rewards.dtype, device=rewards.device)
    for t in range(T - 1, -1, -1):
        delta = rewards[t] + gamma * not_done[t] * next_values[t] - values[t]
        gae = delta + gamma * lam * not_done[t] * gae
        advantages[t] = gae
    returns = advantages + values
    return advantages, returns


def ppo_loss(
    new_logprobs,
    old_logprobs,
    advantages,
    values,
    returns,
    clip_eps=0.2,
    vf_coef=0.5,
    ent_coef=0.01,
    entropy=None,
    normalize_adv=True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """PPO Clipped Surrogate 目标、价值损失与熵正则。"""
    if normalize_adv:
        adv = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    else:
        adv = advantages

    log_ratio = new_logprobs - old_logprobs
    ratio = torch.exp(log_ratio)
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    policy_loss = -torch.minimum(surr1, surr2).mean()
    value_loss = 0.5 * ((values - returns) ** 2).mean()
    entropy_bonus = entropy.mean() if entropy is not None else torch.zeros((), dtype=values.dtype, device=values.device)

    total_loss = policy_loss + vf_coef * value_loss - ent_coef * entropy_bonus

    with torch.no_grad():
        clip_frac = ((ratio - 1.0).abs() > clip_eps).float().mean().item()
        approx_kl = ((ratio - 1.0) - log_ratio).mean().item()

    info = {
        "policy_loss": float(policy_loss.detach().item()),
        "value_loss": float(value_loss.detach().item()),
        "clip_frac": float(clip_frac),
        "approx_kl": float(approx_kl),
    }
    return total_loss, info


if __name__ == "__main__":
    r = torch.ones(5, 2)
    v = torch.zeros(5, 2)
    nv = torch.zeros(5, 2)
    d = torch.zeros(5, 2)
    adv, ret = compute_gae(r, v, nv, d)
    print(adv.shape, ret.shape)
