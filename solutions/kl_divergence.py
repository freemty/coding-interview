import torch


def kl_divergence(log_p, log_q):
    """KL(P || Q) = sum_x p(x) (log p(x) - log q(x))，沿最后一维求和。

    log_p、log_q: (..., C)，都是归一化后的对数概率；log_p 可以含 -inf（概率为 0 的类别）。
    返回形状 (...)。
    """
    p = log_p.exp()
    # 约定 0 * log 0 = 0；先把概率为 0 的位置换成有限值，避免 0 * (-inf) 产生 nan
    safe_log_p = torch.where(p > 0, log_p, torch.zeros_like(log_p))
    terms = torch.where(p > 0, p * (safe_log_p - log_q), torch.zeros_like(p))
    return terms.sum(dim=-1)


def forward_kl(model_logits, target_logits):
    """前向 KL（forward KL）：KL(target || model)。logits: (..., C)，返回对所有行取平均的标量。"""
    log_model = torch.log_softmax(model_logits, dim=-1)
    log_target = torch.log_softmax(target_logits, dim=-1)
    return kl_divergence(log_target, log_model).mean()


def reverse_kl(model_logits, target_logits):
    """逆向 KL（reverse KL）：KL(model || target)。logits: (..., C)，返回对所有行取平均的标量。"""
    log_model = torch.log_softmax(model_logits, dim=-1)
    log_target = torch.log_softmax(target_logits, dim=-1)
    return kl_divergence(log_model, log_target).mean()


def kl_estimators(logp, logq):
    """用从 q 采样得到的样本估计 KL(q || p)。

    logp、logq: 同形状 (...)，分别是每个样本 x ~ q 在 p 和 q 下的对数概率。
    返回 (k1, k2, k3)，每个都与输入同形状，是逐样本的估计值。
    """
    log_ratio = logp - logq  # log r，r = p(x) / q(x)
    k1 = -log_ratio
    k2 = 0.5 * log_ratio**2
    k3 = torch.expm1(log_ratio) - log_ratio
    return k1, k2, k3


if __name__ == "__main__":
    import torch.nn.functional as F

    torch.manual_seed(0)
    model = torch.randn(4, 10)
    target = torch.randn(4, 10)
    ref = F.kl_div(F.log_softmax(model, -1), F.log_softmax(target, -1), log_target=True, reduction="batchmean")
    print("前向 KL:", forward_kl(model, target).item(), "F.kl_div:", ref.item())
    print("逆向 KL:", reverse_kl(model, target).item())

    logq = torch.log_softmax(torch.randn(10), -1)
    logp = torch.log_softmax(logq + 0.3 * torch.randn(10), -1)
    x = torch.multinomial(logq.exp(), 100000, replacement=True)
    k1, k2, k3 = kl_estimators(logp[x], logq[x])
    print("真实 KL(q||p):", kl_divergence(logq, logp).item())
    for name, k in [("k1", k1), ("k2", k2), ("k3", k3)]:
        print(f"{name}: 均值 {k.mean().item():.5f}，标准差 {k.std().item():.5f}")
