import torch


def cross_entropy(logits, target, ignore_index=-100, label_smoothing=0.0, reduction="mean"):
    """logits: (..., C)，类别在最后一维；target: (...)，int64 类别下标。

    reduction="none" 返回形状 (...) 的逐样本损失（被忽略的位置为 0）；
    "sum" 返回所有未忽略位置之和；"mean" 返回未忽略位置的平均。
    """
    C = logits.shape[-1]
    valid = target != ignore_index
    safe_target = torch.where(valid, target, torch.zeros_like(target))
    # log p_c = z_c - logsumexp(z)，logsumexp 内部先减去最大值，大 logits 不会溢出
    log_z = torch.logsumexp(logits, dim=-1)
    target_logit = logits.gather(-1, safe_target.unsqueeze(-1)).squeeze(-1)
    nll = log_z - target_logit
    if label_smoothing > 0:
        # 均匀分布部分的交叉熵：-(1/C) * sum_c log p_c
        smooth = log_z - logits.mean(dim=-1)
        loss = (1 - label_smoothing) * nll + label_smoothing * smooth
    else:
        loss = nll
    loss = torch.where(valid, loss, torch.zeros_like(loss))
    if reduction == "none":
        return loss
    if reduction == "sum":
        return loss.sum()
    return loss.sum() / valid.sum()


if __name__ == "__main__":
    import torch.nn.functional as F

    torch.manual_seed(0)
    logits = torch.randn(2, 5, 10) * 4
    target = torch.randint(0, 10, (2, 5))
    target[0, 1] = -100
    ours = cross_entropy(logits, target, label_smoothing=0.1)
    ref = F.cross_entropy(logits.reshape(-1, 10), target.reshape(-1), label_smoothing=0.1)
    print("ours:", ours.item(), "F.cross_entropy:", ref.item())
    big = torch.tensor([[1000.0, -1000.0, 0.0]])
    print("大 logits:", cross_entropy(big, torch.tensor([1])).item())
