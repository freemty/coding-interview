import torch


def _reduce(loss, reduction):
    if reduction == "none":
        return loss
    if reduction == "sum":
        return loss.sum()
    return loss.mean()


def triplet_margin_loss(anchor, positive, negative, margin=1.0, eps=1e-6, reduction="mean"):
    """anchor、positive、negative: (N, D)。reduction="none" 时返回逐样本损失 (N,)。"""
    d_p = (anchor - positive + eps).norm(dim=-1)
    d_n = (anchor - negative + eps).norm(dim=-1)
    return _reduce((d_p - d_n + margin).clamp_min(0), reduction)


def margin_ranking_loss(x1, x2, y, margin=0.0, reduction="mean"):
    """x1、x2、y: 同形状，y 取 +1 或 -1。"""
    return _reduce((-y * (x1 - x2) + margin).clamp_min(0), reduction)


def huber_loss(input, target, delta=1.0, reduction="mean"):
    """input、target: 同形状。"""
    r = input - target
    ar = r.abs()
    loss = torch.where(ar <= delta, 0.5 * r * r, delta * (ar - 0.5 * delta))
    return _reduce(loss, reduction)


if __name__ == "__main__":
    import torch.nn.functional as F

    x = torch.linspace(-3, 3, 7)
    print("Huber loss:", huber_loss(x, torch.zeros(7), delta=1.0, reduction="none"))
    print("F.huber_loss:", F.huber_loss(x, torch.zeros(7), delta=1.0, reduction="none"))

    a = torch.tensor([[0.0, 0.0]])
    p = torch.tensor([[1.0, 0.0]])
    for n in [torch.tensor([[1.5, 0.0]]), torch.tensor([[3.0, 0.0]])]:
        print("d(a,n) =", n.norm().item(), "triplet loss (margin=1):", triplet_margin_loss(a, p, n).item(),
              "F:", F.triplet_margin_loss(a, p, n).item())
