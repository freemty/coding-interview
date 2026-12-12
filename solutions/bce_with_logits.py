import torch


def binary_cross_entropy_with_logits(logits, target, pos_weight=None, reduction="mean"):
    """logits、target: 同形状 (...)；pos_weight: None 或可广播到 logits 的张量（通常形状为 (C,)）。"""
    # softplus(-x) = log(1 + e^{-x}) = max(-x, 0) + log1p(e^{-|x|})，指数部分不超过 0
    softplus_neg = torch.clamp(-logits, min=0) + torch.log1p(torch.exp(-logits.abs()))
    coef = 1.0 if pos_weight is None else 1 + (pos_weight - 1) * target
    loss = (1 - target) * logits + coef * softplus_neg
    if reduction == "none":
        return loss
    if reduction == "sum":
        return loss.sum()
    return loss.mean()


if __name__ == "__main__":
    import torch.nn.functional as F

    x = torch.tensor([-1000.0, -3.0, 0.5, 2.0, 1000.0])
    y = torch.tensor([1.0, 0.0, 1.0, 0.5, 0.0])
    print("ours:", binary_cross_entropy_with_logits(x, y, reduction="none"))
    print("ref :", F.binary_cross_entropy_with_logits(x, y, reduction="none"))
