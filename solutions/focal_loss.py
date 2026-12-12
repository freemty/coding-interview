import torch
import torch.nn.functional as F


def _reduce(loss, reduction):
    if reduction == "none":
        return loss
    if reduction == "sum":
        return loss.sum()
    return loss.mean()


def sigmoid_focal_loss(logits, targets, alpha=0.25, gamma=2.0, reduction="mean"):
    """二分类（多标签）focal loss，RetinaNet 的版本。

    logits、targets: 同形状 (...)，targets 取 0 或 1；alpha < 0 表示不加类别权重。
    """
    p = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = p * targets + (1 - p) * (1 - targets)
    loss = ce * (1 - p_t) ** gamma
    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss
    return _reduce(loss, reduction)


def softmax_focal_loss(logits, target, gamma=2.0, alpha=None, reduction="mean"):
    """多分类 focal loss。

    logits: (N, C)；target: (N,) int64；alpha: None 或形状 (C,) 的逐类别权重。
    reduction="mean" 时除以样本数 N。
    """
    log_p = torch.log_softmax(logits, dim=-1)
    log_pt = log_p.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    pt = log_pt.exp()
    loss = -((1 - pt) ** gamma) * log_pt
    if alpha is not None:
        loss = alpha[target] * loss
    return _reduce(loss, reduction)


if __name__ == "__main__":
    logits = torch.tensor([[4.0, 0.0, 0.0], [0.5, 0.0, 0.0], [-2.0, 0.0, 0.0]])
    target = torch.tensor([0, 0, 0])
    ce = F.cross_entropy(logits, target, reduction="none")
    fl = softmax_focal_loss(logits, target, gamma=2.0, reduction="none")
    print("p_t        :", torch.softmax(logits, -1)[:, 0])
    print("交叉熵      :", ce)
    print("focal loss :", fl)
    print("两者之比    :", fl / ce)
