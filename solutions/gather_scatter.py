import torch


def token_log_probs(logits, targets, ignore_index=-100):
    """取每个位置目标 token 的 log-prob，用 gather 实现。

    logits: (..., V) 浮点张量；targets: (...) int64，取值在 [0, V) 或等于 ignore_index。
    返回 (...)，第 t 个位置为 log_softmax(logits[t])[targets[t]]；targets 等于 ignore_index 的位置返回 0。
    """
    log_probs = logits.log_softmax(dim=-1)
    valid = targets != ignore_index
    # ignore_index 不是合法下标，先替换成 0 再 gather，最后把这些位置清零
    safe_targets = targets.masked_fill(~valid, 0)
    picked = log_probs.gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)
    return picked.masked_fill(~valid, 0.0)


def one_hot(indices, num_classes):
    """one-hot 编码，用 scatter 实现。

    indices: (...) int64，取值在 [0, num_classes)。
    返回 (..., num_classes) int64，indices 指向的位置为 1，其余为 0。
    """
    out = torch.zeros(*indices.shape, num_classes, dtype=torch.long, device=indices.device)
    return out.scatter_(-1, indices.unsqueeze(-1), 1)


if __name__ == "__main__":
    torch.manual_seed(0)
    logits = torch.randn(2, 5, 11)
    targets = torch.randint(0, 11, (2, 5))
    targets[0, -2:] = -100
    lp = token_log_probs(logits, targets)
    ref = -torch.nn.functional.cross_entropy(logits.transpose(1, 2), targets, reduction="none")
    print("token_log_probs 最大误差:", (lp - ref).abs().max().item())
    print(one_hot(torch.tensor([0, 2, 1]), 4))
