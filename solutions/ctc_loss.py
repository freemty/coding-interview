import torch

NEG = -1e30  # 表示 log 0；用有限值代替 -inf，递推中 logsumexp 的输入始终有限


def ctc_loss(log_probs, targets, input_lengths, target_lengths, blank=0, reduction="mean"):
    """log_probs: (T, N, C)，log_softmax 之后的结果；targets: (N, S) 补齐后的标签；
    input_lengths、target_lengths: (N,)。返回逐样本负对数似然或其汇总。"""
    T, N, C = log_probs.shape
    S = targets.shape[1]
    L = 2 * S + 1
    dtype = log_probs.dtype
    # 插入 blank：blank, y1, blank, y2, ..., yS, blank
    ext = torch.full((N, L), blank, dtype=torch.long)
    ext[:, 1::2] = targets
    # 位置 s 能否从 s-2 跳转过来：ext[s] 不是 blank，且 ext[s] != ext[s-2]
    skip = torch.zeros(N, L, dtype=torch.bool)
    skip[:, 2:] = (ext[:, 2:] != blank) & (ext[:, 2:] != ext[:, :-2])
    ext_len = 2 * target_lengths + 1
    valid_state = torch.arange(L)[None, :] < ext_len[:, None]

    neg = torch.full((N, 1), NEG, dtype=dtype)
    emit0 = log_probs[0].gather(1, ext)
    init = torch.full((N, L), NEG, dtype=dtype)
    init[:, 0] = 0
    init[:, 1] = torch.where(target_lengths > 0, 0.0, NEG).to(dtype)
    alpha = init + emit0
    for t in range(1, T):
        prev1 = torch.cat([neg, alpha[:, :-1]], dim=1)
        prev2 = torch.cat([neg, neg, alpha[:, :-2]], dim=1)
        prev2 = torch.where(skip, prev2, torch.full_like(prev2, NEG))
        new = torch.logsumexp(torch.stack([alpha, prev1, prev2]), dim=0) + log_probs[t].gather(1, ext)
        new = torch.where(valid_state, new, torch.full_like(new, NEG))
        alpha = torch.where((t < input_lengths)[:, None], new, alpha)

    last = alpha.gather(1, (ext_len - 1)[:, None]).squeeze(1)
    second = alpha.gather(1, (ext_len - 2).clamp(min=0)[:, None]).squeeze(1)
    second = torch.where(target_lengths > 0, second, torch.full_like(second, NEG))
    log_lik = torch.logaddexp(last, second)
    nll = -log_lik
    nll = torch.where(nll > 1e29, torch.full_like(nll, float("inf")), nll)
    if reduction == "none":
        return nll
    if reduction == "sum":
        return nll.sum()
    return (nll / target_lengths.clamp(min=1).to(dtype)).mean()


if __name__ == "__main__":
    import torch.nn.functional as F

    torch.manual_seed(0)
    T, N, C, S = 12, 3, 5, 4
    log_probs = torch.randn(T, N, C, dtype=torch.float64).log_softmax(-1)
    targets = torch.randint(1, C, (N, S))
    input_lengths = torch.tensor([12, 10, 7])
    target_lengths = torch.tensor([4, 2, 3])
    print("ours:", ctc_loss(log_probs, targets, input_lengths, target_lengths, reduction="none"))
    print("ref :", F.ctc_loss(log_probs, targets, input_lengths, target_lengths, reduction="none"))
