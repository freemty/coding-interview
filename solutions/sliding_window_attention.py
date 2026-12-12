import math

import torch
import torch.nn.functional as F


def sliding_window_mask(seq_len, window, device=None):
    ones = torch.ones(seq_len, seq_len, dtype=torch.bool, device=device)
    causal = torch.tril(ones)  # j <= i
    in_window = torch.triu(ones, diagonal=-(window - 1))  # j >= i - window + 1
    return causal & in_window


def sliding_window_attention(q, k, v, window):
    T, d = q.shape[-2], q.shape[-1]
    mask = sliding_window_mask(T, window, device=q.device)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d)
    scores = scores.masked_fill(~mask, float("-inf"))
    return scores.softmax(dim=-1) @ v


if __name__ == "__main__":
    torch.manual_seed(0)
    print(sliding_window_mask(6, 3).int())
    q, k, v = (torch.randn(1, 2, 8, 4) for _ in range(3))
    print("输出形状:", sliding_window_attention(q, k, v, window=3).shape)
