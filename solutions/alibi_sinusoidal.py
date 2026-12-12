import math

import torch


def sinusoidal_position_encoding(max_len, d_model, base=10000.0):
    """返回形状 (max_len, d_model) 的正弦位置编码，d_model 为偶数。
    pe[pos, 2i] = sin(pos * base^(-2i / d_model))，pe[pos, 2i+1] = cos(pos * base^(-2i / d_model))。"""
    pos = torch.arange(max_len, dtype=torch.float32)[:, None]  # (max_len, 1)
    freq = base ** (-torch.arange(0, d_model, 2, dtype=torch.float32) / d_model)  # (d_model // 2,)
    angle = pos * freq  # (max_len, d_model // 2)
    pe = torch.zeros(max_len, d_model)
    pe[:, 0::2] = angle.sin()
    pe[:, 1::2] = angle.cos()
    return pe


def alibi_slopes(n_heads):
    """返回形状 (n_heads,) 的 ALiBi 斜率。"""

    def power_of_2(n):
        start = 2 ** (-8 / n)
        return [start ** (h + 1) for h in range(n)]

    if math.log2(n_heads).is_integer():
        slopes = power_of_2(n_heads)
    else:
        closest = 2 ** math.floor(math.log2(n_heads))
        slopes = power_of_2(closest) + power_of_2(2 * closest)[0::2][: n_heads - closest]
    return torch.tensor(slopes, dtype=torch.float32)


def alibi_bias(slopes, seq_len):
    """slopes: (H,)。返回形状 (H, seq_len, seq_len) 的浮点偏置：
    j <= i 时 bias[h, i, j] = -slopes[h] * (i - j)；j > i 时为 -inf（causal mask）。"""
    pos = torch.arange(seq_len)
    dist = (pos[:, None] - pos[None, :]).to(slopes.dtype)  # (L, L)，第 i 行第 j 列为 i - j
    bias = -slopes[:, None, None] * dist
    future = pos[None, :] > pos[:, None]
    return bias.masked_fill(future, float("-inf"))


def alibi_attention(q, k, v, slopes):
    """q、k、v: (B, H, L, Dh)；slopes: (H,)。返回 (B, H, L, Dh)，带 ALiBi 偏置的 causal 注意力。"""
    L = q.shape[-2]
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    scores = scores + alibi_bias(slopes, L).to(scores.dtype)
    return scores.softmax(dim=-1) @ v


if __name__ == "__main__":
    pe = sinusoidal_position_encoding(50, 16)
    print("位置编码形状:", tuple(pe.shape))
    print("位置 0:", pe[0])
    print("8 个 head 的斜率:", alibi_slopes(8))
    print("第 0 个 head 的偏置:\n", alibi_bias(alibi_slopes(8), 5)[0])
