import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossAttention(nn.Module):
    def __init__(self, d_model, n_heads, d_kv=None, bias=True):
        super().__init__()
        assert d_model % n_heads == 0
        d_kv = d_model if d_kv is None else d_kv
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=bias)  # 作用于 decoder 隐藏状态
        self.k_proj = nn.Linear(d_kv, d_model, bias=bias)  # 作用于 encoder 输出
        self.v_proj = nn.Linear(d_kv, d_model, bias=bias)  # 作用于 encoder 输出
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)

    def _split(self, t):
        B, T, _ = t.shape
        return t.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)  # (B, H, T, head_dim)

    def forward(self, x, memory, memory_key_padding_mask=None):
        B, Tq, _ = x.shape
        q = self._split(self.q_proj(x))
        k = self._split(self.k_proj(memory))
        v = self._split(self.v_proj(memory))
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)  # (B, H, T_q, T_k)
        if memory_key_padding_mask is not None:
            scores = scores.masked_fill(memory_key_padding_mask[:, None, None, :], float("-inf"))
        out = scores.softmax(dim=-1) @ v  # (B, H, T_q, head_dim)
        out = out.transpose(1, 2).reshape(B, Tq, -1)
        return self.out_proj(out)


if __name__ == "__main__":
    torch.manual_seed(0)
    attn = CrossAttention(d_model=32, n_heads=4, d_kv=24)
    x = torch.randn(2, 5, 32)
    memory = torch.randn(2, 7, 24)
    pad = torch.tensor([[False] * 7, [False] * 4 + [True] * 3])
    y = attn(x, memory, pad)
    print("输出形状:", y.shape)
