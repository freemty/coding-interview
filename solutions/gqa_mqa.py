import math

import torch
import torch.nn as nn


def repeat_kv(x, n_rep):
    """x: (B, H_kv, T, Dh) -> (B, H_kv * n_rep, T, Dh)。
    输出的第 h 个 head 等于输入的第 h // n_rep 个 head。"""
    if n_rep == 1:
        return x
    B, H_kv, T, Dh = x.shape
    return x[:, :, None, :, :].expand(B, H_kv, n_rep, T, Dh).reshape(B, H_kv * n_rep, T, Dh)


class GroupedQueryAttention(nn.Module):
    def __init__(self, d_model, n_heads, n_kv_heads):
        super().__init__()
        assert d_model % n_heads == 0, "d_model 必须能被 n_heads 整除"
        assert n_heads % n_kv_heads == 0, "n_heads 必须能被 n_kv_heads 整除"
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=False)

    def forward(self, x, is_causal=True):
        """x: (B, T, d_model) -> (B, T, d_model)。"""
        B, T, _ = x.shape
        Dh = self.head_dim
        q = self.q_proj(x).view(B, T, self.n_heads, Dh).transpose(1, 2)  # (B, H, T, Dh)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, Dh).transpose(1, 2)  # (B, H_kv, T, Dh)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, Dh).transpose(1, 2)
        n_rep = self.n_heads // self.n_kv_heads
        k = repeat_kv(k, n_rep)  # (B, H, T, Dh)
        v = repeat_kv(v, n_rep)
        scores = q @ k.transpose(-2, -1) / math.sqrt(Dh)
        if is_causal:
            future = torch.ones(T, T, dtype=torch.bool, device=x.device).triu(1)
            scores = scores.masked_fill(future, float("-inf"))
        out = scores.softmax(dim=-1) @ v  # (B, H, T, Dh)
        return self.o_proj(out.transpose(1, 2).reshape(B, T, self.n_heads * Dh))


if __name__ == "__main__":
    torch.manual_seed(0)
    for n_kv in [8, 2, 1]:
        attn = GroupedQueryAttention(64, 8, n_kv)
        y = attn(torch.randn(2, 5, 64))
        n_params = sum(p.numel() for p in attn.parameters())
        print(f"n_kv_heads={n_kv}: 输出形状 {tuple(y.shape)}，参数量 {n_params}")
