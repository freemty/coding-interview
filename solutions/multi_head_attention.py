import math

import torch
import torch.nn as nn


def split_heads(x, num_heads):
    """x: (B, T, E) -> (B, num_heads, T, E // num_heads)。"""
    return x.unflatten(-1, (num_heads, -1)).transpose(1, 2)


def merge_heads(x):
    """x: (B, H, T, Dh) -> (B, T, H * Dh)。"""
    return x.transpose(1, 2).flatten(-2)


class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, bias=True):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim 必须能被 num_heads 整除"
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)

    def forward(self, query, key, value, key_padding_mask=None, is_causal=False):
        """query: (B, L, E)；key、value: (B, S, E)。
        key_padding_mask: (B, S) bool，True 表示该 key 是 padding，需要忽略。
        is_causal: True 时第 i 个查询只能注意第 0 到第 i 个键。
        返回 (B, L, E)。"""
        q = split_heads(self.q_proj(query), self.num_heads)  # (B, H, L, Dh)
        k = split_heads(self.k_proj(key), self.num_heads)  # (B, H, S, Dh)
        v = split_heads(self.v_proj(value), self.num_heads)  # (B, H, S, Dh)

        # b=batch，h=头，l=query 长度，s=key 长度，d=每头维度；等价于 q @ k.transpose(-2, -1)
        scores = torch.einsum("bhld,bhsd->bhls", q, k) / math.sqrt(self.head_dim)
        L, S = scores.shape[-2:]
        if is_causal:
            future = torch.ones(L, S, dtype=torch.bool, device=scores.device).triu(1)
            scores = scores.masked_fill(future, float("-inf"))
        if key_padding_mask is not None:
            scores = scores.masked_fill(key_padding_mask[:, None, None, :], float("-inf"))

        attn = scores.softmax(dim=-1)  # (B, H, L, S)
        out = torch.einsum("bhls,bhsd->bhld", attn, v)  # 等价于 attn @ v
        return self.out_proj(merge_heads(out))


if __name__ == "__main__":
    torch.manual_seed(0)
    mha = MultiHeadAttention(32, 4)
    x = torch.randn(2, 5, 32)
    ref = nn.MultiheadAttention(32, 4, batch_first=True)
    with torch.no_grad():
        ref.in_proj_weight.copy_(torch.cat([mha.q_proj.weight, mha.k_proj.weight, mha.v_proj.weight]))
        ref.in_proj_bias.copy_(torch.cat([mha.q_proj.bias, mha.k_proj.bias, mha.v_proj.bias]))
        ref.out_proj.weight.copy_(mha.out_proj.weight)
        ref.out_proj.bias.copy_(mha.out_proj.bias)
    y = mha(x, x, x)
    print("输出形状:", tuple(y.shape))
    print("与 nn.MultiheadAttention 的最大误差:", (y - ref(x, x, x, need_weights=False)[0]).abs().max().item())
