import math

import torch


def causal_mask(L, S, device=None):
    """返回形状 (L, S) 的 bool 张量，True 表示允许注意（下三角，含对角线）。"""
    return torch.ones(L, S, dtype=torch.bool, device=device).tril()


def padding_mask(lengths, max_len):
    """lengths: (B,) 每个序列的有效长度。
    返回形状 (B, 1, 1, max_len) 的 bool 张量，True 表示该 key 是有效 token。"""
    valid = torch.arange(max_len, device=lengths.device) < lengths[:, None]
    return valid[:, None, None, :]


def scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal=False, scale=None):
    """q: (..., L, d)；k: (..., S, d)；v: (..., S, d_v)。
    attn_mask: None、bool 张量（True 表示允许注意）或浮点张量（加到分数上），可广播到 (..., L, S)。
    is_causal: True 时叠加 causal mask。
    scale: None 时取 1 / sqrt(d)。
    返回 (out, weights)：out 形状 (..., L, d_v)，weights 形状 (..., L, S)。"""
    if scale is None:
        scale = 1.0 / math.sqrt(q.size(-1))
    scores = (q @ k.transpose(-2, -1)) * scale
    L, S = scores.shape[-2:]
    if is_causal:
        scores = scores.masked_fill(~causal_mask(L, S, scores.device), float("-inf"))
    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            scores = scores.masked_fill(~attn_mask, float("-inf"))
        else:
            scores = scores + attn_mask
    weights = scores.softmax(dim=-1)
    return weights @ v, weights


if __name__ == "__main__":
    import torch.nn.functional as F

    torch.manual_seed(0)
    q, k, v = torch.randn(2, 4, 6, 8), torch.randn(2, 4, 6, 8), torch.randn(2, 4, 6, 8)
    mask = causal_mask(6, 6) & padding_mask(torch.tensor([6, 4]), 6)
    out, w = scaled_dot_product_attention(q, k, v, attn_mask=mask)
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    print("最大误差:", (out - ref).abs().max().item())
    print("第二个样本第 0 个 head 的注意力权重:\n", w[1, 0])
