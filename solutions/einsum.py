import math

import torch


def attention(q, k, v, mask=None):
    """缩放点积注意力，两次矩阵乘法都用 torch.einsum。

    q: (B, H, Lq, D)；k: (B, H, Lk, D)；v: (B, H, Lk, Dv)。
    mask: 可选的布尔张量，能广播到 (B, H, Lq, Lk)，True 表示该位置参与注意力。
    返回 (B, H, Lq, Dv)。
    """
    scores = torch.einsum("bhqd,bhkd->bhqk", q, k) / math.sqrt(q.shape[-1])
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    weights = scores.softmax(dim=-1)
    return torch.einsum("bhqk,bhkd->bhqd", weights, v)


def batched_matmul(a, b):
    """批量矩阵乘法。a: (..., N, K)；b: (..., K, M)，两者的批量维形状相同。返回 (..., N, M)。"""
    return torch.einsum("...nk,...km->...nm", a, b)


def bilinear(x1, x2, weight, bias=None):
    """双线性变换 y_o = x1^T W_o x2 + b_o。

    x1: (..., in1)；x2: (..., in2)，两者的前导维形状相同。
    weight: (out, in1, in2)；bias: 可选，(out,)。返回 (..., out)。
    """
    y = torch.einsum("...i,oij,...j->...o", x1, weight, x2)
    if bias is not None:
        y = y + bias
    return y


if __name__ == "__main__":
    torch.manual_seed(0)
    q, k, v = torch.randn(2, 4, 5, 8), torch.randn(2, 4, 7, 8), torch.randn(2, 4, 7, 6)
    out = attention(q, k, v)
    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    print("attention 最大误差:", (out - ref).abs().max().item())

    a, b = torch.randn(3, 4, 5), torch.randn(3, 5, 6)
    print("batched_matmul 最大误差:", (batched_matmul(a, b) - torch.bmm(a, b)).abs().max().item())

    x1, x2, w, bias = torch.randn(10, 3), torch.randn(10, 4), torch.randn(5, 3, 4), torch.randn(5)
    ref = torch.nn.functional.bilinear(x1, x2, w, bias)
    print("bilinear 最大误差:", (bilinear(x1, x2, w, bias) - ref).abs().max().item())
