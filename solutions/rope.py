import torch


def rope_angles(head_dim, seq_len, base=10000.0):
    """返回形状 (seq_len, head_dim // 2) 的旋转角，第 m 行第 i 列为 m * base^(-2i / head_dim)。"""
    inv_freq = base ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)  # (head_dim // 2,)
    pos = torch.arange(seq_len, dtype=torch.float32)
    return torch.outer(pos, inv_freq)


def rope_cos_sin(head_dim, seq_len, base=10000.0):
    """返回 (cos, sin)，形状都是 (seq_len, head_dim // 2)。"""
    angles = rope_angles(head_dim, seq_len, base)
    return angles.cos(), angles.sin()


def apply_rope_interleaved(x, cos, sin):
    """相邻维度配对：第 i 对是 (x[..., 2i], x[..., 2i+1])。
    x: (..., T, D)；cos、sin: (T, D // 2)。返回与 x 同形状。"""
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)  # (..., T, D // 2, 2)
    return out.flatten(-2)


def apply_rope_half(x, cos, sin):
    """前后两半配对：第 i 对是 (x[..., i], x[..., i + D/2])。
    x: (..., T, D)；cos、sin: (T, D // 2)。返回与 x 同形状。"""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def rope_freqs_cis(head_dim, seq_len, base=10000.0):
    """返回形状 (seq_len, head_dim // 2) 的复数张量 exp(i * angle)。"""
    angles = rope_angles(head_dim, seq_len, base)
    return torch.polar(torch.ones_like(angles), angles)


def apply_rope_complex(x, freqs_cis):
    """用 torch.view_as_complex 实现相邻维度配对的 RoPE。
    x: (..., T, D) 实数；freqs_cis: (T, D // 2) 复数。返回与 x 同形状、同 dtype。"""
    xc = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))  # (..., T, D // 2)
    out = torch.view_as_real(xc * freqs_cis).flatten(-2)
    return out.type_as(x)


def interleaved_to_half_perm(head_dim):
    """返回下标排列 perm，满足 apply_rope_half(x[..., perm]) == apply_rope_interleaved(x)[..., perm]。"""
    return torch.cat([torch.arange(0, head_dim, 2), torch.arange(1, head_dim, 2)])


if __name__ == "__main__":
    torch.manual_seed(0)
    q = torch.randn(1, 2, 6, 8)  # (B, H, T, D)
    cos, sin = rope_cos_sin(8, 6)
    a = apply_rope_interleaved(q, cos, sin)
    b = apply_rope_complex(q, rope_freqs_cis(8, 6))
    print("cos/sin 与复数实现的最大误差:", (a - b).abs().max().item())
    perm = interleaved_to_half_perm(8)
    c = apply_rope_half(q[..., perm], cos, sin)
    print("两种配对约定经过排列后的最大误差:", (c - a[..., perm]).abs().max().item())
