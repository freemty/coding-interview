import ast
import inspect
import math

import pytest
import torch

from solution import (
    apply_rope_complex,
    apply_rope_half,
    apply_rope_interleaved,
    interleaved_to_half_perm,
    rope_angles,
    rope_cos_sin,
    rope_freqs_cis,
)


def _ref_interleaved(x, base=10000.0):
    """逐对旋转的参考实现：第 i 对 (2i, 2i+1) 在位置 m 旋转 m * base^(-2i/D)。"""
    T, D = x.shape[-2:]
    out = x.clone()
    for m in range(T):
        for i in range(D // 2):
            theta = m * base ** (-2 * i / D)
            c, s = math.cos(theta), math.sin(theta)
            a, b = x[..., m, 2 * i], x[..., m, 2 * i + 1]
            out[..., m, 2 * i] = a * c - b * s
            out[..., m, 2 * i + 1] = a * s + b * c
    return out


def _ref_half(x, base=10000.0):
    """HuggingFace LLaMA 的 rotate_half 写法。"""
    T, D = x.shape[-2:]
    inv_freq = 1.0 / (base ** (torch.arange(0, D, 2, dtype=torch.float64) / D))
    freqs = torch.outer(torch.arange(T, dtype=torch.float64), inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    x1, x2 = x[..., : D // 2], x[..., D // 2 :]
    rotate_half = torch.cat([-x2, x1], dim=-1)
    return x * emb.cos().to(x.dtype) + rotate_half * emb.sin().to(x.dtype)


def _x(shape=(2, 3, 5, 8), seed=0):
    torch.manual_seed(seed)
    return torch.randn(*shape)


def test_angles_and_freqs_cis():
    """旋转角为 m * base^(-2i/D)；cos/sin 与之对应；freqs_cis 是模为 1、辐角等于旋转角的复数"""
    ang = rope_angles(16, 7, base=500.0)
    assert ang.shape == (7, 8)
    for m in [0, 3, 6]:
        for i in [0, 1, 7]:
            assert abs(ang[m, i].item() - m * 500.0 ** (-2 * i / 16)) < 1e-5
    cos, sin = rope_cos_sin(16, 7, base=500.0)
    torch.testing.assert_close(cos, ang.cos())
    torch.testing.assert_close(sin, ang.sin())
    fc = rope_freqs_cis(16, 7, base=500.0)
    assert fc.is_complex() and fc.shape == (7, 8)
    torch.testing.assert_close(fc.abs(), torch.ones(7, 8))
    torch.testing.assert_close(fc.real, cos)
    torch.testing.assert_close(fc.imag, sin)


def test_interleaved_matches_pairwise_rotation():
    """相邻维度配对的实现与逐对旋转的参考实现一致"""
    x = _x((2, 6, 8))
    cos, sin = rope_cos_sin(8, 6)
    torch.testing.assert_close(apply_rope_interleaved(x, cos, sin), _ref_interleaved(x), rtol=1e-5, atol=1e-5)


def test_half_matches_rotate_half():
    """前后两半配对的实现与 HuggingFace LLaMA 的 rotate_half 写法一致"""
    x = _x((2, 3, 6, 16))
    cos, sin = rope_cos_sin(16, 6)
    torch.testing.assert_close(apply_rope_half(x, cos, sin), _ref_half(x), rtol=1e-5, atol=1e-5)


def test_complex_matches_interleaved_and_uses_view_as_complex():
    """view_as_complex 实现与相邻维度配对的 cos/sin 实现一致，输出 dtype 与输入相同"""
    src = inspect.getsource(apply_rope_complex)
    names = {n.attr for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Attribute)}
    assert "view_as_complex" in names, "apply_rope_complex 需要使用 torch.view_as_complex"
    x = _x()
    cos, sin = rope_cos_sin(8, 5)
    out = apply_rope_complex(x, rope_freqs_cis(8, 5))
    assert out.dtype == x.dtype and out.shape == x.shape
    torch.testing.assert_close(out, apply_rope_interleaved(x, cos, sin), rtol=1e-5, atol=1e-5)


def test_two_conventions_related_by_permutation():
    """两种配对约定相差一个维度排列：apply_rope_half(x[..., perm]) == apply_rope_interleaved(x)[..., perm]"""
    perm = interleaved_to_half_perm(8)
    assert perm.tolist() == [0, 2, 4, 6, 1, 3, 5, 7]
    x = _x()
    cos, sin = rope_cos_sin(8, 5)
    a = apply_rope_interleaved(x, cos, sin)
    b = apply_rope_half(x, cos, sin)
    assert not torch.allclose(a, b)
    torch.testing.assert_close(apply_rope_half(x[..., perm], cos, sin), a[..., perm], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("impl", ["interleaved", "half", "complex"])
def test_relative_position_property(impl):
    """q 和 k 的位置同时平移时内积不变，内积只依赖相对位置；位置 0 不旋转，向量模长不变"""
    D, T, shift = 16, 6, 9
    x = _x((T, D), seed=1)

    def rope(t, start):
        if impl == "complex":
            return apply_rope_complex(t, rope_freqs_cis(D, start + T)[start:])
        cos, sin = rope_cos_sin(D, start + T)
        fn = apply_rope_interleaved if impl == "interleaved" else apply_rope_half
        return fn(t, cos[start:], sin[start:])

    q = x
    k = _x((T, D), seed=2)
    s0 = rope(q, 0) @ rope(k, 0).T
    s1 = rope(q, shift) @ rope(k, shift).T
    torch.testing.assert_close(s0, s1, rtol=1e-4, atol=1e-4)
    r = rope(q, 0)
    torch.testing.assert_close(r[0], q[0])
    torch.testing.assert_close(r.norm(dim=-1), q.norm(dim=-1), rtol=1e-5, atol=1e-5)
