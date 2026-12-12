import ast
import inspect
import textwrap

import pytest
import torch
import torch.nn.functional as F

import solution
from solution import (
    feature_map,
    linear_attention_parallel,
    linear_attention_recurrent,
    linear_attention_step,
    ssm_parallel,
    ssm_recurrent,
    ssm_step,
)


def _qkv(B=2, H=3, T=10, dk=6, dv=5, seed=0):
    torch.manual_seed(seed)
    return (
        torch.randn(B, H, T, dk, dtype=torch.float64),
        torch.randn(B, H, T, dk, dtype=torch.float64),
        torch.randn(B, H, T, dv, dtype=torch.float64),
    )


def _ssm(batch=2, T=12, d_in=3, N=6, d_out=4, seed=0):
    torch.manual_seed(seed)
    x = torch.randn(batch, T, d_in, dtype=torch.float64)
    a = torch.rand(N, dtype=torch.float64) * 0.8 + 0.1
    B = torch.randn(N, d_in, dtype=torch.float64)
    C = torch.randn(d_out, N, dtype=torch.float64)
    return x, a, B, C


def _ref_linear_attention(q, k, v, eps=1e-6):
    fq, fk = F.elu(q) + 1, F.elu(k) + 1
    T = q.shape[-2]
    out = torch.zeros(*q.shape[:-1], v.shape[-1], dtype=q.dtype)
    for t in range(T):
        w = (fq[..., t : t + 1, :] * fk[..., : t + 1, :]).sum(-1)  # (B, H, t+1)
        out[..., t, :] = (w.unsqueeze(-1) * v[..., : t + 1, :]).sum(-2) / (w.sum(-1, keepdim=True) + eps)
    return out


def _assert_no_loops(fn):
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    for node in ast.walk(tree):
        assert not isinstance(node, (ast.For, ast.While, ast.comprehension)), f"{fn.__name__} 中出现了循环"


def test_feature_map():
    """特征映射为 elu(x) + 1，输出全部为正"""
    x = torch.linspace(-5, 5, 21, dtype=torch.float64)
    torch.testing.assert_close(feature_map(x), F.elu(x) + 1)
    assert (feature_map(x) > 0).all()


@pytest.mark.parametrize("shape", [(2, 3, 10, 6, 5), (1, 1, 1, 4, 4), (1, 2, 17, 3, 8)])
def test_linear_attention_parallel_matches_definition(shape):
    """并行形式与按定义逐项求和的结果一致"""
    B, H, T, dk, dv = shape
    q, k, v = _qkv(B, H, T, dk, dv)
    torch.testing.assert_close(linear_attention_parallel(q, k, v), _ref_linear_attention(q, k, v))


def test_linear_attention_causal():
    """修改未来位置的 q、k、v 不影响过去位置的输出"""
    q, k, v = _qkv(T=12)
    out = linear_attention_parallel(q, k, v)
    q2, k2, v2 = q.clone(), k.clone(), v.clone()
    for t in (q2, k2, v2):
        t[..., 7:, :] += 3.0
    out2 = linear_attention_parallel(q2, k2, v2)
    torch.testing.assert_close(out2[..., :7, :], out[..., :7, :])
    assert (out2[..., 7:, :] - out[..., 7:, :]).abs().max() > 1e-6


@pytest.mark.parametrize("T", [1, 9, 24])
def test_linear_attention_recurrent_matches_parallel(T):
    """递推形式与并行形式输出一致，状态形状固定为 (B, H, d_k, d_v) 和 (B, H, d_k)"""
    q, k, v = _qkv(T=T)
    out, (S, z) = linear_attention_recurrent(q, k, v)
    torch.testing.assert_close(out, linear_attention_parallel(q, k, v))
    assert S.shape == (2, 3, 6, 5) and z.shape == (2, 3, 6)
    torch.testing.assert_close(z, (F.elu(k) + 1).sum(-2))


def test_linear_attention_incremental_decoding():
    """前缀用递推形式得到状态，之后逐步调用 step，结果等于完整序列的并行形式"""
    q, k, v = _qkv(T=14)
    full = linear_attention_parallel(q, k, v)
    out_prefix, state = linear_attention_recurrent(q[..., :9, :], k[..., :9, :], v[..., :9, :])
    torch.testing.assert_close(out_prefix, full[..., :9, :])
    for t in range(9, 14):
        o_t, state = linear_attention_step(q[..., t, :], k[..., t, :], v[..., t, :], state)
        assert state[0].shape == (2, 3, 6, 5)
        torch.testing.assert_close(o_t, full[..., t, :])


@pytest.mark.parametrize("T", [1, 12, 30])
def test_ssm_recurrent_matches_parallel(T):
    """SSM 的递推形式与并行形式输出一致，前缀状态接续后结果不变"""
    x, a, B, C = _ssm(T=T)
    y_par = ssm_parallel(x, a, B, C)
    y_rec, h = ssm_recurrent(x, a, B, C)
    assert y_par.shape == (2, T, 4) and h.shape == (2, 6)
    torch.testing.assert_close(y_rec, y_par)
    if T > 4:
        _, h4 = ssm_recurrent(x[:, :4], a, B, C)
        y_rest, h_end = ssm_recurrent(x[:, 4:], a, B, C, h4)
        torch.testing.assert_close(y_rest, y_par[:, 4:])
        torch.testing.assert_close(h_end, h)
        y_t, _ = ssm_step(x[:, 4], h4, a, B, C)
        torch.testing.assert_close(y_t, y_par[:, 4])


def test_ssm_impulse_response():
    """输入只在第 0 步取单位向量 e_i 时，输出为 C (a^t * B e_i)"""
    _, a, B, C = _ssm()
    T = 10
    x = torch.zeros(1, T, 3, dtype=torch.float64)
    x[0, 0, 1] = 1.0
    y = ssm_parallel(x, a, B, C)
    t = torch.arange(T, dtype=torch.float64)
    expected = (a.unsqueeze(0) ** t.unsqueeze(1) * B[:, 1]) @ C.T  # (T, d_out)
    torch.testing.assert_close(y[0], expected)


def test_parallel_forms_have_no_loops():
    """linear_attention_parallel 和 ssm_parallel 的函数体不含 for、while 和推导式"""
    q, k, v = _qkv(T=5)
    assert linear_attention_parallel(q, k, v).shape == (2, 3, 5, 5)
    x, a, B, C = _ssm(T=5)
    assert ssm_parallel(x, a, B, C).shape == (2, 5, 4)
    _assert_no_loops(solution.linear_attention_parallel)
    _assert_no_loops(solution.ssm_parallel)
