import torch
import torch.nn.functional as F


def feature_map(x):
    return F.elu(x) + 1


def linear_attention_parallel(q, k, v, eps=1e-6):
    T = q.shape[-2]
    fq, fk = feature_map(q), feature_map(k)
    sim = fq @ fk.transpose(-2, -1)  # (B, H, T, T)
    causal = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()
    sim = sim.masked_fill(~causal, 0.0)
    return (sim @ v) / (sim.sum(dim=-1, keepdim=True) + eps)


def linear_attention_step(q_t, k_t, v_t, state=None, eps=1e-6):
    fq, fk = feature_map(q_t), feature_map(k_t)
    if state is None:
        S = q_t.new_zeros(*q_t.shape, v_t.shape[-1])
        z = q_t.new_zeros(q_t.shape)
    else:
        S, z = state
    S = S + fk.unsqueeze(-1) * v_t.unsqueeze(-2)  # 外积 phi(k_t)^T v_t
    z = z + fk
    num = (fq.unsqueeze(-2) @ S).squeeze(-2)  # (B, H, d_v)
    den = (fq * z).sum(dim=-1, keepdim=True) + eps
    return num / den, (S, z)


def linear_attention_recurrent(q, k, v, state=None, eps=1e-6):
    outs = []
    for t in range(q.shape[-2]):
        o_t, state = linear_attention_step(q[..., t, :], k[..., t, :], v[..., t, :], state, eps)
        outs.append(o_t)
    return torch.stack(outs, dim=-2), state


def ssm_parallel(x, a, B, C):
    T = x.shape[1]
    t = torch.arange(T, device=x.device)
    lag = t[:, None] - t[None, :]  # (T, T)，t - s
    decay = a ** lag.clamp(min=0).unsqueeze(-1).to(a.dtype)  # (T, T, N)
    decay = decay * (lag >= 0).unsqueeze(-1)  # s > t 的位置置零
    u = x @ B.T  # (batch, T, N)
    h = torch.einsum("tsn,bsn->btn", decay, u)
    return h @ C.T


def ssm_step(x_t, h, a, B, C):
    u = x_t @ B.T
    h = u if h is None else a * h + u
    return h @ C.T, h


def ssm_recurrent(x, a, B, C, h=None):
    ys = []
    for t in range(x.shape[1]):
        y_t, h = ssm_step(x[:, t], h, a, B, C)
        ys.append(y_t)
    return torch.stack(ys, dim=1), h


if __name__ == "__main__":
    torch.manual_seed(0)
    q, k, v = torch.randn(1, 2, 16, 8), torch.randn(1, 2, 16, 8), torch.randn(1, 2, 16, 4)
    o_par = linear_attention_parallel(q, k, v)
    o_rec, (S, z) = linear_attention_recurrent(q, k, v)
    print("linear attention 两种形式最大误差:", (o_par - o_rec).abs().max().item())
    x = torch.randn(2, 16, 3)
    a, B, C = torch.rand(6) * 0.9, torch.randn(6, 3), torch.randn(5, 6)
    y_par = ssm_parallel(x, a, B, C)
    y_rec, h = ssm_recurrent(x, a, B, C)
    print("SSM 两种形式最大误差:", (y_par - y_rec).abs().max().item())
