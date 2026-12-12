import torch


def flow_matching_loss(model, x1, cond, t=None, x0=None) -> torch.Tensor:
    """线性插值条件流匹配（Rectified Flow）MSE 损失。"""
    B = x1.shape[0]
    if x0 is None:
        x0 = torch.randn_like(x1)
    if t is None:
        t = torch.rand(B, dtype=x1.dtype, device=x1.device)

    t_view = t.reshape((B,) + (1,) * (x1.ndim - 1))
    x_t = (1.0 - t_view) * x0 + t_view * x1
    u_t = x1 - x0
    v_pred = model(x_t, t, cond)
    return ((v_pred - u_t) ** 2).mean()


def sample_flow_euler(
    model, shape, cond, num_steps, x0=None, cfg_scale=1.0, uncond=None
) -> torch.Tensor:
    """Euler ODE 采样器（支持 Classifier-Free Guidance）。"""
    if num_steps <= 0:
        raise ValueError(f"num_steps 必须为正整数，收到 {num_steps}")
    B = shape[0]
    with torch.no_grad():
        if x0 is None:
            x = torch.randn(shape, dtype=cond.dtype, device=cond.device)
        else:
            x = x0.clone()
        dt = 1.0 / num_steps
        use_cfg = (cfg_scale != 1.0) and (uncond is not None)
        for k in range(num_steps):
            t = torch.full((B,), k * dt, dtype=x.dtype, device=x.device)
            if use_cfg:
                v_cond = model(x, t, cond)
                v_uncond = model(x, t, uncond)
                v = v_uncond + cfg_scale * (v_cond - v_uncond)
            else:
                v = model(x, t, cond)
            x = x + dt * v
        return x


def sample_flow_heun(model, shape, cond, num_steps, x0=None) -> torch.Tensor:
    """二阶 Heun（预测-校正）ODE 采样器。"""
    if num_steps <= 0:
        raise ValueError(f"num_steps 必须为正整数，收到 {num_steps}")
    B = shape[0]
    with torch.no_grad():
        if x0 is None:
            x = torch.randn(shape, dtype=cond.dtype, device=cond.device)
        else:
            x = x0.clone()
        dt = 1.0 / num_steps
        for k in range(num_steps):
            t1 = torch.full((B,), k * dt, dtype=x.dtype, device=x.device)
            v1 = model(x, t1, cond)
            x_pred = x + dt * v1
            t2 = torch.full((B,), (k + 1) * dt, dtype=x.dtype, device=x.device)
            v2 = model(x_pred, t2, cond)
            x = x + 0.5 * dt * (v1 + v2)
        return x


if __name__ == "__main__":
    cond = torch.zeros(2, 4)
    out = sample_flow_heun(lambda x, t, c: 2.0 * t.view(-1, 1, 1).expand_as(x), (2, 3, 2), cond, 1, x0=torch.zeros(2, 3, 2))
    print(out.mean().item())
