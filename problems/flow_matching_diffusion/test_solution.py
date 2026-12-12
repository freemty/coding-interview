import pytest
import torch
import torch.nn as nn

from solution import flow_matching_loss, sample_flow_euler, sample_flow_heun


class DummyLinearVel(nn.Module):
    def __init__(self, action_dim, cond_dim):
        super().__init__()
        self.proj_x = nn.Linear(action_dim, action_dim)
        self.proj_c = nn.Linear(cond_dim, action_dim)
        self.proj_t = nn.Linear(1, action_dim)

    def forward(self, x_t, t, cond):
        t_feat = self.proj_t(t[:, None])[:, None, :]
        c_feat = self.proj_c(cond)[:, None, :]
        return self.proj_x(x_t) + t_feat + c_feat


def test_loss_exact_and_gradient():
    """给定 x0 和 t 时损失值与解析解一致，梯度正常回传到模型参数"""
    torch.manual_seed(0)
    B, H, A, D = 4, 6, 3, 5
    model = DummyLinearVel(A, D)
    x1 = torch.randn(B, H, A)
    x0 = torch.randn(B, H, A)
    cond = torch.randn(B, D)
    t = torch.tensor([0.1, 0.3, 0.7, 0.9])

    loss = flow_matching_loss(model, x1, cond, t=t, x0=x0)
    assert loss.ndim == 0

    t_b = t.view(B, 1, 1)
    x_t = (1.0 - t_b) * x0 + t_b * x1
    expected = ((model(x_t, t, cond) - (x1 - x0)) ** 2).mean()
    torch.testing.assert_close(loss, expected, atol=1e-6, rtol=1e-6)

    loss.backward()
    for p in model.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
        assert p.grad.abs().sum() > 0


def test_loss_default_sampling():
    """不传 x0 和 t 时自动采样并完成反向传播"""
    torch.manual_seed(1)
    model = DummyLinearVel(2, 4)
    x1 = torch.randn(8, 4, 2)
    cond = torch.randn(8, 4)
    loss = flow_matching_loss(model, x1, cond)
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    assert model.proj_x.weight.grad is not None


def test_euler_and_heun_analytic_ode():
    """Euler 常值速度场一步精确；Heun 线性时变速度场一步精确且优于 Euler"""
    B, H, A = 3, 4, 2
    cond = torch.randn(B, 5)
    x0 = torch.randn(B, H, A)
    x0_copy = x0.clone()

    # 常值速度场 v = 2.5
    const_field = lambda x, t, c: torch.full_like(x, 2.5)
    out_const = sample_flow_euler(const_field, (B, H, A), cond, num_steps=1, x0=x0)
    torch.testing.assert_close(x0, x0_copy)
    assert not out_const.requires_grad
    torch.testing.assert_close(out_const, x0 + 2.5, atol=1e-6, rtol=1e-6)

    # 时变速度场 v(x, t) = 2 * t，积分 int_0^1 2t dt = 1
    linear_t_field = lambda x, t, c: (2.0 * t).view(B, 1, 1).expand_as(x)
    out_euler_1 = sample_flow_euler(linear_t_field, (B, H, A), cond, num_steps=1, x0=x0)
    out_heun_1 = sample_flow_heun(linear_t_field, (B, H, A), cond, num_steps=1, x0=x0)
    assert not out_heun_1.requires_grad
    # Euler 1 步在 t=0 处速度为 0，停在 x0；Heun 1 步精确到 x0 + 1
    torch.testing.assert_close(out_euler_1, x0, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(out_heun_1, x0 + 1.0, atol=1e-6, rtol=1e-6)


def test_euler_cfg_guidance():
    """Classifier-Free Guidance 按 v_uncond + s * (v_cond - v_uncond) 合成"""
    B, H, A, D = 2, 3, 2, 2
    cond = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
    uncond = torch.zeros_like(cond)
    x0 = torch.zeros(B, H, A)

    # 速度等于 cond 广播到动作块
    model = lambda x, t, c: c[:, None, :].expand_as(x)
    s = 2.5
    out = sample_flow_euler(model, (B, H, A), cond, num_steps=4, x0=x0, cfg_scale=s, uncond=uncond)
    expected = (uncond + s * (cond - uncond))[:, None, :].expand(B, H, A)
    torch.testing.assert_close(out, expected, atol=1e-6, rtol=1e-6)


def test_end_to_end_tiny_policy_training():
    """用流匹配损失训练小型条件动作策略，采样结果落在对应目标动作附近"""
    torch.manual_seed(42)

    class TinyPolicy(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(2 + 1 + 1, 32),
                nn.SiLU(),
                nn.Linear(32, 32),
                nn.SiLU(),
                nn.Linear(32, 2),
            )

        def forward(self, x_t, t, cond):
            B, H, _ = x_t.shape
            t_in = t[:, None, None].expand(B, H, 1)
            c_in = cond[:, None, :].expand(B, H, 1)
            return self.net(torch.cat([x_t, t_in, c_in], dim=-1))

    model = TinyPolicy()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    # cond = +1 -> 目标动作 [+2, -2]；cond = -1 -> 目标动作 [-2, +2]
    for _ in range(180):
        c_sign = (torch.randint(0, 2, (64, 1)).float() * 2.0 - 1.0)
        target = torch.cat([c_sign * 2.0, -c_sign * 2.0], dim=-1)[:, None, :].expand(64, 3, 2)
        loss = flow_matching_loss(model, target, c_sign)
        opt.zero_grad()
        loss.backward()
        opt.step()

    c_pos = torch.ones(16, 1)
    c_neg = -torch.ones(16, 1)
    act_pos = sample_flow_euler(model, (16, 3, 2), c_pos, num_steps=20)
    act_neg = sample_flow_euler(model, (16, 3, 2), c_neg, num_steps=20)
    assert (act_pos.mean(dim=(0, 1)) - torch.tensor([2.0, -2.0])).abs().max() < 0.35
    assert (act_neg.mean(dim=(0, 1)) - torch.tensor([-2.0, 2.0])).abs().max() < 0.35


def test_invalid_num_steps():
    """num_steps <= 0 抛出 ValueError"""
    cond = torch.zeros(2, 3)
    fn = lambda x, t, c: torch.zeros_like(x)
    with pytest.raises(ValueError):
        sample_flow_euler(fn, (2, 3, 2), cond, num_steps=0)
    with pytest.raises(ValueError):
        sample_flow_heun(fn, (2, 3, 2), cond, num_steps=-3)
