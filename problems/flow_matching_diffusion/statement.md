用 PyTorch 实现具身策略中常用的条件流匹配（Conditional Flow Matching / Rectified Flow）训练损失与 ODE 推理采样器。

数据 `x1` 为目标动作块（形状为 $(B, H, A)$ 或任意 $(B, \dots)$），条件 `cond` 形状为 $(B, D)$。速度场网络 `model` 的调用签名固定为

```python
v = model(x_t, t, cond)   # x_t 与 v 同形状，t 形状为 (B,)
```

**训练损失** `flow_matching_loss`：

- 若 `x0` 为 `None`，从标准正态分布采样与 `x1` 同形状、同 dtype、同设备的噪声 $x_0 \sim \mathcal{N}(0, I)$。
- 若 `t` 为 `None`，从均匀分布 $\mathrm{Uniform}(0, 1)$ 采样形状为 $(B,)$ 的时间步（与 `x1` 同 dtype、同设备）。
- 将 $t$ 广播到 `x1` 的维度，构造线性插值状态与目标速度场：

$$
x_t = (1 - t)\, x_0 + t\, x_1, \qquad u_t = x_1 - x_0 .
$$

- 计算模型预测速度 $v_\theta = \mathrm{model}(x_t, t, \mathrm{cond})$，返回标量均方误差：

$$
\mathcal{L} = \mathrm{mean}\big((v_\theta - u_t)^2\big) .
$$

**Euler 采样** `sample_flow_euler`：

- 从 $t = 0$ 积分到 $t = 1$，共 `num_steps` 步（`num_steps >= 1`，否则抛出 `ValueError`），步长 $\Delta t = 1 / \text{num\_steps}$。
- 初始状态 `x`：若传入 `x0` 则从其拷贝出发（不修改 `x0`），否则按 `shape` 采样标准正态噪声（与 `cond` 同 dtype、同设备）。
- 第 $k$ 步（$k = 0, \dots, \text{num\_steps} - 1$）取 $t_k = k \cdot \Delta t$（构造全为 $t_k$ 的长度 $B$ 向量）：
  - 若 `cfg_scale != 1.0` 且传入 `uncond`，按 Classifier-Free Guidance 合成速度：
    $$v = v_{\text{uncond}} + s \cdot (v_{\text{cond}} - v_{\text{uncond}}) ,$$
    其中 $v_{\text{cond}} = \mathrm{model}(x, t_k, \mathrm{cond})$，$v_{\text{uncond}} = \mathrm{model}(x, t_k, \mathrm{uncond})$，$s$ 为 `cfg_scale`。
  - 否则直接取 $v = \mathrm{model}(x, t_k, \mathrm{cond})$。
  - 更新 $x \leftarrow x + \Delta t \cdot v$。
- 采样在 `torch.no_grad()` 下执行，返回最终的 $x$。

**二阶 Heun 采样** `sample_flow_heun`：

- 与 Euler 相同地从 $t = 0$ 积分到 $t = 1$（`num_steps >= 1`，否则抛出 `ValueError`），每步用预测-校正更新：

$$
v_1 = \mathrm{model}(x, t_k, \mathrm{cond}), \qquad \tilde{x} = x + \Delta t \cdot v_1, \qquad v_2 = \mathrm{model}(\tilde{x}, t_k + \Delta t, \mathrm{cond}), \qquad x \leftarrow x + \frac{\Delta t}{2}(v_1 + v_2) .
$$

同样在 `torch.no_grad()` 下执行，不修改 `x0`。

## 接口

```python
def flow_matching_loss(model, x1, cond, t=None, x0=None) -> torch.Tensor
def sample_flow_euler(
    model, shape, cond, num_steps, x0=None, cfg_scale=1.0, uncond=None
) -> torch.Tensor
def sample_flow_heun(model, shape, cond, num_steps, x0=None) -> torch.Tensor
```

## 要求

- 给定 `x0` 和 `t` 时，`flow_matching_loss` 的标量值和对模型参数的梯度与解析公式一致（支持 $(B, H, A)$ 三维动作块输入）。
- 不传 `x0`/`t` 时自动采样并正常反向传播。
- 常值速度场下，`sample_flow_euler` 一步精确积分；时间一次函数速度场 $v(x, t) = 2 t \cdot c$ 下，`sample_flow_heun` 一步即可精确积分到 $x_0 + c$，且显著优于一步 Euler。
- `sample_flow_euler` 开启 `cfg_scale` 与 `uncond` 时与显式引导公式精确一致，输出不带计算图（`requires_grad == False`），且不修改传入的 `x0`。
- 用一个小型 MLP 动作策略在简单条件双峰动作分布上用 `flow_matching_loss` 训练后，`sample_flow_euler` 能生成接近对应条件目标的动作块。
- `num_steps <= 0` 时抛出 `ValueError`。
