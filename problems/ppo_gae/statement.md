用 PyTorch 实现强化学习中最常用的广义优势估计（GAE）和 PPO 裁剪目标函数。

**广义优势估计** `compute_gae`：

给定并行采样轨迹（时间长度 $T$，并行环境数 $B$）：

- `rewards`：形状 $(T, B)$，第 $t$ 步的即时奖励 $r_t$。
- `values`：形状 $(T, B)$，当前状态价值估计 $V(s_t)$。
- `next_values`：形状 $(T, B)$，下一状态价值估计 $V(s_{t+1})$。
- `dones`：形状 $(T, B)$，布尔或 0/1 浮点张量，$d_t = 1$（或 `True`）表示第 $t$ 步后该环境 episode 终止（非截断），不向后引导，也不跨 episode 传递优势。

记 $m_t = 1 - d_t$。从 $t = T - 1$ 倒序递推到 $0$（边界 $A_T = 0$）：

$$
\delta_t = r_t + \gamma\, m_t\, V(s_{t+1}) - V(s_t), \qquad A_t = \delta_t + \gamma \lambda\, m_t\, A_{t+1} .
$$

回报目标定义为 $R_t = A_t + V(s_t)$。返回 `(advantages, returns)`，形状均为 $(T, B)$。不修改输入。

**PPO 裁剪目标** `ppo_loss`：

给定展开后的一批样本（一维张量，长度 $N$）：`new_logprobs`、 `old_logprobs`、`advantages`、`values`、`returns`，以及可选的 `entropy`（形状 $(N,)$）：

- 若 `normalize_adv=True`，对优势做总体标准差归一化（`unbiased=False`）：
  $$\hat{A} = \frac{A - \mathrm{mean}(A)}{\mathrm{std}(A, \text{unbiased}=\text{False}) + 10^{-8}} ;$$
  否则直接取 $\hat{A} = A$。
- 重要性采样比率 $r = \exp(\log\pi_{\text{new}} - \log\pi_{\text{old}})$。
- 策略裁剪损失：
  $$L_{\text{clip}} = -\mathrm{mean}\Big(\min\big(r \hat{A},\ \mathrm{clip}(r, 1-\epsilon, 1+\epsilon)\hat{A}\big)\Big) .$$
- 价值损失：
  $$L_{V} = \frac{1}{2}\,\mathrm{mean}\big((V - R)^2\big) .$$
- 熵项：若 `entropy` 不为 `None`，取 $H = \mathrm{mean}(\text{entropy})$，否则取 $0$。
- 总损失：
  $$L = L_{\text{clip}} + c_v L_V - c_e H ,$$
  其中 $c_v$ 为 `vf_coef`，$c_e$ 为 `ent_coef`，$\epsilon$ 为 `clip_eps`。
- 返回 `(total_loss, info)`，其中 `total_loss` 为可反向传播的标量张量，`info` 为包含 Python `float` 标量的字典，至少包含四个键：
  - `"policy_loss"`：$L_{\text{clip}}$
  - `"value_loss"`：$L_V$
  - `"clip_frac"`：$|r - 1| > \epsilon$ 的样本占比
  - `"approx_kl"`：$\mathrm{mean}\big((r - 1) - (\log\pi_{\text{new}} - \log\pi_{\text{old}})\big)$

## 接口

```python
def compute_gae(
    rewards, values, next_values, dones, gamma=0.99, lam=0.95
) -> tuple[torch.Tensor, torch.Tensor]   # (advantages (T, B), returns (T, B))

def ppo_loss(
    new_logprobs,
    old_logprobs,
    advantages,
    values,
    returns,
    clip_eps=0.2,
    vf_coef=0.5,
    ent_coef=0.01,
    entropy=None,
    normalize_adv=True,
) -> tuple[torch.Tensor, dict[str, float]]
```

## 要求

- $\lambda = 0$ 时 `advantages` 等于单步 TD 误差；$\lambda = 1$ 且 $d_{T-1} = 1$ 时 `returns` 等于折扣 Monte Carlo 回报。
- 中间步骤出现 `dones = 1` 时，后续 episode 的奖励和优势完全不会反向泄漏到终止步之前；`dones = 0` 时正确使用 `next_values` 做 bootstrap。
- `dones` 为 `bool` 张量和 `0/1` 浮点张量时结果完全一致；输入张量不被修改。
- `ppo_loss` 在正优势且 $r > 1 + \epsilon$、以及负优势且 $r < 1 - \epsilon$ 的区域被裁剪，此时对应样本对 `new_logprobs` 的梯度为 0；未被裁剪区域的梯度非零且方向正确。
- `total_loss`、`policy_loss`、`value_loss`、`clip_frac`、`approx_kl` 的数值与定义精确一致，且 `info` 中均为普通 Python `float`。
- `normalize_adv=False` 和 `entropy=None` 时计算正确；梯度正常回传至 `new_logprobs`、`values`、`entropy`。
