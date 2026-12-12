实现 KL 散度的精确计算、前向 KL（forward KL）和逆向 KL（reverse KL）两个方向的 KL 损失，以及 k1、k2、k3 三种蒙特卡洛估计量。

**定义.** 两个离散分布 $P$ 和 $Q$ 定义在同一组类别上：

$$
\mathrm{KL}(P\,\Vert\,Q) = \sum_{x} p(x)\big(\log p(x) - \log q(x)\big).
$$

$p(x)=0$ 的类别按约定 $0\cdot\log 0 = 0$ 处理。$q(x)=0$ 而 $p(x)>0$ 时，KL 为 $+\infty$。`kl_divergence(log_p, log_q)` 的输入是两个分布的对数概率，沿最后一维求和，`log_p` 可以含 $-\infty$。

**前向 KL 和逆向 KL.** 模型分布 $q_\theta$ 是 `model_logits` 的 softmax，目标分布 $p$ 是 `target_logits` 的 softmax。前向 KL（forward KL）是 $\mathrm{KL}(p\,\Vert\,q_\theta)$，知识蒸馏通常使用这个方向。逆向 KL（reverse KL）是 $\mathrm{KL}(q_\theta\,\Vert\,p)$，RLHF 中策略与参考模型之间的 KL 惩罚使用这个方向。两个函数都对除最后一维外的所有行取平均，返回标量。

**蒙特卡洛估计量.** 样本 $x$ 从 $q$ 中采样，$r = p(x)/q(x)$。三个逐样本的量都用来估计 $\mathrm{KL}(q\,\Vert\,p)$：

$$
k_1 = -\log r,\qquad
k_2 = \tfrac{1}{2}(\log r)^2,\qquad
k_3 = (r - 1) - \log r.
$$

`kl_estimators(logp, logq)` 的输入是每个样本在 $p$ 和 $q$ 下的对数概率，三个输出与输入同形状。

## 接口

```python
def kl_divergence(log_p, log_q) -> torch.Tensor
def forward_kl(model_logits, target_logits) -> torch.Tensor
def reverse_kl(model_logits, target_logits) -> torch.Tensor
def kl_estimators(logp, logq) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]
```

- `kl_divergence`：`log_p`、`log_q` 形状 $(\dots, C)$，返回形状 $(\dots)$ 的 $\mathrm{KL}(P\Vert Q)$。
- `forward_kl`：`model_logits`、`target_logits` 形状 $(\dots, C)$，返回 $\mathrm{KL}(\text{target}\Vert\text{model})$ 对所有行的平均（标量）。
- `reverse_kl`：参数同上，返回 $\mathrm{KL}(\text{model}\Vert\text{target})$ 对所有行的平均（标量）。
- `kl_estimators`：`logp`、`logq` 是同形状 $(\dots)$ 的张量，返回 `(k1, k2, k3)`，三者都与输入同形状。

## 要求

- `kl_divergence(log_p, log_q)` 等于 `F.kl_div(log_q, log_p, reduction="none", log_target=True).sum(-1)`，测试覆盖二维和三维输入。
- `forward_kl` 的输出与 `F.kl_div(log_softmax(model), log_softmax(target), log_target=True, reduction="batchmean")` 一致。
- `reverse_kl` 的输出与交换前两个参数后的 `F.kl_div` 一致。三维输入时对所有行取平均。
- 两个方向的 KL 都非负，分布相同时为 0，分布不同时两者不相等。
- 目标分布为 $(0.49, 0.02, 0.49)$ 时，前向 KL 下宽分布 $(0.33, 0.34, 0.33)$ 的损失更小，逆向 KL 下单峰分布 $(0.98, 0.01, 0.01)$ 的损失更小。
- 目标 logits 含 $-\infty$ 时，前向 KL 是有限值，并与 `F.kl_div` 的概率形式一致。逆向 KL 为 $+\infty$。
- 对 $q$ 的所有类别加权求和得到精确期望：$k_1$ 和 $k_3$ 的期望都等于 $\mathrm{KL}(q\Vert p)$。$k_2$ 的期望与 KL 的相对偏差在 $p$ 接近 $q$ 时小于 3%，在 $p$ 远离 $q$ 时大于 10%。
- 逐样本 $k_2 \ge 0$、$k_3 \ge 0$，$k_1$ 存在负值。从 $q$ 采样 20 万个样本时，$k_1$ 和 $k_3$ 的均值与真实 KL 的相对误差在 5% 以内，$k_3$ 的方差小于 $k_1$。
