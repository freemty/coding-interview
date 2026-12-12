用 PyTorch 张量运算实现二维 BatchNorm 层 `BatchNorm2d`，支持训练和推理两种模式。

输入 $x$ 的形状为 $(N, C, H, W)$。BatchNorm 对每个通道 $c$ 单独归一化。训练模式下，统计量取自当前 batch 在该通道上的全部 $M = N\cdot H\cdot W$ 个元素：

$$
\mu_c = \frac{1}{M}\sum_{n,h,w} x_{n,c,h,w},\qquad
\sigma_c^2 = \frac{1}{M}\sum_{n,h,w} (x_{n,c,h,w}-\mu_c)^2
$$

$$
\hat{x}_{n,c,h,w} = \frac{x_{n,c,h,w}-\mu_c}{\sqrt{\sigma_c^2+\epsilon}},\qquad
y_{n,c,h,w} = \gamma_c\,\hat{x}_{n,c,h,w} + \beta_c
$$

其中 $\gamma$（`weight`）和 $\beta$（`bias`）的形状都是 $(C,)$。

训练模式还要更新两个 running 统计量，供推理模式使用。更新规则是指数滑动平均，`momentum` 是新 batch 统计量的权重：

$$
\text{running\_mean} \leftarrow (1-\text{momentum})\cdot\text{running\_mean} + \text{momentum}\cdot\mu_c
$$

$$
\text{running\_var} \leftarrow (1-\text{momentum})\cdot\text{running\_var} + \text{momentum}\cdot\frac{M}{M-1}\sigma_c^2
$$

running variance 使用无偏方差（分母为 $M-1$），归一化本身使用有偏方差（分母为 $M$）。这一约定与 `nn.BatchNorm2d` 相同。

推理模式用 running_mean 和 running_var 代替上式中的 $\mu_c$ 和 $\sigma_c^2$，并且不更新 running 统计量。

## 接口

```python
class BatchNorm2d(nn.Module):
    # 属性：eps、momentum；参数 weight、bias；buffer running_mean、running_var，形状都是 (C,)
    def __init__(self, num_features, eps=1e-5, momentum=0.1): ...
    def forward(self, x): ...   # x: (N, C, H, W)，返回同形状；根据 self.training 选择模式
```

## 要求

- 参数 `weight` 初始化为全 1，参数 `bias` 初始化为全 0，模块只有这两个参数。buffer `running_mean` 初始化为全 0，buffer `running_var` 初始化为全 1。四者的形状都是 $(C,)$。
- 训练模式的输出与 `nn.BatchNorm2d` 一致。单测覆盖多种输入形状，包括 $H = W = 1$。
- 训练模式下 running_mean 和 running_var 按上式更新。单测用 `momentum` 等于 0.1 和 0.3 连续训练三步，每一步都与 `nn.BatchNorm2d` 对照。
- 推理模式的输出与 `nn.BatchNorm2d` 的推理模式一致，并且推理模式下 running 统计量保持不变。
- 不调用 `F.batch_norm`、`torch.batch_norm`、`nn.BatchNorm1d`、`nn.BatchNorm2d`、`nn.BatchNorm3d`，也不继承这些模块。
