实现 GroupNorm 层和 InstanceNorm 层。两者都写成 `nn.Module` 子类，和 `nn.GroupNorm`、`nn.InstanceNorm2d` 一样自己持有可学习参数。

输入 $x$ 的形状为 $(N, C, \dots)$。$N$ 是样本数，$C$ 是通道数，通道维之后可以有 0 到 3 个空间维。

GroupNorm 把 $C$ 个通道按顺序分成 $G$ 组，$G$ 是构造时给定的 `num_groups`，每组含 $C/G$ 个相邻通道。对每个样本的每一组，均值和有偏方差在组内全部通道和全部空间位置上统计：

$$
\mu_{n,k} = \frac{1}{M}\sum_{i\in S_{n,k}} x_i,\qquad
\sigma_{n,k}^2 = \frac{1}{M}\sum_{i\in S_{n,k}} (x_i-\mu_{n,k})^2,\qquad
\hat{x}_i = \frac{x_i-\mu_{n,k}}{\sqrt{\sigma_{n,k}^2+\epsilon}}
$$

公式中 $S_{n,k}$ 是第 $n$ 个样本第 $k$ 组的元素集合，$M = (C/G)\times(\text{空间元素个数})$ 是这个集合的元素个数，$\epsilon$ 是构造时给定的 `eps`。元素 $i$ 属于集合 $S_{n,k}$ 时，$\hat{x}_i$ 用这一组的 $\mu_{n,k}$ 和 $\sigma_{n,k}^2$ 计算。

仿射变换按通道进行。元素 $i$ 所在通道为 $c$ 时，$y_i = \gamma_c\,\hat{x}_i + \beta_c$。$\gamma$ 是可学习参数 `weight`，构造时初始化为全 1。$\beta$ 是可学习参数 `bias`，构造时初始化为全 0。两者的形状都是 $(C,)$。

InstanceNorm 对每个样本的每个通道单独统计均值和有偏方差，归一化公式与 GroupNorm 相同。它同样持有 `weight` 和 `bias`，仿射变换同样按通道进行。

## 接口

```python
class GroupNorm(nn.Module):
    def __init__(self, num_groups, num_channels, eps=1e-5)  # 创建 weight（全 1）和 bias（全 0），形状都是 (num_channels,)
    def forward(self, x) -> torch.Tensor                     # x: (N, num_channels, *spatial)；输出形状与 x 相同

class InstanceNorm(nn.Module):
    def __init__(self, num_channels, eps=1e-5)               # 创建 weight（全 1）和 bias（全 0），形状都是 (num_channels,)
    def forward(self, x) -> torch.Tensor                     # x: (N, num_channels, *spatial)；输出形状与 x 相同
```

## 要求

- `GroupNorm` 和 `InstanceNorm` 都继承 `nn.Module`。构造后的参数只有 `weight` 和 `bias`，类型为 `nn.Parameter`，形状为 `(num_channels,)`。`weight` 初始值全 1，`bias` 初始值全 0。
- 通道数不能被组数整除时，`GroupNorm` 在构造时抛出 `ValueError`。
- 复制同一组 `weight`、`bias` 后，`GroupNorm` 的输出与 `nn.GroupNorm(num_groups, C, eps=eps)` 一致。单测覆盖 0 到 3 个空间维，组数取 1、$C$ 和中间值。float32 输入的输出仍为 float32。
- `eps` 加在方差上，位于根号内部，默认值为 1e-5。`eps` 取 0.5 和取默认值时，`GroupNorm` 的输出与相同 `eps` 的 `nn.GroupNorm` 一致，`InstanceNorm` 的输出与相同 `eps` 的 `nn.InstanceNorm2d` 一致。单测用 `.double()` 把模块转为 float64 后对照。
- 复制同一组 `weight`、`bias` 后，`InstanceNorm` 的输出与 `nn.InstanceNorm1d`、`nn.InstanceNorm2d`、`nn.InstanceNorm3d`（`affine=True`）中对应维数的模块一致。
- 不调用 `F.group_norm`、`F.instance_norm`、`F.batch_norm`、`F.layer_norm` 及对应的 `torch.*` 函数，不使用 `nn.GroupNorm`、`nn.InstanceNorm1d/2d/3d`、`nn.BatchNorm*`、`nn.LayerNorm`，也不继承 PyTorch 内置的归一化模块。
