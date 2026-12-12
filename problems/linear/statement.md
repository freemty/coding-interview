用 PyTorch 张量运算实现全连接层 `linear`，再用它搭建 `Linear` 模块。

输入 $x$ 的形状为 $(\dots, d_\text{in})$，前导维可以有任意多个。权重 $W$ 的形状为 $(d_\text{out}, d_\text{in})$，偏置 $b$ 的形状为 $(d_\text{out},)$，偏置可以为 `None`。输出为

$$
y = x W^\top + b
$$

输出形状为 $(\dots, d_\text{out})$。

`Linear` 模块的权重和偏置的每个元素都从均匀分布 $U(-1/\sqrt{d_\text{in}},\ 1/\sqrt{d_\text{in}})$ 中采样，与 `nn.Linear` 的默认初始化相同。`bias=False` 时 `self.bias` 为 `None`，并且不出现在 `named_parameters()` 里。

## 接口

```python
def linear(x, weight, bias=None) -> torch.Tensor  # x: (..., in)，weight: (out, in)，bias: (out,) 或 None；返回 (..., out)

class Linear(nn.Module):
    # 参数 weight: (out_features, in_features)；bias: (out_features,)，bias=False 时 self.bias 为 None
    def __init__(self, in_features, out_features, bias=True): ...
    def forward(self, x): ...
```

## 要求

- `linear` 的输出与 `F.linear` 一致，输入可以带任意多个前导维。
- `bias` 为 `None` 时输出与 `F.linear(x, weight)` 一致。
- `Linear` 模块的参数名为 `weight` 和 `bias`，形状和初始化范围符合上面的描述，输出与 `F.linear` 一致。`bias=False` 时模块只有 `weight` 一个参数。
- 不调用 `F.linear`、`torch.addmm`，也不使用或继承 `nn.Linear`。
