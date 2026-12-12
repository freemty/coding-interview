用 PyTorch 张量运算实现 inverted dropout。

训练时，输入 $x$（任意形状）的每个元素以概率 $p$ 被置零，以保留概率 $1-p$ 被保留。被保留的元素除以保留概率 $1-p$：

$$
m_i \sim \mathrm{Bernoulli}(1-p),\qquad
y_i = \frac{m_i\,x_i}{1-p}
$$

其中 $m_i$ 是第 $i$ 个元素的保留标记（mask），取值 0 或 1。推理时输出等于输入。`p` 的取值范围为 $[0, 1]$。

## 接口

```python
def dropout(x, p=0.5, training=True) -> torch.Tensor
# x: 任意形状的浮点张量；p: float，取值 [0, 1]；training: bool
# 返回与 x 同形状的张量

class Dropout(torch.nn.Module):
    def __init__(self, p=0.5): ...
    def forward(self, x) -> torch.Tensor: ...
    # self.training 为 True 时按训练行为计算，eval() 后按推理行为计算
```

## 要求

- 训练时被保留的元素等于 $x_i/(1-p)$，被置零的元素等于 0。在 20 万个元素上，被保留的比例与 $1-p$ 相差不超过 0.01，输出均值与输入均值相差不超过 0.03。
- 推理时（`training=False`，或 `Dropout` 模块处于 `eval()` 状态）输出与输入逐元素相等。
- `p=0` 时输出等于输入。`p=1` 时输出全为 0，不出现 NaN。
- mask 由 PyTorch 的全局随机数生成器产生，固定随机种子后结果可复现。
- 不调用 `F.dropout`、`torch.dropout`、`nn.Dropout` 等内置 dropout。
