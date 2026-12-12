用 PyTorch 张量运算实现 LayerNorm 层。

输入 $x$ 的形状为 $(\dots, D)$，沿最后一维计算均值和有偏方差：

$$
\mu = \frac{1}{D}\sum_{i=1}^{D} x_i,\qquad
\sigma^2 = \frac{1}{D}\sum_{i=1}^{D} (x_i-\mu)^2,\qquad
\hat{x}_i = \frac{x_i-\mu}{\sqrt{\sigma^2+\epsilon}},\qquad
y_i = \gamma_i\,\hat{x}_i + \beta_i
$$

其中 $\gamma$（`weight`）和 $\beta$（`bias`）是层的可学习参数，形状都是 $(D,)$。

## 接口

```python
class LayerNorm(nn.Module):
    def __init__(self, dim, eps=1e-5): ...   # 参数 weight 初始全 1，bias 初始全 0，形状都是 (dim,)
    def forward(self, x) -> torch.Tensor: ...  # x: (..., dim)；输出形状与 x 相同
```

## 要求

- `weight`、`bias` 是 `nn.Parameter`，形状和初始值与 `nn.LayerNorm(dim)` 相同。
- 参数相同时，输出与 `nn.LayerNorm(dim, eps=eps)` 一致。`x` 可以是任意维数，只在最后一维上归一化。
- 不调用 `F.layer_norm`、`torch.layer_norm`，不使用也不继承 `nn.LayerNorm`。
