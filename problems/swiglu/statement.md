实现 LLaMA 系列模型使用的 SwiGLU 前馈网络，以及 LLaMA 计算隐藏维度的规则。

SwiGLU 前馈网络包含三个线性层：门控投影 `w1`、上投影 `w3` 和下投影 `w2`。输入 $x$ 的最后一维是模型维度 $d$，输出为

$$
\mathrm{FFN}(x) = W_2\big(\mathrm{SiLU}(W_1 x)\odot W_3 x\big),\qquad \mathrm{SiLU}(u) = u\cdot\sigma(u)
$$

其中 $W_1$、$W_3$ 是形状为 $(h, d)$ 的门控投影和上投影权重，$W_2$ 是形状为 $(d, h)$ 的下投影权重，$h$ 是隐藏维度，$\sigma$ 是 sigmoid，$\odot$ 是逐元素乘法。`bias=True` 时每个线性变换再加上各自的偏置。

隐藏维度按 LLaMA 的规则计算：

1. `hidden = int(2 * 4 * d_model / 3)`。
2. 若 `ffn_dim_multiplier` 不为 `None`，令 `hidden = int(ffn_dim_multiplier * hidden)`。
3. 把 `hidden` 向上取整到 `multiple_of` 的整数倍。

## 接口

```python
def swiglu_hidden_dim(d_model: int, multiple_of: int = 256, ffn_dim_multiplier: float | None = None) -> int

class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int | None = None, multiple_of: int = 256, bias: bool = False): ...
    # 属性 self.w1、self.w3: nn.Linear(d_model, hidden_dim)，self.w2: nn.Linear(hidden_dim, d_model)
    def forward(self, x: torch.Tensor) -> torch.Tensor: ...  # (..., d_model) -> (..., d_model)
```

`hidden_dim` 为 `None` 时，隐藏维度取 `swiglu_hidden_dim(d_model, multiple_of)`。

## 要求

- `swiglu_hidden_dim` 的结果与 LLaMA-7B、LLaMA-13B、LLaMA-2-70B 的隐藏维度（11008、13824、28672）一致。
- `multiple_of=1` 且 $d$ 能被 3 整除时，SwiGLU 的参数量等于隐藏维度为 $4d$ 的两层标准前馈网络。
- 默认三个线性层不带偏置，形状符合接口。
- 固定权重后前向输出等于上面的公式，输入可以有任意多个前导维度。
- 上投影权重置零时输出为零，门控投影权重置零时输出也为零，输出对上投影一支呈线性。
- `bias=True` 时三个线性层都带偏置，输出包含偏置。
