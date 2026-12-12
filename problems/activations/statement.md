用 PyTorch 张量运算实现四个激活函数：ReLU、GELU（tanh 近似）、SiLU、Softmax。输入 $x$ 为任意形状，输出与输入同形状。

ReLU 把负数置零：

$$
\mathrm{ReLU}(x) = \max(x, 0)
$$

GELU 的 tanh 近似形式如下，其中 $k = \sqrt{2/\pi}$ 是常数：

$$
\mathrm{GELU}(x) = \tfrac12\,x\,\Big(1 + \tanh\!\big(k\,(x + 0.044715\,x^3)\big)\Big)
$$

SiLU 把输入乘以它的 sigmoid 值，$\sigma(x) = 1/(1+e^{-x})$ 是 sigmoid 函数：

$$
\mathrm{SiLU}(x) = x\,\sigma(x)
$$

Softmax 沿指定维度 `dim` 归一化。$x_i$ 是该维度上的第 $i$ 个元素，求和遍历该维度的所有元素：

$$
y_i = \frac{e^{x_i}}{\sum_j e^{x_j}}
$$

## 接口

```python
def relu(x) -> torch.Tensor             # x: 任意形状；返回与 x 同形状的张量
def gelu(x) -> torch.Tensor             # x: 任意形状；返回与 x 同形状的张量
def silu(x) -> torch.Tensor             # x: 任意形状；返回与 x 同形状的张量
def softmax(x, dim=-1) -> torch.Tensor  # x: 任意形状；dim: int；返回与 x 同形状的张量
```

## 要求

- 输出分别与 `F.relu`、`F.gelu(x, approximate="tanh")`、`F.silu`、`F.softmax(x, dim)` 一致。Softmax 在 `dim` 取 0、1、-1 时都正确。
- Softmax 的输入元素达到 $\pm 1000$ 时，输出没有 NaN 或 Inf，并且与 `F.softmax` 一致。
- 不调用 `F.relu`、`F.gelu`、`F.silu`、`F.softmax`、`torch.relu`、`torch.softmax`、`x.softmax()`、`nn.ReLU`、`nn.Softmax` 等内置激活函数。
