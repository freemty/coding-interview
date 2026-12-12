用 im2col 实现二维卷积。

输入 $x$ 的形状为 $(N, C_\text{in}, H, W)$，卷积核 $K$（`weight`）的形状为 $(C_\text{out}, C_\text{in}, k_H, k_W)$，偏置 $b$（`bias`）的形状为 $(C_\text{out},)$ 或为 `None`。`stride`、`padding`、`dilation` 可以是整数，也可以是 (高度方向, 宽度方向) 二元组。输入四周先补 padding 圈 0，再计算

$$
y_{n,o,i,j} = b_o + \sum_{c=1}^{C_\text{in}}\sum_{p=0}^{k_H-1}\sum_{q=0}^{k_W-1} K_{o,c,p,q}\; x_{n,\,c,\;i\cdot s_H + p\cdot d_H,\;j\cdot s_W + q\cdot d_W}
$$

式中 $s_H$、$s_W$ 是两个方向的 stride，$d_H$、$d_W$ 是两个方向的 dilation，$x$ 的下标指补零后的输入。输出形状为 $(N, C_\text{out}, H_\text{out}, W_\text{out})$，其中

$$
H_\text{out} = \left\lfloor \frac{H + 2\,\text{padding} - \text{dilation}\,(k_H - 1) - 1}{\text{stride}} \right\rfloor + 1
$$

式中的 padding、dilation、stride 都取高度方向的值，宽度 $W_\text{out}$ 的计算方式相同。

## 接口

```python
def conv2d(x, weight, bias=None, stride=1, padding=0, dilation=1) -> torch.Tensor
# x: (N, C_in, H, W)，weight: (C_out, C_in, kH, kW)，bias: (C_out,) 或 None
# stride、padding、dilation: int 或二元组；返回 (N, C_out, H_out, W_out)
```

## 要求

- 输出与 `F.conv2d` 一致。单测覆盖 stride、padding、dilation 的整数和二元组形式，以及非方形卷积核和 $1\times 1$ 卷积核。
- `bias` 为 `None` 时输出与 `F.conv2d` 一致。
- 用 `unfold` 做 im2col，再转成矩阵乘法。不调用 `F.conv2d`、`F.conv_transpose2d`、`torch.convolution`、`nn.Conv2d` 等内置卷积。
