实现三种卷积变体，以及普通卷积和转置卷积的输出尺寸公式。输入张量的布局为 $(B, C, H, W)$，即 batch 大小、通道数、高、宽。卷积核为正方形，`stride`、`padding` 等参数都是整数，在高和宽两个方向上取相同的值。

**输出尺寸。** `conv_out_size` 和 `conv_transpose_out_size` 分别返回普通卷积（`nn.Conv2d`）和转置卷积（`nn.ConvTranspose2d`）在一个空间方向上的输出长度。参数 `n` 是该方向的输入长度，`kernel_size` 是卷积核大小，`dilation` 是卷积核元素之间的间隔，`output_padding` 是转置卷积在输出末端额外补出的长度，取值小于 `stride`。

**转置卷积。** 权重 $w$ 的形状为 $(C_{\text{in}}, C_{\text{out}}, k, k)$，与 `nn.ConvTranspose2d` 相同，$k$ 是卷积核大小。记步长为 $s$，补零为 $p$。对每个样本，输出第 $o$ 个通道在位置 $(i, j)$ 的值为

$$
y[o, i, j] = \mathrm{bias}[o] + \sum_{c}\ \sum_{\substack{a s + u - p = i \\ e s + v - p = j}} x[c, a, e]\; w[c, o, u, v]
$$

内层求和遍历满足下标条件的所有输入位置 $(a, e)$ 和卷积核位置 $(u, v)$。输出的高和宽由 `conv_transpose_out_size` 给出。

**depthwise 卷积。** depthwise 卷积对每个输入通道单独做卷积。输入通道数为 $C$、通道倍数为 $m$ 时，权重形状为 $(C m, 1, k, k)$，输出有 $C m$ 个通道。第 $c m$ 到第 $c m + m - 1$ 个输出通道只依赖第 $c$ 个输入通道。

**1x1 卷积。** 1x1 卷积（也称 pointwise 卷积）的权重形状为 $(C_{\text{out}}, C_{\text{in}}, 1, 1)$，在每个像素位置上对通道向量做同一个线性变换：

$$
y[b, o, i, j] = \sum_{c} w[o, c]\, x[b, c, i, j] + \mathrm{bias}[o]
$$

## 接口

```python
def conv_out_size(n, kernel_size, stride=1, padding=0, dilation=1) -> int
def conv_transpose_out_size(n, kernel_size, stride=1, padding=0, output_padding=0, dilation=1) -> int

def conv_transpose2d(x, weight, bias=None, stride=1, padding=0, output_padding=0) -> torch.Tensor
# x: (B, C_in, H, W)；weight: (C_in, C_out, k, k)；bias: (C_out,) 或 None
# 返回 (B, C_out, H_out, W_out)，H_out、W_out 由 conv_transpose_out_size 给出

def depthwise_conv2d(x, weight, bias=None, stride=1, padding=0) -> torch.Tensor
# x: (B, C, H, W)；weight: (C * m, 1, k, k)；bias: (C * m,) 或 None
# 返回 (B, C * m, H_out, W_out)，H_out、W_out 由 conv_out_size 给出

def pointwise_conv2d(x, weight, bias=None) -> torch.Tensor
# x: (B, C_in, H, W)；weight: (C_out, C_in, 1, 1)；bias: (C_out,) 或 None
# 返回 (B, C_out, H, W)
```

## 要求

- `conv_out_size` 和 `conv_transpose_out_size` 返回 Python 整数，在多组参数（含 `stride`、`padding`、`dilation`、`output_padding`）下与 `nn.Conv2d`、`nn.ConvTranspose2d` 实际输出的尺寸一致。
- `conv_transpose2d` 的输出与 `F.conv_transpose2d` 一致，覆盖 `stride` 大于 1、`padding` 非零、`output_padding` 非零和不带偏置的情况。实现中不调用 `F.conv_transpose2d`、`torch.conv_transpose2d` 或 `nn.ConvTranspose2d`。
- `depthwise_conv2d` 只调用一次 `F.conv2d`，并传入 `groups=C`。输出与 `nn.Conv2d(C, C * m, k, groups=C)` 一致，覆盖通道倍数 $m=1$ 和 $m=2$。改变第 $c$ 个输入通道只影响对应的 $m$ 个输出通道。
- `pointwise_conv2d` 不调用 `F.conv2d` 或其他卷积函数。输出与 `nn.Conv2d(C_in, C_out, 1)` 一致，也与把通道维移到最后再用 `nn.Linear` 的结果一致。
