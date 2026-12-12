沿张量的最后一维切出滑动窗口，分别用 `Tensor.unfold` 和 `torch.as_strided` 实现，再用滑动窗口实现一维卷积。

**滑动窗口**。输入 `x` 的形状为 $(\dots, L)$，$L$ 是最后一维的长度。窗口长度为 `window`，相邻窗口起点之间相隔 `stride` 个元素。窗口个数为

$$
n = \left\lfloor \frac{L - \text{window}}{\text{stride}} \right\rfloor + 1 .
$$

输出形状为 $(\dots, n, \text{window})$，第 $i$ 个窗口等于 `x[..., i*stride : i*stride + window]`。末尾凑不满一个窗口的元素被丢弃。题目保证 $L \ge \text{window}$。`x` 可以是非连续张量。`windows_as_strided` 的输出是与 `x` 共享存储的视图。

**一维卷积**。输入 `x` 的形状为 $(B, C_\text{in}, L)$，$B$ 是 batch 大小，$C_\text{in}$ 是输入通道数。权重 `weight` 的形状为 $(C_\text{out}, C_\text{in}, K)$，$C_\text{out}$ 是输出通道数，$K$ 是卷积核长度。可选偏置 `bias` 的形状为 $(C_\text{out},)$。输出形状为 $(B, C_\text{out}, L_\text{out})$，$L_\text{out} = \lfloor (L-K)/\text{stride} \rfloor + 1$，

$$
y_{b,o,t} = \sum_{c=1}^{C_\text{in}} \sum_{k=1}^{K} x_{b,\,c,\,t\cdot\text{stride}+k}\; w_{o,c,k} + \text{bias}_o .
$$

这一定义与不带 padding、dilation 为 1、groups 为 1 的 `F.conv1d` 相同。

## 接口

```python
def windows_unfold(x, window, stride=1) -> torch.Tensor            # (..., n, window)
def windows_as_strided(x, window, stride=1) -> torch.Tensor        # (..., n, window)，与 x 共享存储
def conv1d_unfold(x, weight, bias=None, stride=1) -> torch.Tensor  # (B, C_out, L_out)
```

## 要求

- 两个窗口函数的输出与逐个切片再堆叠的结果完全相同。参数覆盖 $L - \text{window}$ 不被 `stride` 整除、`stride` 大于窗口长度、窗口长度等于 $L$、窗口长度为 1，输入覆盖一维和三维张量。
- 输入是转置或带步长切片得到的非连续张量时，两个窗口函数的输出仍然正确。
- `windows_as_strided` 的输入是带存储偏移的连续张量时，输出与输入共享存储。修改输入后，输出中对应的元素同步变化。
- `conv1d_unfold` 的输出与 `F.conv1d` 一致，覆盖带偏置、不带偏置、`stride` 大于 1、卷积核长度等于 $L$。
- 源码检查：`windows_unfold` 调用 `unfold`，不调用 `as_strided`。`windows_as_strided` 调用 `as_strided`，不调用 `unfold`。`conv1d_unfold` 用两者之一取窗口，不调用 `F.conv1d` 等卷积算子。
- 源码检查：函数体里没有 `for`、`while`、推导式，也没有用 `map`、`filter`、`reduce` 或递归代替循环。被测函数调用的同文件辅助函数一并检查。
