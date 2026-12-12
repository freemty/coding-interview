用 PyTorch 张量运算实现二维最大池化（MaxPool）和平均池化（AvgPool）。

输入 $x$ 的形状为 $(N, C, H, W)$。池化对每个样本的每个通道单独进行。一个 $k_H\times k_W$ 的窗口以步长 `stride` 在输入平面上滑动，每个窗口位置产生一个输出元素。`kernel_size`、`stride`、`padding` 可以是整数，也可以是 (高度方向, 宽度方向) 二元组。`stride` 为 `None` 时取 `kernel_size`。输出高度为

$$
H_\text{out} = \left\lfloor \frac{H + 2\,\text{padding} - k_H}{\text{stride}} \right\rfloor + 1
$$

式中的 padding、stride 都取高度方向的值，宽度 $W_\text{out}$ 的计算方式相同。

MaxPool 输出每个窗口内的最大值。填充位置的值视为 $-\infty$。MaxPool 还要给出每个窗口最大值的位置（argmax），记为展平下标 $h\cdot W + w$，其中 $h$、$w$ 是最大值在未填充输入上的行号和列号。这些下标组成 int64 张量 `indices`，形状与输出相同。

AvgPool 输出每个窗口内元素的平均值。填充位置按 0 计入，除数固定为 $k_Hk_W$，对应 `F.avg_pool2d` 的默认参数 `count_include_pad=True`。

## 接口

```python
def max_pool2d(x, kernel_size, stride=None, padding=0, return_indices=False)
# x: (N, C, H, W)；kernel_size、stride、padding: int 或二元组；stride 为 None 时取 kernel_size
# return_indices=False 时返回 out；return_indices=True 时返回 (out, indices)
# out 和 indices 的形状都是 (N, C, H_out, W_out)，indices 为 int64

def avg_pool2d(x, kernel_size, stride=None, padding=0) -> torch.Tensor  # 返回 (N, C, H_out, W_out)
```

## 要求

- MaxPool 的输出和 `indices` 与 `F.max_pool2d(return_indices=True)` 一致，`indices` 为 int64。单测覆盖默认步长、窗口重叠（步长小于窗口）、填充、非方形窗口和二元组参数。
- AvgPool 的输出与 `F.avg_pool2d` 一致，覆盖的参数组合与 MaxPool 相同。
- 不调用 `F.max_pool2d`、`F.avg_pool2d`、`nn.MaxPool2d`、`nn.AvgPool2d` 等内置池化函数。
