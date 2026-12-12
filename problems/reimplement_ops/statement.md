不调用对应的内置算子，重新实现 `torch.repeat_interleave`、`torch.topk` 和 `torch.cumsum`。

**repeat_interleave**。沿维度 `dim` 把第 $i$ 个切片连续重复 $r_i$ 次，$r_i$ 是 `repeats` 的第 $i$ 个元素。`repeats` 可以是整数（所有切片重复相同次数），也可以是长度等于 `x.shape[dim]` 的一维 int64 张量，元素可以为 0。`dim` 为 None 时先把 `x` 展平成一维再重复。输出沿 `dim` 的长度为 $\sum_i r_i$，dtype 与 `x` 相同。例如 `x = [a, b, c]`、`repeats = [2, 0, 3]` 时输出为 `[a, a, c, c, c]`。

**topk**。沿维度 `dim` 取最大的 $k$ 个元素，按从大到小排列，返回取值 `values` 和它们在 `dim` 上的下标 `indices`。`largest=False` 时取最小的 $k$ 个，按从小到大排列。取值相同的元素中，下标小的排在前面。输出形状为把 `x` 的 `dim` 维长度换成 $k$。

**cumsum**。沿维度 `dim` 求前缀和：

$$
\text{out}_i = \sum_{j=0}^{i} x_j ,
$$

其中下标 $i$、$j$ 都沿 `dim` 计数，其余维度保持不变。浮点输入保持原 dtype，整数和布尔输入返回 int64，与 `torch.cumsum` 相同。

## 接口

```python
def repeat_interleave(x, repeats, dim=None) -> torch.Tensor
# repeats: int 或一维 int64 张量；返回 x 沿 dim 长度变为 sum(repeats) 的张量，dim 为 None 时返回一维张量

def topk(x, k, dim=-1, largest=True) -> tuple[torch.Tensor, torch.Tensor]
# 返回 (values, indices)，形状都是 x 把 dim 维长度换成 k；indices 为 int64

def cumsum(x, dim) -> torch.Tensor
# 返回与 x 同形状的张量
```

## 要求

- `repeat_interleave` 与 `torch.repeat_interleave` 完全相同，覆盖整数 `repeats`、张量 `repeats`（含 0 次）、`dim` 为 None、0、1、-1，dtype 保持不变。
- 取值互不相同时，`topk` 的 `values` 和 `indices` 与 `torch.topk(sorted=True)` 完全相同，覆盖多种 `dim`、$k=1$、$k$ 等于维长和 `largest=False`。
- 存在相同取值时，`topk` 的 `values` 与 `torch.topk` 相同，`indices` 中取值相同的元素按下标从小到大排列（与稳定排序的结果相同）。整数输入同样支持。
- `cumsum` 的浮点结果与 `torch.cumsum` 一致（容差 $10^{-5}$），dtype 不变。整数和布尔输入的结果完全相同，dtype 为 int64。
- 源码检查：三个函数都不调用 `repeat_interleave`、`topk`、`cumsum`、`cumprod`、`logcumsumexp`、`cumulative_trapezoid`，也不调用 `sort`、`argsort`、`msort`、`kthvalue` 等排序算子。三个函数之间可以互相调用。
- 源码检查：函数体里没有 `for`、`while`、推导式，也没有用 `map`、`filter`、`reduce` 或递归代替循环。被测函数调用的同文件辅助函数一并检查。
