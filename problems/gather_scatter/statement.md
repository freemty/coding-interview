用 `gather` 和 `scatter` 实现语言模型训练中的两个操作：取出每个位置目标 token 的对数概率，以及把类别下标转成 one-hot 编码。

**目标 token 的 log-prob**。`logits` 的形状为 $(\dots, V)$，$V$ 是词表大小。`targets` 的形状为 $(\dots)$，每个元素是一个 token 下标。输出形状为 $(\dots)$，第 $t$ 个位置的输出为

$$
\log p_t = \log \mathrm{softmax}(z_t)_{y_t} = z_{t, y_t} - \log \sum_{v=1}^{V} \exp(z_{t,v}) ,
$$

其中 $z_t$ 是第 $t$ 个位置的 logits 向量，$y_t$ 是该位置的目标 token 下标。`targets` 中等于 `ignore_index` 的位置不参与计算，输出为 0。

**one-hot 编码**。`indices` 的形状为 $(\dots)$，取值在 $[0, C)$，$C$ 是类别数 `num_classes`。输出形状为 $(\dots, C)$，dtype 为 int64，在 `indices` 指向的类别上为 1，其余为 0。

## 接口

```python
def token_log_probs(logits, targets, ignore_index=-100) -> torch.Tensor  # (...)
def one_hot(indices, num_classes) -> torch.Tensor                        # (..., num_classes), int64
```

## 要求

- `token_log_probs` 的输出与 `-F.cross_entropy(..., reduction="none")` 一致，`logits` 可以有任意个前导维。
- `targets` 等于 `ignore_index` 的位置输出 0，覆盖默认值 -100 和自定义值。输出中不能出现 NaN。
- `logits` 幅值达到 $10^4$ 时输出仍为有限值，并与参考实现一致。
- `one_hot` 的输出与 `F.one_hot` 完全相同，dtype 为 int64，覆盖一维到三维的 `indices` 和类别数大于最大下标的情况。
- 源码检查：`token_log_probs` 调用 `gather`（或 `torch.take_along_dim`），不调用 `cross_entropy`、`nll_loss`。
- 源码检查：`one_hot` 调用 `scatter` 系列方法，不调用 `F.one_hot`、`torch.eye`。
- 源码检查：两个函数体里都没有 `for`、`while`、推导式，也没有用 `map`、`filter`、`reduce` 或递归代替循环。被测函数调用的同文件辅助函数一并检查。
