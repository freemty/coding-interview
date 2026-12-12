实现多分类交叉熵损失。输入是未归一化的 logits，类别在最后一维。

对一个位置，logits 为 $z \in \mathbb{R}^C$（$C$ 是类别数），真实类别为 $y$，softmax 概率为 $p_c = e^{z_c}/\sum_{j} e^{z_j}$。不带平滑的损失是 $-\log p_y$。

label smoothing 系数为 $\varepsilon$ 时，目标分布从 one-hot 改为 $(1-\varepsilon)\,\text{one-hot}(y) + \varepsilon/C$，损失是对这个目标分布的交叉熵：

$$
\ell = (1-\varepsilon)\,(-\log p_y) + \varepsilon\cdot\frac{1}{C}\sum_{c=1}^{C}\big(-\log p_c\big).
$$

目标值等于 `ignore_index` 的位置不参与损失。这类位置通常对应语言模型里的 padding 或 prompt token。

## 接口

```python
def cross_entropy(logits, target, ignore_index=-100, label_smoothing=0.0, reduction="mean") -> torch.Tensor
```

- `logits`：形状 $(\dots, C)$ 的浮点张量，类别在最后一维。
- `target`：形状 $(\dots)$ 的 int64 类别下标，可以包含 `ignore_index`。
- 返回值：`reduction="none"` 时形状为 $(\dots)$，被忽略的位置为 0。`"sum"` 时为总和标量。`"mean"` 时为未忽略位置的平均（标量）。

## 要求

- 三种 reduction 的结果与 `F.cross_entropy` 一致。比较时把 logits 展平为 $(N, C)$，target 展平为 $(N,)$。
- logits 达到 $\pm 10^4$ 时，逐位置损失和平均损失都是有限值，并与 `F.cross_entropy` 一致。
- `label_smoothing` 的结果与 `F.cross_entropy(label_smoothing=...)` 一致。
- `ignore_index` 的位置不计入损失，也不计入 mean 的分母。`reduction="none"` 时这些位置的损失为 0。
- `ignore_index` 和 label smoothing 同时使用时，三种 reduction 的损失都与 `F.cross_entropy` 一致。
- 源码里使用 `torch.logsumexp`，运行时不调用 `F.cross_entropy`、`F.nll_loss`、`F.log_softmax`、`torch.log_softmax` 和 `Tensor.log_softmax`。
