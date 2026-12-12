实现带 logits 的二分类交叉熵。

对每个元素，logit 为 $x$，目标为 $y \in [0, 1]$（允许软标签），$\sigma(x) = 1/(1+e^{-x})$。正样本权重为 $w$ 时，损失是

$$
\ell = -\big[\,w\,y\log\sigma(x) + (1-y)\log(1-\sigma(x))\,\big].
$$

不传 `pos_weight` 时 $w = 1$。`pos_weight` 的形状通常是 $(C,)$，沿最后一维广播，对应多标签分类里每个类别各自的权重。

## 接口

```python
def binary_cross_entropy_with_logits(logits, target, pos_weight=None, reduction="mean") -> torch.Tensor
```

- `logits`、`target`：同形状 $(\dots)$ 的浮点张量。
- `pos_weight`：`None`，或可广播到 `logits` 的张量（通常形状为 $(C,)$）。
- `reduction="none"` 时返回与 `logits` 同形状的逐元素损失，`"sum"` 返回总和，`"mean"` 返回平均。

## 要求

- 硬标签和软标签下，三种 reduction 的输出都与 `F.binary_cross_entropy_with_logits` 一致。
- logits 达到 $\pm 1000$ 时，逐元素损失都是有限值，并与内置实现一致。
- 带 `pos_weight` 时，`"mean"` 和 `"none"` 两种 reduction 的损失都与内置实现一致。
- 运行时不调用 `F.binary_cross_entropy_with_logits`、`F.binary_cross_entropy`、`torch.binary_cross_entropy_with_logits` 和 `nn.BCEWithLogitsLoss`。
