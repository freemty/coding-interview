实现 focal loss 的两个版本：RetinaNet 使用的 sigmoid 版本（逐元素二分类，也适用于多标签），和多分类的 softmax 版本。

focal loss 在交叉熵前面乘一个调制因子 $(1-p_t)^\gamma$：

$$
\mathrm{FL} = -\,\alpha_t\,(1-p_t)^{\gamma}\,\log p_t,
$$

其中 $p_t$ 是模型给真实类别的概率，$\gamma \ge 0$ 是聚焦参数，$\alpha_t$ 是类别权重。$p_t$ 接近 1 的易分样本，调制因子接近 0，损失被压低。$p_t$ 小的难分样本，损失基本保留。

**sigmoid 版本.** 每个元素有一个 logit $x$ 和目标 $y \in \{0, 1\}$，$p=\sigma(x)$。

$$
p_t = p\,y + (1-p)(1-y),\qquad \alpha_t = \alpha\,y + (1-\alpha)(1-y).
$$

`alpha < 0` 表示不加权重（$\alpha_t = 1$）。这个版本与 `torchvision.ops.sigmoid_focal_loss` 的定义一致。

**softmax 版本.** logits 形状为 $(N, C)$，target 形状为 $(N,)$，$p_t$ 是 softmax 概率在真实类别上的值。`alpha` 是形状为 $(C,)$ 的逐类别权重，$\alpha_t$ 取真实类别对应的那一项。`alpha=None` 表示不加权重。

## 接口

```python
def sigmoid_focal_loss(logits, targets, alpha=0.25, gamma=2.0, reduction="mean") -> torch.Tensor
def softmax_focal_loss(logits, target, gamma=2.0, alpha=None, reduction="mean") -> torch.Tensor
```

- `sigmoid_focal_loss`：`logits`、`targets` 是同形状 $(\dots)$ 的浮点张量，`targets` 取 0 或 1。`alpha` 是 Python 数值，小于 0 表示不加权重。`reduction="none"` 返回形状 $(\dots)$。
- `softmax_focal_loss`：`logits` 形状 $(N, C)$，`target` 形状 $(N,)$、int64。`alpha` 为 `None` 或形状 $(C,)$ 的张量。`reduction="none"` 返回形状 $(N,)$。
- 两个函数的 `reduction` 取 `"none"`、`"sum"`、`"mean"`，后两者返回标量，`"mean"` 除以元素个数。

## 要求

- $\gamma=0$ 且不加 $\alpha$ 时，sigmoid 版本与 `F.binary_cross_entropy_with_logits` 一致，softmax 版本与 `F.cross_entropy` 一致。
- sigmoid 版本在几组 $(\alpha, \gamma)$ 和三种 reduction 下，输出都与 torchvision 的公式一致。
- softmax 版本带逐类别 $\alpha$ 时，输出与公式一致。$\gamma=0$ 时逐样本损失等于 `F.cross_entropy(weight=alpha, reduction="none")`。
- focal loss 与交叉熵之比等于 $(1-p_t)^\gamma$。$p_t$ 为 0.9、0.5、0.1 时，$\gamma=2$ 的比值依次为 0.01、0.25、0.81。
- sigmoid 版本中正样本乘 $\alpha$，负样本乘 $1-\alpha$。
- logits 达到 $\pm 200$ 时，两个版本的损失都是有限值，并与公式一致。
