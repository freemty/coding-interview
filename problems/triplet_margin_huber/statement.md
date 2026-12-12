实现三个分段定义的损失函数：triplet loss、margin ranking loss 和 Huber loss。

**Triplet loss.** 一个三元组包含 anchor $a$、与 anchor 同类的 positive $p$、不同类的 negative $n$，形状都是 $(N, D)$。距离为 $d(x, y) = \lVert x - y + \epsilon\rVert_2$，小常数 $\epsilon$ 加在差向量的每个分量上，与 `F.pairwise_distance` 一致。逐样本损失是

$$
\ell = \max\big(0,\; d(a,p) - d(a,n) + m\big),
$$

其中 $m$ 是 margin。

**Margin ranking loss.** 给定两个分数 $x_1$、$x_2$ 和标签 $y\in\{+1,-1\}$。$y=+1$ 表示 $x_1$ 应当大于 $x_2$，$y=-1$ 相反。逐元素损失是

$$
\ell = \max\big(0,\; -y\,(x_1 - x_2) + m\big).
$$

**Huber loss.** 残差 $r = \text{input} - \text{target}$，阈值为 $\delta$：

$$
\ell = \begin{cases}
\tfrac{1}{2} r^2, & |r| \le \delta,\\[2pt]
\delta\,\big(|r| - \tfrac{1}{2}\delta\big), & |r| > \delta.
\end{cases}
$$

三个函数按 `reduction`（`"none"`、`"sum"`、`"mean"`）汇总逐元素损失。

## 接口

```python
def triplet_margin_loss(anchor, positive, negative, margin=1.0, eps=1e-6, reduction="mean") -> torch.Tensor
def margin_ranking_loss(x1, x2, y, margin=0.0, reduction="mean") -> torch.Tensor
def huber_loss(input, target, delta=1.0, reduction="mean") -> torch.Tensor
```

- `triplet_margin_loss`：`anchor`、`positive`、`negative` 形状 $(N, D)$，`margin`、`eps` 是 Python 数值。`reduction="none"` 时返回形状 $(N,)$ 的逐样本损失。
- `margin_ranking_loss`：`x1`、`x2`、`y` 同形状 $(\dots)$，`y` 取 $\pm 1$。`reduction="none"` 时返回同形状的逐元素损失。
- `huber_loss`：`input`、`target` 同形状 $(\dots)$。`reduction="none"` 时返回同形状的逐元素损失。
- 三个函数在 `reduction="sum"` 时返回总和，`"mean"` 时返回平均。

## 要求

- triplet loss 在三种 margin 和三种 reduction 下，输出都与 `F.triplet_margin_loss` 一致。
- margin 的作用：负样本比正样本远出 margin 以上时，损失为 0。排序正确但差距不足 margin 时，损失等于差额。margin 为 0 时只有排序错误的三元组有损失。
- margin ranking loss 在两种 margin 和三种 reduction 下，输出都与 `F.margin_ranking_loss` 一致。排序正确且差距超过 margin 的样本损失为 0，其余样本的损失等于 $m - y\,(x_1 - x_2)$。
- Huber loss 在三种 $\delta$ 和三种 reduction 下，输出都与 `F.huber_loss` 一致。
- Huber loss 在 $|r|\le\delta$ 内等于 $\tfrac{1}{2}r^2$，在外侧等于 $\delta\,(|r| - \tfrac{1}{2}\delta)$，在 $|r|=\delta$ 处连续。除以 $\delta$ 后与 `F.smooth_l1_loss(beta=δ)` 一致。
- 运行时不调用 `F.triplet_margin_loss`、`F.margin_ranking_loss`、`F.huber_loss`、`F.smooth_l1_loss`、`F.pairwise_distance`，不调用 `torch.triplet_margin_loss`、`torch.margin_ranking_loss`、`torch.pairwise_distance`，也不使用 `nn.TripletMarginLoss`、`nn.MarginRankingLoss`、`nn.HuberLoss`、`nn.SmoothL1Loss`、`nn.PairwiseDistance`。
