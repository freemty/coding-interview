实现对比学习里的 InfoNCE 损失和 CLIP 的对称损失。

一个 batch 里有 $N$ 对样本 $(q_i, k_i)$，例如同一张图的两个增强视图，或者一张图和它的文字描述。对第 $i$ 个 query，$k_i$ 是正样本，batch 内其余 $N-1$ 个 key 是负样本。

先对每个向量做 L2 归一化，$\hat{q}_i = q_i/\lVert q_i\rVert_2$，$\hat{k}_j = k_j/\lVert k_j\rVert_2$。再计算形状为 $(N, N)$ 的相似度矩阵，第 $i$ 行第 $j$ 列为

$$
S_{ij} = \frac{\hat{q}_i^{\top}\hat{k}_j}{\tau},
$$

其中 $\tau > 0$ 是温度。正样本位于对角线上。InfoNCE 是对 $S$ 按行做的交叉熵，标签为 $0,1,\dots,N-1$：

$$
\mathcal{L}_{\text{InfoNCE}}(q, k) = -\frac{1}{N}\sum_{i=1}^{N}\log\frac{\exp(S_{ii})}{\sum_{j=1}^{N}\exp(S_{ij})}.
$$

CLIP 的 $q$ 是图像特征，$k$ 是文本特征。按行做交叉熵对应每张图在 $N$ 段文本中找到自己的描述，按列做交叉熵（对 $S^{\top}$ 按行做）对应每段文本在 $N$ 张图中找到自己的图。CLIP 损失取两者的平均。

`temperature` 可以是 Python 数值，也可以是 0 维张量（CLIP 中温度是可学习参数）。

## 接口

```python
def info_nce(query, key, temperature=0.07) -> torch.Tensor
def clip_loss(image_features, text_features, temperature=0.07) -> torch.Tensor
```

- `query`、`key`、`image_features`、`text_features`：形状 $(N, D)$ 的浮点张量，同一下标的两行互为正样本。
- `temperature`：Python 数值，或 0 维张量。
- 两个函数都返回标量（对 $N$ 个样本取平均）。

## 要求

- `info_nce` 在三种温度下与上面的定义一致。
- 把每个输入向量乘以任意正数，两个损失都不变。
- `clip_loss` 等于按行和按列两次交叉熵的平均。交换图像和文本后 `clip_loss` 不变，`info_nce` 的结果会改变。
- 所有向量相同时，两个损失都等于 $\log N$。$N$ 个向量两两正交且 query 与 key 完全对齐时，损失等于 $\log\big(1 + (N-1)e^{-1/\tau}\big)$。
- 温度是 0 维张量时，两个函数的输出与参考实现一致。
