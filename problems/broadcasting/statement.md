用广播计算两组向量之间的两两欧氏距离矩阵和两两 cosine similarity 矩阵。

**两两距离矩阵**。输入 `x` 的形状为 $(\dots, N, D)$，`y` 的形状为 $(\dots, M, D)$，两者的批量维形状相同。$N$ 和 $M$ 是两组向量的个数，$D$ 是向量维度。输出形状为 $(\dots, N, M)$，第 $(i, j)$ 个元素为

$$
d_{ij} = \lVert x_i - y_j \rVert_2 = \sqrt{\sum_{k=1}^{D} (x_{ik} - y_{jk})^2} .
$$

**cosine similarity 矩阵**。输入形状与距离矩阵相同，输出形状为 $(\dots, N, M)$，第 $(i, j)$ 个元素为

$$
s_{ij} = \frac{x_i \cdot y_j}{\max(\lVert x_i \rVert_2, \epsilon)\,\max(\lVert y_j \rVert_2, \epsilon)} ,
$$

其中 $\epsilon$ 是参数 `eps`，默认 $10^{-8}$。按这一定义，零向量与任何向量的相似度为 0。这一定义与 `F.cosine_similarity` 的行为相同。

## 接口

```python
def pairwise_distances(x, y) -> torch.Tensor                    # (..., N, M)
def cosine_similarity_matrix(x, y, eps=1e-8) -> torch.Tensor    # (..., N, M)
```

## 要求

- `pairwise_distances` 的输出与 `torch.cdist` 一致，覆盖 $N \ne M$、一个和两个批量维。
- `x` 与自身的距离矩阵对称、非负、对角线为 0（float64，容差 $10^{-6}$）。
- float32 输入中存在重复的点时，输出中不能出现 NaN 或负数，并与 float64 下的 `torch.cdist` 在 $10^{-2}$ 以内一致。
- `cosine_similarity_matrix` 的输出与 `F.cosine_similarity` 加广播的结果一致，取值在 $[-1, 1]$。
- 零向量的相似度为 0 且不产生 NaN，同向和方向相反的向量的相似度分别为 1 和 -1，`eps` 参数生效。
- 源码检查：不调用 `torch.cdist`、`torch.pdist`、`F.pairwise_distance`、`F.cosine_similarity`。允许使用 `@` 和 `torch.matmul`。
- 源码检查：函数体里没有 `for`、`while`、推导式，也没有用 `map`、`filter`、`reduce` 或递归代替循环。被测函数调用的同文件辅助函数一并检查。
