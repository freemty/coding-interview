用 NumPy 实现 K-means 聚类（Lloyd 算法）和 k-means++ 初始化。

**K-means**。输入样本 `X` 形状为 $(N, D)$，初始中心 `init_centers` 形状为 $(k, D)$，均为浮点数组。记当前中心为 $c_1, \dots, c_k$，一轮迭代包括两步：

1. 分配：每个样本分到平方欧氏距离最近的中心，
$$
\ell_i = \arg\min_{j} \lVert x_i - c_j \rVert_2^2 ,
$$
距离并列时取下标最小的中心。
2. 更新：每个中心换成分到它的样本的均值。没有分到任何样本的空簇保留原来的中心。

记更新前后中心位移的最大值为 $\delta = \max_j \lVert c_j^{\text{new}} - c_j \rVert_2$。每轮更新后若 $\delta \le$ `tol` 就停止，否则继续，最多迭代 `n_iters` 轮。返回最终的中心 `centers`，形状 $(k, D)$，以及每个样本到最终中心的分配结果 `labels`，形状 $(N,)$，整数类型，分配规则同第 1 步。函数不修改传入的 `init_centers`。

**k-means++ 初始化**。`kmeans_pp_init(X, k, rng)` 从 `X` 的行中依次选出 $k$ 个中心：第一个中心在 $N$ 个样本中等概率选取；之后每一步，样本 $x_i$ 被选中的概率正比于 $D(x_i)^2$，$D(x_i)$ 是 $x_i$ 到已选中心的最近欧氏距离。返回形状 $(k, D)$ 的数组，第 $t$ 行是第 $t$ 个选出的中心。`rng` 是 `np.random.Generator`，函数只用它产生随机数。`X` 中不同的点少于 $k$ 个时抛出 `ValueError`。

## 接口

```python
def kmeans(X, k, init_centers, n_iters=100, tol=1e-6) -> tuple[np.ndarray, np.ndarray]
    # 返回 (centers (k, D), labels (N,))
def kmeans_pp_init(X, k, rng: np.random.Generator) -> np.ndarray   # (k, D)
```

## 要求

- 在 $k = 3, 5, 8$ 的随机数据上，`centers` 与朴素参考实现在 $10^{-9}$ 以内一致，`labels` 完全一致，`init_centers` 不被修改。
- 手算小例子：距离并列时分到下标小的中心，空簇保留原中心，`n_iters=1` 只迭代一轮，`labels` 对应返回的中心。
- `tol=np.inf` 时第一轮后即停止，结果与 `n_iters=1` 相同；`tol=0` 迭代到收敛后，每个中心等于其簇内样本的均值，三团分得开的数据被完整分开。
- `kmeans_pp_init` 返回 `X` 中 $k$ 个不同的点，重复点很多时也不会重复选；相同种子的 `rng` 给出相同结果；不同的点少于 $k$ 个时抛出 `ValueError`。
- 一维 4 个点、$k=3$ 重复 6000 次，各有序选择序列的频率与理论概率相差小于 0.02。
- 源码检查：`kmeans` 和 `kmeans_pp_init` 连同它们调用的同文件辅助函数，各自至多一个 `for` 或 `while`（迭代本身或逐个选中心的循环），没有推导式，也不用 `map`、`filter`、`reduce`、`np.apply_along_axis`、`np.vectorize` 代替循环。
