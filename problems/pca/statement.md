用 NumPy 实现主成分分析（PCA）。

输入 `X` 形状为 $(N, D)$，$N \ge 2$，每行是一个样本。记样本均值为 $\bar{x}$，中心化后的数据为 $X_c = X - \bar{x}$，样本协方差矩阵为

$$
\Sigma = \frac{1}{N-1} X_c^\top X_c .
$$

设 $\Sigma$ 的特征值按降序排列为 $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_D$，对应的单位特征向量为 $v_1, \dots, v_D$。取前 $K$ 个（$K$ 为参数 `n_components`，$1 \le K \le \min(N, D)$，否则抛出 `ValueError`），返回：

- `components`：形状 $(K, D)$，第 $j$ 行为 $v_j$。符号约定：每一行中绝对值最大的分量为正，绝对值并列时看下标最小的那个。
- `explained_variance`：形状 $(K,)$，第 $j$ 个元素为 $\lambda_j$。
- `X_proj`：形状 $(N, K)$，等于 $X_c \cdot \text{components}^\top$。

测试数据保证前 $K$ 个特征值互不相同。函数不修改输入。

## 接口

```python
def pca(X, n_components) -> tuple[np.ndarray, np.ndarray, np.ndarray]
    # 返回 (components (K, D), explained_variance (K,), X_proj (N, K))
```

## 要求

- 三个输出与协方差矩阵特征分解的参考实现一致，覆盖 $N > D$、$K = D$ 和 $N < D$ 的情形，输入不被修改。
- `components` 的行两两正交且为单位向量，`explained_variance` 非负、降序，`X_proj` 各列的样本方差（分母 $N-1$）等于 `explained_variance`，各列互不相关。
- $K = D$ 时 $X_\text{proj} \cdot \text{components} + \bar{x}$ 无损重建 $X$；$K < D$ 时重建误差的平方和等于 $(N-1)\sum_{j>K} \lambda_j$。
- 符号约定成立；$X$ 整体平移后三个输出不变；$X$ 取反后 `components` 和 `explained_variance` 不变，`X_proj` 取反。
- `n_components` 为 0 或大于 $\min(N, D)$ 时抛出 `ValueError`。
