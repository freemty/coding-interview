用 NumPy 实现点云平面拟合和法向估计的三个函数。平面用 $n \cdot x + d = 0$ 表示，$\lVert n \rVert = 1$，点 $x$ 到平面的距离为 $|n \cdot x + d|$。

**符号约定**。$(n, d)$ 与 $(-n, -d)$ 是同一个平面。`fit_plane_svd` 和 `ransac_plane` 返回的 $n$ 中绝对值最大的分量为正，$d$ 随之确定。

**最小二乘平面**。`fit_plane_svd(points)` 输入 $(K, 3)$ 的点（$K \ge 3$，不共线），返回使 $\sum_i (n \cdot x_i + d)^2$ 最小的 $(n, d)$：`n` 形状 $(3,)$，`d` 为浮点数。

**RANSAC 平面**。`ransac_plane(points, threshold, n_iters, rng)` 输入 $(N, 3)$ 的点，其中有一部分是离群点。`rng` 是 `np.random.Generator`，所有随机数都从它取，所以同一个种子结果相同。重复 `n_iters` 次：从点中随机取 3 个不同的点，求过这 3 点的平面，统计距离不大于 `threshold` 的点数；3 点重合或共线时这次采样作废。取内点数最多的候选平面，用它的全部内点调用 `fit_plane_svd` 得到精修平面 $(n, d)$。返回 `(n, d, inlier_mask)`，`inlier_mask` 是形状 $(N,)$ 的 `bool` 数组，为 $|n \cdot x_i + d| \le$ `threshold`（用精修平面计算）。题目保证至少有一次采样不退化。

**法向估计**。`estimate_normals(points, k, viewpoint=None)` 输入 $(N, 3)$ 的点，对每个点 $x_i$，取包括它自己在内、欧氏距离最近的 $k$ 个点（$3 \le k \le N$），求这 $k$ 个点的协方差矩阵，法向为最小特征值对应的单位特征向量。法向朝向视点 `viewpoint`（形状 $(3,)$，缺省为原点）：满足 $n_i \cdot (\text{viewpoint} - x_i) \ge 0$。返回形状 $(N, 3)$ 的单位法向。

所有函数不修改输入。

## 接口

```python
def fit_plane_svd(points) -> tuple[np.ndarray, float]                      # n (3,), d
def ransac_plane(points, threshold, n_iters, rng) -> tuple[np.ndarray, float, np.ndarray]
                                                                           # n (3,), d, inlier_mask (N,) bool
def estimate_normals(points, k, viewpoint=None) -> np.ndarray             # (N, 3)
```

## 要求

- `fit_plane_svd` 对精确平面上的点（含只有 3 个点）精确恢复 $(n, d)$（容差 $10^{-9}$），满足符号约定；带噪声时平方距离和不大于真实平面，也不大于对解做小扰动后的平面。
- 平面内点加标准差 0.003 的噪声、30% 离群点、`threshold=0.01`、`n_iters=100`：法向夹角误差小于 0.5°，$|d - d_{\text{true}}| < 0.005$；`inlier_mask` 等于用返回的平面按阈值计算的结果，与真实内外点标签的一致率不低于 97%，真实内点中被判为内点的不低于 98%。
- 离群点到平面的距离都大于 0.2、`threshold=0.05` 时，`inlier_mask` 与真实标签完全一致，返回的平面等于对真实内点调用 `fit_plane_svd` 的结果（容差 $10^{-9}$）。
- 同一个种子的 `rng` 两次调用结果完全相同。
- 点集中有大量重合点时跳过退化采样，计算中不出现除以零或无效运算（测试在 `np.errstate(divide="raise", invalid="raise")` 下运行），结果仍正确。
- `estimate_normals`：平面上的点得到真实法向（容差 $10^{-8}$），并朝向给定视点；单位球面上的点得到径向法向，缺省视点（原点）时指向球心；带噪声曲面上的结果与逐点计算的参考实现一致。
- 源码检查：不导入 `scipy`、`sklearn`、`open3d`；`estimate_normals`（含它调用的同文件辅助函数）里没有 `for`、`while`、推导式，也没有用 `map`、`filter`、`np.vectorize`、`np.apply_along_axis` 或递归代替循环。
