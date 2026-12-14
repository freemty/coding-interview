用 NumPy 实现点到点 ICP（Iterative Closest Point），把源点云 `src`（形状 $(N, 3)$）配准到目标点云 `dst`（形状 $(M, 3)$）。两片点云之间没有给定对应关系，顺序任意，也可能只有一部分重叠。

**最近邻**。`nearest_neighbor(src, dst)` 对每个源点 $s_i$ 返回 `dst` 中欧氏距离最近的点的下标 `idx[i]`（整数，形状 $(N,)$）和这个距离 `dist[i]`（形状 $(N,)$）。

**最小二乘刚体变换**。`best_fit_transform(P, Q)` 给定 $K$ 对对应点 $p_i, q_i$（形状都是 $(K, 3)$），返回使 $\sum_i \lVert R p_i + t - q_i \rVert^2$ 最小的旋转 $R$（$3 \times 3$，行列式为 $+1$，不能是反射）和平移 $t$（形状 $(3,)$）。

**ICP**。维护当前估计 $(R, t)$，初值为 `R0`、`t0`，缺省时分别为单位阵和零向量。每轮迭代：

1. 用当前 $(R, t)$ 变换全部源点，对每个变换后的源点求 `dst` 中的最近邻和距离。
2. 剔除错误对应：给了 `max_dist` 时，去掉距离大于 `max_dist` 的点对；给了 `trim_ratio` 时，在剩下的 $n$ 对中只保留距离最小的 $\lceil \texttt{trim\_ratio} \cdot n \rceil$ 对。两者都给时先按 `max_dist` 剔除，再按 `trim_ratio` 保留。
3. 用保留的点对（原始源点 $s_i$ 和它的最近邻）求最小二乘刚体变换，作为新的 $(R, t)$。

记第 $j$ 轮第 2 步保留的点对的平均距离为 $e_j$。从第 2 轮起，若 $|e_j - e_{j-1}| <$ `tol` 则在这一轮更新 $(R, t)$ 后停止；否则最多执行 `max_iter` 轮。

返回 `(R, t, info)`。$(R, t)$ 是把 `src` 变到 `dst` 的总变换，即 $R s_i + t$ 与 `dst` 对齐。`info` 是字典，至少包含：

- `"n_iter"`：实际执行的轮数（整数）。
- `"mean_error"`：用返回的 $(R, t)$ 变换源点，求最近邻，按同样的规则剔除后，保留点对的平均距离（浮点数）。

题目保证每轮保留的点对不少于 3 对且不共线。

## 接口

```python
def nearest_neighbor(src, dst) -> tuple[np.ndarray, np.ndarray]        # idx (N,) 整数, dist (N,)
def best_fit_transform(P, Q) -> tuple[np.ndarray, np.ndarray]          # R (3, 3), t (3,)
def icp(src, dst, R0=None, t0=None, max_iter=50, tol=1e-8,
        max_dist=None, trim_ratio=None) -> tuple[np.ndarray, np.ndarray, dict]
```

## 要求

- `nearest_neighbor` 的下标和距离与逐点暴力搜索一致；点与自身的距离为 0。
- `best_fit_transform` 在无噪声的已知对应上精确恢复 $R$、$t$（容差 $10^{-9}$）；`Q` 是 `P` 的镜像时返回的仍是行列式为 $+1$ 的旋转。
- 曲面点云乱序、加标准差 0.003 的噪声、转角 15° 时，从单位变换出发收敛到真值：旋转误差小于 0.2°，平移误差小于 0.005。
- 两片点云各自裁掉一侧，重叠约 55%–60%：不剔除时旋转误差大于 3°；`trim_ratio=0.5` 时，或从偏离真值 2° 的初值出发、`max_dist=0.03` 时，旋转误差小于 0.2°，平移误差小于 0.005。
- 转角 120° 时，给出偏离真值约 4° 的初值 `R0`、`t0` 也能收敛到真值。
- `max_iter=1` 和 `max_iter=2`（`tol=0`）时的结果与按上面定义手动迭代一致，`info` 的两个字段符合定义。
- 返回的 $R$ 都是行列式为 $+1$ 的正交阵。
- 源码检查：不导入 `scipy`、`sklearn`、`open3d`；`nearest_neighbor`（含它调用的同文件辅助函数）里没有 `for`、`while`、推导式，也没有用 `map`、`filter`、`np.vectorize`、`np.apply_along_axis` 或递归代替循环。
