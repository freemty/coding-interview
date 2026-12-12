实现三个刚体变换相关的函数。

**点云配准**。给定 $N$ 对对应点 $p_i, q_i \in \mathbb{R}^3$（`P`、`Q` 的形状为 $(N, 3)$）和非负权重 $w_i$（`weights` 形状 $(N,)$，缺省时全为 1），求旋转 $R \in SO(3)$ 和平移 $t \in \mathbb{R}^3$ 使

$$
\sum_{i=1}^{N} w_i \lVert R p_i + t - q_i \rVert^2
$$

最小。$R$ 必须是行列式为 $+1$ 的旋转矩阵，不能是反射。题目保证有效点（权重为正的点）不少于 3 个且不共线，解唯一。

**齐次变换求逆**。`T` 形状为 $(\dots, 4, 4)$，每个都是刚体变换 $\begin{pmatrix} R & t \\ 0 & 1 \end{pmatrix}$，返回它们的逆。

**变换点**。`T` 形状为 $(4, 4)$，`X` 形状为 $(N, 3)$，返回 $R x_i + t$，形状 $(N, 3)$。

## 接口

```python
def rigid_align(P, Q, weights=None) -> tuple[np.ndarray, np.ndarray]   # R (3, 3), t (3,)
def invert_transform(T) -> np.ndarray                                  # (..., 4, 4)
def transform_points(T, X) -> np.ndarray                               # (N, 3)
```

## 要求

- 无噪声时精确恢复随机的 $R$ 和 $t$（容差 $10^{-9}$），包括只有 3 个点、所有点共面的情形。
- 有噪声时目标函数值不大于真实 $(R, t)$ 的目标函数值，也不大于对解做小扰动后的目标函数值。
- `Q` 是 `P` 的镜像（行列式为 $-1$ 的变换）时，返回的 $R$ 仍是行列式为 $+1$ 的旋转。
- 权重为 0 的点不影响结果：一半的点被替换成离群点并给权重 0 时，仍精确恢复 $R$、$t$。
- `invert_transform` 支持批量输入，与原变换相乘得到单位阵；源码检查：不调用 `np.linalg.inv`、`pinv`、`solve`。
- `transform_points` 与齐次坐标乘法结果一致。
