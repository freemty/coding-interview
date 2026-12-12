实现旋转矩阵和旋转向量（轴角）之间的互相转换，即 SO(3) 的指数映射和对数映射。

对旋转向量 $\omega \in \mathbb{R}^3$，记转角 $\theta = \lVert \omega \rVert$，反对称矩阵

$$
[\omega]_\times = \begin{pmatrix} 0 & -\omega_z & \omega_y \\ \omega_z & 0 & -\omega_x \\ -\omega_y & \omega_x & 0 \end{pmatrix} .
$$

**指数映射** `so3_exp` 返回 $R = \exp([\omega]_\times) = \sum_{n \ge 0} [\omega]_\times^n / n!$，即绕单位轴 $\omega / \theta$ 旋转 $\theta$ 的旋转矩阵。$\omega = 0$ 时返回单位阵。

**对数映射** `so3_log` 是它的逆：给定旋转矩阵 $R$，返回满足 $\exp([\omega]_\times) = R$ 且 $\lVert \omega \rVert \in [0, \pi]$ 的旋转向量。转角为 $\pi$ 时 $\omega$ 和 $-\omega$ 都满足条件，返回其中任意一个。

两个函数都支持批量输入：`so3_exp` 的输入形状为 $(\dots, 3)$，输出 $(\dots, 3, 3)$；`so3_log` 的输入形状为 $(\dots, 3, 3)$，输出 $(\dots, 3)$。输入是 float64。

## 接口

```python
def so3_exp(omega) -> np.ndarray   # (..., 3) -> (..., 3, 3)
def so3_log(R) -> np.ndarray       # (..., 3, 3) -> (..., 3)
```

## 要求

- `so3_exp` 与矩阵指数的幂级数结果一致（容差 $10^{-10}$），输出正交且行列式为 1，支持零个、一个和两个批量维。
- $\omega = 0$ 和 $\lVert \omega \rVert = 10^{-12}$ 时 `so3_exp` 不产生 NaN，结果正确。
- 转角在 $(0, \pi)$ 内随机取值时，`so3_log(so3_exp(ω))` 还原 $\omega$（容差 $10^{-9}$）。
- 转角为 $10^{-6}$、$10^{-9}$、0 时 `so3_log` 不产生 NaN，绝对误差不超过 $10^{-12}$。
- 转角为 $\pi - 10^{-6}$、$\pi - 10^{-9}$ 和 $\pi$ 时，`so3_log` 的转角误差不超过 $10^{-7}$，`so3_exp(so3_log(R))` 与 $R$ 的误差不超过 $10^{-8}$；转角为 $\pi - 10^{-6}$ 时还原的 $\omega$ 误差不超过 $10^{-6}$。
- 转角大于 $\pi$ 的旋转（例如 $\lVert \omega \rVert = 4$）取 log 后转角落在 $[0, \pi]$，且 exp 回去等于原矩阵。
- 源码检查：不导入 `scipy`；两个函数体里没有 `for`、`while`、推导式，也没有用 `map`、`filter`、`np.vectorize` 或递归代替循环。
