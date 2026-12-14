实现三种旋转表示之间的转换：旋转矩阵 $R \in SO(3)$、单位四元数 $q = (w, x, y, z)$ 和 6D 表示（Zhou et al., *On the Continuity of Rotation Representations in Neural Networks*, CVPR 2019）。所有函数都支持任意个批量维，输入是 float64。

**四元数到旋转矩阵** `quat_to_rotmat`：输入形状 $(\dots, 4)$，按 $(w, x, y, z)$ 排列，Hamilton 约定，不一定是单位长度（保证非零），先归一化。单位四元数对应的旋转矩阵为

$$
R(q) = \begin{pmatrix}
1 - 2(y^2 + z^2) & 2(xy - wz) & 2(xz + wy) \\
2(xy + wz) & 1 - 2(x^2 + z^2) & 2(yz - wx) \\
2(xz - wy) & 2(yz + wx) & 1 - 2(x^2 + y^2)
\end{pmatrix} .
$$

输出形状 $(\dots, 3, 3)$。$q$ 和 $-q$ 给出同一个矩阵。

**旋转矩阵到四元数** `rotmat_to_quat`：输入形状 $(\dots, 3, 3)$ 的旋转矩阵，返回满足 $R(q) = R$ 的单位四元数，形状 $(\dots, 4)$。约定 $w \ge 0$；$w = 0$（转角恰为 $180°$）时 $q$ 和 $-q$ 都满足约定，返回其中任意一个。对所有转角（包括接近和等于 $180°$）都要求结果精确。

**6D 表示到旋转矩阵** `rot6d_to_rotmat`：输入 $x \in \mathbb{R}^6$，形状 $(\dots, 6)$。记 $a_1 = x_{0:3}$、$a_2 = x_{3:6}$，它们是旋转矩阵前两列的未归一化估计（保证 $a_1 \ne 0$ 且 $a_1, a_2$ 不共线）。输出

$$
b_1 = \frac{a_1}{\lVert a_1 \rVert}, \quad
b_2 = \frac{a_2 - (b_1^\top a_2)\, b_1}{\lVert a_2 - (b_1^\top a_2)\, b_1 \rVert}, \quad
b_3 = b_1 \times b_2, \quad
R = \begin{pmatrix} b_1 & b_2 & b_3 \end{pmatrix} ,
$$

即 $b_1, b_2, b_3$ 依次是 $R$ 的第 0、1、2 **列**，输出形状 $(\dots, 3, 3)$。

**旋转矩阵到 6D 表示** `rotmat_to_rot6d`：返回 $R$ 的第 0 列和第 1 列拼接成的 6 维向量 $(R_{00}, R_{10}, R_{20}, R_{01}, R_{11}, R_{21})$，形状 $(\dots, 6)$。

## 接口

```python
def quat_to_rotmat(q) -> np.ndarray     # (..., 4) -> (..., 3, 3)
def rotmat_to_quat(R) -> np.ndarray     # (..., 3, 3) -> (..., 4)，w >= 0
def rot6d_to_rotmat(x) -> np.ndarray    # (..., 6) -> (..., 3, 3)
def rotmat_to_rot6d(R) -> np.ndarray    # (..., 3, 3) -> (..., 6)
```

## 要求

- `quat_to_rotmat` 与轴角的 Rodrigues 公式结果一致（误差不超过 $10^{-12}$），对非单位长度和取负的四元数给出同一个矩阵，输出正交且行列式为 1；支持零个、一个和两个批量维。
- 随机旋转往返：`rotmat_to_quat(quat_to_rotmat(q))` 等于取 $w \ge 0$ 的 $q$（误差不超过 $10^{-12}$），输出为单位四元数且 $w \ge 0$；支持零个、一个和两个批量维。
- 单位阵、绕 $z$ 轴 $90°$，以及绕 $x$、$y$、$z$ 轴和绕 $(1, -1, 0)/\sqrt{2}$ 转 $180°$ 的矩阵：结果没有 NaN，与解析值一致（$180°$ 时允许差一个符号），$w \ge 0$。
- 转角为 $\pi - 10^{-7}$、$\pi - 10^{-10}$ 和 $\pi$ 的随机旋转：`rotmat_to_quat` 的结果与真值一致（误差不超过 $10^{-10}$，转角为 $\pi$ 时允许差一个符号），转回矩阵后与原矩阵的误差不超过 $10^{-12}$。
- `rotmat_to_rot6d` 取前两列；随机旋转矩阵经 6D 表示往返后不变。
- 6D 输入经缩放和加噪声后，`rot6d_to_rotmat` 的输出正交、行列式为 1，与按上式正交化的参考结果一致（误差不超过 $10^{-10}$）；支持零个、一个和两个批量维。
- 源码检查：不导入 `scipy`；四个函数体里没有 `for`、`while`、推导式，也没有用 `map`、`filter`、`np.vectorize` 或递归代替循环。
