对一个 $n$ 自由度、全部为转动关节的串联机械臂，按标准 DH 约定计算正运动学和末端的几何雅可比。

**单个关节的 DH 变换**。参数为 $(\theta, d, a, \alpha)$，从坐标系 $i-1$ 到坐标系 $i$ 的齐次变换为

$$
A(\theta, d, a, \alpha) = \mathrm{Rot}_z(\theta)\,\mathrm{Trans}_z(d)\,\mathrm{Trans}_x(a)\,\mathrm{Rot}_x(\alpha)
= \begin{pmatrix}
\cos\theta & -\sin\theta\cos\alpha & \sin\theta\sin\alpha & a\cos\theta \\
\sin\theta & \cos\theta\cos\alpha & -\cos\theta\sin\alpha & a\sin\theta \\
0 & \sin\alpha & \cos\alpha & d \\
0 & 0 & 0 & 1
\end{pmatrix} .
$$

`dh_transform` 的四个参数按 NumPy 规则广播，形状为 $(\dots)$，输出 $(\dots, 4, 4)$。

**正运动学**。`dh` 的形状为 $(n, 3)$，第 $i$ 行是第 $i$ 个关节的 $(d_i, a_i, \alpha_i)$；关节角 `q` 的形状为 $(n,)$，$\theta_i = q_i$。返回所有坐标系在基座系下的位姿，形状 $(n+1, 4, 4)$：$T_0 = I$，$T_i = T_{i-1} A(q_i, d_i, a_i, \alpha_i)$。末端位姿为 $T_n$。

**几何雅可比**。返回 $6 \times n$ 矩阵 $J$，满足 $\begin{pmatrix} v \\ \omega \end{pmatrix} = J \dot q$，$v$ 是末端原点的线速度，$\omega$ 是末端的角速度，都在基座系下表示。第 $i$ 个关节绕坐标系 $i-1$ 的 $z$ 轴转动（$i$ 从 1 计）。

## 接口

```python
def dh_transform(theta, d, a, alpha) -> np.ndarray     # (..., 4, 4)
def forward_kinematics(q, dh) -> np.ndarray            # (n+1, 4, 4)
def geometric_jacobian(q, dh) -> np.ndarray            # (6, n)，前 3 行线速度，后 3 行角速度
```

## 要求

- `dh_transform` 等于四个基本变换的乘积，支持广播输入，函数体里没有 Python 循环。
- 平面二连杆的末端位置等于 $(l_1 \cos q_1 + l_2 \cos(q_1+q_2),\ l_1 \sin q_1 + l_2 \sin(q_1+q_2),\ 0)$。
- 六轴机械臂（UR5 的 DH 参数）上：`forward_kinematics` 返回 $n+1$ 个坐标系，$T_0$ 为单位阵，每个旋转部分正交、行列式为 1，最后一行为 $(0, 0, 0, 1)$。
- 雅可比的线速度部分与末端位置的中心差分一致，角速度部分与 $\dot R R^\top$ 的中心差分一致（容差 $10^{-6}$）。
- 平面二连杆在 $q_2 = 0$（伸直）时，雅可比的前两行秩为 1。
