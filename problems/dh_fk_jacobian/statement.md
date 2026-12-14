**正运动学**：已知机械臂每个关节转了多少角度，算出末端（夹爪）在空间里的位置和朝向。**雅可比**：一个矩阵，把各关节的转速换算成末端的移动速度和转动速度。逆运动学、速度控制都要用到这两样计算。这道题对一条全部是转动关节的串联机械臂，按标准 DH 约定实现这两样计算。

串联机械臂指一节连杆接一节连杆、从基座一路连到末端的手臂；转动关节只能绕一根轴转；$n$ 自由度就是有 $n$ 个可以独立控制的关节。

## 坐标系和位姿怎么表示

- **坐标系**：在每个关节上固定一个坐标系，随这个关节后面的连杆一起动。坐标系 $0$ 是**基座系**，固定在机械臂底座上不动；坐标系 $i$ 跟着第 $i$ 个关节后面的连杆动；坐标系 $n$ 就是末端。
- **齐次变换**：用一个 $4 \times 4$ 矩阵 $T = \begin{pmatrix} R & p \\ 0 & 1 \end{pmatrix}$ 同时表示旋转和平移。$R$ 是 $3 \times 3$ 旋转矩阵，表示朝向；$p$ 是位置。两次变换连起来就是两个矩阵相乘。
- 文中 $\mathrm{Rot}_z(\theta)$ 表示绕 $z$ 轴转 $\theta$，$\mathrm{Trans}_z(d)$ 表示沿 $z$ 轴平移 $d$，$\mathrm{Trans}_x(a)$、$\mathrm{Rot}_x(\alpha)$ 同理，都写成 $4 \times 4$ 齐次变换。

## 第一步：单个关节的变换 `dh_transform`

**DH 参数**用 4 个数描述相邻两个坐标系之间的关系：

- $\theta$：关节角，绕上一个坐标系的 $z$ 轴（也就是这个关节的转轴）转多少。
- $d$：沿这根 $z$ 轴平移多远。
- $a$：连杆长度，再沿新的 $x$ 轴平移多远。
- $\alpha$：连杆扭转，最后绕新的 $x$ 轴转多少，决定下一根转轴相对这一根歪了多少。

参数为 $(\theta, d, a, \alpha)$ 时，从坐标系 $i-1$ 到坐标系 $i$ 的齐次变换为

$$
A(\theta, d, a, \alpha) = \mathrm{Rot}_z(\theta)\,\mathrm{Trans}_z(d)\,\mathrm{Trans}_x(a)\,\mathrm{Rot}_x(\alpha) ,
$$

四步乘开后是

$$
A = \begin{pmatrix}
\cos\theta & -\sin\theta\cos\alpha & \sin\theta\sin\alpha & a\cos\theta \\
\sin\theta & \cos\theta\cos\alpha & -\cos\theta\sin\alpha & a\sin\theta \\
0 & \sin\alpha & \cos\alpha & d \\
0 & 0 & 0 & 1
\end{pmatrix} .
$$

`dh_transform` 的四个参数按 NumPy 规则广播（形状不同的输入自动扩展成同一形状 $(\dots)$），输出 $(\dots, 4, 4)$，即每组参数对应一个 $4 \times 4$ 矩阵。

## 第二步：正运动学 `forward_kinematics`

- **机械臂结构** `dh`：形状 $(n, 3)$，第 $i$ 行是第 $i$ 个关节的 $(d_i, a_i, \alpha_i)$。
- **关节角** `q`：形状 $(n,)$，第 $i$ 个关节的 $\theta_i = q_i$（弧度）。

返回所有坐标系在基座系下的位姿，形状 $(n+1, 4, 4)$：

$$
T_0 = I, \qquad T_i = T_{i-1}\, A(q_i, d_i, a_i, \alpha_i) .
$$

也就是从基座开始，一个关节一个关节地往后乘。末端位姿为 $T_n$。

## 第三步：几何雅可比 `geometric_jacobian`

返回 $6 \times n$ 矩阵 $J$，满足

$$
\begin{pmatrix} v \\ \omega \end{pmatrix} = J \dot q .
$$

- $\dot q$ 是各关节的转速（rad/s）。
- $v$ 是末端原点的**线速度**（位置每秒变化多少），$\omega$ 是末端的**角速度**（方向是当前的转轴，长度是每秒转过的弧度），都在基座系下表示。
- 所以 $J$ 的第 $i$ 列表示「只让第 $i$ 个关节以 1 rad/s 转动、其他关节不动时，末端的线速度（前 3 行）和角速度（后 3 行）」。
- 第 $i$ 个关节绕坐标系 $i-1$ 的 $z$ 轴转动（$i$ 从 1 计）。

## 接口

```python
def dh_transform(theta, d, a, alpha) -> np.ndarray     # (..., 4, 4)
def forward_kinematics(q, dh) -> np.ndarray            # (n+1, 4, 4)
def geometric_jacobian(q, dh) -> np.ndarray            # (6, n)，前 3 行线速度，后 3 行角速度
```

## 要求

- `dh_transform` 的结果等于四个基本变换（绕 $z$ 转、沿 $z$ 移、沿 $x$ 移、绕 $x$ 转）依次相乘，支持广播输入，函数体里没有 Python 循环。
- 平面二连杆（两节长度分别为 $l_1$、$l_2$ 的连杆，都在同一平面里转）的末端位置等于 $(l_1 \cos q_1 + l_2 \cos(q_1+q_2),\ l_1 \sin q_1 + l_2 \sin(q_1+q_2),\ 0)$。
- 用 6 轴机械臂（UR5 的 DH 参数）测试：`forward_kinematics` 返回 $n+1$ 个坐标系，$T_0$ 为单位阵，每个旋转部分都是合法的旋转矩阵（正交、行列式为 1），最后一行为 $(0, 0, 0, 1)$。
- 雅可比和数值求导的结果一致（容差 $10^{-6}$）：把某个关节角加、减一个很小的量，看末端怎么变（中心差分）。线速度部分和末端位置的中心差分一致，角速度部分和 $\dot R R^\top$ 的中心差分一致（$R$ 是末端的旋转矩阵，$\dot R R^\top$ 是一个由角速度决定的反对称矩阵）。
- 平面二连杆在 $q_2 = 0$（手臂伸直）时，雅可比的前两行秩为 1：末端此时只能沿一个方向动，沿手臂方向伸缩不了。
