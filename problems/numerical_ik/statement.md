**逆运动学（IK）**：已知想让机械臂末端到达的位置和朝向，反过来求每个关节该转多少角度。关节一多就写不出公式，常用数值方法：从一组初始关节角出发，每一轮看末端离目标还差多少，把关节往缩小差距的方向转一点，重复到足够接近为止。这道题实现其中最常用的一种：阻尼最小二乘（Damped Least Squares，DLS）。

## 机械臂和位姿怎么表示

- **机械臂结构** `dh`：形状 $(n, 3)$，每行 $(d_i, a_i, \alpha_i)$ 描述一节连杆（标准 DH 参数）。$n$ 个关节都是转动关节。
- **关节角** `q`：形状 $(n,)$，$q_i$ 是第 $i$ 个关节转过的角度（弧度）。
- **位姿**：用 $4 \times 4$ 齐次变换 $T = \begin{pmatrix} R & p \\ 0 & 1 \end{pmatrix}$ 表示。$R$ 是 $3 \times 3$ 旋转矩阵，表示末端朝向哪里；$p$ 是末端的位置。都在基座坐标系下表示。
- **正运动学**（由关节角算末端位姿）：把每个关节的变换依次相乘，

$$
T(q) = A_1 A_2 \cdots A_n, \qquad A_i = \mathrm{Rot}_z(q_i)\,\mathrm{Trans}_z(d_i)\,\mathrm{Trans}_x(a_i)\,\mathrm{Rot}_x(\alpha_i) .
$$

## 第一步：算末端还差多少 `pose_error_6d`

输入当前位姿 `T_curr` $= (R_c, p_c)$ 和目标位姿 `T_target` $= (R_t, p_t)$，返回 6 个数：

$$
e = \begin{pmatrix} p_t - p_c \\ \mathrm{Log}(R_t R_c^\top) \end{pmatrix} .
$$

- 前 3 个数是**位置差**：从当前位置指向目标位置的向量。
- 后 3 个数是**朝向差**：$R_t R_c^\top$ 是「从当前朝向再转多少才到目标朝向」，$\mathrm{Log}$ 把这个旋转写成旋转向量，方向是转轴，长度是转角（取 $[0, \pi]$ 内的那个）。
- 两部分都在基座坐标系下表示。

## 第二步：迭代求关节角 `solve_ik_dls`

从 `q_init` 出发，最多迭代 `max_iters` 轮，每一轮做四件事：

1. **看差距**：用当前的 `q` 算末端位姿 $T(q)$，再算误差 $e$ = `pose_error_6d(T(q), T_target)`。
2. **够近就停**：位置误差 $\lVert e_{:3} \rVert \le$ `pos_tol` 并且朝向误差 $\lVert e_{3:} \rVert \le$ `rot_tol`，就返回 `(q, True)`。
3. **算这一步转多少**：
   - 先算**雅可比** $J$，形状 $6 \times n$。它的第 $i$ 列表示「只让第 $i$ 个关节以 1 rad/s 转动时，末端的线速度（前 3 行）和角速度（后 3 行）」，都在基座坐标系下表示。
   - 再求关节增量
     $$
     \Delta q = J^\top \big(J J^\top + \lambda^2 I_6\big)^{-1} e .
     $$
     意思是找一个 $\Delta q$，让末端这一步的移动 $J \Delta q$ 尽量接近误差 $e$。$\lambda$ 就是参数 `damping`：机械臂接近伸直之类的姿态时，某些方向几乎动不了，不加 $\lambda$ 算出来的 $\Delta q$ 会非常大；$\lambda$ 越大，每一步越保守。
   - 如果 $\lVert \Delta q \rVert$ 超过 `max_step`，把它等比例缩短到长度正好是 `max_step`，免得一步迈太大冲过头。
4. **更新**：$q \leftarrow q + \Delta q$。如果传了 `joint_limits`（形状 $(n, 2)$，每行是这个关节的 $[q_{\min}, q_{\max}]$），把每个关节角截断到自己的范围里。

所有轮次跑完后，再按第 2 步检查一次是否够近，返回 `(q, converged)`。不要修改传入的 `q_init`。

## 接口

```python
def pose_error_6d(T_curr, T_target) -> np.ndarray   # (6,)
def solve_ik_dls(
    T_target,
    q_init,
    dh,
    damping=1e-2,
    max_iters=200,
    pos_tol=1e-5,
    rot_tol=1e-5,
    max_step=0.2,
    joint_limits=None,
) -> tuple[np.ndarray, bool]                        # (q (n,), converged)
```

## 要求

- `pose_error_6d`：两个位姿相同时返回全 0；朝向只差 $10^{-9}$ 弧度、随机朝向、两个朝向相差接近 180° 时，结果都准确且没有 NaN。
- 用 6 轴机械臂（UR5 的 DH 参数）测试：随机生成能够到达的目标，初值取在正确答案附近，`solve_ik_dls` 都能收敛，末端位置误差和朝向误差都不超过 $10^{-5}$，并且 `q_init` 没被修改。
- 从「卡死」姿态附近出发（雅可比接近奇异，某些方向几乎动不了）时，不出现 NaN、不发散，最后能收敛到可以到达的目标。
- 传了 `joint_limits` 时，返回的每个关节角都在 $[q_{\min}, q_{\max}]$ 之内；目标在关节范围内能够到达时仍能收敛。
- 目标明显够不着（超出手臂最大伸展距离）时，返回 `converged = False`，并且 `q` 里的数都是有限值。
- 源码检查：不导入 `scipy`；函数和它调用的同文件辅助函数里不调用 `inv`、`pinv`。
