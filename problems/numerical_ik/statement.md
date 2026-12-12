对全转动关节的标准 DH 串联机械臂，实现 6D 末端位姿误差计算和阻尼最小二乘（Damped Least Squares, DLS / Levenberg–Marquardt）数值逆运动学。

**标准 DH 约定**。`dh` 形状为 $(n, 3)$，第 $i$ 行是第 $i$ 个关节的 $(d_i, a_i, \alpha_i)$；关节角 `q` 形状为 $(n,)$，第 $i$ 个关节变换为

$$
A(q_i, d_i, a_i, \alpha_i) = \mathrm{Rot}_z(q_i)\,\mathrm{Trans}_z(d_i)\,\mathrm{Trans}_x(a_i)\,\mathrm{Rot}_x(\alpha_i) ,
$$

末端在基座系下的位姿为 $T(q) = \prod_{i=1}^{n} A(q_i, d_i, a_i, \alpha_i)$，基座系几何雅可比 $J(q) \in \mathbb{R}^{6 \times n}$ 满足 $\begin{pmatrix} v \\ \omega \end{pmatrix} = J(q)\dot{q}$。

**6D 位姿误差** `pose_error_6d`：给定当前位姿 $T_{\text{curr}} = (R_c, p_c)$ 和目标位姿 $T_{\text{target}} = (R_t, p_t)$（均为 $4 \times 4$ 齐次变换），返回基座系下的 6 维误差向量

$$
e = \begin{pmatrix} p_t - p_c \\ \mathrm{Log}(R_t R_c^\top) \end{pmatrix} \in \mathbb{R}^6 ,
$$

其中 $\mathrm{Log}: SO(3) \to \mathbb{R}^3$ 返回转角在 $[0, \pi]$ 内的旋转向量。

**DLS 数值逆运动学** `solve_ik_dls`：从初始关节角 `q_init` 出发，迭代不超过 `max_iters` 轮，每轮：

1. 计算当前末端位姿 $T(q)$ 和误差 $e = \mathrm{pose\_error\_6d}(T(q), T_{\text{target}})$。
2. 若 $\lVert e_{:3} \rVert_2 \le$ `pos_tol` 且 $\lVert e_{3:} \rVert_2 \le$ `rot_tol`，则收敛并返回 `(q, True)`。
3. 计算几何雅可比 $J \in \mathbb{R}^{6 \times n}$，用阻尼最小二乘求增量

$$
\Delta q = J^\top \big(J J^\top + \lambda^2 I_6\big)^{-1} e ,
$$

其中 $\lambda$ 为 `damping`。若 $\lVert \Delta q \rVert_2 >$ `max_step`，按比例缩放到长度等于 `max_step`。
4. 更新 $q \leftarrow q + \Delta q$；若传入 `joint_limits`（形状 $(n, 2)$，每行为 $[q_{\min}, q_{\max}]$），逐关节裁剪到限位内。

迭代结束前需再检查一次收敛条件，最终返回 `(q, converged)`。不修改输入的 `q_init`。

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

- `pose_error_6d` 在相同位姿时返回 0；小转角（$10^{-9}$）、随机姿态和接近 $\pi$ 的相对旋转下结果精确且无 NaN。
- 6 自由度机械臂（UR5 DH 参数）上，对随机生成的可达目标位姿（初值在真解附近扰动），`solve_ik_dls` 全部收敛，求解结果的末端位置误差 $\le 10^{-5}$、姿态误差 $\le 10^{-5}$，且不修改 `q_init`。
- 从奇异构型附近出发（雅可比奇异值接近 0）时，迭代不产生 NaN 或发散，并能正常收敛到可达目标。
- 传入 `joint_limits` 时，返回的 `q` 严格满足 $q_{\min} \le q \le q_{\max}$，限位内的目标仍能收敛。
- 对明显不可达的目标位姿（超出最大臂展），返回 `converged = False` 且 `q` 全部有限。
- 源码检查：不导入 `scipy`；函数及其同文件辅助函数不调用 `inv`、`pinv`。
