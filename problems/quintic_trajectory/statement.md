实现关节空间点到点运动常用的两种时间参数化：五次多项式轨迹和梯形速度曲线。

**五次多项式**。在 $t \in [0, T]$ 上取

$$
q(t) = c_0 + c_1 t + c_2 t^2 + c_3 t^3 + c_4 t^4 + c_5 t^5 ,
$$

使其满足 6 个边界条件：$q(0) = q_0$，$\dot q(0) = v_0$，$\ddot q(0) = a_0$，$q(T) = q_1$，$\dot q(T) = v_1$，$\ddot q(T) = a_1$。

- `quintic_coeffs` 返回系数 $(c_0, c_1, \dots, c_5)$，按升幂排在最后一维。`q0, v0, a0, q1, v1, a1, T` 按 NumPy 规则广播到形状 $(\dots)$（每个元素对应一个关节或一条独立轨迹），输出 $(\dots, 6)$。$T > 0$。
- `quintic_eval` 对系数 `coeffs`（形状 $(\dots, 6)$）和时间 `t` 求位置、速度、加速度。`t` 的形状为 $S$（可以是标量，也可以是 $(M,)$ 等任意形状），三个输出的形状都是 $S + (\dots)$，即时间维在前、关节维在后；例如 `t` 为 $(M,)$、`coeffs` 为 $(J, 6)$ 时输出 $(M, J)$。直接按多项式求值，不截断 $t$ 的范围。

**梯形速度曲线**。从静止出发，以加速度 $a_{\max}$ 加速、以速度 $v_{\max}$ 匀速、再以 $-a_{\max}$ 减速，在时刻 $T$ 静止到达位移 `distance`；用时最短。若距离不足以加速到 $v_{\max}$，则没有匀速段，退化为三角形速度曲线（峰值速度小于 $v_{\max}$）。`distance` 可以为负，此时位置、速度、加速度整体取反；`distance` 为 0 时 $T = 0$。

- `trapezoid_duration` 返回总时长 $T$。
- `trapezoid_profile` 返回时刻 `t` 的位置、速度、加速度，输出形状与 `t` 相同。$t \le 0$ 时为 $(0, 0, 0)$，$t \ge T$ 时为 $(\text{distance}, 0, 0)$。加速度只取 $a_{\max}$、$-a_{\max}$、0 三个值，在分段切换的时刻取哪一侧都可以。

`distance`、`v_max`、`a_max` 是 Python 浮点数，`v_max, a_max > 0`。输入是 float64。

## 接口

```python
def quintic_coeffs(q0, v0, a0, q1, v1, a1, T) -> np.ndarray     # 广播到 (...) -> (..., 6)
def quintic_eval(coeffs, t) -> tuple[np.ndarray, np.ndarray, np.ndarray]
    # coeffs (..., 6)，t 形状 S -> pos, vel, acc 形状均为 S + (...)
def trapezoid_duration(distance, v_max, a_max) -> float
def trapezoid_profile(distance, v_max, a_max, t) -> tuple[np.ndarray, np.ndarray, np.ndarray]
    # t 任意形状 -> pos, vel, acc 形状与 t 相同
```

## 要求

- 随机边界条件下，$t = 0$ 和 $t = T$ 处的位置、速度、加速度与给定值一致（误差不超过 $10^{-9}$），支持多关节批量和逐关节不同的 $T$。
- 系数与逐个求解 $6 \times 6$ 线性方程组的结果一致，支持零个、一个和两个批量维。
- `quintic_eval` 的输出形状符合约定（`t` 为标量、$(M,)$；`coeffs` 为 $(6,)$、$(J, 6)$、$(2, 3, 6)$），速度和加速度与位置的数值微分一致。
- 静止到静止（$v_0 = a_0 = v_1 = a_1 = 0$）时位置单调，速度在 $T/2$ 处最大且等于 $\frac{15}{8} \cdot \frac{q_1 - q_0}{T}$，轨迹关于中点对称。
- `trapezoid_duration` 在梯形、三角形、负距离和零距离四种情形下与解析时长一致。
- `trapezoid_profile`：速度不超过 $v_{\max}$，加速度只取 $\pm a_{\max}$ 或 0，速度和位置分别与加速度、速度的数值积分一致，终点精确到达，$t$ 超出 $[0, T]$ 时取端点值；梯形情形有一段速度恰为 $v_{\max}$，三角形情形峰值速度为 $\sqrt{a_{\max} \lvert \text{distance} \rvert}$；负距离时结果是正距离的镜像；支持二维的 `t`。
- 源码检查：不导入 `scipy`；`quintic_coeffs` 和 `quintic_eval` 的函数体里没有 `for`、`while`、推导式，也没有用 `map`、`filter`、`np.vectorize` 或递归代替循环。
