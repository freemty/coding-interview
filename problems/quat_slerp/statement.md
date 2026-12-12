实现单位四元数之间的球面线性插值（slerp），用于在两个姿态之间按比例插值。

输入 `q0`、`q1` 是单位四元数 $(w, x, y, z)$，`tau` 是插值比例，$\tau \in [0, 1]$。三者按 NumPy 规则广播：`q0`、`q1` 的形状为 $(\dots, 4)$，`tau` 的形状为 $(\dots)$。输出形状为广播后的 $(\dots, 4)$。

由于 $q$ 和 $-q$ 表示同一个旋转，插值必须沿短弧进行：若 $\langle q_0, q_1 \rangle < 0$，先把 $q_1$ 换成 $-q_1$。记 $\Omega = \arccos \langle q_0, q_1 \rangle \in [0, \pi/2]$，

$$
\mathrm{slerp}(q_0, q_1, \tau) = \frac{\sin((1-\tau)\Omega)}{\sin \Omega} q_0 + \frac{\sin(\tau\Omega)}{\sin \Omega} q_1 .
$$

$\Omega$ 趋于 0 时上式的极限是线性插值。输出必须是单位四元数。

## 接口

```python
def quat_slerp(q0, q1, tau) -> np.ndarray   # (..., 4)
```

## 要求

- $\tau = 0$ 和 $\tau = 1$ 时分别返回 $q_0$ 和 $q_1$（$q_1$ 被翻转时返回 $-q_1$）。
- 插值结果与 $q_0$ 之间的转角等于 $\tau$ 乘以 $q_0$、$q_1$ 之间的转角（匀角速度），且与解析结果 $q_0 \otimes \exp(\tau \cdot \log(q_0^{-1} \otimes q_1))$ 一致。
- $\langle q_0, q_1 \rangle < 0$ 时走短弧：`quat_slerp(q0, -q1, tau)` 与 `quat_slerp(q0, q1, tau)` 表示同一个旋转。
- $q_0$ 与 $q_1$ 相同或只差 $10^{-9}$ 弧度时不产生 NaN，输出为单位四元数。
- 支持广播：一个 `tau` 向量对一对四元数，或成批的四元数对一个标量 `tau`。
- 源码检查：不导入 `scipy`；函数体里没有 `for`、`while`、推导式，也没有用 `map`、`filter`、`np.vectorize` 或递归代替循环。
