给定一条带时间戳的位姿轨迹（例如机械臂末端或相机的位姿序列），用相邻两帧的差分计算每一段的线速度和角速度。

输入：

- `t`：形状 $(T,)$，严格递增的时间戳，间隔不一定均匀，$T \ge 2$。
- `p`：形状 $(T, 3)$，世界系下的位置。
- `q`：形状 $(T, 4)$，单位四元数 $(w, x, y, z)$，Hamilton 约定，表示从本体系到世界系的旋转 $R(q_i)$。相邻两帧的四元数可能符号相反（$q$ 和 $-q$ 表示同一个旋转）。

对第 $i$ 段（$i = 0, \dots, T-2$），记 $\Delta t_i = t_{i+1} - t_i$：

- 线速度 $v_i = (p_{i+1} - p_i) / \Delta t_i$。
- 世界系角速度 $\omega^{w}_i = \mathrm{Log}\big(R_{i+1} R_i^\top\big) / \Delta t_i$。
- 本体系角速度 $\omega^{b}_i = \mathrm{Log}\big(R_i^\top R_{i+1}\big) / \Delta t_i$。

其中 $\mathrm{Log}$ 把旋转转换为转角在 $[0, \pi]$ 内的旋转向量（轴乘以转角）。题目保证相邻两帧的相对转角不超过 $3.1$ 弧度。

## 接口

```python
def pose_velocities(t, p, q) -> tuple[np.ndarray, np.ndarray, np.ndarray]
    # 返回 (v, omega_world, omega_body)，形状都是 (T-1, 3)
```

## 要求

- 线速度在不均匀的时间间隔下正确。
- 绕本体系固定轴匀速转动的轨迹 $R(t) = R_0 \exp(t\,[\omega_b]_\times)$：本体系角速度等于 $\omega_b$，世界系角速度等于 $R_0 \omega_b$（容差 $10^{-9}$）。
- 随机翻转部分帧四元数的符号，结果不变。
- 随机轨迹上满足 $\omega^w_i = R_i\, \omega^b_i$，且 $\exp(\Delta t_i [\omega^b_i]_\times) = R_i^\top R_{i+1}$。
- 相邻帧相对转角为 $10^{-10}$ 或 0 时不产生 NaN，绝对误差不超过 $10^{-12} / \Delta t$；相对转角为 3.1 时结果正确。
- 源码检查：不导入 `scipy`；函数体里没有 `for`、`while`、推导式，也没有用 `map`、`filter`、`np.vectorize` 或递归代替循环。
