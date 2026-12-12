实现离散时间线性卡尔曼滤波的预测步、更新步和整段序列滤波。

系统模型（状态维数 $n$，观测维数 $m$，可选控制维数 $p$）：

$$
x_k = F x_{k-1} + B u_k + w_k, \qquad w_k \sim \mathcal{N}(0, Q) ,
$$
$$
z_k = H x_k + v_k, \qquad v_k \sim \mathcal{N}(0, R) .
$$

**预测步** `kf_predict`：给定状态 `x` $(n,)$、协方差 `P` $(n, n)$、状态转移 `F` $(n, n)$、过程噪声 `Q` $(n, n)$，以及可选控制矩阵 `B` $(n, p)$ 与控制输入 `u` $(p,)$，计算

$$
\hat{x} = F x + B u, \qquad \hat{P} = F P F^\top + Q .
$$

`B` 或 `u` 为 `None` 时不含控制项。

**更新步** `kf_update`：给定先验 `(x, P)`、观测 `z` $(m,)$、观测矩阵 `H` $(m, n)$ 和观测噪声协方差 `R` $(m, m)$，计算新息 $y = z - H x$、新息协方差 $S = H P H^\top + R$、卡尔曼增益 $K = P H^\top S^{-1}$，并更新状态和协方差：

$$
x^+ = x + K y, \qquad P^+ = (I - K H)\, P\, (I - K H)^\top + K R K^\top .
$$

这里采用 Joseph 形式更新 $P^+$ 以保持协方差的数值对称性和半正定性。

**序列滤波** `kf_filter`：从初始状态 `x0` $(n,)$、初始协方差 `P0` $(n, n)$ 出发，对长度为 $T$ 的观测序列 `zs` $(T, m)$（以及可选控制序列 `us` $(T, p)$ 和有效观测标记 `valid` $(T,)$ bool）逐步执行：第 $k$ 步（$k = 0, \dots, T-1$）先调用预测步（若有 `B` 和 `us` 则使用 `us[k]`）；若该步观测有效（`valid` 为 `None` 或 `valid[k]` 为 `True`，且 `zs[k]` 中不含 `NaN`），再调用更新步，否则跳过更新直接保留预测结果。

返回滤波后的 `(xs, Ps)`，形状分别为 $(T, n)$ 和 $(T, n, n)$。不修改输入。

## 接口

```python
def kf_predict(x, P, F, Q, B=None, u=None) -> tuple[np.ndarray, np.ndarray]
    # 返回 (x_pred (n,), P_pred (n, n))
def kf_update(x, P, z, H, R) -> tuple[np.ndarray, np.ndarray]
    # 返回 (x_new (n,), P_new (n, n))
def kf_filter(x0, P0, F, H, Q, R, zs, B=None, us=None, valid=None) -> tuple[np.ndarray, np.ndarray]
    # 返回 (xs (T, n), Ps (T, n, n))
```

## 要求

- 一维标量系统下的 `kf_predict` 和 `kf_update` 与手算解析公式在 $10^{-12}$ 内一致；带控制项 `B, u` 时预测结果正确。
- 二维匀速跟踪模型（4 维状态 $[p_x, p_y, v_x, v_y]$，2 维位置观测）上，`kf_filter` 的位置估计 RMSE 显著低于原始含噪观测，且能准确估计出隐藏速度分量。
- 缺失观测帧（`valid[k] = False` 或 `zs[k]` 含 `NaN`）不产生 NaN，跳过更新时协方差迹严格增大。
- 病态协方差（大 `P` 搭配极小 `R = 1e-10`）下，Joseph 更新得到的 $P^+$ 保持严格对称（$\lVert P^+ - (P^+)^\top \rVert < 10^{-12}$）且最小特征值非负。
- $T = 0$ 时返回形状 $(0, n)$ 和 $(0, n, n)$；不修改输入数组。
- 源码检查：不导入 `scipy`；函数及其同文件辅助函数不调用 `inv`、`pinv`。
