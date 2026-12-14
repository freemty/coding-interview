实现针孔相机的深度图反投影（2D 深度图转 3D 点云）和 3D 点云投影到图像平面。

针孔相机内参矩阵为

$$
K = \begin{pmatrix}
f_x & 0 & c_x \\
0 & f_y & c_y \\
0 & 0 & 1
\end{pmatrix} .
$$

图像尺寸为 $(H, W)$，像素 $(v, u)$ 对应第 $v$ 行、第 $u$ 列（$v \in \{0, \dots, H-1\}$，$u \in \{0, \dots, W-1\}$）。相机坐标系下深度 $Z > 0$ 的 3D 点 $p_c = (X, Y, Z)^\top$ 与像素坐标 $(u, v)$ 的关系为

$$
u = f_x \frac{X}{Z} + c_x, \qquad v = f_y \frac{Y}{Z} + c_y .
$$

**深度图转点云** `depth_to_pointcloud`：

- `depth`：形状 $(H, W)$ 的浮点数组，单位为米。有限且严格大于 0 的像素视为有效像素（`valid_mask` 为 `True`），其余（$\le 0$、`NaN`、`inf`）为无效像素。
- `K`：形状 $(3, 3)$ 的内参矩阵。
- `T_world_cam`：可选，形状 $(4, 4)$ 的齐次刚体变换，把相机坐标系下的点变换到世界坐标系 $p_w = R p_c + t$。为 `None` 时直接返回相机坐标系下的点。
- 返回 `(points, valid_mask)`：`points` 为形状 $(M, 3)$ 的 float64 点云，按行优先顺序与 `valid_mask` 为 `True` 的像素一一对应；`valid_mask` 为形状 $(H, W)$ 的 `bool` 数组。无有效像素时 `points` 形状为 $(0, 3)$。

**3D 点投影到图像** `project_points`：

- `points_world`：形状 $(N, 3)$ 的世界系 3D 点。
- `K`：形状 $(3, 3)$ 的内参矩阵。
- `T_cam_world`：形状 $(4, 4)$ 的齐次刚体变换，把世界系点变换到相机系 $p_c = R p_w + t$。
- `image_size`：二元组 `(H, W)`。
- 对 $Z > 0$ 的点按针孔模型计算 $(u, v)$；对 $Z \le 0$（在相机平面上或背后）的点，对应 `uv` 填 `NaN`，且不触发除零警告。
- `in_view` 为形状 $(N,)$ 的 `bool` 数组，当且仅当 $Z > 0$ 且 $0 \le u < W$ 且 $0 \le v < H$ 时为 `True`。
- 返回 `(uv, in_view)`，`uv` 形状 $(N, 2)$ float64。不修改输入。

## 接口

```python
def depth_to_pointcloud(depth, K, T_world_cam=None) -> tuple[np.ndarray, np.ndarray]
    # 返回 (points (M, 3), valid_mask (H, W) bool)
def project_points(points_world, K, T_cam_world, image_size) -> tuple[np.ndarray, np.ndarray]
    # 返回 (uv (N, 2), in_view (N,) bool)
```

## 要求

- 单个像素与小尺寸非方阵（$H \ne W$）深度图的反投影结果精确，不把 $(u, v)$ 与行列写反。
- 包含 `0`、负数、`NaN`、`inf` 的深度图被正确过滤；全无效深度图返回形状 $(0, 3)$。
- 给定随机的相机位姿 `T_world_cam`（cam → world）及其逆、即外参 `T_cam_world`（world → cam）：`depth_to_pointcloud` 得到的点再经 `project_points` 投影回去，精确还原所有有效像素的 $(u, v)$ 坐标，且 `in_view` 全为 `True`。
- `project_points` 对 $Z \le 0$（含 $Z = 0$）的点输出 `NaN` 和 `in_view = False`，在 `np.errstate(divide="raise", invalid="raise")` 下不报错。
- 投影落在图像边界 $u = 0, v = 0$ 时在视野内，$u = W, v = H$ 或负坐标时不在视野内；$N = 0$ 时返回形状 $(0, 2)$ 和 $(0,)$。
- 源码检查：不导入 `scipy`、`cv2`；两个函数及其同文件辅助函数中没有 Python 循环或推导式。
