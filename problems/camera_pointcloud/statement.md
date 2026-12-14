**深度图和点云互转**：深度相机除了普通图像，还会给出一张深度图，每个像素记录该处物体离相机多远。机器人做抓取、避障、建图时，要把深度图变成三维空间里的一堆点（点云，这一步叫反投影）；反过来，也常要把三维点画回图像上，看它落在哪个像素（投影）。这道题用针孔相机模型实现这两个方向。

## 坐标系和相机模型

- **相机坐标系**：原点在相机的光心，$Z$ 轴指向相机正前方，$X$、$Y$ 分别对应图像的列方向和行方向。点的 $Z$ 就是它的**深度**，深度图上每个像素的值就是该处点的 $Z$。
- **像素**：图像尺寸为 $(H, W)$，像素 $(v, u)$ 对应第 $v$ 行、第 $u$ 列（$v \in \{0, \dots, H-1\}$，$u \in \{0, \dots, W-1\}$）。$u$ 是横向坐标，$v$ 是纵向坐标。
- **内参** $K$：描述相机自身成像方式的 $3 \times 3$ 矩阵，与相机摆在哪里无关。

  $$
  K = \begin{pmatrix}
  f_x & 0 & c_x \\
  0 & f_y & c_y \\
  0 & 0 & 1
  \end{pmatrix} .
  $$

  $f_x, f_y$ 是以像素为单位的焦距，决定图像放大多少；$(c_x, c_y)$ 是相机正前方那条线（光轴）落在图像上的像素位置。
- **针孔模型**：相机坐标系下深度 $Z > 0$ 的 3D 点 $p_c = (X, Y, Z)^\top$ 与像素坐标 $(u, v)$ 的关系为

  $$
  u = f_x \frac{X}{Z} + c_x, \qquad v = f_y \frac{Y}{Z} + c_y .
  $$

- **齐次刚体变换**：$4 \times 4$ 矩阵 $\begin{pmatrix} R & t \\ 0 & 1 \end{pmatrix}$，$R$ 是 $3 \times 3$ 旋转矩阵，$t$ 是平移，把一个坐标系下的点 $p$ 变到另一个坐标系下的 $R p + t$。本题有两个方向：
  - `T_world_cam`：cam → world，把相机系的点变到世界系，也就是相机在世界中的位姿。
  - `T_cam_world`：world → cam，把世界系的点变到相机系，称为**外参**。它是 `T_world_cam` 的逆。

## 第一步：深度图转点云 `depth_to_pointcloud`

对每个有效像素，已知它的 $(u, v)$ 和深度 $Z$，由针孔模型反过来求出 $X$、$Y$，得到相机系下的 3D 点。

- `depth`：形状 $(H, W)$ 的浮点数组，单位为米。深度相机测不到的地方会给出无意义的值，所以：有限且严格大于 0 的像素视为有效像素（`valid_mask` 为 `True`），其余（$\le 0$、`NaN`、`inf`）为无效像素。
- `K`：形状 $(3, 3)$ 的内参矩阵。
- `T_world_cam`：可选，形状 $(4, 4)$ 的齐次刚体变换（cam → world），把相机坐标系下的点变换到世界坐标系 $p_w = R p_c + t$。为 `None` 时直接返回相机坐标系下的点。
- 返回 `(points, valid_mask)`：
  - `points` 为形状 $(M, 3)$ 的 float64 点云，按行优先顺序（先按行号 $v$ 从小到大，同一行内按列号 $u$ 从小到大）与 `valid_mask` 为 `True` 的像素一一对应。无有效像素时 `points` 形状为 $(0, 3)$。
  - `valid_mask` 为形状 $(H, W)$ 的 `bool` 数组。

## 第二步：3D 点投影到图像 `project_points`

先用外参把世界系的点变到相机系，再按针孔模型算出落在哪个像素。

- `points_world`：形状 $(N, 3)$ 的世界系 3D 点。
- `K`：形状 $(3, 3)$ 的内参矩阵。
- `T_cam_world`：形状 $(4, 4)$ 的齐次刚体变换（world → cam，外参），把世界系点变换到相机系 $p_c = R p_w + t$。
- `image_size`：二元组 `(H, W)`。
- 对 $Z > 0$ 的点按针孔模型计算 $(u, v)$。$Z \le 0$ 的点在相机平面上或在相机背后，拍不到，对应 `uv` 填 `NaN`，且不触发除零警告。
- `in_view` 表示点能否出现在图像里：形状 $(N,)$ 的 `bool` 数组，当且仅当 $Z > 0$ 且 $0 \le u < W$ 且 $0 \le v < H$ 时为 `True`。
- 返回 `(uv, in_view)`，`uv` 形状 $(N, 2)$ float64。不修改输入。

## 接口

```python
def depth_to_pointcloud(depth, K, T_world_cam=None) -> tuple[np.ndarray, np.ndarray]
    # 返回 (points (M, 3), valid_mask (H, W) bool)
def project_points(points_world, K, T_cam_world, image_size) -> tuple[np.ndarray, np.ndarray]
    # 返回 (uv (N, 2), in_view (N,) bool)
```

## 要求

- 单个像素以及小尺寸、行列数不等（$H \ne W$）的深度图，反投影结果精确；$u$ 对应列、$v$ 对应行，不能写反。
- 深度为 `0`、负数、`NaN`、`inf` 的像素被正确过滤；全部像素无效时返回形状 $(0, 3)$。
- 给定随机的相机位姿 `T_world_cam`（cam → world）及其逆、即外参 `T_cam_world`（world → cam）：`depth_to_pointcloud` 得到的点再经 `project_points` 投影回去，精确还原所有有效像素的 $(u, v)$ 坐标，且 `in_view` 全为 `True`。
- `project_points` 对 $Z \le 0$（含 $Z = 0$）的点输出 `NaN` 和 `in_view = False`，在 `np.errstate(divide="raise", invalid="raise")` 下不报错。
- 投影正好落在图像边界 $u = 0, v = 0$ 时算在视野内；落在 $u = W, v = H$ 或坐标为负时不在视野内；$N = 0$ 时返回形状 $(0, 2)$ 和 $(0,)$。
- 源码检查：不导入 `scipy`、`cv2`；两个函数和它们调用的同文件辅助函数里没有 `for`、`while`、推导式，也没有用 `map`、`filter`、`reduce`、`np.vectorize`、`np.apply_along_axis`、`np.frompyfunc` 或递归代替循环。
