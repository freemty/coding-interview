用 NumPy 实现点云的体素降采样。

输入点云 `points` 形状为 $(N, 3)$。空间按边长 $s$ 的轴对齐网格划分成体素，网格原点为 $o$（`origin`，形状 $(3,)$，缺省为零向量）。`voxel_size` 是正标量，或形状 $(3,)$ 的数组（三个轴边长不同）。点 $p$ 所属体素的整数索引为

$$
v(p) = \left\lfloor \frac{p - o}{s} \right\rfloor
$$

逐分量向下取整，所以负坐标也向负无穷取整，恰好落在体素边界上的点归入较大索引的那个体素（例如 $s = 0.5$ 时 $x = 0.5$ 属于索引 1，$x = -0.5$ 属于索引 $-1$）。

对每个至少含一个点的体素输出一个点：体素内所有点坐标的均值。输出形状 $(K, 3)$，$K$ 是非空体素个数；各行按体素索引 $(v_x, v_y, v_z)$ 的字典序从小到大排列（先比 $v_x$，再比 $v_y$，再比 $v_z$）。

可选参数 `features` 是每个点附带的特征（例如颜色），形状 $(N, C)$。给了 `features` 时返回二元组 `(points_out, features_out)`，`features_out` 形状 $(K, C)$，第 $j$ 行是第 $j$ 个输出体素内各点特征的均值；不给时只返回 `points_out`。

$N = 0$ 时返回形状 $(0, 3)$（和 $(0, C)$）的数组。函数不修改输入。

## 接口

```python
def voxel_downsample(points, voxel_size, origin=None, features=None)
    # features 为 None：返回 np.ndarray (K, 3)
    # 否则：返回 (np.ndarray (K, 3), np.ndarray (K, C))
```

## 要求

- 随机点云（含负坐标、给定 `origin`、三个轴边长不同）的结果与逐点放进 dict 分组的参考实现一致，输入不被修改。
- 负坐标按向下取整分组：$(-1, 0)$ 里的点和 $[0, 1)$ 里的点不会被合并。
- 恰好落在体素边界上的点按 $\lfloor (p - o)/s \rfloor$ 归属；输出行按体素索引的字典序排列。
- `features` 与坐标一起按体素求均值，行与输出点一一对应。
- 空输入返回形状 $(0, 3)$（和 $(0, C)$）；所有点在同一个体素内时输出它们的均值。
- $2 \times 10^4$ 个点的点云结果与参考实现一致。
- 源码检查：不导入 `scipy`、`open3d`、`sklearn`、`pandas`；函数体（含调用的同文件辅助函数）里没有 `for`、`while`、推导式，也没有用 `map`、`filter`、`np.vectorize`、`np.apply_along_axis` 或递归代替循环。
