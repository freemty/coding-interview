给定一个二值 mask（例如逐帧的「接触」「静止」检测结果），把其中长度小于 `min_run_length` 的连续 `True` 段（游程）全部置为 `False`，长度不小于 `min_run_length` 的游程保持不变，`False` 位置保持不变。

输入 `mask` 的形状为 $(\dots, T)$，沿最后一维（时间维）计算游程，各条序列互不影响：一条序列末尾的游程不能和下一条序列开头的游程连在一起。`mask` 可以是 `bool` 数组，也可以是只含 0 和 1 的整数数组。`min_run_length` 是正整数，等于 1 时输出与输入相同。

输出为与 `mask` 同形状的 `bool` 数组，不修改输入。

例如 `min_run_length = 3` 时：

```
mask:   1 1 0 1 1 1 0 0 1 1 1 1 0 1
output: 0 0 0 1 1 1 0 0 1 1 1 1 0 0
```

## 接口

```python
def remove_short_runs(mask, min_run_length: int) -> np.ndarray   # (..., T) bool
```

## 要求

- 一维输入的结果与逐元素扫描的参考实现一致，覆盖随机 mask 和 `min_run_length` 取 1 到 8。
- 游程贴着序列首尾、全 0、全 1、长度 0 的序列、`min_run_length` 大于 $T$ 时结果正确。
- 二维和三维输入按最后一维逐条处理，相邻序列的游程不会连在一起。
- 输入为 0/1 整数数组时同样正确；输出 dtype 为 `bool`；输入数组不被修改。
- 规模：形状 $(64, 2 \times 10^5)$、`min_run_length = 50` 时 3 秒内完成。
- 源码检查：不导入 `scipy`、`itertools`；函数体里没有 `for`、`while`、推导式，也没有用 `map`、`filter`、`np.vectorize`、`np.apply_along_axis` 或递归代替循环。
