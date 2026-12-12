给定一个类似 SQL `WHERE` 子句的谓词树和一张按列存储的表，返回每一行是否满足谓词。

表 `table` 是一个字典，键为列名，值为长度相同的一维 NumPy 数组，行数记为 $n$。

谓词树的每个结点是一个字典：

- 比较结点 `{"op": "cmp", "col": 列名, "cmp": 比较符, "value": 常数}`，比较符为 `"=="`、`"!="`、`"<"`、`"<="`、`">"`、`">="` 之一，表示 `table[col] <比较符> value`；比较符为 `"in"` 时 `value` 是一个列表，表示该列的值属于列表。
- 逻辑结点 `{"op": "and", "children": [...]}`、`{"op": "or", "children": [...]}`：子结点的逐行与、或。`children` 为空时，`and` 的结果全为 `True`，`or` 的结果全为 `False`。
- 取反结点 `{"op": "not", "children": [子结点]}`，恰好一个子结点。

`op` 或 `cmp` 不在上述取值中时抛出 `ValueError`。返回长度为 $n$ 的 `bool` 数组。不修改输入的树和表。

树的深度可能超过 Python 的递归上限。

## 接口

```python
def filter_rows(tree: dict, table: dict[str, np.ndarray]) -> np.ndarray   # (n,) bool
```

## 要求

- 手写的小例子（各比较符、`in`、嵌套的 `and`/`or`/`not`）结果正确。
- 随机生成的谓词树上与递归参考实现一致。
- 深度为 800 的树（长链的 `not` 和 `and` 嵌套）在递归上限设为 400 时能正常求值。
- 空的 `and`、`or` 按约定处理；未知的 `op` 或 `cmp` 抛出 `ValueError`；输入的树不被修改。
- 规模：$10^5$ 行、约 4000 个结点的树 2 秒内完成。
