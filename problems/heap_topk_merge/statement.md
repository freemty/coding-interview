实现两个基于堆的流式操作，堆用 `heapq` 维护。

`top_k(iterable, k, key=None)` 只遍历一次输入，返回 `key` 值最大的 `k` 个元素，按 `key` 降序排列。`key` 为 `None` 时比较元素本身。`key` 相同时先到的元素排在前面，也优先被保留。元素本身不一定可比较。`k` 不大于 0 时返回空列表，`k` 超过元素个数时返回全部元素。内存占用只与 `k` 有关。

`merge_k_sorted(streams, key=None)` 输入若干个按 `key` 升序排列的可迭代对象，返回一个迭代器，按 `key` 升序依次产出所有元素。`key` 相同时编号较小的流的元素在前，同一个流内保持原顺序。输入流可以是无限的，所以合并是惰性的：产出前 $m$ 个元素时，每个流最多比已产出的元素多读一个元素。

## 接口

```python
def top_k(iterable, k: int, key=None) -> list: ...
def merge_k_sorted(streams, key=None) -> Iterator: ...
```

## 要求

- `top_k` 的结果等于全部元素降序排序后的前 `k` 个。`k` 为 0 或超过元素个数时同样正确。在 logits 上与 `torch.topk` 的结果一致。
- `top_k` 支持 `key`，同 `key` 的元素按到达顺序排列，元素可以是不可比较的字典。
- `top_k` 的函数体调用 `heapq` 的堆操作，不调用 `sorted`、`list.sort`、`heapq.nlargest`、`heapq.nsmallest`。在 10 万个元素的生成器上 `k=8` 时峰值内存低于 200 KB。
- `merge_k_sorted` 的结果等于全部元素排序后的结果，空流和空输入都正确。
- `merge_k_sorted` 支持 `key`，并按上面的规则处理相同的 `key`。元素可以是不可比较的字典。
- `merge_k_sorted` 能合并无限流，取前 30 个输出时三个流总共最多读取 33 个元素。函数体不调用 `sorted`、`list.sort`、`heapq.merge`。
