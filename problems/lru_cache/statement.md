实现一个容量固定的 Least Recently Used（LRU）缓存。缓存最多保存 `capacity` 个键值对。写入新键时如果缓存已满，先淘汰最久未被访问的键。`get` 命中和 `put` 写入都算一次访问。

缓存由哈希表和双向链表组成，`get` 和 `put` 的时间复杂度都是 $O(1)$。不能用 `collections.OrderedDict`、`collections.deque`、`functools.lru_cache` 或 `functools.cache` 代替这两个结构。

## 接口

```python
class LRUCache:
    capacity: int
    map: dict    # 键 -> 链表节点
    head: ...    # 哨兵节点，head.next 是最近访问的节点
    tail: ...    # 哨兵节点，tail.prev 是最久未访问的节点

    def __init__(self, capacity: int): ...  # capacity <= 0 时抛出 ValueError
    def get(self, key): ...                 # 命中返回值，未命中返回 -1
    def put(self, key, value): ...          # 返回被淘汰的键，没有淘汰时返回 None
    def __len__(self) -> int: ...
    def keys(self) -> list: ...             # 从最近访问到最久未访问的键
```

链表节点有 `key`、`value`、`prev`、`next` 四个属性。

## 要求

- `get` 命中时返回值并把该键移到最近访问端，未命中返回 `-1`。容量满时 `put` 新键淘汰最久未访问的键，并返回这个键。
- `put` 已有的键会更新值并移到最近访问端，不触发淘汰。`capacity` 为 0 时抛出 `ValueError`。
- 从 `head` 沿 `next` 走到 `tail` 得到的键序列等于 `keys()`，每个节点的 `prev` 指向前一个节点，`map[node.key] is node`。
- 3000 次随机操作的结果与按列表模拟的 LRU 一致。
- 源码中不出现 `OrderedDict`、`deque`、`lru_cache`、`move_to_end`，也不导入 `functools.cache`。
- 容量从 40 增大到 4000，相同次数的操作耗时不超过原来的 6 倍。
