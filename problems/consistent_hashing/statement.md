多个推理实例各自保存 prefix cache。路由器把相同前缀的请求发到同一个实例，以复用该实例上已缓存的 KV。实例增减时，只有一小部分请求改变去向。本题用带虚拟节点的一致性哈希实现这个路由器。

哈希函数 `hash64(data)` 对字节串计算 MD5 摘要，取前 8 个字节按大端序解释成无符号整数。哈希环是 $[0, 2^{64})$ 上的一个圆。每个实例在环上有 `vnodes` 个虚拟节点，名为 `name` 的实例的第 $i$ 个虚拟节点位于 `hash64(f"{name}#{i}".encode())`。

`get_node(key)` 计算 `hash64(key)`，在环上找哈希值不小于它的第一个虚拟节点，返回该虚拟节点所属的实例。不存在这样的虚拟节点时回绕到哈希值最小的虚拟节点。多个虚拟节点哈希值相同时，取实例名较小的。`route(tokens)` 取请求的前 `prefix_len` 个 token（不足时取全部），用逗号连接它们的十进制表示，编码成字节串后调用 `get_node`。例如 `[3, 1, 4]` 对应 `b"3,1,4"`。

查找的时间复杂度为 $O(\log V)$，其中 $V$ 是环上虚拟节点的总数。

## 接口

```python
def hash64(data: bytes) -> int: ...

class ConsistentHashRouter:
    def __init__(self, nodes=(), vnodes: int = 100, prefix_len: int = 32): ...
    @property
    def nodes(self) -> set[str]: ...
    def add_node(self, name: str) -> None: ...     # 已存在时抛出 ValueError
    def remove_node(self, name: str) -> None: ...  # 不存在时抛出 KeyError
    def get_node(self, key: bytes) -> str: ...     # 环为空时抛出 RuntimeError
    def route(self, tokens: list[int]) -> str: ...
```

## 要求

- `hash64` 与上述定义一致。
- `get_node` 和 `route` 的结果与暴力扫描全部虚拟节点的结果一致，包括回绕到环首的情况。
- 前 `prefix_len` 个 token 相同的请求路由到同一实例，后缀不影响路由。不同前缀分散到多个实例。
- 3 个实例增加到 4 个时，迁移的请求全部迁到新实例，迁移比例在 0.15 到 0.35 之间。
- 删除实例时，只有原本属于该实例的请求改变去向。
- 5 个实例各有 200 个虚拟节点时，每个实例分到的请求比例在 0.12 到 0.28 之间。
- 重复添加、删除不存在的实例、在空环上路由时抛出对应的异常。
