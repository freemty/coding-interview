推理服务的 prefix cache 按 token 序列保存已经算好的 KV cache。新请求到达时，服务先找出它与已缓存序列的最长公共前缀，只计算前缀之后的 token。本题实现两种前缀树。

`Trie` 的每个节点对应一个 token。`RadixTree` 是压缩前缀树：每条边保存一段 token 序列，只有一个子节点的路径被压缩成一条边。插入的序列在某条边的中途与边上的 token 分叉时，这条边在分叉处切成两段。两种树都要求插入和最长前缀匹配。

`RadixTree` 还要支持按最久未访问优先的淘汰。树维护一个逻辑时钟，每次调用 `insert` 或 `match_prefix` 时钟加 1。`insert` 把路径上所有节点的访问时间设为当前时钟。`match_prefix` 把至少匹配了一个 token 的节点的访问时间设为当前时钟，包括只匹配了一部分边的节点，但不改变树的结构。切边产生的下半段节点保留原节点的访问时间。`evict(num_tokens)` 反复删除访问时间最早的叶子节点（根节点除外），直到释放的 token 数不少于 `num_tokens` 或树为空。删掉子节点后变成叶子的节点也参与后续淘汰。淘汰后不合并节点。

## 接口

```python
class Trie:
    def __init__(self): ...
    def insert(self, tokens: list[int]) -> int: ...        # 返回此前未缓存的 token 数
    def match_prefix(self, tokens: list[int]) -> int: ...  # 最长已缓存前缀的长度
    def num_nodes(self) -> int: ...                        # 不含根节点

class RadixTree:
    def __init__(self): ...
    def insert(self, tokens: list[int]) -> int: ...        # 返回此前未缓存的 token 数
    def match_prefix(self, tokens: list[int]) -> int: ...  # 最长已缓存前缀的长度
    def evict(self, num_tokens: int) -> int: ...           # 返回实际释放的 token 数
    def total_tokens(self) -> int: ...                     # 所有边上的 token 总数
    def num_nodes(self) -> int: ...                        # 不含根节点
```

## 要求

- 两种树在随机插入的序列上，`match_prefix` 的结果等于查询序列与所有已插入序列的最长公共前缀长度。空查询和不存在的首 token 返回 0。
- `insert` 返回此前未缓存的 token 数。`Trie` 的节点数等于不同前缀的个数。
- `RadixTree` 插入分叉序列时切边，节点数与压缩前缀树的定义一致。
- 随机插入过程中，`RadixTree.total_tokens()` 始终等于 `Trie.num_nodes()`，两者的 `insert` 返回值相同。
- `evict` 按访问时间从早到晚淘汰叶子，父节点在子节点删光后成为可淘汰的叶子。树为空后 `evict` 返回 0。
- 淘汰后剩余前缀仍能匹配，再次插入时只计入被淘汰的部分。
