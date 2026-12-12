从长度未知的数据流中采样。数据流只能遍历一次，内存只能保存与样本数 $k$ 相关的数据。

`reservoir_sample(stream, k, rng)` 返回流中 $k$ 个不同位置的元素。流的长度为 $n \ge k$ 时，$n$ 个元素中每个大小为 $k$ 的子集被选中的概率都是 $1/\binom{n}{k}$。流的元素少于 $k$ 个时返回全部元素。$k \le 0$ 时返回空列表。

`weighted_reservoir_sample(stream, k, rng)` 的流中每个元素是 `(item, weight)`，`weight` 为正数，否则抛出 `ValueError`。函数返回 $k$ 个 `item`。选中的集合与按权重依次不放回抽取 $k$ 次的结果同分布：每次抽取时，剩余元素被抽中的概率与其权重成正比。

两个函数只使用参数 `rng`（一个 `random.Random` 实例）产生随机数，返回列表中元素的顺序不限。

## 接口

```python
def reservoir_sample(stream, k: int, rng: random.Random) -> list: ...
def weighted_reservoir_sample(stream, k: int, rng: random.Random) -> list: ...
```

## 要求

- 元素不足 $k$ 个时返回全部元素，$k=0$ 和空流返回空列表，结果是流中 $k$ 个不同的元素。
- 相同种子的 `rng` 给出相同结果，不消耗全局 `random` 模块的状态。
- 20 万个元素的生成器只遍历一次，两个函数的峰值内存（`tracemalloc` 统计）低于 100 KB。
- $n=10$、$k=3$ 重复 2 万次，每个元素被选中的频率与 0.3 的差小于 0.02。
- $n=5$、$k=2$ 重复 2 万次，10 个二元子集各自的频率与 0.1 的差小于 0.015。
- 加权采样 $k=1$ 时选中频率与权重成正比。$k=2$ 时各二元子集的频率与依次不放回抽取的理论概率的差小于 0.02。权重为 0 时抛出 `ValueError`。
