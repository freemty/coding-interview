import heapq
import random


def reservoir_sample(stream, k, rng):
    """Algorithm R：单次遍历 stream，等概率地返回 k 个元素（不足 k 个时全部返回）。"""
    reservoir = []
    if k <= 0:
        return reservoir
    for i, item in enumerate(stream):
        if i < k:
            reservoir.append(item)
        else:
            j = rng.randrange(i + 1)  # 0..i 上均匀
            if j < k:
                reservoir[j] = item
    return reservoir


def weighted_reservoir_sample(stream, k, rng):
    """A-Res（Efraimidis-Spirakis）：stream 的元素是 (item, weight)，key = u ** (1 / weight)，保留 key 最大的 k 个。"""
    if k <= 0:
        return []
    heap = []  # 小根堆，堆顶是 key 最小的元素
    for seq, (item, weight) in enumerate(stream):
        if weight <= 0:
            raise ValueError("权重必须为正数")
        key = rng.random() ** (1.0 / weight)
        if len(heap) < k:
            heapq.heappush(heap, (key, seq, item))
        elif key > heap[0][0]:
            heapq.heapreplace(heap, (key, seq, item))
    return [item for _, _, item in heap]


if __name__ == "__main__":
    rng = random.Random(0)
    print(reservoir_sample(iter(range(100)), 5, rng))
    counts = [0] * 10
    for _ in range(10000):
        for x in reservoir_sample(range(10), 3, rng):
            counts[x] += 1
    print("每个元素被选中的频率（理论值 0.3）:", [round(c / 10000, 3) for c in counts])
    w_counts = {"a": 0, "b": 0, "c": 0}
    for _ in range(10000):
        (x,) = weighted_reservoir_sample([("a", 1), ("b", 2), ("c", 7)], 1, rng)
        w_counts[x] += 1
    print("按权重采样的频率（理论值 0.1, 0.2, 0.7）:", {k: v / 10000 for k, v in w_counts.items()})
