import heapq


def _identity(x):
    return x


def top_k(iterable, k, key=None):
    """返回 key 最大的 k 个元素，按 key 降序；key 相同时先到的元素在前。"""
    if k <= 0:
        return []
    key = key or _identity
    # 堆顶是最先被替换的元素：key 最小，key 相同时到达最晚
    heap = []
    for seq, item in enumerate(iterable):
        entry = (key(item), -seq, item)
        if len(heap) < k:
            heapq.heappush(heap, entry)
        elif entry[0] > heap[0][0]:
            heapq.heapreplace(heap, entry)
    out = []
    while heap:
        out.append(heapq.heappop(heap)[2])
    out.reverse()
    return out


def merge_k_sorted(streams, key=None):
    """惰性合并 k 个按 key 升序的流；key 相同时编号小的流在前。"""
    key = key or _identity
    iters = [iter(s) for s in streams]
    heap = []
    sentinel = object()
    for idx, it in enumerate(iters):
        first = next(it, sentinel)
        if first is not sentinel:
            heap.append((key(first), idx, first))
    heapq.heapify(heap)
    while heap:
        _, idx, item = heap[0]
        yield item
        nxt = next(iters[idx], sentinel)
        if nxt is sentinel:
            heapq.heappop(heap)
        else:
            heapq.heapreplace(heap, (key(nxt), idx, nxt))


if __name__ == "__main__":
    import itertools

    print(top_k([3, 1, 4, 1, 5, 9, 2, 6], 3))  # [9, 6, 5]
    logits = [("a", 0.1), ("b", 2.0), ("c", 1.5), ("d", 2.0)]
    print(top_k(logits, 2, key=lambda x: x[1]))  # [('b', 2.0), ('d', 2.0)]
    merged = merge_k_sorted([[1, 4, 7], [2, 5, 8], [3, 6, 9]])
    print(list(merged))
    evens, odds = itertools.count(0, 2), itertools.count(1, 2)
    print(list(itertools.islice(merge_k_sorted([evens, odds]), 10)))
