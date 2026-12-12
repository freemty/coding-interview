import ast
import inspect
import itertools
import random
import tracemalloc
import types

import pytest
import torch

import solution
from solution import merge_k_sorted, top_k


def _calls_in(fn):
    tree = ast.parse(inspect.getsource(fn).lstrip())
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            names.add(f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else "")
    return names


@pytest.mark.parametrize("n,k", [(100, 5), (50, 50), (10, 20), (30, 0)])
def test_top_k_values(n, k):
    """top_k 返回最大的 k 个元素并按降序排列，k 为 0 或超过元素个数时同样正确"""
    rng = random.Random(n + k)
    data = [rng.randrange(1000) for _ in range(n)]
    assert top_k(iter(data), k) == sorted(data, reverse=True)[:k]


def test_top_k_matches_torch_topk():
    """在 logits 上取 top-k，结果与 torch.topk 一致"""
    torch.manual_seed(0)
    logits = torch.randn(5000)
    vals, _ = torch.topk(logits, 10)
    got = top_k((x for x in logits.tolist()), 10)
    torch.testing.assert_close(torch.tensor(got), vals)


def test_top_k_key_and_ties():
    """支持 key；key 相同时先到的元素在前，元素本身不必可比较"""
    items = [{"tok": "a", "score": 1.0}, {"tok": "b", "score": 3.0}, {"tok": "c", "score": 2.0},
             {"tok": "d", "score": 3.0}, {"tok": "e", "score": 2.0}, {"tok": "f", "score": 3.0}]
    got = top_k(items, 4, key=lambda d: d["score"])
    assert [d["tok"] for d in got] == ["b", "d", "f", "c"]
    got = top_k(items, 2, key=lambda d: d["score"])
    assert [d["tok"] for d in got] == ["b", "d"]


def test_top_k_uses_bounded_heap():
    """单次遍历流式输入，用 heapq 维护大小为 k 的堆：不排序整个输入，内存与输入长度无关"""
    calls = _calls_in(top_k)
    assert not calls & {"sorted", "sort", "nlargest", "nsmallest"}, f"不能使用 {calls & {'sorted', 'sort', 'nlargest', 'nsmallest'}}"
    assert calls & {"heappush", "heappop", "heapreplace", "heappushpop", "heapify"}, "需要用 heapq 维护堆"
    rng = random.Random(0)
    stream = (rng.random() for _ in range(100_000))
    tracemalloc.start()
    out = top_k(stream, 8)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert len(out) == 8 and out == sorted(out, reverse=True)
    assert peak < 200_000, f"峰值内存 {peak} 字节，看起来保存了整个输入"


def test_merge_k_sorted_basic():
    """合并若干升序列表，包括空列表；结果与排序全部元素一致"""
    rng = random.Random(0)
    streams = [sorted(rng.randrange(100) for _ in range(rng.randrange(0, 20))) for _ in range(7)]
    streams.append([])
    out = merge_k_sorted(streams)
    assert isinstance(out, types.GeneratorType) or hasattr(out, "__next__"), "应返回迭代器"
    assert list(out) == sorted(itertools.chain.from_iterable(streams))
    assert list(merge_k_sorted([])) == []
    assert list(merge_k_sorted([[], []])) == []


def test_merge_k_sorted_key_and_stability():
    """支持 key；key 相同时编号小的流在前，同一流内保持原顺序"""
    a = [(1, "a0"), (2, "a1"), (2, "a2")]
    b = [(1, "b0"), (2, "b1")]
    c = [(0, "c0"), (2, "c1")]
    out = list(merge_k_sorted([a, b, c], key=lambda t: t[0]))
    assert [t[1] for t in out] == ["c0", "a0", "b0", "a1", "a2", "b1", "c1"]
    payload = [[(1, {"x": 1})], [(1, {"x": 2})]]  # 字典不可比较
    assert [d["x"] for _, d in merge_k_sorted(payload, key=lambda t: t[0])] == [1, 2]


def test_merge_k_sorted_is_lazy():
    """惰性合并：能处理无限流，取前 m 个输出时每个流最多多读一个元素"""
    pulled = [0, 0, 0]

    def counting(i, start, step):
        for x in itertools.count(start, step):
            pulled[i] += 1
            yield x

    streams = [counting(0, 0, 3), counting(1, 1, 3), counting(2, 2, 3)]
    first = list(itertools.islice(merge_k_sorted(streams), 30))
    assert first == list(range(30))
    assert sum(pulled) <= 30 + 3, f"读取了 {sum(pulled)} 个元素"
    calls = _calls_in(merge_k_sorted)
    assert not calls & {"sorted", "sort", "merge"}, "需要自己用 heapq 维护 k 个流的当前元素"
