import random
import tracemalloc
from collections import Counter
from itertools import combinations

import pytest

from solution import reservoir_sample, weighted_reservoir_sample


def _once(iterable):
    """只能遍历一次的流。"""
    yield from iterable


def test_small_streams():
    """元素不足 k 个时全部返回；k 为 0 返回空列表；结果是流中不重复的 k 个元素"""
    rng = random.Random(0)
    assert sorted(reservoir_sample(_once(range(3)), 5, rng)) == [0, 1, 2]
    assert reservoir_sample(_once(range(10)), 0, rng) == []
    assert reservoir_sample(_once([]), 3, rng) == []
    out = reservoir_sample(_once(range(1000)), 10, rng)
    assert len(out) == 10 and len(set(out)) == 10 and all(0 <= x < 1000 for x in out)


def test_uses_given_rng_only():
    """只使用传入的 rng：相同种子结果相同，不消耗全局 random 状态"""
    a = reservoir_sample(_once(range(500)), 7, random.Random(42))
    b = reservoir_sample(_once(range(500)), 7, random.Random(42))
    assert a == b
    wa = weighted_reservoir_sample(_once((i, i + 1) for i in range(200)), 5, random.Random(42))
    wb = weighted_reservoir_sample(_once((i, i + 1) for i in range(200)), 5, random.Random(42))
    assert wa == wb
    random.seed(123)
    expected = random.random()
    random.seed(123)
    reservoir_sample(_once(range(500)), 7, random.Random(1))
    weighted_reservoir_sample(_once((i, 1.0) for i in range(500)), 7, random.Random(1))
    assert random.random() == expected


def test_constant_memory_single_pass():
    """单次遍历流，内存只与 k 有关：20 万个元素的流，峰值内存低于 100 KB"""
    rng = random.Random(0)
    tracemalloc.start()
    out = reservoir_sample((i * 3 for i in range(200_000)), 5, rng)
    w = weighted_reservoir_sample(((i, 1 + i % 7) for i in range(200_000)), 5, rng)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert len(out) == 5 and len(w) == 5
    assert peak < 100_000, f"峰值内存 {peak} 字节，看起来保存了整个流"


def test_uniform_marginals():
    """等概率：n=10、k=3，每个元素被选中的频率接近 0.3"""
    rng = random.Random(1)
    trials = 20_000
    counts = Counter()
    for _ in range(trials):
        counts.update(reservoir_sample(_once(range(10)), 3, rng))
    for x in range(10):
        assert abs(counts[x] / trials - 0.3) < 0.02, (x, counts[x] / trials)


def test_uniform_subsets():
    """等概率到子集层面：n=5、k=2，10 个二元子集各自的频率接近 0.1"""
    rng = random.Random(2)
    trials = 20_000
    counts = Counter(frozenset(reservoir_sample(_once(range(5)), 2, rng)) for _ in range(trials))
    for s in combinations(range(5), 2):
        assert abs(counts[frozenset(s)] / trials - 0.1) < 0.015, (s, counts[frozenset(s)] / trials)


def test_weighted_single_item():
    """加权采样 k=1：选中概率与权重成正比"""
    rng = random.Random(3)
    weights = {"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0}
    trials = 20_000
    counts = Counter()
    for _ in range(trials):
        (x,) = weighted_reservoir_sample(_once(weights.items()), 1, rng)
        counts[x] += 1
    for x, w in weights.items():
        assert abs(counts[x] / trials - w / 10) < 0.02, (x, counts[x] / trials)


def test_weighted_pairs_without_replacement():
    """加权采样 k=2：等价于按权重依次不放回抽取两次，二元子集频率与理论值一致"""
    rng = random.Random(4)
    w = [1.0, 2.0, 3.0, 4.0]
    total = sum(w)
    trials = 20_000
    counts = Counter(frozenset(weighted_reservoir_sample(_once(enumerate(w)), 2, rng)) for _ in range(trials))
    for i, j in combinations(range(4), 2):
        p = w[i] / total * w[j] / (total - w[i]) + w[j] / total * w[i] / (total - w[j])
        assert abs(counts[frozenset((i, j))] / trials - p) < 0.02, ((i, j), p)
    with pytest.raises(ValueError):
        weighted_reservoir_sample(_once([("x", 1.0), ("y", 0.0)]), 1, rng)
