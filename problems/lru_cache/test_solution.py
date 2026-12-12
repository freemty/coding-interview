import ast
import inspect
import random
import time

import pytest

import solution
from solution import LRUCache


def _walk(cache):
    """从 head 走到 tail，同时检查每个节点的 prev 指针。"""
    keys = []
    node = cache.head.next
    prev = cache.head
    while node is not cache.tail:
        assert node.prev is prev, "双向链表的 prev 指针不一致"
        assert cache.map[node.key] is node, "哈希表应把键映射到链表节点"
        keys.append(node.key)
        prev, node = node, node.next
        assert len(keys) <= cache.capacity + 1, "链表出现环或长度超过容量"
    assert cache.tail.prev is prev
    return keys


def test_basic_get_put():
    """get 命中返回值并刷新顺序，未命中返回 -1；容量满时淘汰最久未使用的键"""
    cache = LRUCache(2)
    assert cache.put(1, 10) is None
    assert cache.put(2, 20) is None
    assert cache.get(1) == 10
    assert cache.put(3, 30) == 2
    assert cache.get(2) == -1
    assert cache.put(4, 40) == 1
    assert cache.get(1) == -1
    assert cache.get(3) == 30
    assert cache.get(4) == 40
    assert len(cache) == 2


def test_update_existing_key():
    """更新已有键会改写值并移到最近使用端，不触发淘汰"""
    cache = LRUCache(2)
    cache.put("a", 1)
    cache.put("b", 2)
    assert cache.put("a", 100) is None
    assert len(cache) == 2
    assert cache.keys() == ["a", "b"]
    assert cache.put("c", 3) == "b"
    assert cache.get("a") == 100
    one = LRUCache(1)
    one.put(1, 1)
    assert one.put(2, 2) == 1
    assert one.get(1) == -1 and one.get(2) == 2
    with pytest.raises(ValueError):
        LRUCache(0)


def test_linked_list_structure():
    """哈希表加双向链表：head 和 tail 哨兵、prev 和 next 指针、节点顺序与 keys() 一致"""
    cache = LRUCache(3)
    assert cache.head.next is cache.tail and cache.tail.prev is cache.head
    for k in [1, 2, 3]:
        cache.put(k, k)
    assert _walk(cache) == [3, 2, 1]
    cache.get(1)
    assert _walk(cache) == [1, 3, 2]
    cache.put(4, 4)
    assert _walk(cache) == [4, 1, 3]
    assert cache.keys() == [4, 1, 3]
    assert set(cache.map) == {1, 3, 4}


def test_random_ops_against_model():
    """随机操作序列与按列表模拟的 LRU 行为一致，链表结构始终合法"""
    rng = random.Random(0)
    cache = LRUCache(8)
    order = []  # 最近使用在前
    values = {}
    for _ in range(3000):
        k = rng.randrange(20)
        if rng.random() < 0.5:
            got = cache.get(k)
            if k in values:
                assert got == values[k]
                order.remove(k)
                order.insert(0, k)
            else:
                assert got == -1
        else:
            v = rng.randrange(1000)
            evicted = cache.put(k, v)
            if k in values:
                order.remove(k)
                expect = None
            elif len(order) == 8:
                expect = order.pop()
                del values[expect]
            else:
                expect = None
            assert evicted == expect
            order.insert(0, k)
            values[k] = v
    assert _walk(cache) == order


def test_no_ordereddict_or_lru_cache():
    """不能用 OrderedDict、functools.lru_cache 或 deque 代替哈希表加双向链表"""
    tree = ast.parse(inspect.getsource(solution))
    banned = {"OrderedDict", "lru_cache", "deque", "move_to_end"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            assert node.id not in banned, f"不能使用 {node.id}"
        elif isinstance(node, ast.Attribute):
            assert node.attr not in banned, f"不能使用 {node.attr}"
            if isinstance(node.value, ast.Name) and node.value.id == "functools":
                assert node.attr != "cache", "不能使用 functools.cache"
        elif isinstance(node, ast.alias):
            assert node.name.split(".")[-1] not in banned | {"cache"}, f"不能导入 {node.name}"


def _bench(capacity, ops=8000):
    rng = random.Random(1)
    keys = [rng.randrange(2 * capacity) for _ in range(ops)]
    cache = LRUCache(capacity)
    for k in range(capacity):
        cache.put(k, k)
    t0 = time.perf_counter()
    for i, k in enumerate(keys):
        if i & 1:
            cache.get(k)
        else:
            cache.put(k, i)
    return time.perf_counter() - t0


def test_operations_are_constant_time():
    """get 和 put 是 O(1)：容量放大 100 倍，单次操作耗时基本不变"""
    small = min(_bench(40) for _ in range(3))
    large = min(_bench(4000) for _ in range(3))
    assert large < 6 * small + 0.01, f"容量 40 用时 {small:.4f}s，容量 4000 用时 {large:.4f}s"
