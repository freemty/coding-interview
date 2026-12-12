import hashlib
import random
from collections import Counter

import pytest

from solution import ConsistentHashRouter, hash64


def _h(data):
    return int.from_bytes(hashlib.md5(data).digest()[:8], "big")


def _brute_force(nodes, vnodes, key):
    """不排序的参考实现：顺时针方向第一个哈希值不小于 key 哈希的虚拟节点，没有就回绕到最小的。"""
    points = [(_h(f"{n}#{i}".encode()), n) for n in nodes for i in range(vnodes)]
    hk = _h(key)
    after = [p for p in points if p[0] >= hk]
    return min(after or points)[1]


def _random_prompts(rng, count, length=12):
    return [[rng.randrange(50_000) for _ in range(length)] for _ in range(count)]


def test_hash64_definition():
    """hash64 取 MD5 摘要前 8 字节按大端序解释"""
    for data in [b"", b"gpu-0#0", "你好".encode()]:
        assert hash64(data) == _h(data)


def test_matches_brute_force_ring():
    """路由结果与暴力扫描整个环一致（含回绕到环首的情况）"""
    nodes = ["node-a", "node-b", "node-c"]
    router = ConsistentHashRouter(nodes, vnodes=20, prefix_len=8)
    rng = random.Random(0)
    for _ in range(300):
        key = bytes(rng.randrange(256) for _ in range(rng.randrange(1, 12)))
        assert router.get_node(key) == _brute_force(nodes, 20, key)
    for prompt in _random_prompts(rng, 100):
        key = ",".join(map(str, prompt[:8])).encode()
        assert router.route(prompt) == _brute_force(nodes, 20, key)
    assert router.nodes == set(nodes)


def test_prefix_affinity():
    """前 prefix_len 个 token 相同的请求路由到同一实例，后缀不影响路由"""
    router = ConsistentHashRouter([f"gpu-{i}" for i in range(4)], vnodes=50, prefix_len=16)
    rng = random.Random(1)
    targets = set()
    for _ in range(50):
        system = [rng.randrange(50_000) for _ in range(16)]
        node = router.route(system)
        targets.add(node)
        for _ in range(5):
            suffix = [rng.randrange(50_000) for _ in range(rng.randrange(0, 20))]
            assert router.route(system + suffix) == node
    assert len(targets) > 1, "不同前缀应分散到多个实例"
    short = [3, 1, 4]
    assert router.route(short) == router.get_node(b"3,1,4")


def test_add_node_moves_minimal_keys():
    """新增实例时只有一部分请求迁移，并且全部迁到新实例"""
    rng = random.Random(2)
    prompts = _random_prompts(rng, 3000)
    router = ConsistentHashRouter(["n0", "n1", "n2"], vnodes=200, prefix_len=12)
    before = [router.route(p) for p in prompts]
    router.add_node("n3")
    after = [router.route(p) for p in prompts]
    moved = [(b, a) for b, a in zip(before, after) if b != a]
    assert all(a == "n3" for _, a in moved)
    assert 0.15 < len(moved) / len(prompts) < 0.35, f"迁移比例 {len(moved) / len(prompts):.3f}，理论约 0.25"


def test_remove_node_only_moves_its_keys():
    """删除实例时只有原本属于该实例的请求迁移"""
    rng = random.Random(3)
    prompts = _random_prompts(rng, 2000)
    router = ConsistentHashRouter(["n0", "n1", "n2", "n3"], vnodes=100, prefix_len=12)
    before = [router.route(p) for p in prompts]
    router.remove_node("n1")
    after = [router.route(p) for p in prompts]
    for b, a in zip(before, after):
        if b != "n1":
            assert a == b
        else:
            assert a != "n1"
    assert router.nodes == {"n0", "n2", "n3"}


def test_virtual_nodes_balance_load():
    """虚拟节点让负载均衡：5 个实例各 200 个虚拟节点，每个实例分到 12% 到 28% 的请求"""
    rng = random.Random(4)
    router = ConsistentHashRouter([f"gpu-{i}" for i in range(5)], vnodes=200, prefix_len=12)
    counts = Counter(router.route(p) for p in _random_prompts(rng, 5000))
    assert len(counts) == 5
    for node, c in counts.items():
        assert 0.12 < c / 5000 < 0.28, f"{node} 分到 {c / 5000:.3f}"


def test_errors():
    """重复添加抛 ValueError，删除不存在的实例抛 KeyError，空环路由抛 RuntimeError"""
    router = ConsistentHashRouter(vnodes=10)
    with pytest.raises(RuntimeError):
        router.route([1, 2, 3])
    router.add_node("a")
    with pytest.raises(ValueError):
        router.add_node("a")
    with pytest.raises(KeyError):
        router.remove_node("b")
    router.remove_node("a")
    with pytest.raises(RuntimeError):
        router.get_node(b"x")
