import random

import pytest

from solution import RadixTree, Trie


def _lcp(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def _random_seqs(rng, count):
    """生成共享前缀较多的 token 序列，模拟多个请求共用 system prompt。"""
    prefixes = [[rng.randrange(5) for _ in range(rng.randrange(1, 6))] for _ in range(4)]
    seqs = []
    for _ in range(count):
        p = rng.choice(prefixes)
        seqs.append(p + [rng.randrange(4) for _ in range(rng.randrange(0, 6))])
    return seqs


@pytest.mark.parametrize("cls", [Trie, RadixTree])
def test_longest_prefix_match_random(cls):
    """Trie 和 RadixTree 的 match_prefix 等于与所有已插入序列的最长公共前缀"""
    rng = random.Random(0)
    tree = cls()
    inserted = []
    for seq in _random_seqs(rng, 60):
        tree.insert(seq)
        inserted.append(seq)
        q = rng.choice(inserted)[: rng.randrange(0, 8)] + [rng.randrange(5) for _ in range(rng.randrange(0, 4))]
        assert tree.match_prefix(q) == max(_lcp(q, s) for s in inserted), q
    assert tree.match_prefix([]) == 0
    assert tree.match_prefix([99]) == 0


def test_insert_returns_new_tokens_and_trie_nodes():
    """insert 返回此前未缓存的 token 数；Trie 每个节点一个 token"""
    trie = Trie()
    assert trie.insert([1, 2, 3, 4]) == 4
    assert trie.insert([1, 2, 5, 6]) == 2
    assert trie.insert([1, 2]) == 0
    assert trie.num_nodes() == 6
    tree = RadixTree()
    assert tree.insert([1, 2, 3, 4]) == 4
    assert tree.insert([1, 2, 5, 6]) == 2
    assert tree.insert([1, 2]) == 0
    assert tree.insert([1, 2, 3, 4, 7]) == 1
    assert tree.total_tokens() == 7


def test_radix_split_and_compression():
    """RadixTree 一条边存一段 token；插入分叉序列时把边切开"""
    tree = RadixTree()
    tree.insert([1, 2, 3, 4, 5])
    assert tree.num_nodes() == 1
    tree.insert([1, 2, 3, 9])
    assert tree.num_nodes() == 3  # [1,2,3] -> [4,5] 和 [9]
    tree.insert([1, 2])
    assert tree.num_nodes() == 4  # [1,2] -> [3] -> [4,5] 和 [9]
    assert tree.match_prefix([1, 2, 3, 4, 5, 6]) == 5
    assert tree.match_prefix([1, 2, 3, 4, 6]) == 4
    assert tree.total_tokens() == 6


def test_radix_total_tokens_equals_trie_nodes():
    """RadixTree 存储的 token 总数等于 Trie 的节点数，节点数不超过 Trie"""
    rng = random.Random(1)
    trie, tree = Trie(), RadixTree()
    for seq in _random_seqs(rng, 80):
        assert trie.insert(seq) == tree.insert(seq)
        assert tree.total_tokens() == trie.num_nodes()
        assert tree.num_nodes() <= trie.num_nodes()


def test_evict_least_recently_used_leaves():
    """evict 按最久未访问优先淘汰叶子，叶子删光后父节点成为新的叶子"""
    tree = RadixTree()
    tree.insert([1, 2, 3, 4])  # 时刻 1
    tree.insert([1, 2, 5, 6])  # 时刻 2，切出 [1,2]
    tree.insert([7, 8, 9])  # 时刻 3
    assert tree.match_prefix([1, 2, 3, 4]) == 4  # 时刻 4，刷新 [1,2] 和 [3,4]
    assert tree.total_tokens() == 9
    assert tree.evict(1) == 2  # 淘汰最久未访问的叶子 [5,6]
    assert tree.total_tokens() == 7
    assert tree.match_prefix([1, 2, 5, 6]) == 2
    assert tree.match_prefix([7, 8, 9]) == 3  # 时刻 6，[7,8,9] 被刷新
    assert tree.evict(1) == 2  # 叶子 [3,4] 的时刻 4 最早
    assert tree.match_prefix([1, 2, 3, 4]) == 2
    assert tree.match_prefix([7, 8, 9]) == 3
    assert tree.evict(100) == 5  # 依次淘汰 [1,2] 和 [7,8,9]，树为空
    assert tree.total_tokens() == 0 and tree.num_nodes() == 0
    assert tree.match_prefix([1, 2]) == 0
    assert tree.evict(5) == 0


def test_evict_then_reinsert():
    """淘汰后再插入，insert 只计算被淘汰部分；淘汰不破坏剩余前缀的匹配"""
    tree = RadixTree()
    system = [100, 101, 102, 103]
    tree.insert(system + [1, 2, 3])
    tree.insert(system + [4, 5])
    tree.insert(system + [6])
    tree.match_prefix(system + [6])
    freed = tree.evict(4)
    assert freed == 5  # [1,2,3] 和 [4,5] 两个叶子
    assert tree.total_tokens() == 5
    assert tree.match_prefix(system + [1, 2, 3]) == 4
    assert tree.insert(system + [1, 2, 3]) == 3
    assert tree.total_tokens() == 8
