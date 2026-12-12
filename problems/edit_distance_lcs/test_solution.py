import random
import tracemalloc

import pytest

from solution import edit_distance, lcs, lcs_length


def _ref_edit(a, b):
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        for j in range(len(b) + 1):
            if i == 0 or j == 0:
                dp[i][j] = i + j
            elif a[i - 1] == b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j - 1], dp[i - 1][j], dp[i][j - 1])
    return dp[-1][-1]


def _ref_lcs(a, b):
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            dp[i][j] = dp[i - 1][j - 1] + 1 if a[i - 1] == b[j - 1] else max(dp[i - 1][j], dp[i][j - 1])
    return dp[-1][-1]


def _is_subsequence(sub, seq):
    it = iter(seq)
    return all(any(x == y for y in it) for x in sub)


@pytest.mark.parametrize(
    "a,b,dist,common",
    [("kitten", "sitting", 3, 4), ("", "abc", 3, 0), ("abc", "", 3, 0), ("", "", 0, 0),
     ("intention", "execution", 5, 5), ("ABCBDAB", "BDCABA", 5, 4), ("same", "same", 0, 4)],
)
def test_known_cases(a, b, dist, common):
    """经典例子和空串边界：编辑距离与最长公共子序列长度"""
    assert edit_distance(a, b) == dist
    assert lcs_length(a, b) == common


def test_random_against_full_table():
    """随机字符串和 token 列表上，与完整二维表的动态规划结果一致"""
    rng = random.Random(0)
    for _ in range(150):
        a = [rng.randrange(4) for _ in range(rng.randrange(0, 15))]
        b = [rng.randrange(4) for _ in range(rng.randrange(0, 15))]
        if rng.random() < 0.5:
            a, b = "".join("acgt"[x] for x in a), "".join("acgt"[x] for x in b)
        assert edit_distance(a, b) == _ref_edit(a, b), (a, b)
        assert lcs_length(a, b) == _ref_lcs(a, b), (a, b)


def test_lcs_reconstruction():
    """lcs 返回的序列同时是两个输入的子序列，长度等于 lcs_length"""
    rng = random.Random(1)
    assert lcs("", "abc") == []
    for _ in range(100):
        a = [rng.randrange(5) for _ in range(rng.randrange(0, 20))]
        b = [rng.randrange(5) for _ in range(rng.randrange(0, 20))]
        s = list(lcs(a, b))
        assert len(s) == _ref_lcs(a, b)
        assert _is_subsequence(s, a) and _is_subsequence(s, b), (a, b, s)


def test_symmetry_and_triangle():
    """编辑距离满足对称性和三角不等式；edit_distance >= max(len) - lcs_length"""
    rng = random.Random(2)
    for _ in range(60):
        a, b, c = ("".join(rng.choice("ab") for _ in range(rng.randrange(0, 10))) for _ in range(3))
        assert edit_distance(a, b) == edit_distance(b, a)
        assert edit_distance(a, c) <= edit_distance(a, b) + edit_distance(b, c)
        assert edit_distance(a, b) >= max(len(a), len(b)) - lcs_length(a, b)


@pytest.mark.parametrize("fn", [edit_distance, lcs_length], ids=["edit_distance", "lcs_length"])
@pytest.mark.parametrize("long_first", [True, False])
def test_space_compression(fn, long_first):
    """空间压缩：额外内存 O(min(m, n))，长度 6000 和 40 的输入峰值内存低于 24 KB"""
    rng = random.Random(3)
    long_s = "".join(rng.choice("abcd") for _ in range(6000))
    short_s = "".join(rng.choice("abcd") for _ in range(40))
    a, b = (long_s, short_s) if long_first else (short_s, long_s)
    expected = (_ref_edit if fn is edit_distance else _ref_lcs)(long_s[:300], short_s)
    assert fn(long_s[:300], short_s) == expected
    tracemalloc.start()
    fn(a, b)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 24_000, f"峰值内存 {peak} 字节，应只保留较短输入长度的一两行"
