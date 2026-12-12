def edit_distance(a, b):
    """Levenshtein 距离：插入、删除、替换代价都是 1。额外空间 O(min(len(a), len(b)))。"""
    if len(a) < len(b):
        a, b = b, a
    m = len(b)
    prev = list(range(m + 1))
    for i in range(1, len(a) + 1):
        ai = a[i - 1]
        cur = [i] * (m + 1)
        for j in range(1, m + 1):
            if ai == b[j - 1]:
                cur[j] = prev[j - 1]
            else:
                cur[j] = 1 + min(prev[j - 1], prev[j], cur[j - 1])
        prev = cur
    return prev[m]


def lcs_length(a, b):
    """最长公共子序列长度。额外空间 O(min(len(a), len(b)))。"""
    if len(a) < len(b):
        a, b = b, a
    m = len(b)
    prev = [0] * (m + 1)
    for i in range(1, len(a) + 1):
        ai = a[i - 1]
        cur = [0] * (m + 1)
        for j in range(1, m + 1):
            if ai == b[j - 1]:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = max(prev[j], cur[j - 1])
        prev = cur
    return prev[m]


def lcs(a, b):
    """返回一条最长公共子序列（元素列表）。允许使用完整的 (len(a)+1) x (len(b)+1) 表回溯。"""
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if a[i - 1] == b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    out = []
    i, j = n, m
    while i > 0 and j > 0:
        if a[i - 1] == b[j - 1]:
            out.append(a[i - 1])
            i -= 1
            j -= 1
        elif dp[i - 1][j] >= dp[i][j - 1]:
            i -= 1
        else:
            j -= 1
    out.reverse()
    return out


if __name__ == "__main__":
    print(edit_distance("kitten", "sitting"))  # 3
    print(lcs_length("ABCBDAB", "BDCABA"))  # 4
    print("".join(lcs("ABCBDAB", "BDCABA")))
    print(edit_distance([101, 7, 42, 9], [101, 42, 9, 9]))  # token 序列同样适用，结果 2
