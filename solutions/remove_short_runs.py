import numpy as np


def remove_short_runs(mask, min_run_length: int) -> np.ndarray:
    """把长度小于 min_run_length 的连续 True 段置为 False，沿最后一维逐条处理。

    做法是一维形态学开运算：先找出所有全 1 的长度为 k 的窗口（腐蚀），
    再把这些窗口覆盖到的位置置回 True（膨胀）。两步都用前缀和完成，O(T)，与 k 无关。
    """
    m = np.asarray(mask).astype(bool)
    k = int(min_run_length)
    T = m.shape[-1]
    if k <= 1:
        return m.copy()
    if k > T:
        return np.zeros(m.shape, dtype=bool)
    lead = m.shape[:-1]
    c = np.concatenate([np.zeros(lead + (1,), np.int64), np.cumsum(m, axis=-1)], axis=-1)  # (..., T+1)
    full = (c[..., k:] - c[..., :-k]) == k          # (..., T-k+1)：从 i 开始的窗口全是 1
    d = np.zeros(lead + (T + 1,), np.int64)          # 差分数组：窗口 [i, i+k) 覆盖计数
    d[..., : T - k + 1] += full
    d[..., k:] -= full
    return np.cumsum(d, axis=-1)[..., :T] > 0


if __name__ == "__main__":
    m = np.array([1, 1, 0, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 1], dtype=bool)
    print(m.astype(int))
    print(remove_short_runs(m, 3).astype(int))
