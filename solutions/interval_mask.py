import numpy as np


def interval_mask(t, intervals) -> np.ndarray:
    """时间戳是否落在至少一个闭区间内。

    覆盖 t 的区间个数 = (起点 <= t 的区间数) - (终点 < t 的区间数)。
    起点和终点分别排序后用 searchsorted 计数，O((N + M) log M)，不构造 N×M 矩阵。
    """
    t = np.asarray(t, dtype=float)
    iv = np.asarray(intervals, dtype=float).reshape(-1, 2)
    starts = np.sort(iv[:, 0])
    ends = np.sort(iv[:, 1])
    started = np.searchsorted(starts, t, side="right")   # s_j <= t
    ended = np.searchsorted(ends, t, side="left")        # e_j < t
    return (started - ended) > 0


if __name__ == "__main__":
    t = np.array([0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.5])
    iv = np.array([[1.0, 2.0], [1.8, 3.0], [5.5, 5.5]])
    print(interval_mask(t, iv))
