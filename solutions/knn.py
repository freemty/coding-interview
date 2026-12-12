import numpy as np


def _sq_dists(A, B):
    """A: (M, D)，B: (N, D)，返回 (M, N) 的平方欧氏距离。"""
    d = (A * A).sum(axis=1)[:, None] + (B * B).sum(axis=1)[None, :] - 2 * A @ B.T
    return np.maximum(d, 0.0)


def knn_predict(X_train, y_train, X_test, k):
    """k 近邻分类：多数投票，票数并列时取最小的标签。返回 (M,) 整数标签。"""
    X_train = np.asarray(X_train, dtype=np.float64)
    X_test = np.asarray(X_test, dtype=np.float64)
    y_train = np.asarray(y_train)
    n = X_train.shape[0]
    if not 1 <= k <= n:
        raise ValueError(f"k 应在 [1, {n}] 内，实际为 {k}")
    d = _sq_dists(X_test, X_train)                                  # (M, N)
    idx = np.argpartition(d, k - 1, axis=1)[:, :k]                  # (M, k)，k 个最近邻，顺序不限
    votes = y_train[idx]                                            # (M, k)
    classes = np.arange(int(y_train.max()) + 1)
    counts = (votes[:, :, None] == classes[None, None, :]).sum(axis=1)   # (M, C)
    # argmax 在并列时取下标最小的，即最小的标签
    return np.argmax(counts, axis=1).astype(np.int64)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = np.concatenate([rng.normal(0, 1, (30, 2)), rng.normal(4, 1, (30, 2))])
    y = np.repeat([0, 1], 30)
    print(knn_predict(X, y, np.array([[0.0, 0.0], [4.0, 4.0], [2.0, 2.0]]), k=5))
