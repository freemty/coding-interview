import numpy as np


def _sq_dists(X, C):
    """X: (N, D)，C: (K, D)，返回 (N, K) 的平方欧氏距离。"""
    # ||x - c||^2 = ||x||^2 + ||c||^2 - 2 x·c，浮点抵消可能略小于 0，截断到 0
    d = (X * X).sum(axis=1)[:, None] + (C * C).sum(axis=1)[None, :] - 2 * X @ C.T
    return np.maximum(d, 0.0)


def _assign(X, centers):
    # np.argmin 在并列时取下标最小的中心
    return np.argmin(_sq_dists(X, centers), axis=1)


def _update(X, labels, centers):
    k = centers.shape[0]
    onehot = (labels[:, None] == np.arange(k)[None, :]).astype(X.dtype)   # (N, K)
    counts = onehot.sum(axis=0)                                            # (K,)
    sums = onehot.T @ X                                                    # (K, D)
    means = sums / np.maximum(counts, 1.0)[:, None]
    # 空簇保留原来的中心
    return np.where(counts[:, None] > 0, means, centers)


def kmeans(X, k, init_centers, n_iters=100, tol=1e-6):
    """Lloyd 算法。

    X: (N, D)；init_centers: (k, D)。
    返回 (centers, labels)：centers (k, D)，labels (N,) 为每个样本到最终中心的最近中心下标。
    """
    X = np.asarray(X, dtype=np.float64)
    centers = np.array(init_centers, dtype=np.float64)   # 拷贝，不修改调用方的数组
    if X.ndim != 2 or centers.shape != (k, X.shape[1]):
        raise ValueError(f"init_centers 的形状应为 ({k}, {X.shape[-1]})，实际为 {centers.shape}")
    for _ in range(n_iters):
        new_centers = _update(X, _assign(X, centers), centers)
        shift = np.sqrt(((new_centers - centers) ** 2).sum(axis=1)).max()
        centers = new_centers
        if shift <= tol:
            break
    return centers, _assign(X, centers)


def kmeans_pp_init(X, k, rng):
    """k-means++ 初始化，返回 (k, D)，每一行是 X 的某一行。"""
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    first = int(rng.integers(n))
    chosen = (first,)
    closest = ((X - X[first]) ** 2).sum(axis=1)   # 每个点到已选中心的最近平方距离
    for _ in range(k - 1):
        total = closest.sum()
        if total <= 0:
            raise ValueError(f"X 中不同的点少于 k={k} 个")
        j = int(rng.choice(n, p=closest / total))
        chosen = chosen + (j,)
        closest = np.minimum(closest, ((X - X[j]) ** 2).sum(axis=1))
    return X[list(chosen)].copy()


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = np.concatenate([rng.normal(m, 0.3, size=(50, 2)) for m in ([0, 0], [4, 0], [0, 4])])
    init = kmeans_pp_init(X, 3, rng)
    centers, labels = kmeans(X, 3, init)
    print("中心:\n", centers.round(3))
    print("各簇样本数:", np.bincount(labels, minlength=3))
