import numpy as np


def _canonical(n, d):
    """符号约定：n 中绝对值最大的分量为正。"""
    s = 1.0 if n[np.argmax(np.abs(n))] > 0 else -1.0
    return n * s, d * s


def fit_plane_svd(points):
    """最小二乘平面：过质心，法向是去质心后最小奇异值对应的右奇异向量。"""
    X = np.asarray(points, dtype=float)
    c = X.mean(0)
    _, _, Vt = np.linalg.svd(X - c, full_matrices=False)
    n = Vt[-1]
    return _canonical(n, -float(n @ c))


def ransac_plane(points, threshold, n_iters, rng):
    X = np.asarray(points, dtype=float)
    N = len(X)
    best_count, best = -1, None
    for _ in range(n_iters):
        i, j, k = rng.choice(N, size=3, replace=False).astype(np.intp)
        n = np.cross(X[j] - X[i], X[k] - X[i])
        norm = np.linalg.norm(n)
        if norm < 1e-12:                 # 三点重合或共线，跳过
            continue
        n = n / norm
        count = int((np.abs(X @ n - n @ X[i]) <= threshold).sum())
        if count > best_count:
            best_count, best = count, (n, -float(n @ X[i]))
    n, d = best
    n, d = fit_plane_svd(X[np.abs(X @ n + d) <= threshold])
    return n, d, np.abs(X @ n + d) <= threshold


def estimate_normals(points, k, viewpoint=None):
    """每点取自身在内的 k 个最近点做 PCA，最小特征值方向为法向，朝向 viewpoint。"""
    X = np.asarray(points, dtype=float)
    vp = np.zeros(3) if viewpoint is None else np.asarray(viewpoint, dtype=float)
    d2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)              # (N, N)
    nbr = np.argpartition(d2, k - 1, axis=1)[:, :k]                    # (N, k)
    G = X[nbr]                                                         # (N, k, 3)
    G = G - G.mean(1, keepdims=True)
    C = np.einsum("nki,nkj->nij", G, G) / k                            # (N, 3, 3)
    _, V = np.linalg.eigh(C)                                           # 特征值升序
    n = V[:, :, 0]
    flip = ((vp - X) * n).sum(1) < 0
    return np.where(flip[:, None], -n, n)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    xy = rng.uniform(-1, 1, size=(200, 2))
    plane = np.c_[xy, 0.2 * xy[:, 0] - 0.1 * xy[:, 1] + 0.5]
    pts = np.concatenate([plane, rng.uniform(-1, 1, size=(80, 3))])
    n, d, mask = ransac_plane(pts, 0.01, 100, np.random.default_rng(1))
    print(n, d, mask[:200].mean(), mask[200:].mean())
    print(estimate_normals(plane, 8, viewpoint=(0, 0, 5))[:3])
