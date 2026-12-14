import numpy as np


def nearest_neighbor(src, dst):
    """每个源点在 dst 中的最近邻：广播出 (N, M) 距离矩阵后按行 argmin。"""
    src = np.asarray(src, dtype=float)
    dst = np.asarray(dst, dtype=float)
    d2 = ((src[:, None, :] - dst[None, :, :]) ** 2).sum(-1)      # (N, M)
    idx = np.argmin(d2, axis=1)
    dist = np.sqrt(d2[np.arange(len(src)), idx])
    return idx, dist


def best_fit_transform(P, Q):
    """Kabsch：去质心后对协方差做 SVD，用 diag(1, 1, det) 修正反射。"""
    P = np.asarray(P, dtype=float)
    Q = np.asarray(Q, dtype=float)
    p_bar, q_bar = P.mean(0), Q.mean(0)
    H = (P - p_bar).T @ (Q - q_bar)
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0])
    R = Vt.T @ D @ U.T
    return R, q_bar - R @ p_bar


def _select(dist, max_dist, trim_ratio):
    """按 max_dist 剔除，再在剩下的点对里保留距离最小的 ceil(trim_ratio * n) 对。"""
    keep = np.ones(len(dist), dtype=bool) if max_dist is None else dist <= max_dist
    if trim_ratio is not None:
        cand = np.flatnonzero(keep)
        n_keep = int(np.ceil(trim_ratio * len(cand)))
        order = np.argsort(dist[cand], kind="stable")[:n_keep]
        keep = np.zeros(len(dist), dtype=bool)
        keep[cand[order]] = True
    return keep


def icp(src, dst, R0=None, t0=None, max_iter=50, tol=1e-8, max_dist=None, trim_ratio=None):
    src = np.asarray(src, dtype=float)
    dst = np.asarray(dst, dtype=float)
    R = np.eye(3) if R0 is None else np.asarray(R0, dtype=float)
    t = np.zeros(3) if t0 is None else np.asarray(t0, dtype=float)
    prev_err = None
    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        idx, dist = nearest_neighbor(src @ R.T + t, dst)
        keep = _select(dist, max_dist, trim_ratio)
        err = dist[keep].mean()
        R, t = best_fit_transform(src[keep], dst[idx[keep]])   # 直接求 src → dst 的总变换
        if prev_err is not None and abs(prev_err - err) < tol:
            break
        prev_err = err
    _, dist = nearest_neighbor(src @ R.T + t, dst)
    keep = _select(dist, max_dist, trim_ratio)
    return R, t, {"n_iter": n_iter, "mean_error": float(dist[keep].mean())}


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    xy = rng.uniform(-1, 1, size=(200, 2))
    pts = np.c_[xy, 0.3 * np.sin(2 * xy[:, 0]) + 0.2 * np.cos(3 * xy[:, 1])]
    th = np.deg2rad(15)
    R_true = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1.0]])
    dst = rng.permutation(pts @ R_true.T + [0.1, -0.05, 0.02])
    R, t, info = icp(pts, dst)
    print(np.round(R, 4), np.round(t, 4), info)
