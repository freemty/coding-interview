import numpy as np


def rigid_align(P, Q, weights=None):
    """加权 Kabsch：去质心后对协方差做 SVD，用 diag(1, 1, det) 修正反射。"""
    P = np.asarray(P, dtype=float)
    Q = np.asarray(Q, dtype=float)
    w = np.ones(len(P)) if weights is None else np.asarray(weights, dtype=float)
    w = w / w.sum()
    p_bar = w @ P
    q_bar = w @ Q
    H = (P - p_bar).T @ (w[:, None] * (Q - q_bar))      # Σ w_i p_i' q_iᵀ
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0])
    R = Vt.T @ D @ U.T
    t = q_bar - R @ p_bar
    return R, t


def invert_transform(T) -> np.ndarray:
    T = np.asarray(T, dtype=float)
    R = T[..., :3, :3]
    t = T[..., :3, 3]
    Rt = np.swapaxes(R, -1, -2)
    out = np.zeros_like(T)
    out[..., :3, :3] = Rt
    out[..., :3, 3] = -(Rt @ t[..., None])[..., 0]
    out[..., 3, 3] = 1.0
    return out


def transform_points(T, X) -> np.ndarray:
    T = np.asarray(T, dtype=float)
    return np.asarray(X, dtype=float) @ T[:3, :3].T + T[:3, 3]


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    P = rng.normal(size=(10, 3))
    c, s = np.cos(0.7), np.sin(0.7)
    R_true = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    Q = P @ R_true.T + np.array([1.0, 2.0, 3.0])
    print(*rigid_align(P, Q), sep="\n")
