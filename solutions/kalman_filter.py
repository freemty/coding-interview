import numpy as np


def kf_predict(x, P, F, Q, B=None, u=None) -> tuple[np.ndarray, np.ndarray]:
    """线性卡尔曼滤波预测步。"""
    x = np.asarray(x, dtype=np.float64)
    P = np.asarray(P, dtype=np.float64)
    F = np.asarray(F, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    x_pred = F @ x
    if B is not None and u is not None:
        x_pred = x_pred + np.asarray(B, dtype=np.float64) @ np.asarray(u, dtype=np.float64)
    P_pred = F @ P @ F.T + Q
    return x_pred, P_pred


def kf_update(x, P, z, H, R) -> tuple[np.ndarray, np.ndarray]:
    """线性卡尔曼滤波更新步（Joseph 协方差更新形式）。"""
    x = np.asarray(x, dtype=np.float64)
    P = np.asarray(P, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    H = np.asarray(H, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)

    y = z - H @ x
    PHt = P @ H.T
    S = H @ PHt + R
    # K = PHt @ S^{-1} <=> S.T @ K.T = PHt.T
    K = np.linalg.solve(S.T, PHt.T).T
    x_new = x + K @ y

    I = np.eye(P.shape[0], dtype=np.float64)
    IKH = I - K @ H
    P_new = IKH @ P @ IKH.T + K @ R @ K.T
    return x_new, P_new


def kf_filter(x0, P0, F, H, Q, R, zs, B=None, us=None, valid=None) -> tuple[np.ndarray, np.ndarray]:
    """对长度为 T 的观测序列执行离散卡尔曼滤波。"""
    x = np.array(x0, dtype=np.float64, copy=True)
    P = np.array(P0, dtype=np.float64, copy=True)
    F = np.asarray(F, dtype=np.float64)
    H = np.asarray(H, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    zs = np.asarray(zs, dtype=np.float64)

    T = zs.shape[0]
    n = x.shape[0]
    if T == 0:
        return np.empty((0, n), dtype=np.float64), np.empty((0, n, n), dtype=np.float64)

    xs = np.empty((T, n), dtype=np.float64)
    Ps = np.empty((T, n, n), dtype=np.float64)
    for k in range(T):
        uk = None if us is None else us[k]
        x, P = kf_predict(x, P, F, Q, B=B, u=uk)
        use_z = (valid is None or bool(valid[k])) and bool(np.all(np.isfinite(zs[k])))
        if use_z:
            x, P = kf_update(x, P, zs[k], H, R)
        xs[k] = x
        Ps[k] = P
    return xs, Ps


if __name__ == "__main__":
    F = np.array([[1.0, 0.1], [0.0, 1.0]])
    H = np.array([[1.0, 0.0]])
    xs, Ps = kf_filter(np.zeros(2), np.eye(2), F, H, np.eye(2) * 0.01, np.array([[0.1]]), np.array([[0.1], [0.2], [0.3]]))
    print(xs)
