import numpy as np


def _hat(w):
    """(..., 3) -> (..., 3, 3) 反对称矩阵。"""
    z = np.zeros_like(w[..., 0])
    return np.stack([
        np.stack([z, -w[..., 2], w[..., 1]], axis=-1),
        np.stack([w[..., 2], z, -w[..., 0]], axis=-1),
        np.stack([-w[..., 1], w[..., 0], z], axis=-1),
    ], axis=-2)


def so3_exp(omega) -> np.ndarray:
    """Rodrigues 公式 R = I + A [w] + B [w]^2，A = sinθ/θ，B = (1 - cosθ)/θ²。"""
    w = np.asarray(omega, dtype=float)
    th = np.linalg.norm(w, axis=-1)[..., None, None]
    small = th < 1e-4
    th_safe = np.where(small, 1.0, th)
    th2 = th * th
    A = np.where(small, 1 - th2 / 6 + th2 * th2 / 120, np.sin(th_safe) / th_safe)
    B = np.where(small, 0.5 - th2 / 24 + th2 * th2 / 720, (1 - np.cos(th_safe)) / th_safe**2)
    K = _hat(w)
    return np.eye(3) + A * K + B * (K @ K)


def so3_log(R) -> np.ndarray:
    """返回 |w| ∈ [0, π] 的旋转向量。

    v = vee(R - Rᵀ) = 2 sinθ k，cosθ = (tr R - 1)/2，θ = atan2(|v|/2, cosθ)。
    θ 远离 π 时 w = θ / (2 sinθ) · v（θ 小时用泰勒展开）；
    θ 接近 π 时 sinθ ≈ 0，改从对称部分 (R + Rᵀ)/2 = cosθ I + (1 - cosθ) k kᵀ 取出 k，
    再用 v 的方向确定 k 的符号。
    """
    R = np.asarray(R, dtype=float)
    v = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], axis=-1)
    c = (np.trace(R, axis1=-2, axis2=-1) - 1) / 2
    s = np.linalg.norm(v, axis=-1) / 2
    th = np.arctan2(s, c)

    # 一般情形
    small = th < 1e-4
    s_safe = np.where(small, 1.0, s)
    factor = np.where(small, 0.5 + th * th / 12, th / (2 * s_safe))
    w_gen = factor[..., None] * v

    # 接近 π 的情形
    near_pi = th > np.pi - 1e-3
    denom = np.where(near_pi, 1 - c, 1.0)[..., None, None]
    kk = ((R + np.swapaxes(R, -1, -2)) / 2 - c[..., None, None] * np.eye(3)) / denom   # ≈ k kᵀ
    diag = np.diagonal(kk, axis1=-2, axis2=-1)
    i = np.argmax(diag, axis=-1)
    col = np.take_along_axis(kk, i[..., None, None], axis=-1)[..., 0]                 # kk 的第 i 列 = k_i · k
    k = col / np.sqrt(np.maximum(np.take_along_axis(diag, i[..., None], axis=-1), 1e-300))
    sign = np.where((k * v).sum(axis=-1, keepdims=True) < 0, -1.0, 1.0)
    w_pi = sign * k * th[..., None]

    return np.where(near_pi[..., None], w_pi, w_gen)


if __name__ == "__main__":
    w = np.array([0.3, -0.2, 0.9])
    R = so3_exp(w)
    print(R)
    print(so3_log(R), w)
    print(so3_log(so3_exp(np.array([np.pi, 0, 0]))))
