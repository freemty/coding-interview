import numpy as np


def _qconj(q):
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def _qmul(a, b):
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], axis=-1)


def _qlog(q):
    """单位四元数 -> 转角在 [0, π] 的旋转向量。

    先把 w 翻成非负（q 与 -q 等价，w ≥ 0 对应转角 ≤ π），
    转角 θ = 2 atan2(|v|, w)，旋转向量 = θ · v / |v|；|v| 很小时 θ/|v| ≈ 2 / w。
    """
    q = np.where(q[..., :1] < 0, -q, q)
    w, v = q[..., 0], q[..., 1:]
    n = np.linalg.norm(v, axis=-1)
    th = 2 * np.arctan2(n, w)
    small = n < 1e-8
    scale = np.where(small, 2 / w, th / np.where(small, 1.0, n))
    return scale[..., None] * v


def pose_velocities(t, p, q):
    t = np.asarray(t, dtype=float)
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    dt = np.diff(t)[:, None]
    v = np.diff(p, axis=0) / dt
    q0, q1 = q[:-1], q[1:]
    omega_world = _qlog(_qmul(q1, _qconj(q0))) / dt   # R_{i+1} R_iᵀ
    omega_body = _qlog(_qmul(_qconj(q0), q1)) / dt    # R_iᵀ R_{i+1}
    return v, omega_world, omega_body


if __name__ == "__main__":
    t = np.array([0.0, 0.1, 0.25])
    p = np.array([[0, 0, 0], [0.1, 0, 0], [0.25, 0.05, 0]], dtype=float)
    ang = np.array([0.0, 0.1, 0.25])
    q = np.stack([np.cos(ang / 2), 0 * ang, 0 * ang, np.sin(ang / 2)], axis=-1)   # 绕 z 轴 1 rad/s
    for name, x in zip(["v", "omega_world", "omega_body"], pose_velocities(t, p, q)):
        print(name, x)
