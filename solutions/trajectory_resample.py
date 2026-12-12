import numpy as np


def _slerp(q0: np.ndarray, q1: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    q0 = q0 / np.linalg.norm(q0, axis=-1, keepdims=True)
    q1 = q1 / np.linalg.norm(q1, axis=-1, keepdims=True)
    dot = np.sum(q0 * q1, axis=-1)
    flip = dot < 0.0
    q1 = np.where(flip[..., None], -q1, q1)
    dot = np.clip(np.abs(dot), 0.0, 1.0)

    small = dot > 1.0 - 1e-7
    omega = np.arccos(np.where(small, 1.0, dot))
    sin_om = np.where(small, 1.0, np.sin(omega))

    w0 = np.where(small, 1.0 - alpha, np.sin((1.0 - alpha) * omega) / sin_om)
    w1 = np.where(small, alpha, np.sin(alpha * omega) / sin_om)
    out = w0[..., None] * q0 + w1[..., None] * q1
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


def resample_pose_trajectory(t_src, p_src, q_src, t_dst) -> tuple[np.ndarray, np.ndarray]:
    """将不均匀位姿轨迹重采样到目标时间戳（位置线性插值 + 四元数短弧 Slerp）。"""
    t_src = np.asarray(t_src, dtype=np.float64)
    p_src = np.asarray(p_src, dtype=np.float64)
    q_src = np.asarray(q_src, dtype=np.float64)
    t_dst = np.asarray(t_dst, dtype=np.float64)

    m = t_dst.shape[0]
    if m == 0:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 4), dtype=np.float64)

    T = t_src.shape[0]
    if T == 1:
        q0 = q_src[0] / np.linalg.norm(q_src[0])
        return np.broadcast_to(p_src[0], (m, 3)).copy(), np.broadcast_to(q0, (m, 4)).copy()

    t_clamped = np.clip(t_dst, t_src[0], t_src[-1])
    right = np.searchsorted(t_src, t_clamped, side="right")
    right = np.clip(right, 1, T - 1)
    left = right - 1

    dt = t_src[right] - t_src[left]
    alpha = (t_clamped - t_src[left]) / dt

    p_dst = (1.0 - alpha)[:, None] * p_src[left] + alpha[:, None] * p_src[right]
    q_dst = _slerp(q_src[left], q_src[right], alpha)
    return p_dst, q_dst


if __name__ == "__main__":
    t_s = np.array([0.0, 1.0, 2.0])
    p_s = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    q_s = np.array([[1.0, 0.0, 0.0, 0.0], [0.70710678, 0.0, 0.0, 0.70710678], [0.0, 0.0, 0.0, 1.0]])
    print(resample_pose_trajectory(t_s, p_s, q_s, np.array([-0.5, 0.5, 1.5, 3.0])))
