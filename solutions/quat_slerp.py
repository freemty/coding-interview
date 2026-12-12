import numpy as np


def quat_slerp(q0, q1, tau) -> np.ndarray:
    q0 = np.asarray(q0, dtype=float)
    q1 = np.asarray(q1, dtype=float)
    tau = np.asarray(tau, dtype=float)[..., None]
    dot = (q0 * q1).sum(axis=-1, keepdims=True)
    q1 = np.where(dot < 0, -q1, q1)          # 走短弧
    dot = np.abs(dot).clip(0.0, 1.0)
    omega = np.arccos(dot)
    sin_omega = np.sin(omega)
    near = sin_omega < 1e-6                  # 几乎相同：退化为线性插值
    safe = np.where(near, 1.0, sin_omega)
    a = np.where(near, 1 - tau, np.sin((1 - tau) * omega) / safe)
    b = np.where(near, tau, np.sin(tau * omega) / safe)
    out = a * q0 + b * q1
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


if __name__ == "__main__":
    q0 = np.array([1.0, 0, 0, 0])
    q1 = np.array([np.cos(0.5), 0, 0, np.sin(0.5)])   # 绕 z 轴转 1 rad
    print(quat_slerp(q0, q1, np.linspace(0, 1, 5)))
