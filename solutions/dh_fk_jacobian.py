import numpy as np


def dh_transform(theta, d, a, alpha) -> np.ndarray:
    theta, d, a, alpha = np.broadcast_arrays(np.asarray(theta, dtype=float), np.asarray(d, dtype=float),
                                             np.asarray(a, dtype=float), np.asarray(alpha, dtype=float))
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    z, o = np.zeros_like(theta), np.ones_like(theta)
    return np.stack([
        np.stack([ct, -st * ca, st * sa, a * ct], axis=-1),
        np.stack([st, ct * ca, -ct * sa, a * st], axis=-1),
        np.stack([z, sa, ca, d], axis=-1),
        np.stack([z, z, z, o], axis=-1),
    ], axis=-2)


def forward_kinematics(q, dh) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    dh = np.asarray(dh, dtype=float)
    A = dh_transform(q, dh[:, 0], dh[:, 1], dh[:, 2])     # (n, 4, 4)
    T = [np.eye(4)]
    for Ai in A:                                          # 链式连乘本身是串行的
        T.append(T[-1] @ Ai)
    return np.stack(T)


def geometric_jacobian(q, dh) -> np.ndarray:
    T = forward_kinematics(q, dh)
    z = T[:-1, :3, 2]                 # 关节 i 的转轴：坐标系 i-1 的 z 轴，(n, 3)
    p = T[:-1, :3, 3]                 # 坐标系 i-1 的原点
    p_e = T[-1, :3, 3]
    Jv = np.cross(z, p_e - p)         # (n, 3)
    return np.concatenate([Jv.T, z.T], axis=0)


if __name__ == "__main__":
    dh = np.array([[0.0, 0.7, 0.0], [0.0, 0.4, 0.0]])
    q = np.array([0.3, 0.9])
    print(forward_kinematics(q, dh)[-1])
    print(geometric_jacobian(q, dh))
