import numpy as np


def quat_to_rotmat(q) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], axis=-1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], axis=-1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=-1),
    ], axis=-2)


def rotmat_to_quat(R) -> np.ndarray:
    """Shepperd 方法：第 k 行是 4 q_k · q，选 |q_k| 最大（对应 trace 或对角元最大）的那一行再归一化。"""
    R = np.asarray(R, dtype=float)
    m00, m01, m02 = R[..., 0, 0], R[..., 0, 1], R[..., 0, 2]
    m10, m11, m12 = R[..., 1, 0], R[..., 1, 1], R[..., 1, 2]
    m20, m21, m22 = R[..., 2, 0], R[..., 2, 1], R[..., 2, 2]
    tr = m00 + m11 + m22
    cand = np.stack([
        np.stack([1 + tr, m21 - m12, m02 - m20, m10 - m01], axis=-1),
        np.stack([m21 - m12, 1 + m00 - m11 - m22, m01 + m10, m02 + m20], axis=-1),
        np.stack([m02 - m20, m01 + m10, 1 - m00 + m11 - m22, m12 + m21], axis=-1),
        np.stack([m10 - m01, m02 + m20, m12 + m21, 1 - m00 - m11 + m22], axis=-1),
    ], axis=-2)                                                       # (..., 4, 4)
    i = np.argmax(np.stack([tr, m00, m11, m22], axis=-1), axis=-1)    # 已是 intp
    q = np.take_along_axis(cand, i[..., None, None], axis=-2)[..., 0, :]
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    return np.where(q[..., :1] < 0, -q, q)


def rot6d_to_rotmat(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    a1, a2 = x[..., :3], x[..., 3:]
    b1 = a1 / np.linalg.norm(a1, axis=-1, keepdims=True)
    b2 = a2 - (b1 * a2).sum(axis=-1, keepdims=True) * b1
    b2 = b2 / np.linalg.norm(b2, axis=-1, keepdims=True)
    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], axis=-1)                            # b_i 是第 i 列


def rotmat_to_rot6d(R) -> np.ndarray:
    R = np.asarray(R, dtype=float)
    return np.concatenate([R[..., :, 0], R[..., :, 1]], axis=-1)


if __name__ == "__main__":
    R = np.diag([1.0, -1.0, -1.0])                  # 绕 x 轴 180°
    print(rotmat_to_quat(R))
    q = np.array([0.9, 0.1, -0.3, 0.2])
    print(rotmat_to_quat(quat_to_rotmat(q)), q / np.linalg.norm(q))
    print(rot6d_to_rotmat(rotmat_to_rot6d(quat_to_rotmat(q))) - quat_to_rotmat(q))
