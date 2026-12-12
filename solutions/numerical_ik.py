import math

import numpy as np


def _so3_log(R: np.ndarray) -> np.ndarray:
    """SO(3) 对数映射，返回转角在 [0, pi] 的旋转向量。"""
    R = np.asarray(R, dtype=np.float64)
    vee = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)
    sin_th = 0.5 * float(np.linalg.norm(vee))
    cos_th = 0.5 * (float(np.trace(R)) - 1.0)
    th = math.atan2(sin_th, cos_th)
    if th < 1e-7:
        return 0.5 * (1.0 + th * th / 6.0) * vee
    if math.pi - th < 1e-4:
        # 对称化 (R + R^T)/2 + I 消去 O(pi - th) 的反对称项，轴误差降为 O((pi - th)^2)
        M = 0.5 * (R + R.T) + np.eye(3)
        norms = np.linalg.norm(M, axis=0)
        axis = M[:, int(np.argmax(norms))]
        axis = axis / np.linalg.norm(axis)
        if np.dot(axis, vee) < 0.0:
            axis = -axis
        return th * axis
    return (0.5 * th / math.sin(th)) * vee


def _fk_all(q: np.ndarray, dh: np.ndarray) -> np.ndarray:
    n = len(q)
    Ts = np.empty((n + 1, 4, 4), dtype=np.float64)
    Ts[0] = np.eye(4, dtype=np.float64)
    for i in range(n):
        qi = float(q[i])
        d, a, alpha = float(dh[i, 0]), float(dh[i, 1]), float(dh[i, 2])
        ct, st = math.cos(qi), math.sin(qi)
        ca, sa = math.cos(alpha), math.sin(alpha)
        A = np.array([
            [ct, -st * ca,  st * sa, a * ct],
            [st,  ct * ca, -ct * sa, a * st],
            [0.0, sa,       ca,      d],
            [0.0, 0.0,      0.0,     1.0],
        ], dtype=np.float64)
        Ts[i + 1] = Ts[i] @ A
    return Ts


def _jacobian(Ts: np.ndarray) -> np.ndarray:
    n = Ts.shape[0] - 1
    p_e = Ts[-1, :3, 3]
    J = np.empty((6, n), dtype=np.float64)
    for i in range(n):
        z = Ts[i, :3, 2]
        p = Ts[i, :3, 3]
        J[:3, i] = np.cross(z, p_e - p)
        J[3:, i] = z
    return J


def pose_error_6d(T_curr, T_target) -> np.ndarray:
    """基座系 6D 位姿误差 [p_target - p_curr, log(R_target @ R_curr.T)]。"""
    T_curr = np.asarray(T_curr, dtype=np.float64)
    T_target = np.asarray(T_target, dtype=np.float64)
    e_pos = T_target[:3, 3] - T_curr[:3, 3]
    e_rot = _so3_log(T_target[:3, :3] @ T_curr[:3, :3].T)
    return np.concatenate([e_pos, e_rot])


def solve_ik_dls(
    T_target,
    q_init,
    dh,
    damping=1e-2,
    max_iters=200,
    pos_tol=1e-5,
    rot_tol=1e-5,
    max_step=0.2,
    joint_limits=None,
) -> tuple[np.ndarray, bool]:
    """阻尼最小二乘（DLS）数值逆运动学。"""
    T_target = np.asarray(T_target, dtype=np.float64)
    q = np.array(q_init, dtype=np.float64, copy=True)
    dh = np.asarray(dh, dtype=np.float64)
    limits = None if joint_limits is None else np.asarray(joint_limits, dtype=np.float64)
    lam2_I = (damping * damping) * np.eye(6, dtype=np.float64)

    for _ in range(max_iters):
        Ts = _fk_all(q, dh)
        e = pose_error_6d(Ts[-1], T_target)
        if np.linalg.norm(e[:3]) <= pos_tol and np.linalg.norm(e[3:]) <= rot_tol:
            return q, True
        J = _jacobian(Ts)
        A = J @ J.T + lam2_I
        dq = J.T @ np.linalg.solve(A, e)
        step = float(np.linalg.norm(dq))
        if step > max_step:
            dq = dq * (max_step / step)
        q = q + dq
        if limits is not None:
            q = np.clip(q, limits[:, 0], limits[:, 1])

    Ts = _fk_all(q, dh)
    e = pose_error_6d(Ts[-1], T_target)
    converged = bool(np.linalg.norm(e[:3]) <= pos_tol and np.linalg.norm(e[3:]) <= rot_tol)
    return q, converged


if __name__ == "__main__":
    dh = np.array([
        [0.089159, 0.0, math.pi / 2],
        [0.0, -0.425, 0.0],
        [0.0, -0.39225, 0.0],
        [0.10915, 0.0, math.pi / 2],
        [0.09465, 0.0, -math.pi / 2],
        [0.0823, 0.0, 0.0],
    ])
    q_true = np.array([0.3, -0.5, 0.8, -0.4, 0.6, 0.2])
    T_tgt = _fk_all(q_true, dh)[-1]
    q_sol, ok = solve_ik_dls(T_tgt, q_true + 0.2, dh)
    print("converged:", ok, "err:", np.linalg.norm(pose_error_6d(_fk_all(q_sol, dh)[-1], T_tgt)))
