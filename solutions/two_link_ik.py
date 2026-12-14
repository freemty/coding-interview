import numpy as np

EPS = 1e-9


def _wrap(a):
    """把角度取模到 (-π, π]。"""
    return np.pi - np.mod(np.pi - a, 2 * np.pi)


def fk_2link(q, l1, l2) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    q1 = q[..., 0]
    q12 = q[..., 0] + q[..., 1]
    return np.stack([l1 * np.cos(q1) + l2 * np.cos(q12),
                     l1 * np.sin(q1) + l2 * np.sin(q12)], axis=-1)


def ik_2link(target, l1, l2):
    p = np.asarray(target, dtype=float)
    x, y = p[..., 0], p[..., 1]
    r = np.hypot(x, y)
    reachable = (r <= l1 + l2 + EPS) & (r >= abs(l1 - l2) - EPS)

    # 余弦定理；容差内略超边界或浮点误差导致 |c2| > 1 时截断
    c2 = np.clip((r * r - l1 * l1 - l2 * l2) / (2 * l1 * l2), -1.0, 1.0)
    s2 = np.sqrt(1.0 - c2 * c2)
    elbow = np.arctan2(s2, c2)                                    # [0, π]
    q2 = np.stack([-elbow, elbow], axis=-1)                       # (..., 2)：第 0 组肘上 q2 ≤ 0
    q1 = np.arctan2(y, x)[..., None] - np.arctan2(l2 * np.sin(q2), l1 + l2 * np.cos(q2))
    sols = np.stack([_wrap(q1), q2], axis=-1)                     # (..., 2, 2)
    sols = np.where(reachable[..., None, None], sols, np.nan)
    return sols, reachable


def select_closest(sols, q_current) -> np.ndarray:
    sols = np.asarray(sols, dtype=float)
    qc = np.asarray(q_current, dtype=float)
    d = _wrap(sols - qc[..., None, :])
    cost = (d * d).sum(axis=-1)                                   # (..., 2)
    pick1 = cost[..., 1] < cost[..., 0]
    return np.where(pick1[..., None], sols[..., 1, :], sols[..., 0, :])


if __name__ == "__main__":
    sols, ok = ik_2link(np.array([[1.0, 1.0], [3.0, 0.0]]), 1.0, 1.0)
    print(sols, ok)
    print(fk_2link(sols[0], 1.0, 1.0))
    print(select_closest(sols[0], np.array([0.1, 0.3 + 2 * np.pi])))
