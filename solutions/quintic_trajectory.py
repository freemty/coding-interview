import math

import numpy as np


def quintic_coeffs(q0, v0, a0, q1, v1, a1, T) -> np.ndarray:
    q0, v0, a0, q1, v1, a1, T = np.array(np.broadcast_arrays(q0, v0, a0, q1, v1, a1, T), dtype=float)
    h = q1 - q0
    c3 = (20 * h - (8 * v1 + 12 * v0) * T - (3 * a0 - a1) * T**2) / (2 * T**3)
    c4 = (-30 * h + (14 * v1 + 16 * v0) * T + (3 * a0 - 2 * a1) * T**2) / (2 * T**4)
    c5 = (12 * h - 6 * (v1 + v0) * T + (a1 - a0) * T**2) / (2 * T**5)
    return np.stack([q0, v0, a0 / 2, c3, c4, c5], axis=-1)


def quintic_eval(coeffs, t):
    c = np.asarray(coeffs, dtype=float)
    t = np.asarray(t, dtype=float)
    tt = t.reshape(t.shape + (1,) * (c.ndim - 1))[..., None]    # S + (1,)*batch + (1,)
    powers = tt ** np.arange(6)                                  # t^0 .. t^5
    k = np.arange(6, dtype=float)
    pos = (c * powers).sum(-1)
    vel = (c[..., 1:] * k[1:] * powers[..., :-1]).sum(-1)
    acc = (c[..., 2:] * (k[2:] * k[1:-1]) * powers[..., :-2]).sum(-1)
    return pos, vel, acc


def _trapezoid_params(distance, v_max, a_max):
    d = abs(distance)
    if d * a_max >= v_max * v_max:                 # 能加速到 v_max：梯形
        v_peak = v_max
        t_acc = v_max / a_max
        total = d / v_max + v_max / a_max
    else:                                          # 三角形
        v_peak = math.sqrt(a_max * d)
        t_acc = v_peak / a_max
        total = 2 * t_acc
    return d, v_peak, t_acc, total


def trapezoid_duration(distance, v_max, a_max) -> float:
    return _trapezoid_params(distance, v_max, a_max)[3]


def trapezoid_profile(distance, v_max, a_max, t):
    d, vp, ta, T = _trapezoid_params(distance, v_max, a_max)
    sign = 1.0 if distance >= 0 else -1.0
    t = np.clip(np.asarray(t, dtype=float), 0.0, T)
    td = T - t                                     # 距终点的剩余时间
    accel = t < ta
    decel = td < ta
    pos = np.where(accel, 0.5 * a_max * t * t,
                   np.where(decel, d - 0.5 * a_max * td * td, a_max * ta * ta / 2 + vp * (t - ta)))
    vel = np.where(accel, a_max * t, np.where(decel, a_max * td, vp))
    acc = np.where(accel, a_max, np.where(decel, -a_max, 0.0))
    inside = (t > 0) & (td > 0)
    vel = np.where(inside, vel, 0.0)
    acc = np.where(inside, acc, 0.0)
    pos = np.where(td <= 0, d, pos)
    return sign * pos, sign * vel, sign * acc


if __name__ == "__main__":
    c = quintic_coeffs(np.array([0.0, 1.0]), 0, 0, np.array([1.0, -1.0]), 0, 0, 2.0)
    print(quintic_eval(c, np.linspace(0, 2, 5)))
    print(trapezoid_duration(1.0, 1.0, 2.0), trapezoid_profile(1.0, 1.0, 2.0, np.linspace(0, 1.5, 7)))
