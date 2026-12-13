import numpy as np
from scipy.interpolate import CubicSpline

import common as C

def load_reference_xyz(p_xyz, t=None, v_nom=10.0, closed=True, *, ds_ref=0.5, velocity=None, gate_times=None):
    """Reference from an (x,y,z) path. p_xyz: (K,3) or (3,K); t: optional (K,) timestamps.

    Optional velocity samples follow the path rows. Gate times are in track order.
    """
    from constants import m, g
    p = np.asarray(p_xyz, float)
    if p.shape[0] == 3 and p.shape[1] != 3:
        p = p.T                                       # CPC's pOpt is (3, N+1)

    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    if t is None:
        t = np.concatenate([[0.0], np.cumsum(seg)]) / v_nom   # assume constant speed
    t0 = t[0]
    t = np.asarray(t, float) - t0
    v = None if velocity is None else np.asarray(velocity, float)

    if closed and np.linalg.norm(p[-1] - p[0]) > 1e-6:      # close the loop back to the start
        gap = np.linalg.norm(p[0] - p[-1])
        spd_end = seg[-1] / (t[-1] - t[-2])
        p = np.vstack([p, p[:1]])
        t = np.append(t, t[-1] + gap / spd_end)
        if v is not None:
            v = np.vstack([v, v[:1]])

    keep = np.concatenate([[True], np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-9])
    p, t = p[keep], t[keep]                           # drop repeated points (s must increase)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    L = s[-1]
    v = np.gradient(p, t, axis=0) if v is None else v[keep]

    # Resample in arc length. Only tile closed paths to avoid a jump at the seam.
    s_u = np.arange(0.0, L, ds_ref)
    if not closed:
        s_u = np.append(s_u, L)
    p_u = np.column_stack([np.interp(s_u, s, p[:, i]) for i in range(3)])
    v_u = np.column_stack([np.interp(s_u, s, v[:, i]) for i in range(3)])
    t_u = np.interp(s_u, s, t)

    laps = [-1, 0, 1] if closed else [0]
    ref = {
        "s": np.concatenate([s_u + k * L for k in laps]),
        "p": np.tile(p_u, (len(laps), 1)),
        "v": np.tile(v_u, (len(laps), 1)),
        "t": np.concatenate([t_u + k * t[-1] for k in laps]),
        "L": L,
        "T_lap": t[-1],
    }
    spl = CubicSpline(ref["s"], ref["p"], axis=0)
    tan = spl(ref["s"], 1)
    ref["tan"] = tan / np.linalg.norm(tan, axis=1, keepdims=True)
    if gate_times is None:
        ref["s_gate"] = np.array(
            [s_u[np.argmin(np.linalg.norm(p_u - gc, axis=1))] for gc in C.GATE_CENTERS]
        )
    else:
        ref["s_gate"] = np.interp(np.asarray(gate_times) - t0, t, s)

    # no attitude/inputs from the planner: start level, not rotating, at hover thrust
    T_tau = np.array([m * g, 0.0, 0.0, 0.0])
    ref["x0"] = {
        "position": p[0],
        "velocity": v[0],
        "attitude": np.array([1.0, 0.0, 0.0, 0.0]),
        "angular_velocity": np.zeros(3),
        "rotor_thrust": np.clip(C.ALLOC_INV @ T_tau, C.F_ROTOR_MIN, C.F_ROTOR_MAX),
    }
    ref["defect_end"] = 0.0
    return ref