"""Test references for checking the controller <-> simulator interface.

Each loader returns (ref, x0, gates, t_final):
    ref     : object with .horizon(t, N, dt) -> (p_ref (N+1,3), v_ref (N+1,3))
    x0      : (13,) initial state [p, q(wxyz), v, w_body]
    gates   : list of nmpc Gate objects for scoring (None if there are no gates)
    t_final : how long to simulate [s]
"""
import os

import numpy as np

from nmpc import (TrajectoryReference, WaypointReference, hover_state,
                  naive_waypoints, race_track, toy_track)

ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_NPZ = os.path.join(ROOT, "main_result_dyn", "main_cpc_solution_dyn.npz")


class FixedPoint:
    """Constant position, zero velocity (from tests/test_nmpc.py)."""
    def __init__(self, p):
        self.p = np.asarray(p, dtype=float)

    def horizon(self, t, N, dt):
        return np.tile(self.p, (N + 1, 1)), np.zeros((N + 1, 3))


def load_setpoint(start=(0.0, 0.0, 1.0), target=(1.0, -1.0, 2.0), t_final=3.0):
    """Hover at `start`, fly to `target`. Expect < 2 cm error after 3 s."""
    return FixedPoint(target), hover_state(start), None, t_final


def load_toy_track(speed=5.0, laps=2):
    """4-gate, ~25 m loop at constant speed (from tests/test_nmpc.py)."""
    gates = toy_track()
    ref = WaypointReference(naive_waypoints(gates), speed=speed, closed=True)
    x0 = hover_state(ref.position(0.0))
    return ref, x0, gates, laps * ref.period


def load_cpc(npz_path=DEFAULT_NPZ, offset=(2.5, 0.0, 2.5), extra_time=0.5):
    """Saved CPC solution on the race track (from examples/cpc_race_track.py).

    offset: the CPC was solved with the gate *corners* (_RAW_GATE_CENTERS) as
    targets; the real centers are corners + (2.5, 0, 2.5). Set (0, 0, 0)
    once the CPC is re-solved with the real centers.
    """
    d = np.load(npz_path)
    p = d["p"] + np.asarray(offset, dtype=float)[:, None]          # (3, N+1)
    ref = TrajectoryReference.from_cpc(p, d["v"], float(d["tN"]))
    x0 = np.concatenate([p[:, 0], d["q"][:, 0], d["v"][:, 0], d["w"][:, 0]])
    return ref, x0, race_track(), ref.period + extra_time


###############################################################################
# MPCC: same CPC path, as the arc-length reference dict that mpcc.build_mpcc needs
###############################################################################
def load_cpc_mpcc(npz_path=DEFAULT_NPZ, offset=(2.5, 0.0, 2.5), extra_time=0.5,
                  extend=30.0, n_dense=2001):
    """Saved CPC solution as an MPCC reference (proof of concept).

    Returns (ref, x0, gates, t_final) like the other loaders, but `ref` is the
    MPCC reference dict (keys s, p, v, t, L, T_lap, tan, s_gate, q_c, x0).
    ref["traj"] holds the time-based CPC reference, for replay() and
    compute_stats().

    mpcc.build_reference() assumes a closed lap and tiles the path 3 times;
    the CPC is a single pass that ends ~45 m from its start, so tiling would
    put a jump in the path. Here the path is instead extended `extend` metres
    in a straight line before the start and after the end.
    """
    import common as C

    traj, x0, gates, t_final = load_cpc(npz_path, offset, extra_time)
    d = np.load(npz_path)

    # dense samples of the CPC path
    t = np.linspace(0.0, traj.period, n_dense)
    p, v = traj.position(t), traj.velocity(t)

    # MPCC initial state: CPC start state + start rotor thrusts.
    # The drone starts at rest, so it has been hovering: use hover thrust.
    # (Not d["u"][:, 0]: this npz is the u = [T, tau_x, tau_y, tau_z] CPC, and
    # its first input maps to infeasible rotor thrusts, e.g. -25.6 N.)
    x0_dict = {
        "position": x0[0:3],
        "attitude": x0[3:7] / np.linalg.norm(x0[3:7]),
        "velocity": x0[7:10],
        "angular_velocity": x0[10:13],
        "rotor_thrust": np.full(4, C.MASS * C.G / 4),
    }

    ref = _open_mpcc_reference(t, p, v, x0_dict, extend, C)
    ref["traj"] = traj
    return ref, x0, gates, t_final


def _open_mpcc_reference(t, p, v, x0, extend, C):
    """Same reference dict as mpcc.build_reference(), for an open path."""
    from scipy.interpolate import CubicSpline
    from mpcc.mpcc import DS_REF, Q_C_NOM, Q_C_WP, SIGMA_GATE

    # arc length s(t) = int |v| dt
    speed = np.linalg.norm(v, axis=1)
    s = np.concatenate([[0.0], np.cumsum(0.5 * (speed[1:] + speed[:-1]) * np.diff(t))])
    L, T = s[-1], t[-1]

    # uniform resampling in s (including the end point)
    s_u = np.append(np.arange(0.0, L, DS_REF), L)
    p_u = np.column_stack([np.interp(s_u, s, p[:, i]) for i in range(3)])
    v_u = np.column_stack([np.interp(s_u, s, v[:, i]) for i in range(3)])
    t_u = np.interp(s_u, s, t)

    # straight extensions before the start and after the end
    d0 = p_u[1] - p_u[0];   d0 /= np.linalg.norm(d0)
    d1 = p_u[-1] - p_u[-2]; d1 /= np.linalg.norm(d1)
    s_pre = np.arange(-extend, 0.0, DS_REF)
    s_post = L + np.arange(DS_REF, extend + 0.5 * DS_REF, DS_REF)
    v0, v1 = max(np.linalg.norm(v_u[0]), 1.0), max(np.linalg.norm(v_u[-1]), 1.0)

    s_all = np.concatenate([s_pre, s_u, s_post])
    p_all = np.vstack([p_u[0] + s_pre[:, None] * d0, p_u,
                       p_u[-1] + (s_post - L)[:, None] * d1])
    v_all = np.vstack([np.tile(v0 * d0, (len(s_pre), 1)), v_u,
                       np.tile(v1 * d1, (len(s_post), 1))])
    t_all = np.concatenate([s_pre / v0, t_u, T + (s_post - L) / v1])   # increasing

    spl = CubicSpline(s_all, p_all, axis=0)
    tan = spl(s_all, 1)
    tan /= np.linalg.norm(tan, axis=1, keepdims=True)

    # arc length at which the path passes each gate (on the original path only)
    s_gate = np.array([s_u[np.argmin(np.linalg.norm(p_u - g, axis=1))]
                       for g in C.GATE_CENTERS])

    # dynamic contour weight q_c(theta)
    d2 = np.stack([np.sum((p_all - g) ** 2, axis=1) for g in C.GATE_CENTERS])
    q_c = Q_C_NOM + Q_C_WP * np.sum(np.exp(-0.5 * d2 / SIGMA_GATE ** 2), axis=0)

    return {"s": s_all, "p": p_all, "v": v_all, "t": t_all, "L": L, "T_lap": T,
            "tan": tan, "s_gate": s_gate, "q_c": q_c, "x0": x0}


LOADERS = {"setpoint": load_setpoint, "toy": load_toy_track, "cpc": load_cpc,
           "cpc_mpcc": load_cpc_mpcc}