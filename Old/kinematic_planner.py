# Kinematic planner for ME 231A final project
# Minimum-time kinematic planner for a box drone through a sequence of gates.
#
# Formulation (see the plain-math write-up):
#   phases      one per gate, phase i ends at gate order[i]
#   state       x = [p, v, a]  (position, velocity, acceleration), 9 x 1
#   input       j = jerk, 3 x 1, constant over each step
#   cost        sum of phase durations + smoothing_weight * integral of |j|^2
#   dynamics    exact triple integrator over each step
#   limits      speed, thrust (|a + g e_z|), tilt, tilt rate, arena (all 8 corners)
#   gates       center on the gate plane, forward through it, and every corner's
#               crossing point inside the opening
#
# Solved with CasADi's Opti interface and IPOPT.

import casadi as ca
import numpy as np

from Old.drone_parameters import (corners_world_casadi, orientation_from_casadi,
                              thrust_accel, _safe_normalize)
from Old.track import gate_coords, get_gate

_TINY = 1e-12


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


def step(x, j, dt):
    """Exact triple-integrator step with constant jerk j over time dt."""
    p, v, a = x[0:3], x[3:6], x[6:9]
    return ca.vertcat(
        p + v * dt + a * dt**2 / 2 + j * dt**3 / 6,
        v + a * dt + j * dt**2 / 2,
        a + j * dt,
    )


def _polyline_samples(points, n_samples):
    """n_samples points evenly spaced by arc length along a polyline, plus tangents."""
    points = np.asarray(points, dtype=float)
    seg = np.diff(points, axis=0)
    seg_len = np.linalg.norm(seg, axis=1)
    cum = np.concatenate(([0.0], np.cumsum(seg_len)))
    total = cum[-1]
    s = np.linspace(0.0, total, n_samples)
    pos, tan = [], []
    for si in s:
        k = min(np.searchsorted(cum, si, side="right") - 1, len(seg) - 1)
        frac = (si - cum[k]) / max(seg_len[k], _TINY)
        pos.append(points[k] + frac * seg[k])
        tan.append(seg[k] / max(seg_len[k], _TINY))
    return np.array(pos), np.array(tan), total


def initial_guess(start_p, gate_list, nodes_per_phase, guess_speed, lead=1.0):
    """Straight-line guess that approaches and leaves each gate along its normal.

    Each phase goes: previous point -> (lead m past previous gate) ->
    (lead m before this gate) -> this gate's center. Without the lead points,
    a straight line could cross a gate backwards, which IPOPT struggles to undo.
    """
    P, V, T = [], [], []
    prev_p, prev_n = np.asarray(start_p, dtype=float), None
    for i, g in enumerate(gate_list):
        n = g["R"][:, 0]
        pts = [prev_p]
        if prev_n is not None:
            pts.append(prev_p + lead * prev_n)
        pts += [g["center"] - lead * n, g["center"]]
        pos, tan, length = _polyline_samples(pts, nodes_per_phase + 1)
        if i > 0:  # first node of this phase is the last node of the previous one
            pos, tan = pos[1:], tan[1:]
        P.append(pos)
        V.append(tan * guess_speed)
        T.append(length / guess_speed)
        prev_p, prev_n = g["center"], n
    return np.vstack(P), np.vstack(V), np.array(T)


# ---------------------------------------------------------------------------
# The planner
# ---------------------------------------------------------------------------


def plan_trajectory(drone, arena, gates, order, start_state,
                    nodes_per_phase=20,
                    T_min=0.1, T_max=10.0,
                    smoothing_weight=0,   # set to 0 to turn smoothing off
                    v_cross_min=0.5,         # minimum forward speed through a gate, m/s
                    fallback_yaw=0.0,        # heading used at low speed (see drone file)
                    guess_speed=3.0,         # speed assumed by the initial guess, m/s
                    ipopt_print_level=0,
                    max_iter=3000):
    """Solve the minimum-time problem. Returns a dictionary of results."""
    gate_list = [get_gate(gates, gid) for gid in order]
    M = len(gate_list)
    N = nodes_per_phase
    K = M * N                                   # total number of steps
    g = drone["gravity"]

    opti = ca.Opti()

    # ---------------- decision variables ----------------
    T = opti.variable(M)                        # phase durations
    X = opti.variable(9, K + 1)                 # states at every node
    J = opti.variable(3, K)                     # jerk on every step

    phase_of_step = np.repeat(np.arange(M), N)  # which phase each step belongs to
    dt = [T[phase_of_step[k]] / N for k in range(K)]
    end_node = [(i + 1) * N for i in range(M)]  # node index where phase i reaches its gate

    P, V, A = X[0:3, :], X[3:6, :], X[6:9, :]

    # ---------------- cost ----------------
    cost = ca.sum1(T)
    if smoothing_weight > 0:
        cost += smoothing_weight * sum(dt[k] * ca.sumsqr(J[:, k]) for k in range(K))
    opti.minimize(cost)

    # ---------------- dynamics and start ----------------
    for k in range(K):
        opti.subject_to(X[:, k + 1] == step(X[:, k], J[:, k], dt[k]))

    opti.subject_to(X[:, 0] == ca.vertcat(start_state["p"], start_state["v"], start_state["a"]))
    opti.subject_to(opti.bounded(T_min, T, T_max))

    # ---------------- limits at every node ----------------
    cos_tilt = np.cos(drone["tilt_max"])
    z_body = []
    for k in range(K + 1):
        v_k, a_k = V[:, k], A[:, k]
        f = thrust_accel(a_k, drone)

        opti.subject_to(ca.sumsqr(v_k) <= drone["v_max"] ** 2)           # speed
        opti.subject_to(ca.sumsqr(f) <= drone["a_max"] ** 2)             # thrust
        opti.subject_to(f[2] >= cos_tilt * ca.sqrt(ca.sumsqr(f) + _TINY))  # tilt

        R_k = orientation_from_casadi(v_k, a_k, drone, fallback_yaw)
        z_body.append(_safe_normalize(f))
        for c in corners_world_casadi(P[:, k], R_k, drone):              # arena
            opti.subject_to(opti.bounded(arena["lower"], c, arena["upper"]))

    for k in range(K):                                                   # tilt rate
        opti.subject_to(ca.dot(z_body[k], z_body[k + 1])
                        >= ca.cos(drone["tilt_rate_max"] * dt[k]))

    # ---------------- gates ----------------
    for i, gate in enumerate(gate_list):
        k = end_node[i]
        p_k, v_k, a_k = P[:, k], V[:, k], A[:, k]
        n, t, u = (ca.DM(gate["R"][:, c]) for c in range(3))
        hw, hh = gate["width"] / 2, gate["height"] / 2

        opti.subject_to(gate_coords(p_k, gate)[0] == 0)                  # center on gate plane
        n_v = ca.dot(n, v_k)
        opti.subject_to(n_v >= v_cross_min)                              # forward through it

        # where each corner crosses the gate plane, moving with velocity v
        R_k = orientation_from_casadi(v_k, a_k, drone, fallback_yaw)
        for c in corners_world_casadi(p_k, R_k, drone):
            d = gate_coords(c, gate)
            cross_t = d[1] - d[0] * ca.dot(t, v_k) / n_v
            cross_u = d[2] - d[0] * ca.dot(u, v_k) / n_v
            opti.subject_to(opti.bounded(-hw, cross_t, hw))
            opti.subject_to(opti.bounded(-hh, cross_u, hh))

    # ---------------- initial guess ----------------
    P0, V0, T0 = initial_guess(start_state["p"], gate_list, N, guess_speed)
    opti.set_initial(T, np.clip(T0, T_min, T_max))
    opti.set_initial(P, P0.T)
    opti.set_initial(V, V0.T)
    opti.set_initial(A, 0)
    opti.set_initial(J, 0)

    # ---------------- solve ----------------
    opti.solver("ipopt",
                {"print_time": False},
                {"print_level": ipopt_print_level, "max_iter": max_iter, "tol": 1e-6})
    try:
        sol = opti.solve()
        value, success = sol.value, True
    except RuntimeError:
        value, success = opti.debug.value, False  # last iterate, for inspection

    T_sol = np.atleast_1d(value(T))
    X_sol = value(X)
    J_sol = value(J)
    dt_sol = np.repeat(T_sol / N, N)
    times = np.concatenate(([0.0], np.cumsum(dt_sol)))

    R_sol = [np.array(orientation_from_casadi(X_sol[3:6, k], X_sol[6:9, k], drone, fallback_yaw))
             for k in range(K + 1)]

    return {
        "success": success,
        "status": opti.stats()["return_status"],
        "lap_time": float(T_sol.sum()),
        "phase_times": T_sol,
        "t": times,
        "p": X_sol[0:3, :].T,
        "v": X_sol[3:6, :].T,
        "a": X_sol[6:9, :].T,
        "jerk": J_sol.T,
        "R": R_sol,
        "gate_nodes": end_node,
        "order": list(order),
        "fallback_yaw": fallback_yaw,
    }
