# Minimum-time kinematic planner for a POINT-MASS drone through a sequence of gates.
#
#   phases      one per gate; phase i ends at the CENTER of gate order[i]
#   state       x = [p, v]  (position, velocity), 6 x 1
#   input       a = acceleration, 3 x 1, constant over each step
#   cost        sum of phase durations + smoothing_weight * sum |a_{k+1} - a_k|^2
#   dynamics    exact double integrator over each step
#   limits      speed, thrust |a + g e_z|, thrust tilt, arena (shrunk by clearance)
#   gates       end each phase at the gate center, moving forward through it
#   obstacles   walls and every gate except the target, kept `clearance` away,
#               including the straight segment between consecutive nodes
#
# Solved with CasADi's Opti interface and IPOPT.

import casadi as ca
import numpy as np

from drone_parameters_v2 import thrust_accel
from track_v2 import get_gate, obstacles_for_phase

_TINY = 1e-12


def step(x, a, dt):
    """Exact double-integrator step with constant acceleration a over time dt."""
    p, v = x[0:3], x[3:6]
    return ca.vertcat(p + v * dt + a * dt**2 / 2, v + a * dt)


# ---------------------------------------------------------------------------
# Initial guess
# ---------------------------------------------------------------------------


def _polyline_samples(points, n_samples):
    """n_samples points evenly spaced by arc length along a polyline, plus tangents."""
    points = np.asarray(points, dtype=float)
    seg = np.diff(points, axis=0)
    seg_len = np.linalg.norm(seg, axis=1)
    cum = np.concatenate(([0.0], np.cumsum(seg_len)))
    s = np.linspace(0.0, cum[-1], n_samples)
    pos, tan = [], []
    for si in s:
        k = min(np.searchsorted(cum, si, side="right") - 1, len(seg) - 1)
        frac = (si - cum[k]) / max(seg_len[k], _TINY)
        pos.append(points[k] + frac * seg[k])
        tan.append(seg[k] / max(seg_len[k], _TINY))
    return np.array(pos), np.array(tan), cum[-1]


def initial_guess(start_p, gate_list, nodes_per_phase, guess_speed, lead=1.0):
    """Straight lines that approach and leave each gate along its normal.

    Phase i: previous point -> (lead m past previous gate) ->
             (lead m before this gate) -> this gate's center.
    """
    P, V, T = [], [], []
    prev_p, prev_n = np.asarray(start_p, dtype=float), None
    for i, g in enumerate(gate_list):
        pts = [prev_p]
        if prev_n is not None:
            pts.append(prev_p + lead * prev_n)
        pts += [g["center"] - lead * g["normal"], g["center"]]
        pos, tan, length = _polyline_samples(pts, nodes_per_phase + 1)
        if i > 0:  # first node of this phase is the last node of the previous one
            pos, tan = pos[1:], tan[1:]
        P.append(pos)
        V.append(tan * guess_speed)
        T.append(length / guess_speed)
        prev_p, prev_n = g["center"], g["normal"]
    return np.vstack(P), np.vstack(V), np.array(T)


# ---------------------------------------------------------------------------
# The planner
# ---------------------------------------------------------------------------


def plan_trajectory(drone, arena, gates, order, start_state,
                    walls=(),                # interior walls (boxes from make_wall)
                    avoid_obstacles=True,    # False = ignore walls and other gates
                    clearance=None,          # min distance from obstacles/arena, m; None = size/2
                    nodes_per_phase=20,
                    T_min=0.1, T_max=10.0,
                    smoothing_weight=1e-4,   # penalty on acceleration changes; 0 = off
                    v_cross_min=0.5,         # minimum forward speed through a gate, m/s
                    guess_speed=3.0,         # speed assumed by the initial guess, m/s
                    ipopt_print_level=0,
                    max_iter=3000):
    """Solve the minimum-time problem. Returns a dictionary of results."""
    gate_list = [get_gate(gates, gid) for gid in order]
    M = len(gate_list)
    N = nodes_per_phase
    K = M * N
    clearance = drone["size"] / 2 if clearance is None else clearance

    # The point starts each phase at a gate center and must be `clearance`
    # away from that gate's frame, so clearance must fit inside the opening.
    smallest_half_opening = min(min(g["width"], g["height"]) / 2 for g in gate_list)
    if avoid_obstacles and clearance >= smallest_half_opening:
        raise ValueError(f"clearance {clearance} m must be smaller than half the "
                         f"smallest gate opening ({smallest_half_opening} m)")

    opti = ca.Opti()

    # ---------------- decision variables ----------------
    T = opti.variable(M)          # phase durations
    X = opti.variable(6, K + 1)   # states [p, v] at every node
    A = opti.variable(3, K)       # acceleration on every step (the input)

    phase_of_step = np.repeat(np.arange(M), N)
    dt = [T[phase_of_step[k]] / N for k in range(K)]
    end_node = [(i + 1) * N for i in range(M)]   # node where phase i reaches its gate
    P, V = X[0:3, :], X[3:6, :]

    # ---------------- cost ----------------
    cost = ca.sum1(T)
    if smoothing_weight > 0:
        cost += smoothing_weight * sum(ca.sumsqr(A[:, k + 1] - A[:, k]) for k in range(K - 1))
    opti.minimize(cost)

    # ---------------- dynamics, start, durations ----------------
    for k in range(K):
        opti.subject_to(X[:, k + 1] == step(X[:, k], A[:, k], dt[k]))
    opti.subject_to(X[:, 0] == ca.vertcat(start_state["p"], start_state["v"]))
    opti.subject_to(opti.bounded(T_min, T, T_max))

    # ---------------- limits ----------------
    lower = arena["lower"] + clearance
    upper = arena["upper"] - clearance
    for k in range(K + 1):                                                   # at every node
        opti.subject_to(ca.sumsqr(V[:, k]) <= drone["v_max"] ** 2)           # speed
        opti.subject_to(opti.bounded(lower, P[:, k], upper))                 # arena
    for k in range(K):                                                       # on every step
        f = thrust_accel(A[:, k], drone)
        opti.subject_to(ca.sumsqr(f) <= drone["a_max"] ** 2)                 # thrust
        if drone["tilt_max"] is not None:                                    # thrust tilt
            opti.subject_to(f[2] >= np.cos(drone["tilt_max"]) * ca.sqrt(ca.sumsqr(f) + _TINY))

    # ---------------- gates: reach the center, moving forward ----------------
    for i, gate in enumerate(gate_list):
        k = end_node[i]
        opti.subject_to(P[:, k] == gate["center"])
        opti.subject_to(ca.dot(ca.DM(gate["normal"]), V[:, k]) >= v_cross_min)

    # ---------------- obstacles (separating planes) ----------------
    # A point segment and a box don't touch if and only if some plane has the
    # segment on one side and the box on the other. For every step k and every
    # obstacle of that phase, the plane (normal s, offset b) is a variable:
    #   s . p_k <= b,  s . p_{k+1} <= b     (both ends of the step, so the
    #                                        straight segment between them too)
    #   s . o >= b + clearance              for all 8 obstacle corners o
    #   |s|^2 <= 1                          (so the distance is >= clearance)
    phase_obstacles = []
    for i, gate in enumerate(gate_list):
        previous_id = order[i - 1] if i > 0 else None
        phase_obstacles.append(
            obstacles_for_phase(gates, walls, gate["id"], previous_id) if avoid_obstacles else []
        )

    P0, V0, T0 = initial_guess(start_state["p"], gate_list, N, guess_speed)
    planes = []
    for k in range(K):
        for obs in phase_obstacles[phase_of_step[k]]:
            s = opti.variable(3)
            b = opti.variable()
            opti.subject_to(ca.sumsqr(s) <= 1)
            opti.subject_to(ca.dot(s, P[:, k]) <= b)
            opti.subject_to(ca.dot(s, P[:, k + 1]) <= b)
            opti.subject_to(ca.mtimes(ca.DM(obs["corners"]), s) >= b + clearance)
            planes.append((k, obs, s, b))

    # ---------------- initial guess ----------------
    opti.set_initial(T, np.clip(T0, T_min, T_max))
    opti.set_initial(P, P0.T)
    opti.set_initial(V, V0.T)
    opti.set_initial(A, 0)
    for k, obs, s, b in planes:  # plane facing from the guessed segment to the obstacle
        mid = (P0[k] + P0[k + 1]) / 2
        direction = obs["center"] - mid
        s0 = direction / max(np.linalg.norm(direction), _TINY)
        opti.set_initial(s, s0)
        opti.set_initial(b, s0 @ (mid + obs["center"]) / 2)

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
    A_sol = value(A)
    times = np.concatenate(([0.0], np.cumsum(np.repeat(T_sol / N, N))))

    result = {
        "success": success,
        "status": opti.stats()["return_status"],
        "lap_time": float(T_sol.sum()),
        "phase_times": T_sol,
        "t": times,
        "p": X_sol[0:3, :].T,
        "v": X_sol[3:6, :].T,
        "a": A_sol.T,                 # one per step (K rows), constant over that step
        "gate_nodes": end_node,
        "order": list(order),
        "walls": list(walls),
        "phase_obstacles": phase_obstacles,
        "clearance": clearance,
    }
    print_summary(result, drone)
    return result


def print_summary(result, drone):
    """Print solver status, lap and segment times, and the extremes of the planned motion."""
    print(f"solver status: {result['status']}")
    print(f"lap time: {result['lap_time']:.3f} s")
    for gid, Ti in zip(result["order"], result["phase_times"]):
        print(f"  segment to gate {gid}: {Ti:.3f} s")

    speed = np.linalg.norm(result["v"], axis=1)
    f = thrust_accel(result["a"], drone)              # thrust acceleration on each step
    thrust = np.linalg.norm(f, axis=1)
    tilt = np.degrees(np.arccos(np.clip(f[:, 2] / np.maximum(thrust, _TINY), -1.0, 1.0)))
    print(f"max speed {speed.max():.2f} m/s (limit {drone['v_max']}), "
          f"max thrust {thrust.max():.2f} m/s^2 (limit {drone['a_max']}), "
          f"max tilt {tilt.max():.1f} deg")