"""Minimum-time kinematic planner for drone racing (point mass, jerk input).

Works on any track: a list of gates (center, direction of travel, opening size),
a flight volume and optional walls. The race track and the vehicle limits can
be read from constants.py with track_from_constants() and limits_from_constants().

Model
    state   x = [p, v, a]   position, velocity, acceleration (world frame, z up), 9 x 1
    input   j               jerk, constant over each step
    phases  one per gate; phase i ends at the CENTER of gate order[i]
    cost    sum of phase durations + smoothing_weight * integral of |j|^2

Limits (f = a + g e_z is the thrust acceleration: what the rotors must supply)
    speed        |v| <= v_max
    thrust       a_min <= |f| <= a_max
    body rate    |f x j| <= omega_max |f|^2          (how fast the thrust direction turns)
    thrust rate  |f . j| <= thrust_rate_max |f|      (optional, how fast |f| changes)
    tilt         angle of f from vertical <= tilt_max (optional)
    arena        stay `clearance` inside the flight volume
    gates        reach the center, moving forward through it, optionally inside an
                 approach pyramid on the last few nodes before the gate, and get
                 exit_distance past the gate before turning back
    obstacles    walls and gates other than the one being flown to, kept `clearance`
                 away (separating planes on every step)

Attitude: the drone is a point mass, but its attitude follows from the plan:
body z points along f, and the yaw is held fixed. Roll, pitch, body rates and
collective thrust are computed from (a, j) after solving, so the output has the
same pieces as the CPC planner's (p, q, v, w, thrust).
Quaternions are scalar first [qw, qx, qy, qz], body -> world (same as solve_cpc.py
and nmpc/). Body rates are in the body frame.
"""

from itertools import product

import casadi as ca
import numpy as np

E_Z = np.array([0.0, 0.0, 1.0])
_TINY = 1e-9


###############################################################################
# Track geometry
###############################################################################
def _yaw_frame(yaw):
    """Columns: n (direction of travel), t (width direction), u (up)."""
    n = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    t = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    return np.column_stack((n, t, E_Z))


def make_box(center, half_extents, R=None, kind="box"):
    """A solid box obstacle. R is its orientation (identity = world-aligned)."""
    center = np.asarray(center, dtype=float)
    half_extents = np.asarray(half_extents, dtype=float)
    R = np.eye(3) if R is None else np.asarray(R, dtype=float)
    offsets = np.array([np.array(s) * half_extents for s in product((-1, 1), repeat=3)])
    return {"center": center, "half_extents": half_extents, "R": R,
            "corners": center + offsets @ R.T, "kind": kind}


def make_wall(start, end, z_range, thickness=0.2):
    """Vertical wall between two points in the xy plane, from z_range[0] to z_range[1]."""
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    along = end - start
    yaw = np.arctan2(along[1], along[0])
    center = [*(start + end) / 2, (z_range[0] + z_range[1]) / 2]
    half = [np.linalg.norm(along) / 2, thickness / 2, (z_range[1] - z_range[0]) / 2]
    return make_box(center, half, _yaw_frame(yaw), kind="wall")


def make_gate(gate_id, center, yaw, width, height, frame_thickness=0.2, frame_depth=0.2):
    """Vertical rectangular gate. yaw = direction of travel through it (rad)."""
    center = np.asarray(center, dtype=float)
    R = _yaw_frame(yaw)
    n, t, u = R.T
    hw, hh, th, dp = width / 2, height / 2, frame_thickness, frame_depth
    frame = [make_box(center + s * (hw + th / 2) * t, [dp / 2, th / 2, hh + th], R, "gate_frame")
             for s in (-1, 1)]
    frame += [make_box(center + s * (hh + th / 2) * u, [dp / 2, hw, th / 2], R, "gate_frame")
              for s in (-1, 1)]
    panel = make_box(center, [dp / 2, hw + th, hh + th], R, "gate_panel")   # opening filled in
    return {"id": gate_id, "center": center, "yaw": float(yaw), "R": R, "normal": n,
            "width": float(width), "height": float(height), "frame": frame, "panel": panel}


def make_track(centers, yaws, width, height, arena_lower, arena_upper, walls=(),
               frame_thickness=0.2, frame_depth=0.2):
    """A track: gates numbered 0..M-1 in the given order, a flight volume, walls."""
    gates = [make_gate(i, c, y, width, height, frame_thickness, frame_depth)
             for i, (c, y) in enumerate(zip(centers, yaws))]
    return {"gates": gates,
            "arena": {"lower": np.asarray(arena_lower, dtype=float),
                      "upper": np.asarray(arena_upper, dtype=float)},
            "walls": list(walls)}


def track_from_constants(walls=(), frame_thickness=0.2, frame_depth=0.2):
    """The common race track from constants.py."""
    import constants as K
    return make_track(K.GATE_CENTERS, K.GATE_YAW, K.GATE_SIZE, K.GATE_SIZE,
                      K.params["pos_min"], K.params["pos_max"], walls,
                      frame_thickness, frame_depth)


def limits_from_constants(thrust_fraction=1.0, a_min=2.0):
    """Vehicle limits from constants.py (params.json).

    thrust_fraction < 1 plans with less than the full thrust, leaving rotor
    headroom for the torques the planner does not model.
    """
    import constants as K
    return {
        "mass": K.m,
        "gravity": K.g,
        "inertia": np.asarray(K.J_diagonals, dtype=float),
        "v_max": float(K.vmax),
        "a_max": thrust_fraction * K.Tcoll_max / K.m,   # max |a + g e_z| [m/s^2]
        "a_min": a_min,                                 # min |a + g e_z| [m/s^2]
        "omega_max": float(K.wmax),                     # body-rate limit [rad/s]
        "thrust_rate_max": None,                        # max d|f|/dt [m/s^3], None = no limit
        "tilt_max": None,                               # rad, None = no limit
    }


def get_gate(track, gate_id):
    for g in track["gates"]:
        if g["id"] == gate_id:
            return g
    raise KeyError(f"no gate with id {gate_id}")


def obstacles_for_phase(track, target_id, previous_id=None):
    """Walls, frame bars of the gate just passed, solid panels of every other gate."""
    obstacles = list(track["walls"])
    for g in track["gates"]:
        if g["id"] == target_id:
            continue
        obstacles += g["frame"] if g["id"] == previous_id else [g["panel"]]
    return obstacles


###############################################################################
# Attitude from the plan (thrust direction + fixed yaw)
###############################################################################
def attitude_from_accel(a, yaw, g):
    """Rotation matrix (body -> world): body z along a + g e_z, heading fixed at yaw."""
    f = np.asarray(a, dtype=float) + g * E_Z
    z_b = f / max(np.linalg.norm(f), _TINY)
    x_c = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    y_b = np.cross(z_b, x_c)
    y_b /= max(np.linalg.norm(y_b), _TINY)
    x_b = np.cross(y_b, z_b)
    return np.column_stack((x_b, y_b, z_b))


def rot_to_quat(R):
    """Rotation matrix -> unit quaternion [qw, qx, qy, qz] (scalar first, qw >= 0)."""
    tr = np.trace(R)
    if tr > 0:
        s = 2.0 * np.sqrt(tr + 1.0)
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    q /= np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def body_rates(a, j, yaw, g):
    """Body-frame rates [wx, wy, wz] for fixed yaw (Mellinger & Kumar 2011, flatness).

    h = (j - (z_b . j) z_b) / |f|,  wx = -h . y_b,  wy = h . x_b,  wz = 0 (yaw fixed).
    """
    f = np.asarray(a, dtype=float) + g * E_Z
    R = attitude_from_accel(a, yaw, g)
    x_b, y_b, z_b = R.T
    h = (j - (z_b @ j) * z_b) / max(np.linalg.norm(f), _TINY)
    return np.array([-h @ y_b, h @ x_b, 0.0])


###############################################################################
# Initial guess
###############################################################################
def _polyline_samples(points, n_samples):
    points = np.asarray(points, dtype=float)
    seg = np.diff(points, axis=0)
    seg_len = np.linalg.norm(seg, axis=1)
    cum = np.concatenate(([0.0], np.cumsum(seg_len)))
    pos, tan = [], []
    for si in np.linspace(0.0, cum[-1], n_samples):
        k = min(np.searchsorted(cum, si, side="right") - 1, len(seg) - 1)
        frac = (si - cum[k]) / max(seg_len[k], _TINY)
        pos.append(points[k] + frac * seg[k])
        tan.append(seg[k] / max(seg_len[k], _TINY))
    return np.array(pos), np.array(tan), cum[-1]


def initial_guess(start_p, gate_list, N, guess_speed, lead):
    """Straight lines that approach and leave each gate along its direction of travel."""
    P, V, T = [], [], []
    prev_p, prev_n = np.asarray(start_p, dtype=float), None
    for i, g in enumerate(gate_list):
        pts = [prev_p] + ([prev_p + lead * prev_n] if prev_n is not None else [])
        pts += [g["center"] - lead * g["normal"], g["center"]]
        pos, tan, length = _polyline_samples(pts, N + 1)
        if i > 0:
            pos, tan = pos[1:], tan[1:]
        P.append(pos)
        V.append(tan * guess_speed)
        T.append(length / guess_speed)
        prev_p, prev_n = g["center"], g["normal"]
    return np.vstack(P), np.vstack(V), np.array(T)


###############################################################################
# The planner
###############################################################################
def step(x, j, dt):
    """Exact triple-integrator step with constant jerk j over time dt."""
    p, v, a = x[0:3], x[3:6], x[6:9]
    return ca.vertcat(p + v * dt + a * dt**2 / 2 + j * dt**3 / 6,
                      v + a * dt + j * dt**2 / 2,
                      a + j * dt)


def plan_trajectory(track, limits, start, order=None,
                    yaw=0.0,                 # fixed heading used for the attitude output [rad]
                    nodes_per_phase=20,
                    clearance=0.5,           # distance kept from obstacles and the arena [m]
                    avoid_obstacles=True,    # walls and gates other than the target
                    obstacle_range=25.0,     # only obstacles this close to a phase's guess [m]
                    approach_cone=None,      # dict(half_angle, margin, nodes) or None
                    v_cross_min=1.0,         # minimum forward speed through a gate [m/s]
                    exit_distance=1.0,       # get this far past a gate before turning back [m]
                    exit_nodes=3,            # ... within this many nodes after the gate
                    T_min=0.1, T_max=30.0,   # bounds on each phase's duration [s]
                    smoothing_weight=1e-6,   # penalty on jerk; 0 = pure minimum time
                    guess_speed=15.0,        # speed assumed by the initial guess [m/s]
                    lead=3.0,                # guess approaches/leaves gates along this length [m]
                    stage_factors=(2.0, 1.4),     # looser solves first: thrust, body-rate and
                                                  # thrust-rate limits times these factors
                    ipopt_print_level=5,
                    max_iter=3000):
    """Solve the minimum-time problem. Returns a dictionary (see plan_summary for fields).

    start: dict with "p", "v", "a" (3-vectors). Hover = zero v and a.
    order: list of gate ids to fly through; None = all gates in track order.
    """
    order = [g["id"] for g in track["gates"]] if order is None else list(order)
    gate_list = [get_gate(track, gid) for gid in order]
    M, N = len(gate_list), nodes_per_phase
    K = M * N
    g = limits["gravity"]
    lower = track["arena"]["lower"] + clearance
    upper = track["arena"]["upper"] - clearance

    opti = ca.Opti()
    T = opti.variable(M)               # phase durations
    X = opti.variable(9, K + 1)        # [p, v, a] at every node
    Jk = opti.variable(3, K)           # jerk on every step
    P, V, A = X[0:3, :], X[3:6, :], X[6:9, :]

    phase_of_step = np.repeat(np.arange(M), N)
    dt = [T[phase_of_step[k]] / N for k in range(K)]
    end_node = [(i + 1) * N for i in range(M)]

    # ---------------- cost ----------------
    cost = ca.sum1(T)
    if smoothing_weight > 0:
        cost += smoothing_weight * sum(dt[k] * ca.sumsqr(Jk[:, k]) for k in range(K))
    opti.minimize(cost)

    # ---------------- dynamics, start, durations ----------------
    for k in range(K):
        opti.subject_to(X[:, k + 1] == step(X[:, k], Jk[:, k], dt[k]))
    opti.subject_to(X[:, 0] == np.concatenate([start["p"], start["v"], start["a"]]))
    opti.subject_to(opti.bounded(T_min, T, T_max))

    # ---------------- limits at every node ----------------
    # Thrust, body-rate and thrust-rate limits are parameters (squared values), so
    # they can be loosened for the first solves and tightened in stages (see solve).
    a2, w2, c2 = opti.parameter(), opti.parameter(), opti.parameter()
    has_rate = limits.get("thrust_rate_max") is not None
    f = [A[:, k] + g * E_Z for k in range(K + 1)]
    for k in range(K + 1):
        opti.subject_to(ca.sumsqr(V[:, k]) <= limits["v_max"] ** 2)
        opti.subject_to(ca.sumsqr(f[k]) <= a2)
        if limits.get("a_min"):
            opti.subject_to(ca.sumsqr(f[k]) >= limits["a_min"] ** 2)
        if limits.get("tilt_max") is not None:
            opti.subject_to(f[k][2] >= np.cos(limits["tilt_max"]) * ca.sqrt(ca.sumsqr(f[k]) + _TINY))
        opti.subject_to(opti.bounded(lower, P[:, k], upper))

    # ---------------- body rate and thrust rate, at both ends of each step ----------------
    # body rate (fixed yaw) = |component of j perpendicular to f| / |f| = |f x j| / |f|^2
    for k in range(K):
        for fk in (f[k], f[k + 1]):
            ff = ca.sumsqr(fk)
            opti.subject_to(ca.sumsqr(ca.cross(fk, Jk[:, k])) <= w2 * ff ** 2)
            if has_rate:
                opti.subject_to(ca.dot(fk, Jk[:, k]) ** 2 <= c2 * ff)

    # ---------------- gates ----------------
    for i, gate in enumerate(gate_list):
        k = end_node[i]
        opti.subject_to(P[:, k] == gate["center"])
        opti.subject_to(ca.dot(ca.DM(gate["normal"]), V[:, k]) >= v_cross_min)

        # Leave through the gate: on the next few nodes keep moving away from the
        # gate plane, reaching exit_distance past it, so the path cannot touch the
        # center and turn straight back (the next segment starts at this gate).
        if i < M - 1 and exit_nodes > 0:
            for e in range(1, exit_nodes + 1):
                past = ca.dot(ca.DM(gate["normal"]), P[:, k + e] - gate["center"])
                opti.subject_to(past >= exit_distance * e / exit_nodes)

        if approach_cone is not None:
            # Square approach pyramid (same shape as the MPCC's): apex `offset` past the
            # gate, opening backwards; at the gate plane its half-width is half size - margin.
            n, t, u = gate["R"].T
            tan_a = np.tan(approach_cone["half_angle"])
            half = min(gate["width"], gate["height"]) / 2
            offset = (half - approach_cone["margin"]) / tan_a
            first = max(k - approach_cone.get("nodes", 3), i * N + 1)
            for kk in range(first, k + 1):
                d = P[:, kk] - gate["center"]
                depth = offset - ca.dot(ca.DM(n), d)        # distance back from the apex
                for axis in (t, u):
                    opti.subject_to(opti.bounded(-tan_a * depth, ca.dot(ca.DM(axis), d), tan_a * depth))

    # ---------------- initial guess ----------------
    P0, V0, T0 = initial_guess(start["p"], gate_list, N, guess_speed, lead)

    # ---------------- obstacles (separating planes) ----------------
    # A step's straight segment and a box don't touch if and only if a plane has
    # the segment on one side and the box on the other (s = normal, b = offset).
    phase_obstacles = []
    for i, gate in enumerate(gate_list):
        if not avoid_obstacles:
            phase_obstacles.append([])
            continue
        candidates = obstacles_for_phase(track, gate["id"], order[i - 1] if i > 0 else None)
        guess = P0[i * N:(i + 1) * N + 1]
        near = [o for o in candidates
                if np.min(np.linalg.norm(guess - o["center"], axis=1))
                <= obstacle_range + np.linalg.norm(o["half_extents"])]
        phase_obstacles.append(near)

    planes = []
    for k in range(K):
        for obs in phase_obstacles[phase_of_step[k]]:
            s, b = opti.variable(3), opti.variable()
            opti.subject_to(ca.sumsqr(s) <= 1)
            opti.subject_to(ca.dot(s, P[:, k]) <= b)
            opti.subject_to(ca.dot(s, P[:, k + 1]) <= b)
            opti.subject_to(ca.mtimes(ca.DM(obs["corners"]), s) >= b + clearance)
            planes.append((k, obs, s, b))

    opti.set_initial(T, np.clip(T0, T_min, T_max))
    opti.set_initial(P, P0.T)
    opti.set_initial(V, V0.T)
    opti.set_initial(A, 0)
    opti.set_initial(Jk, 0)
    for k, obs, s, b in planes:
        mid = (P0[k] + P0[k + 1]) / 2
        direction = obs["center"] - mid
        s0 = direction / max(np.linalg.norm(direction), _TINY)
        opti.set_initial(s, s0)
        opti.set_initial(b, s0 @ (mid + obs["center"]) / 2)

    # ---------------- solve ----------------
    # The thrust, body-rate and thrust-rate limits are hard to reach from a
    # straight-line guess, so solve with looser limits first (limits x factor) and
    # tighten step by step, starting each solve from the last. The last stage uses
    # the true limits.
    opti.solver("ipopt", {"print_time": False, "expand": True},
                {"print_level": ipopt_print_level, "max_iter": max_iter, "tol": 1e-6})
    factors = [fa for fa in stage_factors if fa > 1.0] + [1.0]
    sol, success, status = None, False, "not solved"
    for fa in factors:
        opti.set_value(a2, (fa * limits["a_max"]) ** 2)
        opti.set_value(w2, (fa * limits["omega_max"]) ** 2)
        opti.set_value(c2, (fa * limits["thrust_rate_max"]) ** 2 if has_rate else 0.0)
        try:
            sol = opti.solve()
            status = opti.stats()["return_status"]
            success = True
            if fa != factors[-1]:
                opti.set_initial(sol.value_variables())   # warm start the next, tighter solve
        except RuntimeError:
            status = f"{opti.stats()['return_status']} (at {fa:g} x the limits)"
            success = False
            break
    value = sol.value if success else opti.debug.value   # last iterate, for inspection

    T_sol = np.atleast_1d(value(T))
    X_sol = np.asarray(value(X))
    J_sol = np.asarray(value(Jk)).reshape(3, K)
    times = np.concatenate(([0.0], np.cumsum(np.repeat(T_sol / N, N))))

    plan = {
        "success": success,
        "status": status,
        "lap_time": float(T_sol.sum()),
        "phase_times": T_sol,
        "t": times,
        "p": X_sol[0:3].T,
        "v": X_sol[3:6].T,
        "a": X_sol[6:9].T,
        "jerk": J_sol.T,                       # one per step, constant over that step
        "gate_nodes": end_node,
        "order": order,
        "yaw": float(yaw),
        "limits": dict(limits),
        "phase_obstacles": phase_obstacles,
        "clearance": clearance,
    }
    plan.update(attitude_outputs(plan["a"], np.vstack([plan["jerk"], plan["jerk"][-1:]]),
                                 yaw, limits))
    print_summary(plan)
    return plan


def attitude_outputs(a, j, yaw, limits):
    """Attitude, body rates and thrust implied by accelerations a and jerks j (rows)."""
    g, m = limits["gravity"], limits["mass"]
    q = np.array([rot_to_quat(attitude_from_accel(ai, yaw, g)) for ai in a])
    w = np.array([body_rates(ai, ji, yaw, g) for ai, ji in zip(a, j)])
    thrust = m * np.linalg.norm(a + g * E_Z, axis=1)       # collective thrust [N]
    return {"q": q, "w": w, "thrust": thrust}


###############################################################################
# Sampling the plan (between nodes the jerk is constant: exact cubic motion)
###############################################################################
def sample_plan(plan, dt=0.01, extend=0.0):
    """Plan sampled every dt seconds, with attitude, body rates and thrust.

    extend: seconds of straight, constant-velocity flight added after the last
    gate, so a controller's reference does not stop dead at the finish.
    """
    t_nodes = plan["t"]
    lap = plan["lap_time"]
    times = np.arange(0.0, lap + 1e-12, dt)
    if times[-1] < lap - 1e-9:
        times = np.append(times, lap)
    k = np.clip(np.searchsorted(t_nodes, times, side="right") - 1, 0, len(t_nodes) - 2)
    tau = (times - t_nodes[k])[:, None]
    p0, v0, a0, j0 = plan["p"][k], plan["v"][k], plan["a"][k], plan["jerk"][k]
    P = p0 + v0 * tau + a0 * tau**2 / 2 + j0 * tau**3 / 6
    V = v0 + a0 * tau + j0 * tau**2 / 2
    A = a0 + j0 * tau
    Jv = j0.copy()

    if extend > 0:
        t_ext = np.arange(dt, extend + 1e-12, dt)
        P = np.vstack([P, P[-1] + V[-1] * t_ext[:, None]])
        V = np.vstack([V, np.tile(V[-1], (len(t_ext), 1))])
        A = np.vstack([A, np.zeros((len(t_ext), 3))])
        Jv = np.vstack([Jv, np.zeros((len(t_ext), 3))])
        times = np.concatenate([times, lap + t_ext])

    out = {"t": times, "p": P, "v": V, "a": A, "jerk": Jv}
    out.update(attitude_outputs(A, Jv, plan["yaw"], plan["limits"]))
    return out


def print_summary(plan):
    """Solver status, lap and segment times, and the extremes of the planned motion."""
    lim = plan["limits"]
    print(f"solver status: {plan['status']}")
    print(f"lap time: {plan['lap_time']:.3f} s")
    for gid, Ti in zip(plan["order"], plan["phase_times"]):
        print(f"  segment to gate {gid}: {Ti:.3f} s")
    speed = np.linalg.norm(plan["v"], axis=1)
    f = np.linalg.norm(plan["a"] + lim["gravity"] * E_Z, axis=1)
    w = np.linalg.norm(plan["w"], axis=1)
    print(f"max speed {speed.max():.2f} m/s (limit {lim['v_max']}), "
          f"thrust accel {f.min():.1f}-{f.max():.1f} m/s^2 (limits {lim['a_min']}-{lim['a_max']:.1f}), "
          f"max body rate {w.max():.2f} rad/s (limit {lim['omega_max']})")


if __name__ == "__main__":
    track = track_from_constants()
    limits = limits_from_constants()
    import constants as K
    hover = {"p": np.array(K.params["p_start"], dtype=float), "v": np.zeros(3), "a": np.zeros(3)}
    plan_trajectory(track, limits, hover)
