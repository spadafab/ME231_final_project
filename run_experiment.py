"""Run a planner and a controller, then save the commands for a simulator.

Pipeline
    track + vehicle (constants.py) -> planner -> reference -> controller -> plant
    -> saved file: initial state + rotor-thrust commands + hold time

Planners:
    "kinematic"  kinematic_planner.py: point mass, jerk input, solved here (1-2 min)
    "cpc"        solve_cpc_hint8.py (full dynamics, CPC): loaded from its saved result
                 (CPC_SOURCE = "load") or solved first (CPC_SOURCE = "solve", slow)

Controllers:
    "nmpc"  nmpc/ package: tracks p_ref(t), v_ref(t); vehicle from params.json;
            outputs rotor thrusts, re-solved every HOLD seconds
    "mpcc"  mpcc/mpcc.py: tracks the path by progress; vehicle from params.json;
            outputs rotor-thrust RATES every mpcc.DT_MPC (0.05 s), held constant within the step.
            Saved as rotor thrusts held for MPCC_HOLD: the exact average thrust over each
            slice of a step (MuJoCo uses the same held commands).

Saved file (<output directory>/<planner>_<controller>_for_simulator.npz):
    p0, v0, q0, w0   initial state: position, velocity, attitude [qw qx qy qz] body->world,
                     body rates (body frame)
    u                (n, 4) rotor thrusts [T1..T4] in N, one row per command
    t_cmd            (n,) start time of each command [s]
    hold             each command is held constant for this long [s]
    x_cmd, t_state   closed-loop state, order [p, q, v, w], and its times (NMPC: every
                     command; MPCC: every 0.05 s controller step)
    ref_t, ref_p, ref_v, plan_lap_time, plan_phase_times, gate_order
    conventions      JSON text: frames, quaternion, rotor layout, vehicle parameters used
    MPCC only: rotor_thrust0 (its rotor thrusts are states), and the exact commands
               rotor_rate_start / rotor_rate_end (equal rates held constant over each step)
"""

import json
import os
import time

import numpy as np

import constants as K
import kinematic_planner as kp
from sampler import sample

###############################################################################
# Settings
###############################################################################
PLANNER = "cpc"             # "kinematic" or "cpc"
CONTROLLER = "mpcc"        # "nmpc" or "mpcc"
HOLD = 0.05                # NMPC command period = hold time [s]
MPCC_SOLVER = "openscvx"   # "openscvx", "ipopt", or "acados"
MPCC_HOLD = 0.005          # MPCC: hold time of the saved thrusts [s]; must divide mpcc.DT_MPC (0.05 s)
DT_SIM = 1e-4             # physics step [s]; must divide the applicable command hold
EXTEND = 1.0 + 1e-4       # straight flight added after the last gate [s]. Must be longer than
                           # the MPCC horizon (T_HORIZON = 1 s) at exit speed: with 1.0, the
                           # horizon ran past the end of the reference ~20 m after the last gate
                           # (kinematic plan, ~85 m/s) and IPOPT became infeasible
STOP_AFTER = 0.3           # NMPC flies, and the plots show, this long past the planned last
                           # gate [s]; the rest of EXTEND only keeps reference ahead of the
                           # horizon. (MPCC stops by progress instead: s_stop in run_mpcc)
VISUALIZE = True           # True: save and show trajectory plots

# Kinematic planner
KINEMATIC_SOURCE = "load"  # "load" = saved MPCC reference, "solve" = run the kinematic planner
KINEMATIC_NPZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mpcc_ipopt.log.first_solve.npz")
GATE_ORDER = None          # None = all gates in constants.py order, e.g. [0, 1, 2]
YAW = 0.0                  # fixed heading of the planned attitude [rad]
NODES_PER_PHASE = 20
THRUST_FRACTION = 1.0      # plan with this fraction of the max thrust (headroom for torques)
APPROACH_CONE = {"half_angle": np.radians(60.0), "margin": 0.5, "nodes": 3}  # matches MPCC pyramids

# CPC planner (always flies all gates, in P_w order)
CPC_SOURCE = "load"        # "load" = read CPC_NPZ; "solve" = run solve_cpc() first (it saves CPC_NPZ)
# CPC_NPZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "main_result_dyn", "main_cpc_solution_dyn.npz")
CPC_NPZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_hint8", "cpc_solution.npz")
CPC_SHIFT_TO_CENTERS = False   # if the CPC aimed at the raw P_w points (gate corners), shift
                              # its path by the corner -> center offset so it goes through the gates

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_experiment")
if PLANNER == "cpc" and CONTROLLER == "mpcc":
    output_folder = "mpcc" if MPCC_SOLVER == "ipopt" else MPCC_SOLVER
    OUT_DIR = os.path.join(os.path.dirname(CPC_NPZ), output_folder)
P_START = np.array(K.params["p_start"], dtype=float)     # start position (params.json)
SIMULATOR = "mujoco" # choice betwee mujoco (calls simulate_mujoco) and model (calls nmpc.simulate)

from types import SimpleNamespace


class ModelSim:
    """Same interface as QuadSim (run(z, u, dt), env.close()), but integrates the nominal
    model: common.py's rigid body, with the params.json vehicle that mpcc.py sets.
    z = [p, q, v, w]; u = rotor thrusts [T1..T4], held constant for dt."""

    def __init__(self, sim_freq=None):
        self.env = SimpleNamespace(close=lambda: None)

    def run(self, z, u, dt):
        import common as C
        from scipy.integrate import solve_ivp
        p, q, v, w = np.split(np.asarray(z, dtype=float), [3, 7, 10])
        T, tau = C.thrust_torque(u)
        y = solve_ivp(lambda t, s: C.rigid_body_rhs(s, T, tau), (0.0, dt),
                      np.concatenate([p, v, q, w]), rtol=1e-9, atol=1e-9).y[:, -1]
        y[6:10] /= np.linalg.norm(y[6:10])
        return np.concatenate([y[0:3], y[6:10], y[3:6], y[10:13]])   # back to [p, q, v, w]


def make_sim(command_hold):
    """Create the plant for a piecewise-constant thrust command."""
    if SIMULATOR == "mujoco":
        from multi_drone_mujoco.plugins.quad_sim import QuadSim

        if not np.isfinite(DT_SIM) or DT_SIM <= 0:
            raise SystemExit("DT_SIM must be positive and finite")
        sim_freq = round(1 / DT_SIM)
        if sim_freq < 1 or not np.isclose(sim_freq * DT_SIM, 1.0, rtol=0.0, atol=1e-9):
            raise SystemExit("DT_SIM must be the reciprocal of an integer simulator frequency")
        substeps = command_hold * sim_freq
        if round(substeps) < 1 or abs(substeps - round(substeps)) > 1e-9:
            raise SystemExit("DT_SIM must divide the thrust command hold")
        return QuadSim(sim_freq=sim_freq)
    return ModelSim()

###############################################################################
# 1. Plan
###############################################################################
def make_plan():
    """Returns (track, plan, dense).

    plan:  order, lap_time, phase_times, gate_nodes, t (planner nodes)
    dense: reference for the controllers: t, p, v, q, w, ending in EXTEND seconds of
           straight flight after the last gate
    """
    track = kp.track_from_constants()
    if PLANNER == "kinematic":
        return make_plan_kinematic(track)
    if PLANNER == "cpc":
        return make_plan_cpc(track)
    raise SystemExit(f"unknown PLANNER {PLANNER!r}: use 'kinematic' or 'cpc'")


def make_plan_kinematic(track):
    if KINEMATIC_SOURCE == "load":
        return load_kinematic_reference(track)
    if KINEMATIC_SOURCE != "solve":
        raise SystemExit(f"unknown KINEMATIC_SOURCE {KINEMATIC_SOURCE!r}: use 'load' or 'solve'")

    limits = kp.limits_from_constants(thrust_fraction=THRUST_FRACTION)

    if CONTROLLER == "mpcc":
        from mpcc import mpcc
        limits.update({
            "mass": K.m,
            "inertia": np.asarray(K.J_diagonals),
            "a_max": THRUST_FRACTION * K.Tcoll_max / K.m,
            "omega_max": float(K.wmax),
            # No thrust-rate limit in the planner. It used to be n_rotors * mpcc.DF_MAX / m, but
            # DF_MAX = 1e6 made that 4e6 m/s^3: effectively no limit, yet so badly scaled that
            # IPOPT stalled (inf_pr ~1e7 after 500+ iterations). Even a realistic 1000 m/s^3
            # did not converge; None (as for the NMPC) solves.
            "thrust_rate_max": None,
            "v_max": min(limits["v_max"], mpcc.VTHETA_MAX),         # progress-speed limit
        })

    start = {"p": P_START, "v": np.zeros(3), "a": np.zeros(3)}       # hover
    plan = kp.plan_trajectory(track, limits, start, order=GATE_ORDER, yaw=YAW,
                              nodes_per_phase=NODES_PER_PHASE, approach_cone=APPROACH_CONE, max_iter=10000)
    if not plan["success"]:
        raise SystemExit(f"planner failed: {plan['status']}")
    dense = kp.sample_plan(plan, dt=0.01, extend=EXTEND)
    return track, plan, dense


def load_kinematic_reference(track):
    """Read the arc-length reference and initial state saved by the first MPCC solve."""
    from scipy.interpolate import CubicSpline

    with np.load(KINEMATIC_NPZ, allow_pickle=False) as saved:
        s, p, v = (saved[key] for key in ("ref_s", "ref_p", "ref_v"))
        s_gate, x = saved["ref_s_gate"], saved["x_state"]

    # The snapshot includes the exit straight but has no timestamps.
    speed = np.linalg.norm(v, axis=1)
    t = np.r_[0.0, np.cumsum(2 * np.diff(s) / (speed[:-1] + speed[1:]))]
    gate_times = np.interp(s_gate, s, t)
    tangent = CubicSpline(s, p, axis=0)(s, 1)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    reference = {
        "s": s, "p": p, "v": v, "tan": tangent, "t": t, "L": float(s[-1]),
        "s_gate": s_gate,
        "x0": dict(zip(
            ("position", "attitude", "velocity", "angular_velocity", "rotor_thrust"),
            np.split(x, [3, 7, 10, 13]),
        )),
    }
    acceleration = np.gradient(v, t, axis=0)
    jerk = np.gradient(acceleration, t, axis=0)
    attitude = kp.attitude_outputs(acceleration, jerk, YAW, kp.limits_from_constants())
    attitude["q"][0], attitude["w"][0] = x[3:7], x[10:13]
    dense = {"t": t, "p": p, "v": v, **attitude}
    plan = {
        "success": True, "status": f"kinematic reference from {os.path.relpath(KINEMATIC_NPZ)}",
        "lap_time": float(gate_times[-1]), "phase_times": np.diff(np.r_[0.0, gate_times]),
        "t": gate_times, "gate_nodes": list(range(len(s_gate))),
        "order": list(range(len(s_gate))), "mpcc_reference": reference,
    }
    print(plan["status"])
    return track, plan, dense


def make_plan_cpc(track):
    """The CPC planner's result, in the same form as the kinematic planner's."""
    if CPC_SOURCE == "solve":
        from solve_cpc_hint8 import solve_cpc
        solve_cpc()                                  # saves results_hint8/cpc_solution.npz
    elif CPC_SOURCE != "load":
        raise SystemExit(f"unknown CPC_SOURCE {CPC_SOURCE!r}: use 'load' or 'solve'")
    if not os.path.exists(CPC_NPZ):
        raise SystemExit(f"no CPC result at {CPC_NPZ}: set CPC_SOURCE = 'solve' or point CPC_NPZ at one")

    d = np.load(CPC_NPZ, allow_pickle=False)
    p, v, q, w = d["p"].T, d["v"].T, d["q"].T, d["w"].T     # (N+1, .) rows = nodes
    tN = float(d["tN"])
    t = np.linspace(0.0, tN, p.shape[0])                     # CPC nodes are evenly spaced

    # Which points did the CPC aim at? If they are the raw P_w gate corners (all offset
    # by the same amount from the real centers), shift the path by that offset.
    aimed = np.asarray(d["P_w"], dtype=float).T              # (M, 3)
    offset = K.GATE_CENTERS - aimed
    if np.allclose(offset, 0.0, atol=1e-6):
        print("CPC aimed at the real gate centers")
    elif np.allclose(offset, offset[0], atol=1e-6) and CPC_SHIFT_TO_CENTERS:
        p = p + offset[0]
        print(f"CPC aimed at the raw P_w points: path shifted by {offset[0]} to the gate centers")
    else:
        print("WARNING: CPC gate points differ from GATE_CENTERS and were not shifted")

    # gate passing: the node where each gate's progress drops (largest mu)
    gate_nodes = [int(k) for k in np.argmax(d["mu"], axis=1)]
    order = list(range(len(gate_nodes)))
    plan = {"success": True, "status": f"CPC result from {os.path.relpath(CPC_NPZ)}",
            "lap_time": tN, "t": t, "gate_nodes": gate_nodes, "order": order,
            "phase_times": np.diff(np.concatenate([[0.0], t[gate_nodes]]))}
    print(f"CPC plan: lap {tN:.3f} s, {len(t)} nodes, max speed "
          f"{np.linalg.norm(v, axis=1).max():.1f} m/s")

    # reference for the controllers: the nodes, then straight flight after the last gate
    dt = t[1] - t[0]
    tau = dt * np.arange(1, int(round(EXTEND / dt)) + 1)
    dense = {
        "t": np.concatenate([t, tN + tau]),
        "p": np.vstack([p, p[-1] + np.outer(tau, v[-1])]),
        "v": np.vstack([v, np.tile(v[-1], (len(tau), 1))]),
        "q": np.vstack([q, np.tile(q[-1], (len(tau), 1))]),
        "w": np.vstack([w, np.zeros((len(tau), 3))]),
    }
    return track, plan, dense


###############################################################################
# 2. Controllers in closed loop with their plant
###############################################################################
def run_nmpc(dense, plan):
    import nmpc

    if abs(HOLD / DT_SIM - round(HOLD / DT_SIM)) > 1e-9:
        raise SystemExit("DT_SIM must divide HOLD")
    params = nmpc.QuadParams()
    ref = nmpc.TrajectoryReference(dense["t"], dense["p"], dense["v"], closed=False)
    # start at rest: hover attitude from the plan, zero body rates
    # (the plan's first jerk implies a rotation that has not started yet)
    x0 = np.concatenate([dense["p"][0], dense["q"][0], dense["v"][0], np.zeros(3)])

    ctrl = nmpc.NMPCTracker(ref, params, nmpc.NMPCConfig(verbose=True))
    ctrl.reset(x0)
    t_final = min(ref.period, plan["lap_time"] + STOP_AFTER)   # stop just after the last gate

    if SIMULATOR == "mujoco":
        from simulate_mujoco import simulate_mujoco
        dt_sim = 0.001
        log = simulate_mujoco(ctrl, x0, t_final=t_final,
                                dt_ctrl=HOLD, dt_sim=dt_sim)
    else:
        dt_sim = DT_SIM
        log = nmpc.simulate(ctrl, x0, t_final=t_final, params=params,
                            dt_ctrl=HOLD, dt_sim=dt_sim)

    n_sub = int(round(HOLD / dt_sim))   # number of physics steps
    vehicle = {k: (list(v) if isinstance(v, tuple) else v) for k, v in params.__dict__.items()}
    vehicle["allocation_matrix"] = params.allocation_matrix().tolist()
    return {
        "x0": x0,
        "u": log["u"],
        "t_cmd": log["t_u"],
        "hold": HOLD,
        "x_cmd": log["x"][::n_sub],
        "t_state": HOLD * np.arange(len(log["u"]) + 1),
        "t_dense": log["t"],
        "p_dense": log["x"][:, 0:3],
        "v_dense": log["x"][:, 7:10],
        "solve_time": log["solve_time"],
        "vehicle": vehicle,
        "vehicle_source": "params.json (nmpc.QuadParams)",
        "params": params,
    }


def run_mpcc(dense, plan):
    """Run MPCC with the configured plant."""

    import common as C
    from mpcc import mpcc
    from reference_for_mpcc import load_reference_xyz

    dt = mpcc.DT_MPC
    if abs(dt / MPCC_HOLD - round(dt / MPCC_HOLD)) > 1e-9:
        raise SystemExit("MPCC_HOLD must divide mpcc.DT_MPC")

    gate_times = None
    if PLANNER == "cpc":
        gate_times = plan["t"][plan["gate_nodes"]]
    ref = plan.get("mpcc_reference")
    if ref is None:
        ref = load_reference_xyz(
            dense["p"], t=dense["t"], closed=False, ds_ref=mpcc.DS_REF,
            velocity=dense["v"], gate_times=gate_times,
        )
    # arc length of each gate and of the whole reference: compare with theta in the step log
    # (e.g. failures after the last s_gate point at the end of the reference, see EXTEND)
    print("MPCC reference: s_gate =", np.round(ref["s_gate"], 1), f" L = {ref['L']:.1f} m")
    ref["x0"]["attitude"] = dense["q"][0].copy()
    ref["x0"]["angular_velocity"] = dense["w"][0].copy()
    scenario = None
    if PLANNER == "cpc":
        scenario = os.path.basename(os.path.dirname(CPC_NPZ)).removeprefix("results_")
    problem, h = mpcc.build_mpcc(ref, solver=MPCC_SOLVER, scenario=scenario)

    x = dict(ref["x0"])
    theta, vtheta = 0.0, float(np.linalg.norm(x["velocity"]))
    s_last_gate = ref["s_gate"][plan["order"][-1]]
    # stop shortly after the last gate; the rest of the (long, see EXTEND) exit straight
    # only keeps reference ahead of the horizon and does not need to be flown
    s_stop = min(s_last_gate + 20.0, s_last_gate + 0.8 * (ref["L"] - s_last_gate))
    max_steps = int(np.ceil(1.5 * dense["t"][-1] / dt)) + 20

    nodes = None
    commands, rate0, rate1, solve_time, states = [], [], [], [], []
    z = np.concatenate([x["position"], x["attitude"], x["velocity"], x["angular_velocity"]])
    states.append(z)
    thrust0 = np.copy(x["rotor_thrust"])
    sim = make_sim(MPCC_HOLD)
    try:
        for i in range(max_steps):
            tic = time.perf_counter()
            r0, r1, theta, vtheta, nodes = mpcc.step(problem, h, ref, x, theta, vtheta, nodes)
            solve_time.append(time.perf_counter() - tic)
            rate0.append(r0)
            rate1.append(r1)

            f0 = x["rotor_thrust"]
            held = sample(lambda t: f0 + r0 * t, dt, MPCC_HOLD)
            for command in held:
                z = sim.run(z, command, MPCC_HOLD)
                states.append(z)
            commands.append(held)

            x = {
                "position": z[0:3],
                "attitude": z[3:7],
                "velocity": z[7:10],
                "angular_velocity": z[10:13],
                "rotor_thrust": np.clip(f0 + r0 * dt,
                                        C.F_ROTOR_MIN, C.F_ROTOR_MAX),
            }
            print(f"mpcc step {i:3d}  t={i * dt:5.2f}s  theta={theta:7.2f}/{s_stop:.1f}  "
                  f"speed={np.linalg.norm(x['velocity']):5.2f}  solve={1e3 * solve_time[-1]:5.0f} ms")
            if theta >= s_stop:
                break
    finally:
        sim.env.close()

    held = np.concatenate(commands)
    states = np.asarray(states)
    x_cmd = states[::round(dt / MPCC_HOLD)]
    rotor_rate_max = getattr(h["rotor_rate"], "max", [mpcc.DF_MAX])
    vehicle = {"mass": C.MASS, "inertia": C.J_DIAG.tolist(), "gravity": C.G,
               "rotor_thrust_min": C.F_ROTOR_MIN, "rotor_thrust_max": C.F_ROTOR_MAX,
               "arm_length": C.ARM_LENGTH, "allocation_matrix": C.ALLOC.tolist(),
               "omega_max": C.OMEGA_MAX.tolist(),
               "rotor_rate_max": float(rotor_rate_max[0])}
    return {
        "x0": x_cmd[0],
        "rotor_thrust0": thrust0,
        "u": held,
        "t_cmd": MPCC_HOLD * np.arange(len(held)),
        "hold": MPCC_HOLD,
        "x_cmd": x_cmd,
        "t_state": dt * np.arange(len(x_cmd)),
        "rotor_rate_start": np.array(rate0),
        "rotor_rate_end": np.array(rate1),
        "t_dense": MPCC_HOLD * np.arange(len(states)),
        "p_dense": states[:, 0:3],
        "v_dense": states[:, 7:10],
        "solve_time": np.array(solve_time),
        "vehicle": vehicle,
        "vehicle_source": "params.json (MPCC)",
    }


###############################################################################
# 3. Checks
###############################################################################
def gate_report(track, plan, t, p):
    """Which gates the flown path crosses through the opening, in the planned order."""
    import nmpc
    gates = [nmpc.Gate(center=tuple(g["center"]), yaw=g["yaw"], width=g["width"], height=g["height"])
             for g in track["gates"]]
    events = nmpc.gate_crossings(t, p, gates)
    passed = {}                 # first crossing through the opening, else the first crossing
    for te, gi, inside, lat, dz in events:
        if gi not in passed or (inside and not passed[gi][1]):
            passed[gi] = (te, inside, lat, dz)
    print("gate | crossed through opening | time [s] | offset (lateral, z) [m]")
    for gid in plan["order"]:
        e = passed.get(gid)
        if e is None:
            print(f"{gid:4d} | not crossed")
        else:
            print(f"{gid:4d} | {str(bool(e[1])):23s} | {e[0]:8.2f} | ({e[2]:+.2f}, {e[3]:+.2f})")
    return sum(1 for gid in plan["order"] if gid in passed and passed[gid][1])


def replay_error(result):
    """Replay the held commands in the same simulator used for feedback."""
    if CONTROLLER == "nmpc":
        import nmpc
        F = nmpc.rk4_casadi(nmpc.dynamics_casadi(result["params"]), DT_SIM)
        x = np.array(result["x0"], dtype=float)
        n_sub = int(round(result["hold"] / DT_SIM))
        for u in result["u"]:
            for _ in range(n_sub):
                x = np.array(F(x, u)).ravel()
                x[3:7] /= np.linalg.norm(x[3:7])
        return float(np.linalg.norm(x[0:3] - result["x_cmd"][-1, 0:3]))

    sim = make_sim(result["hold"])
    x = result["x0"]
    try:
        for u in result["u"]:
            x = sim.run(x, u, result["hold"])
    finally:
        sim.env.close()
    return float(np.linalg.norm(x[0:3] - result["x_cmd"][-1, 0:3]))


###############################################################################
# 4. Save for the simulator
###############################################################################
def save_for_simulator(result, plan, dense):
    os.makedirs(OUT_DIR, exist_ok=True)
    x0 = result["x0"]
    conventions = {
        "frame": "world, z up, gravity [0, 0, -g]",
        "state_order_x_cmd": "[px py pz, qw qx qy qz, vx vy vz, wx wy wz]",
        "quaternion": "scalar first, body -> world (Hamilton)",
        "body_rates": "body frame",
        "commands": "u rows = rotor thrusts [T1, T2, T3, T4] in N; row k applies on "
                    "[t_cmd[k], t_cmd[k] + hold) and is held constant",
        "rotor_layout": "T1 (+x,+y), T2 (-x,+y), T3 (-x,-y), T4 (+x,-y); "
                        "[F, tau_x, tau_y, tau_z] = allocation_matrix @ u (nmpc/quadrotor.py)",
        "drag": "none",
        "planner": PLANNER,
        "controller": CONTROLLER,
        "vehicle_source": result["vehicle_source"],
        "vehicle": result["vehicle"],
    }
    if CONTROLLER == "mpcc":
        conventions["commands"] += ("; the MPCC really commands rotor-thrust rates every 0.05 s, "
                                    "held constant over "
                                    "each step; u is the exact average thrust over each hold slice")
        conventions["allocation"] = "common.py ALLOC configured by MPCC from params.json"

    data = {
        "p0": x0[0:3], "q0": x0[3:7], "v0": x0[7:10], "w0": x0[10:13],
        "u": result["u"], "t_cmd": result["t_cmd"], "hold": result["hold"],
        "x_cmd": result["x_cmd"], "t_state": result["t_state"],
        "ref_t": dense["t"], "ref_p": dense["p"], "ref_v": dense["v"],
        "plan_lap_time": plan["lap_time"], "plan_phase_times": plan["phase_times"],
        "gate_order": np.array(plan["order"]),
        "conventions": json.dumps(conventions, indent=2),
    }
    for key in ("rotor_thrust0", "rotor_rate_start", "rotor_rate_end"):
        if key in result:
            data[key] = result[key]
    path = os.path.join(OUT_DIR, f"{PLANNER}_{CONTROLLER}_for_simulator.npz")
    np.savez(path, **data)
    return path


###############################################################################
# 5. Plots
###############################################################################
def plot_trajectory(track, plan, dense, result):
    import matplotlib.pyplot as plt

    def gate_square(g):
        c, (_, t, u) = g["center"], g["R"].T
        hw, hh = g["width"] / 2, g["height"] / 2
        pts = [c + a * hw * t + b * hh * u for a, b in [(-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)]]
        return np.array(pts)

    fp, fv, ft = result["p_dense"], result["v_dense"], result["t_dense"]
    # draw the plan only up to just past the last gate, not the long exit straight (EXTEND),
    # so the axes stay zoomed on the track
    keep = dense["t"] <= plan["lap_time"] + STOP_AFTER
    dense = {k: v[keep] for k, v in dense.items()}
    fig = plt.figure(figsize=(14, 10))
    ax3 = fig.add_subplot(2, 2, 1, projection="3d")
    ax3.plot(*dense["p"].T, "k--", lw=1, label="plan")
    ax3.plot(*fp.T, color="tab:blue", lw=1.5, label=CONTROLLER.upper())
    for g in track["gates"]:
        ax3.plot(*gate_square(g).T, color="tab:orange", lw=2)
    ax3.set_xlabel("x [m]"); ax3.set_ylabel("y [m]"); ax3.set_zlabel("z [m]")
    ax3.set_title("3D"); ax3.legend(loc="upper left")

    for idx, (i, j, title) in enumerate([(0, 1, "top view (x-y)"), (0, 2, "side view (x-z)")]):
        ax = fig.add_subplot(2, 2, 2 + idx)
        ax.plot(dense["p"][:, i], dense["p"][:, j], "k--", lw=1, label="plan")
        ax.plot(fp[:, i], fp[:, j], color="tab:blue", lw=1.5, label=CONTROLLER.upper())
        for g in track["gates"]:
            sq = gate_square(g)
            ax.plot(sq[:, i], sq[:, j], color="tab:orange", lw=2)
            ax.annotate(str(g["id"]), g["center"][[i, j]], fontsize=9,
                        xytext=(4, 4), textcoords="offset points")
        ax.plot(*fp[0, [i, j]], "go", label="flown start")
        if title.startswith("top"):
            ax.set_aspect("equal", "datalim")     # side view: heights are small, keep auto scale
        ax.set_xlabel("xyz"[i] + " [m]"); ax.set_ylabel("xyz"[j] + " [m]")
        ax.set_title(title); ax.legend(loc="best", fontsize=9)

    ax = fig.add_subplot(2, 2, 4)
    ax.plot(dense["t"], np.linalg.norm(dense["v"], axis=1), "k--", lw=1, label="plan")
    ax.plot(ft, np.linalg.norm(fv, axis=1), color="tab:blue", lw=1.5, label=CONTROLLER.upper())
    for k in plan["gate_nodes"]:
        ax.axvline(plan["t"][k], color="tab:red", lw=0.6)
    ax.set_xlabel("t [s]"); ax.set_ylabel("speed [m/s]"); ax.set_title("speed (red: planned gate times)")
    ax.legend()

    fig.suptitle(f"{PLANNER} plan ({plan['lap_time']:.2f} s) flown by {CONTROLLER.upper()}")
    fig.tight_layout()
    path = os.path.join(OUT_DIR, f"{PLANNER}_{CONTROLLER}_trajectory.png")
    fig.savefig(path, dpi=130)
    plt.show()
    return path


###############################################################################
# Main
###############################################################################
if __name__ == "__main__":
    track, plan, dense = make_plan()

    result = run_nmpc(dense, plan) if CONTROLLER == "nmpc" else run_mpcc(dense, plan)
    flown_time = result["t_cmd"][-1] + result["hold"]
    print(f"\n{CONTROLLER.upper()}: {len(result['u'])} commands, hold {result['hold']} s, "
          f"flown {flown_time:.2f} s, mean solve {1e3 * np.mean(result['solve_time']):.0f} ms")
    n_ok = gate_report(track, plan, result["t_dense"], result["p_dense"])
    print(f"{n_ok}/{len(plan['order'])} gates crossed through the opening")
    if SIMULATOR == "model":
        print(f"replay of saved commands: final position differs by {replay_error(result):.3f} m")

    print("saved", save_for_simulator(result, plan, dense))
    if VISUALIZE:
        print("saved", plot_trajectory(track, plan, dense, result))
