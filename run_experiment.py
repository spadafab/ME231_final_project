"""Run a planner and a controller, then save the commands for a simulator.

Pipeline
    track + vehicle (constants.py) -> planner -> reference -> controller -> plant
    -> saved file: initial state + rotor-thrust commands + hold time

Planners:
    "kinematic"  kinematic_planner.py: point mass, jerk input, solved here (1-2 min)
    "cpc"        solve_cpc.py (full dynamics, CPC): loaded from its saved result
                 (CPC_SOURCE = "load") or solved first (CPC_SOURCE = "solve", slow)

Controllers (neither file is changed):
    "nmpc"  nmpc/ package: tracks p_ref(t), v_ref(t); vehicle from params.json;
            outputs rotor thrusts, re-solved every HOLD seconds
    "mpcc"  mpcc.py: tracks the path by progress; vehicle from common.py;
            outputs rotor-thrust RATES every mpcc.DT_MPC (0.1 s), ramped within the step.
            Saved as rotor thrusts held for MPCC_HOLD: the exact average thrust over each
            slice of a step (holding the start-of-step thrust for 0.1 s drifts badly).

Saved file (results_experiment/<planner>_<controller>_for_simulator.npz):
    p0, v0, q0, w0   initial state: position, velocity, attitude [qw qx qy qz] body->world,
                     body rates (body frame)
    u                (n, 4) rotor thrusts [T1..T4] in N, one row per command
    t_cmd            (n,) start time of each command [s]
    hold             each command is held constant for this long [s]
    x_cmd, t_state   closed-loop state, order [p, q, v, w], and its times (NMPC: every
                     command; MPCC: every 0.1 s controller step)
    ref_t, ref_p, ref_v, plan_lap_time, plan_phase_times, gate_order
    conventions      JSON text: frames, quaternion, rotor layout, vehicle parameters used
    MPCC only: rotor_thrust0 (its rotor thrusts are states), and the exact commands
               rotor_rate_start / rotor_rate_end (rates ramped linearly over each step)
"""

import json
import os
import time
from mpcc.mpcc import load_reference, build_reference, build_mpcc, step, DT_MPC
from sampler import sample
import numpy as np

import constants as K
import kinematic_planner as kp

###############################################################################
# Settings
###############################################################################
PLANNER = "cpc"      # "kinematic" or "cpc"
CONTROLLER = "mpcc"        # "nmpc" or "mpcc"
HOLD = 0.05                # NMPC command period = hold time [s]
MPCC_HOLD = 0.005          # MPCC: hold time of the saved thrusts [s]; must divide mpcc.DT_MPC (0.1 s)
DT_SIM = 0.005             # plant integration step [s]; must divide HOLD
EXTEND = 1.0               # straight flight added after the last gate [s]
VISUALIZE = True           # True: save and show trajectory plots

# Kinematic planner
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
P_START = np.array(K.params["p_start"], dtype=float)     # start position (params.json)
SIMULATOR = "mujoco" # choice betwee mujoco (calls simulate_mujoco) and model (calls nmpc.simulate)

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
    limits = kp.limits_from_constants(thrust_fraction=THRUST_FRACTION)

    if CONTROLLER == "mpcc":
        # The MPCC models the vehicle in common.py, which differs from params.json.
        # Plan within what that vehicle can do.
        import common as C
        import mpcc
        limits.update({
            "mass": C.MASS,
            "inertia": C.J_DIAG,
            "a_max": THRUST_FRACTION * C.T_MAX / C.MASS,
            "omega_max": float(C.OMEGA_MAX[0]),
            "thrust_rate_max": C.N_ROTORS * mpcc.DF_MAX / C.MASS,   # rotor-rate limit
            "v_max": min(limits["v_max"], mpcc.VTHETA_MAX),         # progress-speed limit
        })

    start = {"p": P_START, "v": np.zeros(3), "a": np.zeros(3)}       # hover
    plan = kp.plan_trajectory(track, limits, start, order=GATE_ORDER, yaw=YAW,
                              nodes_per_phase=NODES_PER_PHASE, approach_cone=APPROACH_CONE)
    if not plan["success"]:
        raise SystemExit(f"planner failed: {plan['status']}")
    dense = kp.sample_plan(plan, dt=0.01, extend=EXTEND)
    return track, plan, dense


def make_plan_cpc(track):
    """The CPC planner's result, in the same form as the kinematic planner's."""
    if CPC_SOURCE == "solve":
        from solve_cpc_hint8 import solve_cpc
        solve_cpc()                                  # saves its result to results/cpc_solution.npz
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
    if CONTROLLER == "mpcc":
        print("NOTE: the CPC planned for params.json's vehicle; the MPCC flies common.py's "
              "weaker one, so expect it to fall behind the plan")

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
def run_nmpc(dense):
    import nmpc

    if abs(HOLD / DT_SIM - round(HOLD / DT_SIM)) > 1e-9:
        raise SystemExit("DT_SIM must divide HOLD")
    params = nmpc.QuadParams()
    ref = nmpc.TrajectoryReference(dense["t"], dense["p"], dense["v"], closed=False)
    # start at rest: hover attitude from the plan, zero body rates
    # (the plan's first jerk implies a rotation that has not started yet)
    x0 = np.concatenate([dense["p"][0], dense["q"][0], dense["v"][0], np.zeros(3)])

    ctrl = nmpc.NMPCTracker(ref, params, nmpc.NMPCConfig())
    ctrl.reset(x0)

    if SIMULATOR == "mujoco":
        from simulate_mujoco import simulate_mujoco
        dt_sim = 0.001
        log = simulate_mujoco(ctrl, x0, t_final=ref.period,
                                dt_ctrl=HOLD, dt_sim=dt_sim)
    else:
        dt_sim = DT_SIM
        log = nmpc.simulate(ctrl, x0, t_final=ref.period, params=params,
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
    """Closed loop of mpcc.py, with our reference instead of planner_orbit.pkl.

    Same steps as mpcc.run(), which always loads its own reference and stops
    after the third gate, so the loop is written out here.
    """
    import common as C
    import mpcc
    from reference_for_mpcc import load_reference_xyz

    ref = load_reference_xyz(dense["p"], t=dense["t"], closed=False)
    problem, h = mpcc.build_mpcc(ref)

    x = dict(ref["x0"])
    theta, vtheta = 0.0, float(np.linalg.norm(x["velocity"]))
    s_last_gate = ref["s_gate"][plan["order"][-1]]
    s_stop = s_last_gate + 0.8 * (ref["L"] - s_last_gate)      # most of the exit segment
    max_steps = int(np.ceil(1.5 * dense["t"][-1] / mpcc.DT_MPC)) + 20

    mpcc.set_initial_state(h, x, theta, vtheta)
    mpcc.initial_guess(h, ref, x, theta)
    problem.initialize()

    states, thrusts, rate0, rate1, solve_time, t_dense, p_dense, v_dense = [], [], [], [], [], [], [], []
    for step in range(max_steps):
        problem.reset()
        tic = time.perf_counter()
        problem.solve()
        nodes = problem.post_process().nodes
        solve_time.append(time.perf_counter() - tic)

        states.append(x)
        thrusts.append(np.copy(x["rotor_thrust"]))              # thrust at the start of the step
        rate0.append(np.asarray(nodes["rotor_rate"][0]))
        rate1.append(np.asarray(nodes["rotor_rate"][1]))
        x, seg, tt = mpcc.plant_step(x, nodes["rotor_rate"][0], nodes["rotor_rate"][1])
        t_dense.append(tt + step * mpcc.DT_MPC)
        p_dense.append(seg[:, 0:3])
        v_dense.append(seg[:, 3:6])

        theta = float(nodes["progress"][1, 0])
        vtheta = float(nodes["progress_rate"][1, 0])
        print(f"mpcc step {step:3d}  t={step * mpcc.DT_MPC:5.2f}s  theta={theta:7.2f}/{s_stop:.1f}  "
              f"speed={np.linalg.norm(x['velocity']):5.2f}  solve={1e3 * solve_time[-1]:5.0f} ms")
        if theta >= s_stop:
            break
        mpcc.set_initial_state(h, x, theta, vtheta)
        mpcc.shift_guess(h, nodes, ref)
    states.append(x)

    def to_pqvw(s):        # MPCC state dict -> [p, q, v, w] (CPC / NMPC order)
        return np.concatenate([s["position"], s["attitude"], s["velocity"], s["angular_velocity"]])

    x_cmd = np.array([to_pqvw(s) for s in states])

    # Held thrusts: each 0.1 s step is split into n slices of MPCC_HOLD, and each
    # slice gets the exact average rotor thrust over it. Within a step the rate ramps
    # linearly from r0 to r1, so thrust(t) = f0 + r0 t + (r1 - r0) t^2 / (2 h).
    h = mpcc.DT_MPC
    n = int(round(h / MPCC_HOLD))
    if abs(h / MPCC_HOLD - n) > 1e-9:
        raise SystemExit("MPCC_HOLD must divide mpcc.DT_MPC")
    held = []
    for f0, r0, r1 in zip(thrusts, rate0, rate1):
        for i in range(n):
            a, b = i * h / n, (i + 1) * h / n
            held.append(f0 + r0 * (a + b) / 2 + (r1 - r0) / (2 * h) * (a * a + a * b + b * b) / 3)
    vehicle = {"mass": C.MASS, "inertia": C.J_DIAG.tolist(), "gravity": C.G,
               "rotor_thrust_min": C.F_ROTOR_MIN, "rotor_thrust_max": C.F_ROTOR_MAX,
               "arm_length": C.ARM_LENGTH, "allocation_matrix": C.ALLOC.tolist(),
               "omega_max": C.OMEGA_MAX.tolist(), "rotor_rate_max": mpcc.DF_MAX}
    return {
        "x0": x_cmd[0],
        "rotor_thrust0": np.copy(states[0]["rotor_thrust"]),
        "u": np.array(held),
        "t_cmd": MPCC_HOLD * np.arange(len(held)),
        "hold": MPCC_HOLD,
        "x_cmd": x_cmd,
        "t_state": h * np.arange(len(x_cmd)),
        "rotor_rate_start": np.array(rate0),
        "rotor_rate_end": np.array(rate1),
        "t_dense": np.concatenate(t_dense),
        "p_dense": np.concatenate(p_dense),
        "v_dense": np.concatenate(v_dense),
        "solve_time": np.array(solve_time),
        "vehicle": vehicle,
        "vehicle_source": "common.py",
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
    """Replay the saved commands from the saved initial state, each held for `hold`.

    NMPC: same plant, so this checks that the file's timing and hold are right (should be ~0).
    MPCC: its real commands ramp within each step, so this shows how much holding the
    thrust constant for `hold` changes the flight.
    """
    from scipy.integrate import solve_ivp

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

    import common as C
    p, q, v, w = np.split(np.array(result["x0"], dtype=float), [3, 7, 10])
    z = np.concatenate([p, v, q, w])                         # common.py order [p, v, q, w]
    for u in result["u"]:
        T, tau = C.thrust_torque(u)
        z = solve_ivp(lambda t, s: C.rigid_body_rhs(s, T, tau), (0.0, result["hold"]), z,
                      rtol=1e-9, atol=1e-9).y[:, -1]
        z[6:10] /= np.linalg.norm(z[6:10])
    return float(np.linalg.norm(z[0:3] - result["x_cmd"][-1, 0:3]))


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
        conventions["commands"] += ("; the MPCC really commands rotor-thrust rates every 0.1 s, "
                                    "ramped linearly from rotor_rate_start to rotor_rate_end over "
                                    "each step; u is the exact average thrust over each hold slice")
        conventions["allocation"] = "common.py ALLOC (old vehicle)"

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
        ax.plot(*P_START[[i, j]], "go")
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

    result = run_nmpc(dense) if CONTROLLER == "nmpc" else run_mpcc(dense, plan)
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