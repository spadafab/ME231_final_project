"""Model Predictive Contouring Control (MPCC) for the 6-DOF quadrotor.

Formulation: Romero, Sun, Foehn, Scaramuzza, "Model Predictive Contouring
Control for Time-Optimal Quadrotor Flight", IEEE T-RO 2022 (Eqs. 12-17):

    x = [p, v, q, w, f, theta, v_theta],   u = [df, dv_theta]
    J = sum_k  q_l e_l^2 + q_c(theta) |e_c|^2 + w'Q_w w + df'R df - mu v_theta

    e   = p - p_d(theta)                (position error)
    e_l = t(theta)' e                   (lag error)
    e_c = e - e_l t(theta)              (contour error)
    q_c(theta) = q_nom + q_wp sum_j exp(-|p_d(theta) - g_j|^2 / (2 sigma^2))

Implementation choices (group decisions):
    * prediction model: 6-DOF rigid body with 4 rotor thrusts as states and
      their rates as inputs (Romero Eq. 13, 16), no drag;
    * reference: lap 2 (periodic orbit) of dynamic_planner.py;
    * gates: dynamic contour weight + square approach-pyramid constraints;
    * solver: OpenSCvx (sequential convex programming), continuous time,
      cost as an integrated state, -mu * sum(v_theta) <=> -mu * theta(T_h);
    * input to the plant: FOH on the rotor thrust rates (see step()).
"""

import pickle
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

import openscvx as ox
from openscvx import Problem

import common as C
import constants as K

# Vehicle from constants.py / params.json instead of common.py.
# common.py's functions read these at call time, so overriding them here is enough.
C.G = K.g
C.GRAVITY = np.array([0.0, 0.0, -K.g])
C.MASS = K.m
C.J_DIAG = np.array(K.J_diagonals, dtype=float)
C.N_ROTORS = 4
C.F_ROTOR_MIN = K.Tmin
C.F_ROTOR_MAX = K.Tmax
C.T_MAX = K.Tcoll_max
C.TAU_MAX = np.array(K.tau_max, dtype=float)
C.ARM_LENGTH = K.l
C.C_TAU = K.ct
C.ALLOC = np.vstack([np.ones(4), np.array(K.params["torque_allocation"])])
C.ALLOC_INV = np.linalg.inv(C.ALLOC)
C.VEL_MAX = np.array(K.params["vel_max"], dtype=float)
C.OMEGA_MAX = np.array(K.params["omega_max"], dtype=float)
C.POS_MIN = np.array(K.params["pos_min"], dtype=float)
C.POS_MAX = np.array(K.params["pos_max"], dtype=float)
C.P_START = np.array(K.params["p_start"], dtype=float)

###############################################################################
# MPCC parameters
###############################################################################
N_MPC = 16  # horizon nodes
T_HORIZON = 1.5  # horizon length [s]
DT_MPC = T_HORIZON / (N_MPC - 1)  # receding step [s]

Q_LAG = 1.0  # q_l
Q_C_NOM = 0.05  # q_nom
Q_C_WP = 5.0  # q_wp (peak increase at gates)
SIGMA_GATE = 3.0  # [m] width of the gate bump
Q_OMEGA = 1e-3  # Q_w = Q_OMEGA * I
R_DF = 1e-6  # R_df = R_DF * I
MU = 0.01  # progress weight mu

DF_MAX = 100.0  # rotor thrust rate bound [N/s]
DVTHETA_MAX = 50.0  # progress acceleration bound [m/s^2]
VTHETA_MAX = 60.0  # progress speed bound [m/s]

S_GATE_MARGIN = 10.0  # [m] pyramid stays active until theta = s_gate + margin
DS_REF = 0.5  # reference resampling [m]


###############################################################################
# Reference path from the planner (lap 2 = periodic orbit)
###############################################################################
REFERENCE_PATH = Path(__file__).resolve().parent.parent / "planner_orbit.pkl"


def load_reference(path=REFERENCE_PATH):
    """Read the planner orbit (pickle), densify lap 2, and build the MPCC reference."""
    with open(path, "rb") as f:
        plan = pickle.load(f)
    nodes, k1 = plan["nodes"], plan["k_lap1"]
    t0 = nodes["time"][k1, 0]
    # Dense lap-2 path by multiple shooting: each interval is propagated from its
    # node with the FOH planner inputs (a single 48 s open-loop propagation of
    # the unstable dynamics drifts by ~1 m, so it is not used).
    t_list, p_list, v_list = [], [], []
    for k in range(k1, len(nodes["time"]) - 1):
        ta, tb = nodes["time"][k, 0], nodes["time"][k + 1, 0]
        x_k = np.concatenate(
            [nodes[n][k] for n in ["position", "velocity", "attitude", "angular_velocity"]]
        )
        Ta, Tb = nodes["thrust_force"][k, 2], nodes["thrust_force"][k + 1, 2]
        ua, ub = nodes["torque"][k], nodes["torque"][k + 1]

        def rhs(tt, z, ta=ta, tb=tb, Ta=Ta, Tb=Tb, ua=ua, ub=ub):
            w = (tt - ta) / (tb - ta)
            return C.rigid_body_rhs(z, Ta + w * (Tb - Ta), ua + w * (ub - ua))

        tt = np.linspace(ta, tb, 41)[: -1 if k < len(nodes["time"]) - 2 else None]
        sol = solve_ivp(rhs, (ta, tb), x_k, t_eval=tt, rtol=1e-10, atol=1e-10)
        t_list.append(sol.t - t0)
        p_list.append(sol.y[0:3].T)
        v_list.append(sol.y[3:6].T)
    t, p, v = np.concatenate(t_list), np.concatenate(p_list), np.concatenate(v_list)
    ref_defect = np.linalg.norm(p[-1] - nodes["position"][-1])

    # initial state of lap 2 (orbit state)
    T_tau = np.concatenate([nodes["thrust_force"][k1, 2:3], nodes["torque"][k1]])
    x0 = {
        "position": nodes["position"][k1],
        "velocity": nodes["velocity"][k1],
        "attitude": nodes["attitude"][k1] / np.linalg.norm(nodes["attitude"][k1]),
        "angular_velocity": nodes["angular_velocity"][k1],
        "rotor_thrust": np.clip(C.ALLOC_INV @ T_tau, C.F_ROTOR_MIN, C.F_ROTOR_MAX),
    }
    ref = build_reference(t, p, v, x0)
    ref["defect_end"] = ref_defect
    return ref


def build_reference(t, p, v, x0):
    """MPCC reference from a dense closed path (one lap) given by any planner.

    t: (n,) times [s] starting at 0; p, v: (n, 3) positions and velocities;
    x0: initial state dict (position, velocity, attitude, angular_velocity, rotor_thrust).
    """
    t = np.asarray(t, float) - t[0]
    T_lap = t[-1]

    # arc length s(t) = int |v| dt
    speed = np.linalg.norm(v, axis=1)
    s = np.concatenate([[0.0], np.cumsum(0.5 * (speed[1:] + speed[:-1]) * np.diff(t))])
    L = s[-1]

    # uniform resampling in s
    s_u = np.arange(0.0, L, DS_REF)
    p_u = np.column_stack([np.interp(s_u, s, p[:, i]) for i in range(3)])
    v_u = np.column_stack([np.interp(s_u, s, v[:, i]) for i in range(3)])
    t_u = np.interp(s_u, s, t)

    # tile 3 laps ([-L, 2L)): periodic thanks to the orbit condition
    laps = [-1, 0, 1]
    ref = {
        "s": np.concatenate([s_u + k * L for k in laps]),
        "p": np.tile(p_u, (len(laps), 1)),
        "v": np.tile(v_u, (len(laps), 1)),
        "t": np.concatenate([t_u + k * T_lap for k in laps]),
        "L": L,
        "T_lap": T_lap,
    }
    spl = CubicSpline(ref["s"], ref["p"], axis=0)
    tan = spl(ref["s"], 1)
    ref["tan"] = tan / np.linalg.norm(tan, axis=1, keepdims=True)

    # arc length at which the reference passes each gate
    ref["s_gate"] = np.array(
        [s_u[np.argmin(np.linalg.norm(p_u - g, axis=1))] for g in C.GATE_CENTERS]
    )

    # dynamic contour weight q_c(theta), evaluated on the reference
    d2 = np.stack([np.sum((ref["p"] - g) ** 2, axis=1) for g in C.GATE_CENTERS])
    ref["q_c"] = Q_C_NOM + Q_C_WP * np.sum(np.exp(-0.5 * d2 / SIGMA_GATE**2), axis=0)

    ref["x0"] = x0
    return ref


###############################################################################
# MPCC problem
###############################################################################
def build_mpcc(ref):
    s_d = ref["s"]

    position = ox.State("position", shape=(3,))
    position.min, position.max = C.POS_MIN, C.POS_MAX
    velocity = ox.State("velocity", shape=(3,))
    velocity.min, velocity.max = -C.VEL_MAX, C.VEL_MAX
    attitude = ox.State("attitude", shape=(4,))
    attitude.min, attitude.max = -np.ones(4), np.ones(4)
    angular_velocity = ox.State("angular_velocity", shape=(3,))
    angular_velocity.min, angular_velocity.max = -C.OMEGA_MAX, C.OMEGA_MAX
    rotor_thrust = ox.State("rotor_thrust", shape=(4,))
    rotor_thrust.min = np.full(4, C.F_ROTOR_MIN)
    rotor_thrust.max = np.full(4, C.F_ROTOR_MAX)
    progress = ox.State("progress", shape=(1,))  # theta
    progress.min, progress.max = np.array([-ref["L"]]), np.array([2.0 * ref["L"]])
    progress_rate = ox.State("progress_rate", shape=(1,))  # v_theta
    progress_rate.min, progress_rate.max = np.array([0.0]), np.array([VTHETA_MAX])
    mpcc_cost = ox.State("mpcc_cost", shape=(1,))  # integrated running cost
    mpcc_cost.min, mpcc_cost.max = np.array([0.0]), np.array([1e3])

    for s in [position, velocity, attitude, angular_velocity, rotor_thrust, progress_rate]:
        s.final = [ox.Free(0.0)] * s.shape[0]
    progress.final = [ox.Maximize(0.0)]  # -mu * int v_theta dt
    mpcc_cost.final = [ox.Minimize(0.0)]

    rotor_rate = ox.Control("rotor_rate", shape=(4,))  # df
    rotor_rate.min, rotor_rate.max = np.full(4, -DF_MAX), np.full(4, DF_MAX)
    progress_acc = ox.Control("progress_acc", shape=(1,))  # dv_theta
    progress_acc.min, progress_acc.max = np.array([-DVTHETA_MAX]), np.array([DVTHETA_MAX])

    # reference p_d(theta), tangent t(theta), weight q_c(theta)
    th = progress[0]
    p_d = ox.Concat(*[ox.Cinterp(th, s_d, ref["p"][:, i]) for i in range(3)])
    tng = ox.Concat(*[ox.Cinterp(th, s_d, ref["tan"][:, i]) for i in range(3)])
    q_c = ox.Cinterp(th, s_d, ref["q_c"])

    e = position - p_d
    e_l = ox.Sum(e * tng)
    e_c2 = ox.Max(ox.Sum(e * e) - e_l**2, 0.0)  # |e_c|^2 = |e|^2 - e_l^2

    running_cost = (
        Q_LAG * e_l**2
        + q_c * e_c2
        + Q_OMEGA * ox.Sum(angular_velocity * angular_velocity)
        + R_DF * ox.Sum(rotor_rate * rotor_rate)
    )

    # Romero Eq. 13: collective thrust and torques from rotor thrusts
    thrust_body = np.array([[0.0] * 4, [0.0] * 4, [1.0] * 4]) @ rotor_thrust
    torque = C.ALLOC[1:, :] @ rotor_thrust
    dynamics = C.rigid_body_dynamics(
        position, velocity, attitude, angular_velocity, thrust_body, torque
    )
    dynamics.update(
        {
            "rotor_thrust": rotor_rate,
            "progress": progress_rate,
            "progress_rate": progress_acc,
            "mpcc_cost": running_cost,
        }
    )

    states = [
        position,
        velocity,
        attitude,
        angular_velocity,
        rotor_thrust,
        progress,
        progress_rate,
        mpcc_cost,
    ]
    controls = [rotor_rate, progress_acc]
    constraints = C.box_constraints(states[:-1])

    # Gate approach pyramids: active while theta is between the previous gate and
    # the current one (plus a margin, since theta may lead the drone), the drone
    # is still on the approach side of the gate plane and moving towards it.
    apexes, rotations = C.gate_cone_geometry()
    s_g = ref["s_gate"]
    s_prev = np.concatenate([[s_g[-1] - ref["L"]], s_g[:-1]])
    normals = np.array(C.GATE_NORMALS, dtype=float)
    centers = np.array(C.GATE_CENTERS)
    cones = ox.Vmap(
        lambda apex, R, n_hat, cen, sg, sp: ox.Cond(
            ox.All(
                [
                    th >= sp,
                    th <= sg + S_GATE_MARGIN,
                    ox.Sum((position - cen) * n_hat) >= 0.0,
                    ox.Sum(velocity * n_hat) <= 0.0,
                ]
            ),
            C.gate_cone_expr(apex, R, position),
            -1.0,
        ),
        batch=[apexes, rotations, normals, centers, s_g, s_prev],
    )
    constraints.append(ox.ctcs(cones <= 0.0))

    # fixed horizon on a uniform grid (as in Romero's discrete-time MPC)
    t = ox.Time(initial=0.0, final=T_HORIZON, min=0.0, max=T_HORIZON, uniform_time_grid=True)

    handles = {s.name: s for s in states}
    handles.update({c.name: c for c in controls})
    handles["time"] = t
    x0 = ref["x0"]
    set_initial_state(handles, x0, 0.0, float(np.linalg.norm(x0["velocity"])))
    initial_guess(handles, ref, x0, 0.0)

    problem = Problem(
        dynamics=dynamics,
        states=states,
        controls=controls,
        time=t,
        constraints=constraints,
        N=N_MPC,
        algorithm={
            "autotuner": ox.ConstantProximalWeight(),
            # OpenSCvx applies lam_cost to the *scaled* states (range-normalized):
            # multiply by the state range to obtain the physical weights 1 and mu.
            "lam_cost": {
                "mpcc_cost": 1.0 * float(mpcc_cost.max[0] - mpcc_cost.min[0]),
                "progress": 1.0 * MU * float(progress.max[0] - progress.min[0]),
            },
            "lam_prox": 1e0,  # SCP proximal (trust-region) weight
            "lam_vc": 1e4,  # virtual-control penalty (> scaled cost weights)
            "k_max": 10,  # max SCP iterations per MPC step
            "ep_tr": 1e-3,
        },
    )
    problem.settings.dev.printing = False
    return problem, handles


###############################################################################
# Warm start and initial state
###############################################################################
def ref_along(ref, s_query):
    """Planner position/velocity at arc length s (periodic)."""
    p = np.column_stack([np.interp(s_query, ref["s"], ref["p"][:, i]) for i in range(3)])
    v = np.column_stack([np.interp(s_query, ref["s"], ref["v"][:, i]) for i in range(3)])
    return p, v


def initial_guess(h, ref, x0, theta0):
    t_g = np.linspace(0.0, T_HORIZON, N_MPC)
    t_start = np.interp(theta0, ref["s"], ref["t"])
    s_g = np.interp(t_start + t_g, ref["t"], ref["s"])
    p_g, v_g = ref_along(ref, s_g)
    h["position"].guess = p_g
    h["velocity"].guess = v_g
    h["attitude"].guess = np.tile(x0["attitude"], (N_MPC, 1))
    h["angular_velocity"].guess = np.tile(x0["angular_velocity"], (N_MPC, 1))
    h["rotor_thrust"].guess = np.tile(x0["rotor_thrust"], (N_MPC, 1))
    h["progress"].guess = s_g.reshape(-1, 1)
    h["progress_rate"].guess = np.linalg.norm(v_g, axis=1).reshape(-1, 1)
    h["mpcc_cost"].guess = np.zeros((N_MPC, 1))
    h["rotor_rate"].guess = np.zeros((N_MPC, 4))
    h["progress_acc"].guess = np.zeros((N_MPC, 1))
    h["time"].guess = t_g.reshape(-1, 1)


def shift_guess(h, nodes, ref):
    """Shift the previous solution by one node, extend the tail along the reference."""
    for name in ["position", "velocity", "attitude", "angular_velocity", "rotor_thrust"]:
        h[name].guess = np.vstack([nodes[name][1:], nodes[name][-1:]])
    th_last, vth_last = nodes["progress"][-1, 0], nodes["progress_rate"][-1, 0]
    h["progress"].guess = np.vstack([nodes["progress"][1:], [[th_last + vth_last * DT_MPC]]])
    h["progress_rate"].guess = np.vstack([nodes["progress_rate"][1:], [[vth_last]]])
    p_ext, v_ext = ref_along(ref, np.array([th_last + vth_last * DT_MPC]))
    h["position"].guess[-1] = p_ext[0]
    h["velocity"].guess[-1] = v_ext[0]
    c = nodes["mpcc_cost"]
    h["mpcc_cost"].guess = np.maximum(np.vstack([c[1:], c[-1:]]) - c[1], 0.0)
    for name in ["rotor_rate", "progress_acc"]:
        h[name].guess = np.vstack([nodes[name][1:], nodes[name][-1:]])
    tt = nodes["time"]
    dtau = 1.0 / (N_MPC - 1)
    t_ext = tt[-1, 0] + nodes["_time_dilation"][-1, 0] * dtau
    shifted = np.vstack([tt[1:], [[t_ext]]])
    h["time"].guess = shifted - shifted[0]
    h["time"]._time_dilation_control.guess = np.vstack(
        [nodes["_time_dilation"][1:], nodes["_time_dilation"][-1:]]
    )


def set_initial_state(h, x, theta, vtheta):
    for name in ["position", "velocity", "attitude", "angular_velocity", "rotor_thrust"]:
        # measured state, clipped into the state box so the OCP stays well posed
        h[name].initial = np.clip(x[name], h[name].min, h[name].max)
    h["progress"].initial = np.array([theta])
    h["progress_rate"].initial = np.array([vtheta])
    h["mpcc_cost"].initial = np.array([0.0])


###############################################################################
# Single MPCC solve (full horizon)
###############################################################################
def solve(problem, h, ref, x, theta, vtheta, nodes_prev=None):
    """Solve the MPCC over the full horizon from state x.

    nodes_prev: previous solution (warm start by shift); None on the first call.
    Returns the solution nodes over the N_MPC horizon nodes.
    """
    set_initial_state(h, x, theta, vtheta)
    if nodes_prev is None:
        initial_guess(h, ref, x, theta)
        problem.initialize()
    else:
        shift_guess(h, nodes_prev, ref)
    problem.reset()
    problem.solve()
    return problem.post_process().nodes


def step(problem, h, ref, x, theta, vtheta, nodes_prev=None):
    """One MPC iteration: solve the full horizon, return the first input segment.

    The input over [0, DT_MPC] is FOH on the rotor thrust rates, from r0 to r1,
    starting at the current thrusts x["rotor_thrust"].
    Returns (r0, r1, theta_next, vtheta_next, nodes).
    """
    nodes = solve(problem, h, ref, x, theta, vtheta, nodes_prev)
    r0 = np.asarray(nodes["rotor_rate"][0])
    r1 = np.asarray(nodes["rotor_rate"][1])
    theta_next = float(nodes["progress"][1, 0])
    vtheta_next = float(nodes["progress_rate"][1, 0])
    return r0, r1, theta_next, vtheta_next, nodes


