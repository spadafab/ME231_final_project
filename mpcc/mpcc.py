"""Model Predictive Contouring Control (MPCC) for the 6-DOF quadrotor.

Formulation: Romero, Sun, Foehn, Scaramuzza, "Model Predictive Contouring
Control for Time-Optimal Quadrotor Flight", IEEE T-RO 2022 (Eqs. 12-17):

    x = [p, v, q, w, f, theta, v_theta],   u = [df, dv_theta]
    J = sum_k  q_l e_l^2 + q_c(theta) |e_c|^2 + w'Q_w w + df'R df + q_v (v_theta - v_target)^2 - mu v_theta

    e   = p - p_d(theta)                (position error)
    e_l = t(theta)' e                   (lag error)
    e_c = e - e_l t(theta)              (contour error)
    q_c(theta) = q_nom + q_wp sum_j exp(-|p_d(theta) - g_j|^2 / (2 sigma^2))

Implementation choices (group decisions):
    * prediction model: 6-DOF rigid body with 4 rotor thrusts as states and
      their rates as inputs (Romero Eq. 13, 16), no drag;
    * reference: lap 2 (periodic orbit) of dynamic_planner.py;
    * gates: dynamic contour weight + square approach-pyramid constraints;
      cost as an integrated state, -mu * sum(v_theta) <=> -mu * theta(T_h);
    * input to the plant: ZOH on the rotor thrust rates (see step()).
"""

import pickle
import sys
from ctypes import CDLL
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import casadi as ca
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
N_MPC = 21  # horizon nodes (20 intervals at 0.05 s)
T_HORIZON = 1.0  # horizon length [s]
DT_MPC = T_HORIZON / (N_MPC - 1)  # receding step [s]

Q_LAG = 120.0  # q_l
Q_C_NOM = 80.0  # q_nom
Q_C_WP = 400.0  # q_wp (peak increase at gates)
SIGMA_GATE = 3.0  # [m] width of the gate bump
Q_OMEGA = 1e-3  # Q_w = Q_OMEGA * I
R_DF = 1e-6  # R_df = R_DF * I
MU = 10.0  # progress weight mu
Q_PROGRESS_RATE = 10.0
PLANNER_SPEED_SCALE = 1.0
PLANNER_SPEED_FLOOR = 6.0  # [m/s] before scaling, so rest can initiate motion

DF_MAX = 1e6  # rotor thrust rate bound [N/s]
MAX_CONSECUTIVE_FAILURES = 5  # IPOPT: failed solves in a row bridged by the shifted previous solution
DVTHETA_MAX = 5e2  # progress acceleration bound [m/s^2]
VTHETA_MAX = 1e2  # progress speed bound [m/s]

S_GATE_MARGIN = 1.0  # [m] pyramid stays active until theta = s_gate + margin
DS_REF = 0.5  # reference resampling [m]

_HINT8_OPENSCVX_OPTIONS = {
    "rotor_rate_limit": 2500.0,
    "progress_acc_limit": 175.0,
    "gate_weight": 1200.0,
    "gate_sigma": 5.0,
    "gate_margin": 5.0,
    "proximal_weight": 0.05,
    "cost_scale": 0.001,
    "max_iterations": 10,
    "speed_scale": 1.25,
}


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

    ref["x0"] = x0
    return ref


###############################################################################
# MPCC problem
###############################################################################
def build_mpcc(ref, *, solver="ipopt", scenario=None, scvx_options=None):
    """Build the MPCC, applying any solver tuning for the named scenario."""
    if solver in {"ipopt", "acados"}:
        problem = _CasadiMPCC(ref) if solver == "ipopt" else _AcadosMPCC(ref)
        return problem, problem.handles
    if solver in {"openscvx", "icore"}:
        tuning = _HINT8_OPENSCVX_OPTIONS if solver == "openscvx" and scenario == "hint8" else {}
        return _build_openscvx(ref, use_icore=solver == "icore", **(tuning | (scvx_options or {})))
    raise ValueError(f"Unknown MPCC solver: {solver!r}")


def _build_openscvx(
    ref, *, use_icore=False, rotor_rate_limit=DF_MAX, progress_acc_limit=DVTHETA_MAX,
    gate_weight=Q_C_WP, gate_sigma=SIGMA_GATE, gate_margin=S_GATE_MARGIN,
    proximal_weight=1.0, max_iterations=10, cost_scale=1.0,
    speed_scale=PLANNER_SPEED_SCALE,
):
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
    rotor_rate.min, rotor_rate.max = np.full(4, -rotor_rate_limit), np.full(4, rotor_rate_limit)
    progress_acc = ox.Control("progress_acc", shape=(1,))  # dv_theta
    progress_acc.min, progress_acc.max = np.array([-progress_acc_limit]), np.array([progress_acc_limit])

    # reference p_d(theta), tangent t(theta), weight q_c(theta)
    th = progress[0]
    p_d = ox.Concat(*[ox.Cinterp(th, s_d, ref["p"][:, i]) for i in range(3)])
    tng = ox.Concat(*[ox.Cinterp(th, s_d, ref["tan"][:, i]) for i in range(3)])
    d2 = np.stack([np.sum((ref["p"] - gate) ** 2, axis=1) for gate in C.GATE_CENTERS])
    contour_weights = Q_C_NOM + gate_weight * np.sum(np.exp(-0.5 * d2 / gate_sigma**2), axis=0)
    q_c = ox.Cinterp(th, s_d, contour_weights)
    planned_speed = ox.Cinterp(th, s_d, np.linalg.norm(ref["v"], axis=1))
    target_speed = speed_scale * ox.Max(PLANNER_SPEED_FLOOR, planned_speed)

    e = position - p_d
    e_l = ox.Sum(e * tng)
    e_c2 = ox.Max(ox.Sum(e * e) - e_l**2, 0.0)  # |e_c|^2 = |e|^2 - e_l^2

    running_cost = (
        Q_LAG * e_l**2
        + q_c * e_c2
        + Q_OMEGA * ox.Sum(angular_velocity * angular_velocity)
        + R_DF * ox.Sum(rotor_rate * rotor_rate)
        + Q_PROGRESS_RATE * (progress_rate[0] - target_speed)**2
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
                    th <= sg + gate_margin,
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
        float_dtype="float64",
        solver={"backend": "icore"} if use_icore else {"backend": "cvxpy"},
        discretizer={
            "dis_type": "ZOH",
            "custom_integrator": True,
            "diffrax_kwargs": {"num_substeps": 2},
        },
        algorithm={
            "autotuner": ox.AdaptiveProximalWeight(),
            # OpenSCvx applies lam_cost to the *scaled* states (range-normalized):
            # The state ranges preserve the 1:mu cost ratio before uniform scaling.
            "lam_cost": {
                "mpcc_cost": cost_scale * float(mpcc_cost.max[0] - mpcc_cost.min[0]),
                "progress": cost_scale * MU * float(progress.max[0] - progress.min[0]),
            },
            "lam_prox": proximal_weight,  # SCP proximal (trust-region) weight
            "lam_vc": cost_scale * 1e6,  # virtual-control penalty (> scaled cost weights)
            "ep_tr": 1e-3,
            "k_max": max_iterations,
        },
    )
    problem.settings.dev.printing = False
    return problem, handles


###############################################################################
# CasADi multiple shooting
###############################################################################
_CASADI_STATES = ("position", "velocity", "attitude", "angular_velocity", "rotor_thrust",
          "progress", "progress_rate", "mpcc_cost")
_CASADI_CONTROLS = ("rotor_rate", "progress_acc")

def _casadi_interval_dynamics(ref):
    """Integrate dynamics and running cost with ZOH inputs and RK4."""
    x, u = ca.MX.sym("x", 20), ca.MX.sym("u", 5)
    position, velocity, attitude, omega = x[:3], x[3:6], x[6:10], x[10:13]
    thrust, theta = x[13:17], x[17]
    q = attitude / ca.sqrt(ca.sumsqr(attitude) + 1e-16)
    w, xyz = q[0], q[1:]
    axis = ca.DM([0, 0, 1])
    body_z = axis + 2 * ca.cross(xyz, w * axis + ca.cross(xyz, axis))
    acceleration = body_z * ca.sum1(thrust) / C.MASS + ca.DM(C.GRAVITY)
    q_dot = 0.5 * ca.vertcat(-ca.dot(xyz, omega), w * omega + ca.cross(xyz, omega))
    inertia = ca.DM(C.J_DIAG)
    omega_dot = (ca.DM(C.ALLOC[1:]) @ thrust - ca.cross(omega, inertia * omega)) / inertia

    grid = ref["s"]
    method = "bspline" if len(grid) >= 4 else "linear"

    def interpolate(name, values):
        spline = ca.interpolant(name, method, [grid], np.asarray(values).ravel())
        reference_theta = ca.fmin(ca.fmax(theta, grid[0]), grid[-1])
        return spline(reference_theta)

    reference = interpolate("path", ref["p"])
    tangent = interpolate("tangent", ref["tan"])
    distance = ref["p"][:, None, :] - np.asarray(C.GATE_CENTERS)[None, :, :]
    weights = Q_C_NOM + Q_C_WP * np.exp(
        -0.5 * np.sum(distance**2, axis=2) / SIGMA_GATE**2
    ).sum(axis=1)
    error = position - reference
    lag = ca.dot(error, tangent)
    contour = error - lag * tangent
    cost = (Q_LAG * lag**2 + interpolate("weight", weights) * ca.sumsqr(contour)
            + Q_OMEGA * ca.sumsqr(omega) + R_DF * ca.sumsqr(u[:4]))
    planned_speed = interpolate("planned_speed", np.linalg.norm(ref["v"], axis=1))
    target_speed = PLANNER_SPEED_SCALE * ca.fmax(PLANNER_SPEED_FLOOR, planned_speed)
    cost += Q_PROGRESS_RATE * (x[18] - target_speed)**2
    rhs = ca.Function("mpcc_rhs", [x, u], [ca.vertcat(
        velocity, acceleration, q_dot, omega_dot, u[:4], x[18], u[4], cost,
    )])

    state, samples = x, []
    k1 = rhs(state, u)
    k2 = rhs(state + DT_MPC / 2 * k1, u)
    k3 = rhs(state + DT_MPC / 2 * k2, u)
    k4 = rhs(state + DT_MPC * k3, u)
    state = state + DT_MPC / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    samples.append(state)

    return ca.Function("mpcc_interval", [x, u], [ca.horzcat(*samples)])


class _MultipleShootingMPCC:
    def __init__(self, ref):
        lower = (C.POS_MIN, -C.VEL_MAX, -np.ones(4), -C.OMEGA_MAX,
                 np.full(4, C.F_ROTOR_MIN), [-ref["L"]], [0], [0])
        upper = (C.POS_MAX, C.VEL_MAX, np.ones(4), C.OMEGA_MAX,
                 np.full(4, C.F_ROTOR_MAX), [2 * ref["L"]], [VTHETA_MAX], [1e3])
        self.handles = {
            name: SimpleNamespace(min=np.asarray(lo), max=np.asarray(hi))
            for name, lo, hi in zip(_CASADI_STATES, lower, upper)
        }
        self.handles.update({name: SimpleNamespace() for name in _CASADI_CONTROLS})
        self.handles["time"] = SimpleNamespace(_time_dilation_control=SimpleNamespace())

        self.state_lower = np.concatenate(lower)
        self.state_upper = np.concatenate(upper)
        self.control_limit = np.array([DF_MAX] * 4 + [DVTHETA_MAX])

    @staticmethod
    def _gate_residuals(ref, states):
        apexes, rotations = C.gate_cone_geometry()
        gates = ref["s_gate"]
        previous = np.r_[gates[-1] - ref["L"], gates[:-1]]
        position, velocity, theta = states[:3], states[3:6], states[17, :]
        residuals = []
        geometry = zip(apexes, rotations, C.GATE_NORMALS, C.GATE_CENTERS, gates, previous)
        for apex, rotation, normal, center, gate, prev in geometry:
            approach = ca.DM(normal).T @ (position - ca.DM(center))
            speed = ca.DM(normal).T @ velocity
            active = (theta >= prev) * (theta <= gate + S_GATE_MARGIN)
            active *= (approach >= 0) * (speed <= 0)
            local = ca.DM(rotation.T) @ (position - ca.DM(apex))
            faces = ca.vertcat(local[:2], -local[:2]) - ca.repmat(C.TAN_CONE * local[2, :], 4, 1)
            residual = ca.if_else(ca.repmat(active, 4, 1), faces, -1)
            residuals.append(ca.vec(residual))
        return ca.vertcat(*residuals)

    def _guess(self, ref, x, theta, vtheta, nodes_prev):
        h = self.handles
        set_initial_state(h, x, theta, vtheta)
        if nodes_prev is None:
            initial_guess(h, ref, x, theta)
        else:
            shift_guess(h, nodes_prev, ref)
        initial = np.concatenate([h[name].initial for name in _CASADI_STATES])
        state_guess = np.hstack([
            np.clip(h[name].guess, h[name].min, h[name].max) for name in _CASADI_STATES
        ])
        state_guess[0] = initial
        control_guess = np.hstack([h[name].guess for name in _CASADI_CONTROLS])
        return initial, state_guess, control_guess[:-1]

    def _nodes(self, states, controls):
        h = self.handles
        # Keep node-aligned controls for the public output and shifted guesses.
        controls = np.vstack([controls, controls[-1]])
        nodes = {}
        for names, values in ((_CASADI_STATES, states), (_CASADI_CONTROLS, controls)):
            start = 0
            for name in names:
                end = start + h[name].guess.shape[1]
                nodes[name] = values[:, start:end]
                start = end
        nodes["time"] = np.linspace(0.0, T_HORIZON, N_MPC)[:, None]
        nodes["_time_dilation"] = np.full((N_MPC, 1), T_HORIZON)
        return nodes


class _CasadiMPCC(_MultipleShootingMPCC):
    def __init__(self, ref):
        super().__init__(ref)
        states = ca.MX.sym("states", 20, N_MPC)
        controls = ca.MX.sym("controls", 5, N_MPC - 1)
        initial = ca.MX.sym("initial", 20)
        defects = [states[:, 0] - initial]
        propagate = _casadi_interval_dynamics(ref)
        interior = []
        for k in range(N_MPC - 1):
            samples = propagate(states[:, k], controls[:, k])
            defects.append(states[:, k + 1] - samples[:, -1])
            interior.append(samples[:, :-1])

        sampled = ca.horzcat(states, *interior)
        gate_residuals = self._gate_residuals(ref, sampled)
        nlp = {
            "x": ca.vertcat(ca.vec(states), ca.vec(controls)),
            "p": initial,
            "f": states[19, -1] - MU * states[17, -1],
            "g": ca.vertcat(*defects, *(ca.vec(sample) for sample in interior), gate_residuals),
        }
        state_lower, state_upper = self.state_lower, self.state_upper
        control_limit = self.control_limit
        self.lbx = np.r_[np.tile(state_lower, N_MPC), np.tile(-control_limit, N_MPC - 1)]
        self.ubx = np.r_[np.tile(state_upper, N_MPC), np.tile(control_limit, N_MPC - 1)]
        equality_bounds = np.zeros(states.numel())
        n_interior = sampled.size2() - N_MPC
        self.lbg = np.r_[equality_bounds, np.tile(state_lower, n_interior),
                         np.full(gate_residuals.numel(), -np.inf)]
        self.ubg = np.r_[equality_bounds, np.tile(state_upper, n_interior),
                         np.zeros(gate_residuals.numel())]
        opts =  {
            "expand": True,
            "print_time": False,
            "ipopt.print_level": 0,
            "ipopt.sb": "yes",
            "ipopt.tol": 1e-6,
            "ipopt.acceptable_tol": 1e-4,
            "ipopt.acceptable_iter": 3,
        }
        self.solver = ca.nlpsol("mpcc", "ipopt", nlp,opts)

    def solve(self, ref, x, theta, vtheta, nodes_prev):
        initial, state_guess, control_guess = self._guess(ref, x, theta, vtheta, nodes_prev)
        guess = np.r_[state_guess.ravel(), control_guess.ravel()]
        solution = self.solver(x0=guess, p=initial, lbx=self.lbx, ubx=self.ubx,
                               lbg=self.lbg, ubg=self.ubg)
        stats = self.solver.stats()
        if not stats["success"]:
            return self._fallback(nodes_prev, stats["return_status"])
        self.consecutive_failures = 0

        decision = np.asarray(solution["x"]).ravel()
        states = decision[:20 * N_MPC].reshape(N_MPC, 20)
        controls = decision[20 * N_MPC:25 * N_MPC - 5].reshape(N_MPC - 1, 5)
        return self._nodes(states, controls)

    def _fallback(self, nodes_prev, status):
        """A failed solve: reuse the previous solution shifted by one step (standard MPC
        fallback), so the next input is the one the last successful plan had for now.
        Raises on the first step (nothing to shift) or after MAX_CONSECUTIVE_FAILURES."""
        self.consecutive_failures = getattr(self, "consecutive_failures", 0) + 1
        self.total_failures = getattr(self, "total_failures", 0) + 1
        if nodes_prev is None or self.consecutive_failures > MAX_CONSECUTIVE_FAILURES:
            raise RuntimeError(f"MPCC IPOPT failed: {status} "
                               f"({self.consecutive_failures} failures in a row)")
        print(f"WARNING: MPCC IPOPT failed ({status}); using the shifted previous solution "
              f"({self.consecutive_failures} in a row, {self.total_failures} total)")
        shifted = {}
        for name, value in nodes_prev.items():
            if name in ("time", "_time_dilation"):
                shifted[name] = value.copy()
            else:                                   # drop node 0, repeat the last node
                shifted[name] = np.vstack([value[1:], value[-1:]])
        return shifted


class _AcadosMPCC(_MultipleShootingMPCC):
    def __init__(self, ref):
        try:
            from acados_template import AcadosOcp, AcadosOcpSolver
        except ModuleNotFoundError as exc:
            if exc.name != "acados_template":
                raise
            raise ImportError("Install the acados Python interface to use solver='acados'.") from exc

        super().__init__(ref)
        ocp = AcadosOcp()
        model = ocp.model
        model.name = "quadrotor_mpcc"
        model.x = ca.MX.sym("x", 20)
        model.u = ca.MX.sym("u", 5)
        model.disc_dyn_expr = _casadi_interval_dynamics(ref)(model.x, model.u)[:, -1]
        model.cost_expr_ext_cost = ca.MX(0)
        model.cost_expr_ext_cost_e = model.x[19] - MU * model.x[17]
        ocp.cost.cost_type = ocp.cost.cost_type_e = "EXTERNAL"

        constraints = ocp.constraints
        constraints.x0 = np.zeros(20)
        constraints.idxbx = constraints.idxbx_e = np.arange(20)
        constraints.lbx = constraints.lbx_e = self.state_lower
        constraints.ubx = constraints.ubx_e = self.state_upper
        constraints.idxbu = np.arange(5)
        constraints.lbu = -self.control_limit
        constraints.ubu = self.control_limit
        gates = self._gate_residuals(ref, model.x)
        model.con_h_expr_0 = model.con_h_expr = model.con_h_expr_e = gates
        constraints.lh_0 = constraints.lh = constraints.lh_e = np.full(gates.numel(), -1e9)
        constraints.uh_0 = constraints.uh = constraints.uh_e = np.zeros(gates.numel())

        options = ocp.solver_options
        options.N_horizon = N_MPC - 1
        options.tf = T_HORIZON
        options.integrator_type = "DISCRETE"
        options.qp_solver = "PARTIAL_CONDENSING_HPIPM"
        options.nlp_solver_type = "SQP"
        options.hessian_approx = "EXACT"
        options.regularize_method = "PROJECT"
        options.globalization = "FIXED_STEP"
        options.nlp_solver_tol_stat = 1e-4
        options.nlp_solver_tol_eq = 1e-6
        options.nlp_solver_tol_ineq = 1e-6
        options.nlp_solver_tol_comp = 1e-6
        options.print_level = 0
        options.nlp_solver_max_iter = 1000

        # Keep each reference's generated C code and shared library isolated.
        self._build_directory = TemporaryDirectory(prefix="acados_mpcc_")
        build_path = Path(self._build_directory.name)
        ocp.code_gen_options.code_export_directory = str(build_path / "code")
        ocp.code_gen_options.json_file = str(build_path / "ocp.json")
        if sys.platform == "darwin":
            library_dir = Path(ocp.code_gen_options.acados_lib_path)
            try:
                CDLL(str(library_dir / "libacados.dylib"))
            except OSError as exc:
                dependencies = [library_dir / f"lib{name}.dylib" for name in ("blasfeo", "hpipm")]
                if "Library not loaded: @rpath/" not in str(exc) or not all(
                    path.is_file() for path in dependencies
                ):
                    raise
                # Some acados builds use @rpath without including their own lib directory.
                for path in dependencies:
                    CDLL(str(path))
        self.solver = AcadosOcpSolver(ocp)
        self._ipopt = None

    def solve(self, ref, x, theta, vtheta, nodes_prev):
        initial, state_guess, control_guess = self._guess(ref, x, theta, vtheta, nodes_prev)
        if nodes_prev is None:
            # Seed SQP with a dynamically consistent trajectory at the current state.
            self._ipopt = self._ipopt or _CasadiMPCC(ref)
            seed = self._ipopt.solve(ref, x, theta, vtheta, None)
            state_guess = np.hstack([seed[name] for name in _CASADI_STATES])
            state_guess[0] = initial
            control_guess = np.hstack([seed[name][:-1] for name in _CASADI_CONTROLS])

        solver = self.solver
        solver.constraints_set(0, "lbx", initial)
        solver.constraints_set(0, "ubx", initial)
        for stage, state in enumerate(state_guess):
            solver.set(stage, "x", state)
        for stage, control in enumerate(control_guess):
            solver.set(stage, "u", control)
        status = solver.solve()
        if status == 4:  # ACADOS_QP_FAILURE
            print(f"MPCC acados QP failed at progress {theta:.2f}. Recovering with IPOPT.")
            self._ipopt = self._ipopt or _CasadiMPCC(ref)
            nodes = self._ipopt.solve(ref, x, theta, vtheta, nodes_prev)
            solver.reset()
            return nodes
        if status != 0:
            raise RuntimeError(f"MPCC acados failed (status {status})")

        states = np.vstack([solver.get(stage, "x") for stage in range(N_MPC)])
        controls = np.vstack([solver.get(stage, "u") for stage in range(N_MPC - 1)])
        return self._nodes(states, controls)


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
    # A solver iterate can land slightly outside the progress bounds.
    for name, value in (("progress", theta), ("progress_rate", vtheta)):
        h[name].initial = np.clip([value], h[name].min, h[name].max)
    h["mpcc_cost"].initial = np.array([0.0])


###############################################################################
# Single MPCC solve (full horizon)
###############################################################################
def solve(problem, h, ref, x, theta, vtheta, nodes_prev=None):
    """Solve the MPCC over the full horizon from state x.

    nodes_prev: previous solution (warm start by shift); None on the first call.
    Returns the solution nodes over the N_MPC horizon nodes.
    """
    if isinstance(problem, _MultipleShootingMPCC):
        return problem.solve(ref, x, theta, vtheta, nodes_prev)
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

    The rate r0 is constant over [0, DT_MPC]. Return it at both segment
    endpoints to preserve the (r0, r1, theta_next, vtheta_next, nodes) API.
    """
    nodes = solve(problem, h, ref, x, theta, vtheta, nodes_prev)
    r0 = np.asarray(nodes["rotor_rate"][0])
    r1 = r0.copy()
    theta_next = float(nodes["progress"][1, 0])
    vtheta_next = float(nodes["progress_rate"][1, 0])
    return r0, r1, theta_next, vtheta_next, nodes


