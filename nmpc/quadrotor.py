"""Quadrotor rigid-body model shared by the NMPC and the toy simulator.

Conventions are the SAME as the dynamics-based (CPC) planner on branch
`cpc-dyn-planner` (utils/common.py, dynamic_helper.py), so that state vectors
and rotor thrusts can be passed between planner and controller unchanged:

State  x (13): [p (3), q (4, w-x-y-z, body->world), v (3), omega (3, body frame)]
Input  u (4) : individual rotor thrusts [T1, T2, T3, T4] in Newtons

World frame is z-up, gravity = [0, 0, -g].
Rotor layout ("X" configuration, seen from above, x forward, y left):

        T2 (-x,+y)   T1 (+x,+y)
               \\     /
                 [ ]
               /     \\
        T3 (-x,-y)   T4 (+x,-y)

which gives exactly the planner's torque map
    tau_x = l/sqrt2 * ( T1 + T2 - T3 - T4)
    tau_y = l/sqrt2 * (-T1 + T2 + T3 - T4)
    tau_z = c_tau   * ( T1 - T2 + T3 - T4)
Optional linear drag  -c_drag * v  (the planner uses this; default 0 here).

Default parameters follow the race quadrotor used in
A. Romero et al., "Model Predictive Contouring Control for Time-Optimal
Quadrotor Flight", T-RO 2022 (thrust-to-weight ratio ~3.3).
"""
from dataclasses import dataclass, field

# state index slices (planner convention)
P, Q, V, W = slice(0, 3), slice(3, 7), slice(7, 10), slice(10, 13)

import casadi as ca
import numpy as np

NX = 13
NU = 4


@dataclass
class QuadParams:
    mass: float = 0.85                                   # kg
    arm_length: float = 0.15                             # m, hub -> rotor
    inertia: tuple = (1.0e-3, 1.0e-3, 1.7e-3)            # kg m^2 (diag)
    c_tau: float = 0.05                                  # yaw torque / thrust [m]
    thrust_min: float = 0.0                              # N, per rotor
    thrust_max: float = 7.0                              # N, per rotor
    omega_max: tuple = (10.0, 10.0, 4.0)                 # rad/s body-rate limits
    c_drag: float = 0.0                                  # 1/s, linear drag (planner: cD)
    g: float = 9.81
    spins: tuple = field(default=(1.0, -1.0, 1.0, -1.0))

    @property
    def rotor_xy(self):
        a = self.arm_length / np.sqrt(2.0)
        # T1, T2, T3, T4  (see diagram above)
        return np.array([[a, a], [-a, a], [-a, -a], [a, -a]])

    @property
    def hover_thrust(self):
        """Per-rotor thrust that exactly cancels gravity."""
        return self.mass * self.g / 4.0

    def allocation_matrix(self):
        """B such that [F_total, tau_x, tau_y, tau_z] = B @ [T1..T4]."""
        xy = self.rotor_xy
        B = np.zeros((4, 4))
        B[0, :] = 1.0
        B[1, :] = xy[:, 1]                       # tau_x =  y_i * T_i
        B[2, :] = -xy[:, 0]                      # tau_y = -x_i * T_i
        B[3, :] = self.c_tau * np.array(self.spins)
        return B


def _quat_rotate(q, v):
    """Rotate vector v by unit quaternion q = [w, x, y, z] (CasADi)."""
    w, x, y, z = q[0], q[1], q[2], q[3]
    R = ca.vertcat(
        ca.horzcat(1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)),
        ca.horzcat(2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)),
        ca.horzcat(2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)),
    )
    return ca.mtimes(R, v)


def dynamics_casadi(params: QuadParams) -> ca.Function:
    """Continuous-time dynamics  x_dot = f(x, u)  as a CasADi Function."""
    x = ca.SX.sym("x", NX)
    u = ca.SX.sym("u", NU)
    q = x[3:7]
    v = x[7:10]
    w = x[10:13]

    wrench = ca.mtimes(ca.DM(params.allocation_matrix()), u)
    F, tau = wrench[0], wrench[1:4]
    J = ca.DM(np.diag(params.inertia))
    J_inv = ca.DM(np.diag(1.0 / np.array(params.inertia)))

    p_dot = v
    v_dot = _quat_rotate(q, ca.vertcat(0, 0, F / params.mass)) - ca.vertcat(0, 0, params.g) \
        - params.c_drag * v
    # q_dot = 0.5 * q (x) [0, w]
    qw, qx, qy, qz = q[0], q[1], q[2], q[3]
    q_dot = 0.5 * ca.vertcat(
        -qx * w[0] - qy * w[1] - qz * w[2],
        qw * w[0] + qy * w[2] - qz * w[1],
        qw * w[1] - qx * w[2] + qz * w[0],
        qw * w[2] + qx * w[1] - qy * w[0],
    )
    w_dot = ca.mtimes(J_inv, tau - ca.cross(w, ca.mtimes(J, w)))

    return ca.Function("f", [x, u], [ca.vertcat(p_dot, q_dot, v_dot, w_dot)],
                       ["x", "u"], ["x_dot"])


def rk4_casadi(f: ca.Function, dt: float) -> ca.Function:
    """One RK4 step of length dt:  x_next = F(x, u)."""
    x = ca.SX.sym("x", NX)
    u = ca.SX.sym("u", NU)
    k1 = f(x, u)
    k2 = f(x + dt / 2 * k1, u)
    k3 = f(x + dt / 2 * k2, u)
    k4 = f(x + dt * k3, u)
    return ca.Function("F", [x, u], [x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)])


def hover_state(position=(0.0, 0.0, 0.0)) -> np.ndarray:
    x = np.zeros(NX)
    x[0:3] = position
    x[3] = 1.0
    return x
