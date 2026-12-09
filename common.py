"""Common definitions shared by planners and controllers (ME 231A, Group 7).

Contents (as agreed in the meeting notes):
    * Global variables  : vehicle parameters, actuator limits, state bounds
    * Constraints       : box constraints, gate constraints (planner), gate cones (MPCC)
    * Race track        : number of gates, gate centers, gate geometry

The vehicle and the track are those of OpenSCvx ``examples/drone/drone_racing.py``
(0.5.3 development branch). Gravity is set to 9.81 m/s^2 (the example uses 9.18).
"""

import numpy as np

import openscvx as ox
from openscvx.utils import gen_vertices, rot

###############################################################################
# Global variables
###############################################################################
G = 9.81  # gravity [m/s^2]
GRAVITY = np.array([0.0, 0.0, -G])
MASS = 1.0  # [kg]
J_DIAG = np.array([1.0, 1.0, 1.0])  # inertia diagonal [kg m^2]

T_MAX = 4.179446268 * 9.81  # max collective thrust [N]
TAU_MAX = np.array([18.665, 18.665, 0.55562])  # max body torque [N m]

# Rotor-level model (Romero et al., Eq. 13). Arm length and drag-torque
# coefficient are chosen so that the 4-rotor model reaches the same
# torque limits as the collective-thrust model of drone_racing.py.
N_ROTORS = 4
F_ROTOR_MAX = T_MAX / N_ROTORS  # [N]
F_ROTOR_MIN = 0.0
ARM_LENGTH = TAU_MAX[0] / (np.sqrt(2.0) * F_ROTOR_MAX)  # l   [m]

print(ARM_LENGTH)
C_TAU = TAU_MAX[2] / (2.0 * F_ROTOR_MAX)  # c_tau [m]

# Allocation matrix: [T, tau_x, tau_y, tau_z]^T = ALLOC @ f
_lr = ARM_LENGTH / np.sqrt(2.0)
ALLOC = np.array(
    [
        [1.0, 1.0, 1.0, 1.0],
        [_lr, _lr, -_lr, -_lr],
        [-_lr, _lr, _lr, -_lr],
        [C_TAU, -C_TAU, C_TAU, -C_TAU],
    ]
)
ALLOC_INV = np.linalg.inv(ALLOC)

# State bounds
POS_MIN = np.array([-200.0, -100.0, 15.0])
POS_MAX = np.array([200.0, 100.0, 200.0])
VEL_MAX = np.array([100.0, 100.0, 100.0])
OMEGA_MAX = np.array([10.0, 10.0, 10.0])

# Start point of the race
P_START = np.array([10.0, 0.0, 20.0])

###############################################################################
# Race track
###############################################################################
N_GATES = 10
_RAW_GATE_CENTERS = [
    np.array([59.436, 0.000, 20.0000]),
    np.array([92.964, -23.750, 25.5240]),
    np.array([92.964, -29.274, 20.0000]),
    np.array([92.964, -23.750, 20.0000]),
    np.array([130.150, -23.750, 20.0000]),
    np.array([152.400, -73.152, 20.0000]),
    np.array([92.964, -75.080, 20.0000]),
    np.array([92.964, -68.556, 20.0000]),
    np.array([59.436, -81.358, 20.0000]),
    np.array([22.250, -42.672, 20.0000]),
]
# Same offset as drone_racing.py (gate center = corner + half size)
GATE_CENTERS = [c + np.array([2.5, 0.0, 2.5]) for c in _RAW_GATE_CENTERS]
GATE_RADII = np.array([2.5, 1e-4, 2.5])
A_GATE = rot @ np.diag(1.0 / GATE_RADII) @ rot.T
GATE_VERTICES = [gen_vertices(c, GATE_RADII) for c in GATE_CENTERS]
GATE_HALF_WIDTH = 2.5
GATE_MARGIN = 0.5  # [m] safety margin from the gate edges (planner and MPCC)

# Gate normals (pointing against the crossing direction), as in
# examples/mpc/double_integrator_drone_racing.py
GATE_NORMALS = [
    np.array([-1.0, 0, 0]),
    np.array([-1.0, 0, 0]),
    np.array([+1.0, 0, 0]),
    np.array([-1.0, 0, 0]),
    np.array([-1.0, 0, 0]),
    np.array([+1.0, 0, 0]),
    np.array([+1.0, 0, 0]),
    np.array([-1.0, 0, 0]),
    np.array([+1.0, 0, 0]),
    np.array([+1.0, 0, 0]),
]

# Gate approach pyramids (MPCC safety constraint)
CONE_HALF_ANGLE = np.deg2rad(60.0)
TAN_CONE = np.tan(CONE_HALF_ANGLE)
_A_CONE = np.diag([1.0, 1.0, 0.0])
_C_CONE = np.array([0.0, 0.0, 1.0])


def gate_cone_geometry():
    """Return (apexes, rotations) of the approach cone of every gate."""
    apex_offset = (GATE_HALF_WIDTH - GATE_MARGIN) / TAN_CONE
    apexes, rotations = [], []
    for c, n in zip(GATE_CENTERS, GATE_NORMALS):
        n_hat = n / np.linalg.norm(n)
        up = np.array([0.0, 0.0, 1.0])
        y = np.cross(n_hat, up)
        y /= np.linalg.norm(y)
        x = np.cross(y, n_hat)
        rotations.append(np.column_stack([x, y, n_hat]))
        apexes.append(c - apex_offset * n_hat)
    return np.array(apexes), np.array(rotations)


###############################################################################
# Constraints
###############################################################################
def box_constraints(states):
    """Continuous-time (CTCS) box constraints on every state with bounds."""
    cons = []
    for s in states:
        cons.extend([ox.ctcs(s <= s.max), ox.ctcs(s.min <= s)])
    return cons


def gate_constraint(position, center, nodes):
    """Planner: the position at every node in ``nodes`` lies inside the (square) gate,
    at least GATE_MARGIN from its edges (same margin as the MPCC pyramids)."""
    return (
        (
            ox.linalg.Norm(A_GATE @ position - A_GATE @ center, ord="inf")
            <= 1.0 - GATE_MARGIN / GATE_HALF_WIDTH
        )
        .convex()
        .at(list(nodes))
    )


def gate_cone_expr(apex, R_gate, position):
    """MPCC: g(p) <= 0  <=>  p inside the square approach pyramid of the gate.

    The infinity norm matches the square gate of the planner (a circular cone
    would exclude the gate corners, which the time-optimal reference uses).
    """
    p_local = R_gate.T @ (position - apex)
    return ox.linalg.Norm(_A_CONE @ p_local, ord="inf") - TAN_CONE * (_C_CONE.T @ p_local)


###############################################################################
# Dynamics
###############################################################################
def rigid_body_dynamics(position, velocity, attitude, angular_velocity, thrust_body, torque):
    """Symbolic 6-DOF dynamics (same as drone_racing.py) for OpenSCvx."""
    q = attitude / ox.linalg.Norm(attitude)
    return {
        position.name: velocity,
        velocity.name: (1.0 / MASS) * ox.spatial.QDCM(q) @ thrust_body + GRAVITY,
        attitude.name: 0.5 * ox.spatial.SSMP(angular_velocity) @ q,
        angular_velocity.name: ox.linalg.Diag(1.0 / J_DIAG)
        @ (torque - ox.spatial.SSM(angular_velocity) @ ox.linalg.Diag(J_DIAG) @ angular_velocity),
    }


def quat_to_dcm(q):
    """Numpy DCM (body -> inertial) of a scalar-first quaternion."""
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def rigid_body_rhs(x, thrust, torque):
    """Numpy 6-DOF dynamics: x = [p, v, q, w] (13), collective thrust, body torque."""
    v, q, w = x[3:6], x[6:10], x[10:13]
    qn = q / np.linalg.norm(q)
    wx, wy, wz = w
    omega_mat = np.array(
        [[0, -wx, -wy, -wz], [wx, 0, wz, -wy], [wy, -wz, 0, wx], [wz, wy, -wx, 0]]
    )
    dv = quat_to_dcm(qn) @ np.array([0.0, 0.0, thrust]) / MASS + GRAVITY
    dq = 0.5 * omega_mat @ qn
    dw = (torque - np.cross(w, J_DIAG * w)) / J_DIAG
    return np.concatenate([v, dv, dq, dw])


def thrust_torque(f):
    """Collective thrust and body torque of the rotor thrusts f (allocation)."""
    Tt = ALLOC @ np.asarray(f, dtype=float)
    return Tt[0], Tt[1:]


def rotor_plant_rhs(x, delta_f):
    """Numpy plant (nominal, no drag): x = [p, v, q, w, f]; input = rotor-thrust rates."""
    Tt = ALLOC @ x[13:17]
    return np.concatenate([rigid_body_rhs(x[:13], Tt[0], Tt[1:]), delta_f])