# open params.json
import numpy as np
import json
import casadi as ca

with open("params.json") as f:
    params = json.load(f)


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

# Gate centers: _RAW_GATE_CENTERS are gate corners; the real centers are
# corner + (2.5, 0, 2.5) (same as GATE_CENTERS in common.py and race_track() in nmpc/track.py)
GATE_OFFSET = np.array([2.5, 0.0, 2.5])
P_w = np.array(_RAW_GATE_CENTERS).T + GATE_OFFSET[:, None]      # (3, M) real gate centers

# Direction of travel through each gate: +1 = +x, -1 = -x
# (same as _RACE_GATE_DIRECTION in nmpc/track.py, i.e. -GATE_NORMALS in common.py)
RACE_GATE_DIRECTION = [+1, +1, -1, +1, +1, -1, -1, +1, -1, -1]
D_w = np.vstack([np.array(RACE_GATE_DIRECTION, dtype=float),     # (3, M) unit vectors,
                 np.zeros(len(RACE_GATE_DIRECTION)),             # column j = direction
                 np.zeros(len(RACE_GATE_DIRECTION))])            # of travel through gate j

# Max angle between the velocity and the gate direction at the passing node
# (pi/2: only "not backwards"; smaller = straighter crossings, larger tN)
theta_max_gate = np.pi/4
N = 800 # CPC, number of nodes
M = P_w.shape[1] # number of waypoints/gates
gate_plane_dist = 5

# CPC define count for state dimensions
npos = 3
nq = 4
nv = 3
nw = 3
n_input = 4
n_prog = M

x0 = np.zeros(npos+nq+nv+nw)
x0[0:3] = params["p_start"]
x0[3] = 1   # "level" orientation, identity quaternion

m = params["mass"]
g = params["gravity"]
g_mat = ca.DM([0, 0, -g])
J_diagonals = params["inertia_diag"]
J = np.diag(J_diagonals)
Jinv = ca.DM(np.linalg.inv(J))
l = params["arm_length"]

ct = params["c_tau"]
amin = 1 # filler, acceleration minimum
amax = 200 # filler, acceleration maximum
wmax_vec = params["omega_max"]
wmax = wmax_vec[0]

Tmin = params["rotor_thrust_min"] 
Tmax = params["rotor_thrust_max"] 
Tcoll_min = Tmin * 4
Tcoll_max = Tmax * 4
tau_max = params["torque_max"]

vmax_vector = params["vel_max"] 
vmax = vmax_vector[0]

cD = np.sqrt((4*Tmax/m)**2 - g**2)/vmax # aprrocimate of drag coefficient from Scaramuzza CPC paper

dtol = 0.6 # CPC waypoint distance tolerance [m]


# Define guesses
q_guess = np.array([[1],[0], [0], [0]])
u_guess = np.full(4, m*g/4)
tN_guess = 15

# Additions for kinematic planner
GATE_SIZE = 5.0  
GATE_CENTERS = np.array(_RAW_GATE_CENTERS) + np.array([GATE_SIZE / 2, 0.0, GATE_SIZE / 2])
GATE_YAW = np.array([0.0, 0.0, np.pi, 0.0, 0.0, np.pi, np.pi, 0.0, np.pi, np.pi])
