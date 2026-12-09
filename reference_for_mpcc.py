import pickle
import time as pytime
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

import openscvx as ox
from openscvx import Problem

import common as C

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
W_COST = 1.0  # overall cost scaling in the SCP objective
LAM_PROX = 1e0  # SCP proximal (trust-region) weight
LAM_VC = 1e4  # SCP virtual-control penalty (> scaled cost weights)
K_MAX = 10  # max SCP iterations per MPC step (real-time-iteration spirit)

DF_MAX = 100.0  # rotor thrust rate bound [N/s]
DVTHETA_MAX = 50.0  # progress acceleration bound [m/s^2]
VTHETA_MAX = 60.0  # progress speed bound [m/s]

S_GATE_MARGIN = 10.0  # [m] pyramid stays active until theta = s_gate + margin
N_GATES_LEG = 3  # first leg: start -> 3rd gate
DS_REF = 0.5  # reference resampling [m]

######################################################################################

def load_reference_xyz(p_xyz, t=None, v_nom=10.0, closed=True):
    """Reference from an (x,y,z) path. p_xyz: (K,3) or (3,K); t: optional (K,) timestamps."""
    from constants import m, g
    p = np.asarray(p_xyz, float)
    if p.shape[0] == 3 and p.shape[1] != 3:
        p = p.T                                       # CPC's pOpt is (3, N+1)

    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    if t is None:
        t = np.concatenate([[0.0], np.cumsum(seg)]) / v_nom   # assume constant speed
    t = np.asarray(t, float) - t[0]

    if closed and np.linalg.norm(p[-1] - p[0]) > 1e-6:      # close the loop back to the start
        gap = np.linalg.norm(p[0] - p[-1])
        spd_end = seg[-1] / (t[-1] - t[-2])
        p = np.vstack([p, p[:1]])
        t = np.append(t, t[-1] + gap / spd_end)

    keep = np.concatenate([[True], np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-9])
    p, t = p[keep], t[keep]                           # drop repeated points (s must increase)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    L = s[-1]
    v = np.gradient(p, t, axis=0)

    # from here on it is the same as load_reference()
    s_u = np.arange(0.0, L, DS_REF)
    p_u = np.column_stack([np.interp(s_u, s, p[:, i]) for i in range(3)])
    v_u = np.column_stack([np.interp(s_u, s, v[:, i]) for i in range(3)])
    t_u = np.interp(s_u, s, t)

    laps = [-1, 0, 1]
    ref = {
        "s": np.concatenate([s_u + k * L for k in laps]),
        "p": np.tile(p_u, (len(laps), 1)),
        "v": np.tile(v_u, (len(laps), 1)),
        "t": np.concatenate([t_u + k * t[-1] for k in laps]),
        "L": L,
        "T_lap": t[-1],
    }
    spl = CubicSpline(ref["s"], ref["p"], axis=0)
    tan = spl(ref["s"], 1)
    ref["tan"] = tan / np.linalg.norm(tan, axis=1, keepdims=True)
    ref["s_gate"] = np.array(
        [s_u[np.argmin(np.linalg.norm(p_u - gc, axis=1))] for gc in C.GATE_CENTERS]
    )
    d2 = np.stack([np.sum((ref["p"] - gc) ** 2, axis=1) for gc in C.GATE_CENTERS])
    ref["q_c"] = Q_C_NOM + Q_C_WP * np.sum(np.exp(-0.5 * d2 / SIGMA_GATE**2), axis=0)

    # no attitude/inputs from the planner: start level, not rotating, at hover thrust
    T_tau = np.array([m * g, 0.0, 0.0, 0.0])
    ref["x0"] = {
        "position": p[0],
        "velocity": v[0],
        "attitude": np.array([1.0, 0.0, 0.0, 0.0]),
        "angular_velocity": np.zeros(3),
        "rotor_thrust": np.clip(C.ALLOC_INV @ T_tau, C.F_ROTOR_MIN, C.F_ROTOR_MAX),
    }
    ref["defect_end"] = 0.0
    return ref