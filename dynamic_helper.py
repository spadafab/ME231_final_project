import numpy as np
from utils.common import *

"""
Note:
T = [0;0; sum of all torques]
T_sep = [T1, T2, T3, T4]
"""

def is_unit_quaternion(q):
    return np.sqrt(q[0]**2 + q[1]**2 + q[2]**2 + q[3]**2) == 1

def euler2quaternion(roll, pitch, yaw):
    # roll = thetax = phi
    # pitch = thetay = theta
    # yaw = thetaz = psi

    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)

    qw = cr*cp*cy + sr*sp*sy
    qx = sr*cp*cy - cr*sp*sy
    qy = cr*sp*cy + sr*cp*sy
    qz = cr*cp*sy - sr*sp*sy

    return [qw, qx, qy, qz]

def quaternion2euler(qw, qx, qy, qz):
    # roll = thetax = phi
    # pitch = thetay = theta
    # yaw = thetaz = psi

    roll = np.atan2(2 * (qw * qx + qy * qz), 1 - 2*(qx**2 + qy**2))
    pitch = np.arcsin(np.clip(2*(qw*qy - qz*qx), -1, 1))
    yaw = np.atan2(2*(qw*qz + qx*qy), 1-2*(qy**2 + qz**2))

    return [roll, pitch, yaw]

def calc_quat_rate(q, w):
    """Calculates the rotational kinematics of quaternion using standard Hamilton product"""
    qw, qx, qy, qz = q[0], q[1], q[2], q[3]
    wx, wy, wz = w[0], w[1], w[2]

    w_mat = np.array([
        [0, -wx, -wy, -wz],
        [wx, 0, wz, -wy],
        [wy, -wz, 0, wx],
        [wz, wy, -wz, 0]
    ])

    q_dot = 0.5 * w_mat @ q

    return q_dot

def calc_v_rate(q, T, v):
    """Gets the quaternion and the control input and outputs the rate of change of velocity"""

    # T = [0;0;T]

    qw, qx, qy, qz = q[0], q[1], q[2], q[3]

    R = np.array([
        [1 - 2 * (qy**2 + qz**2), 2*(qx*qy - qw*qz), 2*(qx*qz + qw*qy)],
        [2*(qx*qy + qw*qz), 1-2*(qx**2 + qz**2), 2*(qy*qz - qw*qx)],
        [2*(qx*qz - qw*qy), 2*(qy*qz + qw*qx), 1-2*(qx**2 + qy**2)]
    ])

    # v_dot = g_mat + (1/m) * R @ T # without linear drag model
    v_dot = g_mat + (1/m) * R @ T - cD*v # with linear drag model

    return v_dot

def calc_tau(T_sep):
    """Calculate the body torque vector tau_b given the thrust of all 4 rotors"""
    
    T1, T2, T3, T4 = T_sep[0], T_sep[1], T_sep[2], T_sep[3]
    tau = np.array([
        [l/np.sqrt(2) * (T1 + T2 - T3 - T4)],
        [l/np.sqrt(2)*(-T1 + T2 + T3 - T4)],
        [ct*(T1 - T2 + T3 - T4)]
    ])

    return tau

def calc_omeg_rate(T_sep, w):

    tau = calc_tau(T_sep)

    w_dot = np.linagl.inv(J) @ (tau - np.cross(w, J@w))

    return w_dot