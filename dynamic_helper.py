import numpy as np
from utils.constants import *
import casadi as ca

"""
Note:
T = [0;0; sum of all torques]
T_sep = [T1, T2, T3, T4]
"""

def is_unit_quaternion(q):
    return np.isclose(np.sqrt(q[0]**2 + q[1]**2 + q[2]**2 + q[3]**2), 1, 1e-3)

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
    qz = cr*cp*sy - sr*sp*cy

    return [qw, qx, qy, qz]

def quaternion2euler(qw, qx, qy, qz):
    # roll = thetax = phi
    # pitch = thetay = theta
    # yaw = thetaz = psi

    roll = np.arctan2(2 * (qw * qx + qy * qz), 1 - 2*(qx**2 + qy**2))
    pitch = np.arcsin(np.clip(2*(qw*qy - qz*qx), -1, 1))
    yaw = np.arctan2(2*(qw*qz + qx*qy), 1-2*(qy**2 + qz**2))

    return [roll, pitch, yaw]

def calc_sumT(T):
    return T[0] + T[1] + T[2] + T[3]

def calc_quat_rate(q, w):
    """Calculates the rotational kinematics of quaternion using standard Hamilton product"""
    qw, qx, qy, qz = q[0], q[1], q[2], q[3]
    wx, wy, wz = w[0], w[1], w[2]

    w_mat = ca.vertcat(
        ca.horzcat(0, -wx, -wy, -wz),
        ca.horzcat(wx, 0, wz, -wy),
        ca.horzcat(wy, -wz, 0, wx),
        ca.horzcat(wz, wy, -wx, 0)
        )
    

    q_dot = 0.5 * ca.mtimes(w_mat, q)

    return q_dot

def calc_v_rate(q, T, v):
    """Gets the quaternion and the control input and outputs the rate of change of velocity"""

    # T = [0;0;T]

    q =  q/ca.norm_2(q)

    qw, qx, qy, qz = q[0], q[1], q[2], q[3]

    R =ca.vertcat(
        ca.horzcat(1 - 2 * (qy**2 + qz**2), 2*(qx*qy - qw*qz), 2*(qx*qz + qw*qy)),
        ca.horzcat(2*(qx*qy + qw*qz), 1-2*(qx**2 + qz**2), 2*(qy*qz - qw*qx)),
        ca.horzcat(2*(qx*qz - qw*qy), 2*(qy*qz + qw*qx), 1-2*(qx**2 + qy**2))
    )

    # v_dot = g_mat + (1/m) * R @ T # without linear drag model
    v_dot = g_mat + (1/m) * ca.mtimes(R, T) - cD*v # with linear drag model

    return v_dot

def calc_tau(T_sep):
    """Calculate the body torque vector tau_b given the thrust of all 4 rotors"""
    
    T1, T2, T3, T4 = T_sep[0], T_sep[1], T_sep[2], T_sep[3]
    tau = ca.vertcat(
        ca.horzcat(l/np.sqrt(2) * (T1 + T2 - T3 - T4)),
        ca.horzcat(l/np.sqrt(2)*(-T1 + T2 + T3 - T4)),
        ca.horzcat(ct*(T1 - T2 + T3 - T4))
    )

    return tau

def calc_omeg_rate(T_sep, w):

    tau = calc_tau(T_sep)

    w_dot = ca.mtimes(Jinv, (tau - ca.cross(w, ca.mtimes(J,w))))

    return w_dot

def f(x,u):
    """Calculate the dynamics f, helper function for Runge-Kutta"""

    p = x[0: 3]
    q = x[3: 7]
    v = x[7: 10]
    w = x[10:13]
    T_coll = ca.vertcat(0, 0, calc_sumT(u))

    p_dot = v
    q_dot = calc_quat_rate(q, w)
    v_dot = calc_v_rate(q, T_coll, v)
    w_dot = calc_omeg_rate(u, w)

    return ca.vertcat(p_dot, q_dot, v_dot, w_dot)

def rk4_step_dyn(x, u, dt):
    """Calculates the fRK4(x,u) for 4th order Runge-Kutta intergration"""

    # get the individual components of state
    k1 = f(x, u)
    k2 = f(x + dt/2*k1, u)
    k3 = f(x + dt/2*k2, u)
    k4 = f(x + dt*k3, u)

    return 1/6 * (k1 + 2*k2 + 2*k3 + k4)

