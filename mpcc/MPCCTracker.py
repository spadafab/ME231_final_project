from mpcc import mpcc
from mpcc.mpcc import DT_MPC
import numpy as np
import time
from sampler import sample
import common as C


class MPCCTracker:
    

    def __init__(self, ref, dt_hold=0.01):

        # build the MPCC problem once
        self.dt_hold = dt_hold
        self.ref = ref
        self.problem, self.handles = mpcc.build_mpcc(self.ref) 

        self.dt = DT_MPC

        # check that DT_MPC is a multiple of dt_hold
        if abs(DT_MPC/dt_hold - round(DT_MPC/dt_hold)) > 1e-9:
            raise ValueError("Invalid choice of dt_hold")

        self.last_info = None
        self.reset(x0=None, f0=None)

    def reset(self, x0=None, f0=None):
        """x0: (13,) start state (only needed for vtheta); f0: (4,) start thrusts"""
        self.theta = 0
        self.vtheta = float(np.linalg.norm(self.ref["x0"]["velocity"])) if x0 is None else float(np.linalg.norm(x0[7:10])) 
        self.f0 = self.ref["x0"]["rotor_thrust"].copy() if f0 is None else np.array(f0, dtype=float)
        self.nodes_prev = None

    def _to_dict(self, x):
        """Simulator 13-vector [p, q, v, w] --> MPCC state dict"""
        return {'position': x[0:3],
                'velocity': x[7:10],
                'attitude':x[3:7],
                'angular_velocity': x[10:13],
                'rotor_thrust': self.f0,
        }
        
    def step(self, x, t):

        """t is unused: MPCC tracks progress, not time"""
        tic = time.perf_counter()
        r0, r1, theta_next, vtheta_next, nodes = mpcc.step(self.problem, self.handles, self.ref, self._to_dict(x), self.theta, self.vtheta, self.nodes_prev)
        toc = time.perf_counter()

        solve_time = toc - tic
        if np.all(np.isfinite(r0)) and np.all(np.isfinite(r1)):
            success = True
        else:
            success = False

        self.last_info = {'solve_time': solve_time, 'success': success}

        # thrust profile over the step
        f0 = self.f0
        f = lambda tau: f0 + r0 * tau + (r1 - r0) * tau**2 / (2 * DT_MPC)

        # piecewise-constant thrusts for the simulator
        U = sample(f, DT_MPC, self.dt_hold)

        # update memory for the next step
        self.f0 = np.clip(f(DT_MPC), C.F_ROTOR_MIN, C.F_ROTOR_MAX)   
        self.theta = theta_next
        self.vtheta = vtheta_next
        self.nodes_prev = nodes

        return U

        