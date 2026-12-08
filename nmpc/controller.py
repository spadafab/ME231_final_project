"""Nonlinear MPC for waypoint tracking (Gia).

Block in the team pipeline:

    Planner --(3D waypoints)--> WaypointReference --> NMPC --(T1..T4)--> Simulator

At every control step the NMPC solves

    min   sum_{k=0}^{N-1} [ |p_k - p_ref,k|^2_Qp + |v_k - v_ref,k|^2_Qv
                          + |omega_k|^2_Qw + q_z,k^2 * Q_yaw
                          + |u_k - u_hover|^2_R + |u_k - u_{k-1}|^2_Rd ]
          + |p_N - p_ref,N|^2_QpN + |v_N - v_ref,N|^2_QvN
    s.t.  x_0 = x_measured
          x_{k+1} = RK4(f, x_k, u_k, dt)          (full nonlinear 13-state model)
          T_min <= u_k <= T_max                   (per-rotor thrust)
          |omega_k| <= omega_max                  (body-rate limits)

with multiple shooting, and applies only u_0 (receding horizon). The solution
is shifted by one step and reused as the next initial guess (warm start).
"""
import time
from dataclasses import dataclass

import casadi as ca
import numpy as np

from .quadrotor import NU, NX, P, Q, V, W, QuadParams, dynamics_casadi, rk4_casadi


@dataclass
class NMPCConfig:
    N: int = 20                    # horizon length (nodes)
    dt: float = 0.05               # s, shooting interval -> 1.0 s look-ahead
    Qp: tuple = (200.0, 200.0, 300.0)
    Qv: tuple = (5.0, 5.0, 5.0)
    Qw: tuple = (0.5, 0.5, 0.5)
    Q_yaw: float = 10.0
    R: float = 0.05
    Rd: float = 0.5
    terminal_scale: float = 5.0    # QpN = terminal_scale * Qp, QvN likewise
    solver: str = "ipopt"          # "ipopt" or "sqp" (sqpmethod + qrqp)
    max_iter: int = 100
    verbose: bool = False


class NMPC:
    """Waypoint-tracking NMPC. Inputs: state + reference. Output: [T1..T4]."""

    def __init__(self, params: QuadParams = None, config: NMPCConfig = None):
        self.params = params or QuadParams()
        self.cfg = config or NMPCConfig()
        self._build()
        self.reset()

    # ------------------------------------------------------------------ build
    def _build(self):
        p, c = self.params, self.cfg
        N = c.N
        F = rk4_casadi(dynamics_casadi(p), c.dt)

        X = ca.SX.sym("X", NX, N + 1)
        U = ca.SX.sym("U", NU, N)
        x0 = ca.SX.sym("x0", NX)
        u_prev = ca.SX.sym("u_prev", NU)
        P_ref = ca.SX.sym("P_ref", 3, N + 1)
        V_ref = ca.SX.sym("V_ref", 3, N + 1)

        Qp, Qv, Qw = (ca.diag(ca.DM(q)) for q in (c.Qp, c.Qv, c.Qw))
        u_hover = p.hover_thrust * ca.DM.ones(NU)

        def quad(e, W):
            return ca.mtimes([e.T, W, e])

        J = 0
        g = [X[:, 0] - x0]
        for k in range(N):
            xk, uk = X[:, k], U[:, k]
            u_before = u_prev if k == 0 else U[:, k - 1]
            J += quad(xk[P] - P_ref[:, k], Qp)
            J += quad(xk[V] - V_ref[:, k], Qv)
            J += quad(xk[W], Qw)
            J += c.Q_yaw * xk[6] ** 2                     # q_z (yaw)
            J += c.R * ca.sumsqr(uk - u_hover)
            J += c.Rd * ca.sumsqr(uk - u_before)
            g.append(X[:, k + 1] - F(xk, uk))
        J += c.terminal_scale * quad(X[P, N] - P_ref[:, N], Qp)
        J += c.terminal_scale * quad(X[V, N] - V_ref[:, N], Qv)

        w = ca.vertcat(ca.reshape(X, -1, 1), ca.reshape(U, -1, 1))
        par = ca.vertcat(x0, u_prev, ca.reshape(P_ref, -1, 1), ca.reshape(V_ref, -1, 1))
        nlp = {"x": w, "f": J, "g": ca.vertcat(*g), "p": par}

        if c.solver == "ipopt":
            opts = {"ipopt.print_level": 5 if c.verbose else 0,
                    "print_time": c.verbose,
                    "ipopt.max_iter": c.max_iter,
                    "ipopt.tol": 1e-6,
                    "ipopt.warm_start_init_point": "yes",
                    "ipopt.mu_init": 1e-3}
            self._solver = ca.nlpsol("nmpc", "ipopt", nlp, opts)
        elif c.solver == "sqp":
            opts = {"qpsol": "qrqp", "print_header": False, "print_iteration": False,
                    "print_time": False, "max_iter": c.max_iter,
                    "qpsol_options": {"print_iter": False, "print_header": False,
                                      "error_on_fail": False},
                    "error_on_fail": False}
            self._solver = ca.nlpsol("nmpc", "sqpmethod", nlp, opts)
        else:
            raise ValueError(f"unknown solver {c.solver}")

        # Bounds: states (only body rates bounded), inputs (thrust limits)
        inf = np.inf
        x_lb = np.full((NX, N + 1), -inf)
        x_ub = np.full((NX, N + 1), inf)
        x_lb[W, :] = -np.array(p.omega_max)[:, None]
        x_ub[W, :] = np.array(p.omega_max)[:, None]
        u_lb = np.full((NU, N), p.thrust_min)
        u_ub = np.full((NU, N), p.thrust_max)
        self._lbw = np.concatenate([x_lb.ravel(order="F"), u_lb.ravel(order="F")])
        self._ubw = np.concatenate([x_ub.ravel(order="F"), u_ub.ravel(order="F")])
        self._ng = NX * (N + 1)
        self._nX = NX * (N + 1)

    # ------------------------------------------------------------------ api
    def reset(self, x0=None):
        N = self.cfg.N
        u_h = self.params.hover_thrust
        self._u_prev = np.full(NU, u_h)
        x_guess = np.tile(x0 if x0 is not None else _hover(), (N + 1, 1)).T
        self._X_guess = x_guess
        self._U_guess = np.full((NU, N), u_h)
        self._lam_g = None

    def solve(self, x, p_ref, v_ref):
        """
        x      : (13,) current state
        p_ref  : (N+1, 3) reference positions over the horizon
        v_ref  : (N+1, 3) reference velocities over the horizon
        returns: u0 (4,) thrusts [N], info dict
        """
        N = self.cfg.N
        x = np.asarray(x, dtype=float)
        if self._X_guess is None:
            self.reset(x)
        self._X_guess[:, 0] = x
        par = np.concatenate([x, self._u_prev,
                              np.asarray(p_ref).T.ravel(order="F"),
                              np.asarray(v_ref).T.ravel(order="F")])
        w0 = np.concatenate([self._X_guess.ravel(order="F"),
                             self._U_guess.ravel(order="F")])
        kw = dict(x0=w0, p=par, lbx=self._lbw, ubx=self._ubw,
                  lbg=np.zeros(self._ng), ubg=np.zeros(self._ng))
        if self._lam_g is not None:
            kw["lam_g0"] = self._lam_g

        t0 = time.perf_counter()
        sol = self._solver(**kw)
        solve_time = time.perf_counter() - t0
        stats = self._solver.stats()

        w_opt = np.array(sol["x"]).ravel()
        X = w_opt[: self._nX].reshape((NX, N + 1), order="F")
        U = w_opt[self._nX:].reshape((NU, N), order="F")
        self._lam_g = np.array(sol["lam_g"]).ravel()

        # shift for warm start
        self._X_guess = np.hstack([X[:, 1:], X[:, -1:]])
        self._U_guess = np.hstack([U[:, 1:], U[:, -1:]])
        u0 = np.clip(U[:, 0], self.params.thrust_min, self.params.thrust_max)
        self._u_prev = u0

        info = {"solve_time": solve_time,
                "success": bool(stats.get("success", False)),
                "status": stats.get("return_status", ""),
                "iters": stats.get("iter_count", -1),
                "cost": float(sol["f"]),
                "X_pred": X, "U_pred": U}
        return u0, info


class NMPCTracker:
    """Convenience wrapper: NMPC + WaypointReference behind one call.

    This is the object the shared simulator loop should hold:
        u = ctrl.step(x, t)        # -> np.array([T1, T2, T3, T4])
    """

    def __init__(self, reference, params=None, config=None):
        self.ref = reference
        self.nmpc = NMPC(params, config)
        self.last_info = None

    def reset(self, x0):
        self.nmpc.reset(x0)

    def step(self, x, t):
        c = self.nmpc.cfg
        p_ref, v_ref = self.ref.horizon(t, c.N, c.dt)
        u, info = self.nmpc.solve(x, p_ref, v_ref)
        self.last_info = info
        return u


def _hover():
    x = np.zeros(NX)
    x[Q.start] = 1.0
    return x
