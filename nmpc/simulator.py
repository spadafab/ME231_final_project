"""Minimal closed-loop simulator + metrics.

This is a stand-in for the team's shared Simulator block. Any controller that
exposes  `step(x, t) -> np.ndarray([T1, T2, T3, T4])`  can be plugged in, so
the same loop works for NMPC and MPCC.
"""
import numpy as np

from .quadrotor import P, Q, V, QuadParams, dynamics_casadi, rk4_casadi
from .track import gate_crossings


def simulate(controller, x0, t_final, params=None, dt_ctrl=0.05, dt_sim=0.005,
             model_mismatch=None, noise_std=0.0, seed=0):
    """
    controller     : object with step(x, t) -> u (4,)
    model_mismatch : dict of QuadParams overrides for the 'true' plant,
                     e.g. {"mass": 0.95} to test robustness
    noise_std      : std of Gaussian noise added to the measured position [m]
    """
    params = params or QuadParams()
    plant = QuadParams(**{**params.__dict__, **(model_mismatch or {})})
    step = rk4_casadi(dynamics_casadi(plant), dt_sim)
    rng = np.random.default_rng(seed)

    n_sub = int(round(dt_ctrl / dt_sim))
    n_ctrl = int(round(t_final / dt_ctrl))
    x = np.array(x0, dtype=float)

    T, Xs, Us, solve_times, ok = [0.0], [x.copy()], [], [], []
    t = 0.0
    for _ in range(n_ctrl):
        x_meas = x.copy()
        if noise_std > 0:
            x_meas[0:3] += rng.normal(0, noise_std, 3)
        u = controller.step(x_meas, t)
        info = getattr(controller, "last_info", None) or {}
        solve_times.append(info.get("solve_time", np.nan))
        ok.append(info.get("success", True))
        for _ in range(n_sub):
            x = np.array(step(x, u)).ravel()
            x[Q] /= np.linalg.norm(x[Q])   # keep quaternion unit length
            t += dt_sim
            T.append(t)
            Xs.append(x.copy())
        Us.append(u.copy())
    return {"t": np.array(T), "x": np.array(Xs), "u": np.array(Us),
            "t_u": dt_ctrl * np.arange(n_ctrl),
            "solve_time": np.array(solve_times), "solver_ok": np.array(ok)}


def compute_stats(log, gates, reference=None):
    """Team-wide metrics: lap time, avg speed, gates, tracking, solver time."""
    t, p, v = log["t"], log["x"][:, P], log["x"][:, V]
    events = gate_crossings(t, p, gates)

    # Lap = consecutive passes through gate 0 with every gate passed in order.
    laps, expected, lap_start, clean = [], 0, None, True
    for (te, gi, inside, _, _) in events:
        if gi != expected:
            continue                                   # out-of-order crossing
        clean &= inside
        if gi == 0:
            if lap_start is not None and clean:
                laps.append(te - lap_start)
            lap_start, clean = te, inside
        expected = (gi + 1) % len(gates)

    speed = np.linalg.norm(v, axis=1)
    stats = {
        "lap_times": laps,
        # steady-state lap time = last complete lap (the first one is
        # distorted by the take-off transient); NaN if any gate was missed
        "lap_time": laps[-1] if laps else np.nan,
        "avg_speed": float(speed.mean()),
        "max_speed": float(speed.max()),
        "gates_crossed": len(events),
        "gates_through_opening": int(sum(e[2] for e in events)),
        "solve_time_mean_ms": 1e3 * float(np.nanmean(log["solve_time"])),
        "solve_time_max_ms": 1e3 * float(np.nanmax(log["solve_time"])),
        "solver_fail_rate": float(1 - np.mean(log["solver_ok"])),
    }
    if reference is not None:
        err = np.linalg.norm(p - reference.position(t), axis=1)
        stats["track_rmse"] = float(np.sqrt(np.mean(err ** 2)))
        stats["track_max_err"] = float(err.max())
        # steady state = everything after the first reference lap
        # (removes the take-off transient from rest)
        ss = t >= getattr(reference, "period", 0.0)
        if ss.any():
            stats["track_rmse_steady"] = float(np.sqrt(np.mean(err[ss] ** 2)))
            stats["track_max_err_steady"] = float(err[ss].max())
            stats["solve_time_mean_ms_steady"] = 1e3 * float(
                np.nanmean(log["solve_time"][log["t_u"] >= reference.period]))
    return stats, events
