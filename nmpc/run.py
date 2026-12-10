"""One-call entry point for run_experiment.py: NMPC tracks the CPC trajectory.

    from nmpc.run import run_nmpc
    nmpc_log, nmpc_stats = run_nmpc(pOpt, qOpt, vOpt, wOpt, tNOpt)

The CPC arrays have one column per node: pOpt (3, N+1), qOpt (4, N+1),
vOpt (3, N+1), wOpt (3, N+1). Only p and v (and tN) are used as the reference;
q and w give the initial state. The planner input u is not used: the NMPC
computes its own per-rotor thrusts.

Gate offset: the current CPC is solved with `_RAW_GATE_CENTERS` as gate
centers, while the gates in nmpc/track.py (and common.py) are at
`_RAW_GATE_CENTERS + (2.5, 0, 2.5)`. Until the team settles which one is right,
the CPC path is shifted by `offset` (default (2.5, 0, 2.5), same as
nmpc/examples/cpc_race_track.py). Pass offset=(0, 0, 0) once the planner uses
the same gate centers as the track.
"""
import numpy as np

from .controller import NMPCConfig, NMPCTracker
from .quadrotor import P, QuadParams
from .reference import TrajectoryReference
from .simulator import compute_stats, simulate
from .track import race_track

DEFAULT_OFFSET = (2.5, 0.0, 2.5)


def run_nmpc(pOpt, qOpt, vOpt, wOpt, tNOpt, offset=DEFAULT_OFFSET,
             params=None, config=None, extra_time=0.5, verbose=True):
    """Simulate the NMPC tracking the CPC trajectory and compute the stats.

    offset     : shift applied to the CPC path [m] (see module docstring)
    params     : QuadParams (default: params.json values)
    config     : NMPCConfig (default: N = 20, dt = 0.05 s)
    extra_time : run this long past tN so the last gate is crossed [s]

    Returns (log, stats). log is the simulate() dict (t, x, u, t_u,
    solve_time, solver_ok); stats is the compute_stats() dict plus
    "gate_events", "track_rmse_to_tN" and "thrust_saturated_frac".
    """
    params = params or QuadParams()
    config = config or NMPCConfig()
    p = np.asarray(pOpt, dtype=float) + np.asarray(offset, dtype=float)[:, None]
    q, v, w = (np.asarray(a, dtype=float) for a in (qOpt, vOpt, wOpt))
    tN = float(tNOpt)

    ref = TrajectoryReference.from_cpc(p, v, tN)
    x0 = np.concatenate([p[:, 0], q[:, 0], v[:, 0], w[:, 0]])

    ctrl = NMPCTracker(ref, params, config)
    ctrl.reset(x0)
    log = simulate(ctrl, x0, t_final=ref.period + extra_time, params=params,
                   dt_ctrl=config.dt)

    gates = race_track()
    stats, events = compute_stats(log, gates, reference=ref)
    t, pos = log["t"], log["x"][:, P]
    err = np.linalg.norm(pos - ref.position(t), axis=1)[t <= ref.period]
    stats["gate_events"] = events
    stats["track_rmse_to_tN"] = float(np.sqrt(np.mean(err ** 2)))
    stats["thrust_saturated_frac"] = float(np.mean(log["u"] >= params.thrust_max - 1e-3))

    if verbose:
        print(f"NMPC: gates through opening {stats['gates_through_opening']}/{len(gates)}, "
              f"tracking RMSE {stats['track_rmse_to_tN']:.3f} m, "
              f"solve time mean {stats['solve_time_mean_ms']:.1f} ms "
              f"(max {stats['solve_time_max_ms']:.1f} ms), "
              f"thrust-saturated {100 * stats['thrust_saturated_frac']:.0f} %")
    return log, stats
