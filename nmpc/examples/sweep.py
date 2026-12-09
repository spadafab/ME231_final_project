"""Parameter sweeps for the NMPC (metrics from the project proposal).

    python nmpc/examples/sweep.py horizon     # solver time & tracking vs horizon N
    python nmpc/examples/sweep.py speed       # how fast can the NMPC track the toy track?

Results go to nmpc/results/sweep_<name>.csv and .png
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import nmpc  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "results")


def run(speed, N, dt=0.05, laps=3, solver="ipopt"):
    params = nmpc.QuadParams()
    gates = nmpc.toy_track()
    ref = nmpc.WaypointReference(nmpc.naive_waypoints(gates), speed=speed, closed=True)
    ctrl = nmpc.NMPCTracker(ref, params, nmpc.NMPCConfig(N=N, dt=dt, solver=solver))
    x0 = nmpc.hover_state(ref.position(0.0))
    ctrl.reset(x0)
    log = nmpc.simulate(ctrl, x0, laps * ref.period, params, dt_ctrl=dt)
    stats, _ = nmpc.compute_stats(log, gates, ref)
    stats.update(speed=speed, N=N, dt=dt, ref_lap=ref.period,
                 sat_frac=float(np.mean(log["u"] >= params.thrust_max - 1e-3)))
    return stats


def save(rows, name):
    os.makedirs(OUT, exist_ok=True)
    keys = ["speed", "N", "dt", "ref_lap", "lap_time", "gates_crossed",
            "gates_through_opening", "track_rmse_steady", "track_max_err_steady",
            "solve_time_mean_ms_steady", "solve_time_max_ms", "solver_fail_rate", "sat_frac"]
    with open(f"{OUT}/sweep_{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for r in rows:
            w.writerow([round(r.get(k, np.nan), 4) for k in keys])
    for r in rows:
        print({k: round(r.get(k, np.nan), 3) for k in keys})


def horizon_sweep(speed=8.0):
    Ns = [5, 10, 15, 20, 30, 40]
    rows = [run(speed, N) for N in Ns]
    save(rows, "horizon")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(Ns, [r["solve_time_mean_ms_steady"] for r in rows], "o-")
    ax[0].set_xlabel("horizon N (dt = 0.05 s)"); ax[0].set_ylabel("mean solve time [ms]")
    ax[0].set_title("Solver time vs horizon")
    ax[1].plot(Ns, [r["track_rmse_steady"] for r in rows], "o-", color="tab:green")
    ax[1].set_xlabel("horizon N"); ax[1].set_ylabel("steady-state RMSE [m]")
    ax[1].set_title(f"Tracking error vs horizon ({speed:g} m/s ref)")
    fig.tight_layout(); fig.savefig(OUT + "/sweep_horizon.png", dpi=130)


def speed_sweep(N=20):
    speeds = [4, 6, 8, 10, 12, 14, 16, 18, 20]
    rows = [run(v, N) for v in speeds]
    save(rows, "speed")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(speeds, [r["ref_lap"] for r in rows], "k--", label="reference lap")
    ax[0].plot(speeds, [r["lap_time"] for r in rows], "o-", label="achieved lap (steady)")
    ax[0].set_xlabel("reference speed [m/s]"); ax[0].set_ylabel("lap time [s]"); ax[0].legend()
    ax[0].set_title("Lap time (NaN = a gate was missed)")
    ax[1].plot(speeds, [r["track_rmse_steady"] for r in rows], "o-", color="tab:green", label="RMSE [m]")
    ax[1].plot(speeds, [r["sat_frac"] for r in rows], "s-", color="tab:red", label="thrust-saturated fraction")
    ax[1].set_xlabel("reference speed [m/s]"); ax[1].legend(); ax[1].set_title("Tracking vs aggressiveness")
    fig.tight_layout(); fig.savefig(OUT + "/sweep_speed.png", dpi=130)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "horizon"
    {"horizon": horizon_sweep, "speed": speed_sweep}[which]()
