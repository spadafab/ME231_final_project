"""NMPC tracks the CPC planner's trajectory on the common race track.

    python nmpc/examples/cpc_race_track.py
    python nmpc/examples/cpc_race_track.py --npz path/to/cpc_solution.npz --c-drag 1.0

Reads the saved CPC solution (main_result_dyn/main_cpc_solution_dyn.npz on
master: p, q, v, w over N+1 nodes and the final time tN).

Gate offset: the current CPC was solved with `_RAW_GATE_CENTERS` as gate
centers, while the real centers are `_RAW_GATE_CENTERS + (2.5, 0, 2.5)`
(common.py). The offset is the same for every gate and the dynamics do not
depend on position, so the whole CPC path is shifted by it. Use
`--offset 0 0 0` once the CPC is re-solved with the real centers.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)
import nmpc  # noqa: E402
from nmpc.examples.toy_gate_track import draw_gate  # noqa: E402

DEFAULT_NPZ = os.path.join(ROOT, "main_result_dyn", "main_cpc_solution_dyn.npz")


def load_cpc(path, offset):
    """CPC solution -> (TrajectoryReference, initial state [p, q, v, w])."""
    d = np.load(path)
    p = d["p"] + np.asarray(offset, dtype=float)[:, None]          # (3, N+1)
    ref = nmpc.TrajectoryReference.from_cpc(p, d["v"], float(d["tN"]))
    x0 = np.concatenate([p[:, 0], d["q"][:, 0], d["v"][:, 0], d["w"][:, 0]])
    return ref, x0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=DEFAULT_NPZ, help="saved CPC solution")
    ap.add_argument("--offset", type=float, nargs=3, default=(2.5, 0.0, 2.5),
                    help="shift applied to the CPC path [m]")
    ap.add_argument("--c-drag", type=float, default=0.0,
                    help="linear drag of the plant and NMPC model [1/s] (the CPC uses ~1.0)")
    ap.add_argument("--N", type=int, default=20)
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--out", default=os.path.join(ROOT, "nmpc", "results"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    params = nmpc.QuadParams(c_drag=args.c_drag)
    gates = nmpc.race_track()
    ref, x0 = load_cpc(args.npz, args.offset)

    ctrl = nmpc.NMPCTracker(ref, params, nmpc.NMPCConfig(N=args.N, dt=args.dt))
    ctrl.reset(x0)
    # run a little past tN so the last gate is crossed (the reference holds its end point)
    log = nmpc.simulate(ctrl, x0, t_final=ref.period + 0.5, params=params, dt_ctrl=args.dt)
    stats, _ = nmpc.compute_stats(log, gates, reference=ref)

    # one pass through the gates (start -> gate 9), so check the planned and the
    # flown paths gate by gate instead of counting laps
    t, p = log["t"], log["x"][:, nmpc.P]
    flown = {e[1]: e for e in nmpc.gate_crossings(t, p, gates)}
    planned = {e[1]: e for e in nmpc.gate_crossings(t, ref.position(t), gates)}
    sat = float(np.mean(log["u"] >= params.thrust_max - 1e-3))

    print(f"CPC time {ref.period:.2f} s, offset {tuple(args.offset)}, c_drag {args.c_drag}")
    print("gate | CPC through opening | NMPC through opening | NMPC offset (lat, z) [m]")
    for i in range(len(gates)):
        a, b = planned.get(i), flown.get(i)
        off = f"({b[3]:+.2f}, {b[4]:+.2f})" if b else "-"
        print(f"{i:4d} | {str(bool(a and a[2])):19s} | {str(bool(b and b[2])):20s} | {off}")
    err = np.linalg.norm(p - ref.position(t), axis=1)[t <= ref.period]   # up to tN
    print(f"tracking RMSE {np.sqrt(np.mean(err ** 2)):.3f} m, max {err.max():.3f} m")
    print(f"solve time mean {stats['solve_time_mean_ms']:.1f} ms, max {stats['solve_time_max_ms']:.1f} ms")
    print(f"max speed {stats['max_speed']:.1f} m/s, thrust-saturated {100 * sat:.0f} %")

    pr = ref.position(t)
    err = np.linalg.norm(p - pr, axis=1)
    fig = plt.figure(figsize=(13, 9))
    ax = fig.add_subplot(2, 2, 1, projection="3d")
    ax.plot(*pr.T, "k--", lw=1, label="CPC reference")
    ax.plot(*p.T, color="tab:blue", lw=1.5, label="NMPC")
    for gt in gates:
        draw_gate(ax, gt)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_zlabel("z [m]")
    ax.set_title("3D trajectory"); ax.legend(loc="upper left")

    ax = fig.add_subplot(2, 2, 2)
    sc = ax.scatter(p[:, 0], p[:, 1], c=np.linalg.norm(log["x"][:, nmpc.V], axis=1), s=2)
    ax.plot(pr[:, 0], pr[:, 1], "k--", lw=0.8)
    for gt in gates:
        draw_gate(ax, gt, three_d=False)
    fig.colorbar(sc, ax=ax, label="speed [m/s]")
    ax.set_aspect("equal"); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    ax.set_title("Top view (coloured by speed)")

    ax = fig.add_subplot(2, 2, 3)
    for i in range(4):
        ax.step(log["t_u"], log["u"][:, i], where="post", lw=1, label=f"T{i+1}")
    ax.axhline(params.thrust_max, color="r", ls=":", lw=1)
    ax.set_xlabel("t [s]"); ax.set_ylabel("thrust [N]"); ax.set_title("Rotor thrusts")
    ax.legend(ncol=4, fontsize=8)

    ax = fig.add_subplot(2, 2, 4)
    ax.plot(t, err)
    ax2 = ax.twinx()
    ax2.plot(log["t_u"], 1e3 * log["solve_time"], color="tab:red", lw=0.8, alpha=0.7)
    ax2.set_ylabel("solve time [ms]", color="tab:red")
    ax.set_xlabel("t [s]"); ax.set_ylabel("tracking error [m]")
    ax.set_title("Tracking error / solver time")

    fig.suptitle(f"NMPC tracking the CPC trajectory (c_drag = {args.c_drag:g})")
    fig.tight_layout()
    path = os.path.join(args.out, f"nmpc_cpc_race_drag{args.c_drag:g}.png")
    fig.savefig(path, dpi=130)
    print("saved", path)


if __name__ == "__main__":
    main()
