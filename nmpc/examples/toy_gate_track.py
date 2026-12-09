"""NMPC tracks waypoints through a gate track.

    python nmpc/examples/toy_gate_track.py               # 4-gate toy loop, 5 m/s
    python nmpc/examples/toy_gate_track.py --speed 8 --laps 3
    python nmpc/examples/toy_gate_track.py --track race --speed 15

Until the planners are merged, waypoints come from `naive_waypoints`
(points before / at / after each gate) timed at a constant speed.
Swap that line for the kinematic or dynamics planner output.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import nmpc  # noqa: E402


def draw_gate(ax, gt, three_d=True):
    c = np.asarray(gt.center)
    l, w, h = gt.lateral, gt.width / 2, gt.height / 2
    corners = np.array([c - w * l - [0, 0, h], c + w * l - [0, 0, h],
                        c + w * l + [0, 0, h], c - w * l + [0, 0, h], c - w * l - [0, 0, h]])
    if three_d:
        ax.plot(*corners.T, color="tab:orange", lw=2.5)
    else:
        ax.plot(corners[:2, 0], corners[:2, 1], color="tab:orange", lw=4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", choices=["toy", "race"], default="toy",
                    help="toy: 4-gate loop, race: common 10-gate track")
    ap.add_argument("--speed", type=float, default=5.0, help="nominal reference speed [m/s]")
    ap.add_argument("--laps", type=int, default=3)
    ap.add_argument("--approach", type=float, default=1.0,
                    help="distance of the before/after waypoints from each gate [m]")
    ap.add_argument("--N", type=int, default=20)
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    params = nmpc.QuadParams()
    if args.track == "race":
        gates = nmpc.race_track()
        waypoints = np.vstack([nmpc.RACE_START,
                               nmpc.naive_waypoints(gates, approach=args.approach)])
    else:
        gates = nmpc.toy_track()
        waypoints = nmpc.naive_waypoints(gates, approach=args.approach)

    # ---- planner output (placeholder) -> reference ------------------------
    ref = nmpc.WaypointReference(waypoints, speed=args.speed, closed=True)

    # ---- controller --------------------------------------------------------
    cfg = nmpc.NMPCConfig(N=args.N, dt=args.dt)
    ctrl = nmpc.NMPCTracker(ref, params, cfg)
    x0 = nmpc.hover_state(ref.position(0.0))
    ctrl.reset(x0)

    log = nmpc.simulate(ctrl, x0, t_final=args.laps * ref.period, params=params,
                        dt_ctrl=args.dt)
    stats, events = nmpc.compute_stats(log, gates, reference=ref)

    print(f"reference lap time : {ref.period:.2f} s  (nominal speed {args.speed} m/s)")
    for k, v in stats.items():
        print(f"{k:22s}: {np.round(v, 3) if not isinstance(v, list) else np.round(v, 3).tolist()}")
    missed = [e for e in events if not e[2]]
    if missed:
        print("gates hit / missed (t, gate, lateral off, z off):",
              [(round(e[0], 2), e[1], round(e[3], 2), round(e[4], 2)) for e in missed])

    # ---- plots ---------------------------------------------------------------
    p = log["x"][:, 0:3]
    pr = ref.position(log["t"])
    fig = plt.figure(figsize=(13, 9))
    ax = fig.add_subplot(2, 2, 1, projection="3d")
    ax.plot(*pr.T, "k--", lw=1, label="reference")
    ax.plot(*p.T, color="tab:blue", lw=1.5, label="NMPC")
    ax.scatter(*waypoints.T, color="k", s=8)
    for gt in gates:
        draw_gate(ax, gt)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_zlabel("z [m]")
    ax.set_title("3D trajectory"); ax.legend(loc="upper left")

    ax = fig.add_subplot(2, 2, 2)
    speed = np.linalg.norm(log["x"][:, nmpc.V], axis=1)
    sc = ax.scatter(p[:, 0], p[:, 1], c=speed, s=2, cmap="viridis")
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
    ax.axhline(params.hover_thrust, color="gray", ls=":", lw=1)
    ax.set_xlabel("t [s]"); ax.set_ylabel("thrust [N]"); ax.set_title("Rotor thrusts (controller output)")
    ax.legend(ncol=4, fontsize=8)

    ax = fig.add_subplot(2, 2, 4)
    err = np.linalg.norm(p - pr, axis=1)
    ax.plot(log["t"], err, label="position error [m]")
    ax2 = ax.twinx()
    ax2.plot(log["t_u"], 1e3 * log["solve_time"], color="tab:red", lw=0.8, alpha=0.7)
    ax2.set_ylabel("solve time [ms]", color="tab:red")
    ax.set_xlabel("t [s]"); ax.set_ylabel("tracking error [m]")
    ax.set_title(f"Tracking error / solver time  (N={args.N}, dt={args.dt})")

    fig.suptitle(f"NMPC on {args.track} gate track — ref {args.speed} m/s, lap "
                 f"{stats['lap_time']:.2f} s, RMSE {stats['track_rmse']:.3f} m")
    fig.tight_layout()
    path = os.path.join(args.out, f"nmpc_{args.track}_track_v{args.speed:g}.png")
    fig.savefig(path, dpi=130)
    np.savez(os.path.join(args.out, f"nmpc_{args.track}_track_v{args.speed:g}.npz"), **log)
    print("saved", path)


if __name__ == "__main__":
    main()
