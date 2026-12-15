"""Replay a simulate_mujoco() log as an animation (GIF or MP4).

The run is simulated first; this only *draws* it: for every logged state the
MuJoCo drone is placed at that state and one frame is rendered. The MuJoCo
scene contains only the drone and a floor, so the gates, the reference path
and the flown path are drawn on top of each frame as markers.

    from replay import replay
    replay(log, "results/flight.gif", gates=gates, ref=ref)                  # follow cam
    replay(log, "results/overview.gif", gates=gates, ref=ref, view="overview")

`log` is the dict returned by simulate_mujoco (needs "t" and "x").
"""
import os

import imageio
import mujoco
import numpy as np

from multi_drone_mujoco.plugins.quad_sim import QuadSim

# marker colours (RGBA)
GATE_RGBA = np.array([1.0, 0.45, 0.0, 1.0], dtype=np.float32)     # orange
REF_RGBA = np.array([0.2, 0.6, 1.0, 0.6], dtype=np.float32)       # blue
TRAIL_RGBA = np.array([1.0, 0.9, 0.1, 1.0], dtype=np.float32)     # yellow
DRONE_RGBA = np.array([1.0, 0.1, 0.1, 1.0], dtype=np.float32)     # red
TARGET_RGBA = np.array([0.1, 1.0, 0.2, 0.8], dtype=np.float32)    # green

MAX_PATH_SEGMENTS = 400        # keeps the per-frame marker count well below max_geom
ARM_RGBA = np.array([0.15, 0.15, 0.15, 1.0], dtype=np.float32)    # dark grey frame
FRONT_RGBA = np.array([1.0, 0.1, 0.1, 0.9], dtype=np.float32)     # front rotors (+x body)
BACK_RGBA = np.array([0.2, 0.4, 1.0, 0.9], dtype=np.float32)      # back rotors
ARM_LENGTH = 0.15              # m, hub -> rotor (params.json)


def replay(log, out_path, gates=None, ref=None, view="follow", fps=None, stride=1,
           width=960, height=540, follow_distance=4.0, azimuth=-60.0, elevation=-20.0,
           overview_zoom=1.8, enlarge_drone=False,
           sim=None):
    """Render `log` to `out_path` (.gif or .mp4) and return the path.

    gates     : list of nmpc Gate objects to draw (or None)
    ref       : reference to draw: anything with .position(t), or with a fixed .p
    view      : "follow" (camera follows the drone) or "overview" (whole path)
    overview_zoom : overview only: > 1 moves the camera closer (1 = whole path with margin)
    enlarge_drone : overview only: draw the drone larger than its true size so it shows from
                    far away (capped so it still fits through a gate). Default: true size
    fps       : frames per second; default = real time for the chosen stride
    stride    : draw every `stride`-th logged state (2 -> half the frames)
    sim       : an existing QuadSim to reuse
    """
    t = np.asarray(log["t"])
    X = np.asarray(log["x"])
    idx = np.arange(0, len(X), stride)
    if fps is None:
        dt_log = float(np.median(np.diff(t))) if len(t) > 1 else 0.05
        fps = max(1, int(round(1.0 / (dt_log * stride))))

    sim = sim or QuadSim()
    model, data = sim.env.model, sim.env.data

    # static geometry, computed once
    pos = X[:, 0:3]
    ref_pts = _reference_points(ref, t)
    trail_idx = _subsample_idx(len(pos), MAX_PATH_SEGMENTS)   # log indices of trail points
    lo, hi = pos.min(axis=0), pos.max(axis=0)
    if ref_pts is not None:
        lo, hi = np.minimum(lo, ref_pts.min(axis=0)), np.maximum(hi, ref_pts.max(axis=0))
    extent = float(np.linalg.norm(hi - lo))

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth, cam.elevation = azimuth, elevation
    if view == "overview":
        cam.lookat[:] = 0.5 * (lo + hi)
        cam.distance = max(3.0, 1.2 * extent / overview_zoom)
        marker_r = max(0.05, extent / 150)      # drone marker, visible from far away
        drone_scale = 1.0                       # true size (~0.4 m across)
        if enlarge_drone:
            # enlarged so it shows from far away, but capped at a 1 m arm (about 2.8 m across
            # with rotors) so it still visibly fits through the 5 m gate opening
            drone_scale = min(max(1.0, 2.5 * marker_r / ARM_LENGTH), 1.0 / ARM_LENGTH)
        gate_bar = max(0.05, extent / 200)      # thicker frame bars so gates show from far away
    elif view == "follow":
        cam.distance = follow_distance
        marker_r = 0.06                         # the drone mesh is Crazyflie-sized
        drone_scale = 1.0                       # true size
        gate_bar = 0.15                         # a bit thicker than the real 0.05 m, for visibility
    else:
        raise ValueError("view must be 'follow' or 'overview'")
    ref_px, trail_px = 1.5, 3.0                 # line widths [pixels]

    # Rendering-only adjustments to the model (no effect on the physics):
    model.mat_reflectance[:] = 0.0              # no floor reflections
    # the far clipping plane is zfar * stat.extent; push it past the camera distance
    model.vis.map.zfar = max(model.vis.map.zfar, 4.0 * (cam.distance + extent) / model.stat.extent)
    # the floor plane is infinite for collisions but drawn only geom_size[:2] wide
    floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    if floor >= 0:
        half = np.abs(np.vstack([lo, hi])[:, 0:2]).max() + max(50.0, extent)
        model.geom_size[floor, 0:2] = np.maximum(model.geom_size[floor, 0:2], half)
    # the offscreen buffer must be at least as large as the image
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, height)
    # create the renderer only after the model edits above
    renderer = mujoco.Renderer(model, height=height, width=width)

    frames = []
    for n, i in enumerate(idx):
        sim.set_state(X[i])
        if view == "follow":
            cam.lookat[:] = X[i, 0:3]
        renderer.update_scene(data, cam)
        scn = renderer.scene

        if gates:
            for g in gates:
                _add_gate(scn, g, frame_thickness=gate_bar, frame_depth=gate_bar)
        if ref_pts is not None:
            if len(ref_pts) == 1:
                _add_sphere(scn, ref_pts[0], max(0.05, marker_r), TARGET_RGBA)
            else:
                _add_polyline(scn, ref_pts, REF_RGBA, ref_px)
        # flown path up to the current state
        k = np.searchsorted(trail_idx, i, side="right")
        if i > 0:
            _add_polyline(scn, np.vstack([pos[trail_idx[:k]], X[i, 0:3]]), TRAIL_RGBA, trail_px)
        _add_quad(scn, X[i, 0:3], X[i, 3:7], drone_scale)

        frames.append(renderer.render().copy())

    renderer.close()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    if out_path.lower().endswith(".gif"):
        imageio.mimsave(out_path, frames, duration=1000.0 / fps, loop=0)
    else:
        imageio.mimsave(out_path, frames, fps=fps)
    print(f"replay: {len(frames)} frames at {fps} fps -> {out_path}")
    return out_path


###############################################################################
# helpers
###############################################################################
def _reference_points(ref, t):
    """Reference positions to draw: (n, 3) along the run, (1, 3) for a fixed point."""
    if ref is None:
        return None
    if hasattr(ref, "position"):
        ts = np.linspace(t[0], t[-1], MAX_PATH_SEGMENTS + 1)
        return np.asarray(ref.position(ts), dtype=float).reshape(-1, 3)
    if hasattr(ref, "p"):
        return np.asarray(ref.p, dtype=float).reshape(1, 3)
    return None


def _subsample_idx(n, n_max):
    """Indices of at most n_max + 1 of n points, always keeping the first and last."""
    if n <= n_max + 1:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, n_max + 1).round().astype(int))


def _next_geom(scn):
    if scn.ngeom >= scn.maxgeom:
        return None
    g = scn.geoms[scn.ngeom]
    scn.ngeom += 1
    return g


def _add_quad(scn, p, q, scale=1.0):
    """Quadrotor at position p with attitude q = [qw qx qy qz] (body -> world):
    an X frame with arms at +-45 deg (rotor layout of nmpc/quadrotor.py) and a disc
    per rotor, red in front (+x body), blue behind. scale enlarges it for far views."""
    p = np.asarray(p, float)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, float) / np.linalg.norm(q))
    Rm = R.reshape(3, 3)
    l = ARM_LENGTH * scale
    rotors = [(1, 1), (-1, 1), (-1, -1), (1, -1)]               # T1..T4 in body x, y
    tips = [p + Rm @ (l / np.sqrt(2) * np.array([sx, sy, 0.0])) for sx, sy in rotors]
    for a, b in [(tips[0], tips[2]), (tips[1], tips[3])]:          # the two arms
        g = _next_geom(scn)
        if g is None:
            return
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3),
                            np.eye(3).ravel(), ARM_RGBA)
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.012 * scale, a, b)
    g = _next_geom(scn)                                             # body
    if g is not None:
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_BOX, np.array([0.04, 0.03, 0.015]) * scale,
                            p, R, ARM_RGBA)
    for (sx, _), tip in zip(rotors, tips):                          # rotor discs
        g = _next_geom(scn)
        if g is None:
            return
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CYLINDER,
                            np.array([0.06, 0.004, 0.0]) * scale,
                            tip + Rm[:, 2] * 0.015 * scale, R,
                            FRONT_RGBA if sx > 0 else BACK_RGBA)


def _add_sphere(scn, p, r, rgba):
    g = _next_geom(scn)
    if g is not None:
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([r, r, r]),
                            np.asarray(p, float), np.eye(3).ravel(), rgba)


def _add_polyline(scn, P, rgba, width_px):
    for a, b in zip(P[:-1], P[1:]):
        g = _next_geom(scn)
        if g is None:
            return
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3),
                            np.eye(3).ravel(), rgba)
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_LINE, width_px,
                             np.asarray(a, float), np.asarray(b, float))


def _add_gate(scn, gate, frame_thickness=0.05, frame_depth=0.05):
    """Square gate frame, same geometry as make_gate() in the kinematic planner's
    track_v2.py: two posts and top/bottom bars around the opening.

    frame_thickness: bar width around the opening [m]
    frame_depth:     bar thickness along the direction of travel (gate normal) [m]
    """
    c = np.asarray(gate.center, dtype=float)
    n, lat, up = gate.normal, gate.lateral, np.array([0.0, 0.0, 1.0])
    hw, hh = gate.width / 2, gate.height / 2
    th, dp = frame_thickness, frame_depth
    R = np.column_stack([n, lat, up]).ravel()          # box axes: normal, lateral, up
    # box half-sizes are along (normal, lateral, up)
    for off, half in [(lat * (hw + th / 2), (dp / 2, th / 2, hh + th)),     # right post
                      (-lat * (hw + th / 2), (dp / 2, th / 2, hh + th)),    # left post
                      (up * (hh + th / 2), (dp / 2, hw, th / 2)),           # top bar
                      (-up * (hh + th / 2), (dp / 2, hw, th / 2))]:         # bottom bar
        g = _next_geom(scn)
        if g is None:
            return
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_BOX, np.array(half),
                            c + off, R, GATE_RGBA)

###############################################################################
# command line: replay a run saved by run_experiment.py
###############################################################################
def load_experiment(npz_path):
    """(log, gates, ref) from a run_experiment.py *_for_simulator.npz file."""
    import nmpc
    import kinematic_planner as kp

    d = np.load(npz_path, allow_pickle=False)
    log = {"t": d["t_state"], "x": d["x_cmd"]}           # closed-loop state, one row per command
    ref = nmpc.TrajectoryReference(d["ref_t"], d["ref_p"], d["ref_v"], closed=False)
    gates = [nmpc.Gate(center=tuple(g["center"]), yaw=g["yaw"], width=g["width"], height=g["height"])
             for g in kp.track_from_constants()["gates"]]
    return log, gates, ref


if __name__ == "__main__":
    import argparse

    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="Render a run_experiment.py result as a GIF/MP4.")
    ap.add_argument("npz", nargs="?",
                    default=os.path.join(here, "results_experiment", "cpc_nmpc_for_simulator.npz"),
                    help="saved run (default: results_experiment/cpc_nmpc_for_simulator.npz)")
    ap.add_argument("--view", choices=["follow", "overview", "both"], default="both")
    ap.add_argument("--out", default=None, help="output file (default: replay_gifs/<run>_<view>.gif in the repo folder)")
    ap.add_argument("--stride", type=int, default=1, help="draw every n-th logged state")
    ap.add_argument("--fps", type=int, default=None, help="default: real time")
    ap.add_argument("--enlarge-drone", action="store_true",
                    help="overview: draw the drone enlarged so it shows from far away")
    ap.add_argument("--zoom", type=float, default=1.8,
                    help="overview zoom: > 1 is closer, 1 = whole path with margin (default 1.8)")
    args = ap.parse_args()

    log, gates, ref = load_experiment(args.npz)
    # default output: one replay_gifs/ folder in the repo for every run (replay() creates it).
    # The run name is the npz name, prefixed by its results folder when that is not
    # results_experiment, so runs of different plans do not overwrite each other:
    #   results_experiment/cpc_nmpc_for_simulator.npz     -> replay_gifs/cpc_nmpc_<view>.gif
    #   results_hint8/mpcc/cpc_mpcc_for_simulator.npz     -> replay_gifs/hint8_mpcc_cpc_mpcc_<view>.gif
    gif_dir = os.path.join(here, "replay_gifs")
    name = os.path.splitext(os.path.basename(args.npz))[0].replace("_for_simulator", "")
    rel = os.path.relpath(os.path.dirname(os.path.abspath(args.npz)), here)
    parts = [d.removeprefix("results_") for d in rel.split(os.sep)
             if d not in (".", "results_experiment")]
    base = os.path.join(gif_dir, "_".join(parts + [name]))
    views = ["follow", "overview"] if args.view == "both" else [args.view]
    for v in views:
        out = args.out if (args.out and len(views) == 1) else f"{base}_{v}.gif"
        replay(log, out, gates=gates, ref=ref, view=v, stride=args.stride, fps=args.fps,
               overview_zoom=args.zoom, enlarge_drone=args.enlarge_drone)
