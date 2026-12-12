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


def replay(log, out_path, gates=None, ref=None, view="follow", fps=None, stride=1,
           width=960, height=540, follow_distance=4.0, azimuth=-60.0, elevation=-20.0,
           sim=None):
    """Render `log` to `out_path` (.gif or .mp4) and return the path.

    gates     : list of nmpc Gate objects to draw (or None)
    ref       : reference to draw: anything with .position(t), or with a fixed .p
    view      : "follow" (camera follows the drone) or "overview" (whole path)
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
        cam.distance = max(3.0, 1.2 * extent)
        marker_r = max(0.05, extent / 150)      # drone marker, visible from far away
    elif view == "follow":
        cam.distance = follow_distance
        marker_r = 0.06                         # the drone mesh is Crazyflie-sized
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
                _add_gate(scn, g)
        if ref_pts is not None:
            if len(ref_pts) == 1:
                _add_sphere(scn, ref_pts[0], max(0.05, marker_r), TARGET_RGBA)
            else:
                _add_polyline(scn, ref_pts, REF_RGBA, ref_px)
        # flown path up to the current state
        k = np.searchsorted(trail_idx, i, side="right")
        if i > 0:
            _add_polyline(scn, np.vstack([pos[trail_idx[:k]], X[i, 0:3]]), TRAIL_RGBA, trail_px)
        _add_sphere(scn, X[i, 0:3], marker_r, DRONE_RGBA)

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
