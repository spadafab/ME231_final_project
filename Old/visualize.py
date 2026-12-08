# Plots and animation for planner results.
#
#   plot_views(...)   saves the 3D scene from several camera angles, one PNG each
#   animate(...)      saves a GIF of the box flying the trajectory
#
# Camera angles in matplotlib: elev = degrees above the xy plane (90 = straight
# down), azim = rotation around the z axis (-90 = looking along +y).

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from Old.drone_parameters import corners_world, orientation_from_casadi
from Old.track import plot_track

# Pairs of corner indices joined by an edge (corners differ in exactly one sign)
BOX_EDGES = [(i, j) for i in range(8) for j in range(i + 1, 8) if (i ^ j) in (1, 2, 4)]

DEFAULT_VIEWS = {
    "iso": (25, -60),    # angled overview
    "top": (90, -90),    # looking straight down, x right, y up
    "side": (0, -90),    # looking along +y, shows x and height
}


def draw_box(ax, p, R, drone, color, lw=1.0):
    """Draw the drone box as 12 edges. Returns the line objects (for animation)."""
    c = corners_world(p, R, drone)
    return [ax.plot(*zip(c[i], c[j]), color=color, lw=lw)[0] for i, j in BOX_EDGES]


def _scene(ax, result, drone, arena, gates):
    """Track, path colored by speed, and the box at the start and at each gate."""
    plot_track(arena, gates, ax)
    p = result["p"]
    speed = np.linalg.norm(result["v"], axis=1)
    sc = ax.scatter(p[:, 0], p[:, 1], p[:, 2], c=speed, cmap="viridis", s=8)
    ax.plot(p[:, 0], p[:, 1], p[:, 2], color="black", lw=0.6)
    draw_box(ax, p[0], result["R"][0], drone, "tab:green")
    for k in result["gate_nodes"]:
        draw_box(ax, p[k], result["R"][k], drone, "tab:red")
    return sc


def _clean_flat_view(ax, elev, azim):
    """For straight top or side views: no perspective, and hide the axis we look along."""
    looking_down = abs(elev) == 90
    side_on = elev == 0
    if not (looking_down or side_on):
        return
    ax.set_proj_type("ortho")
    if looking_down:
        ax.set_zticks([])
        ax.set_zlabel("")
    elif azim % 180 == 90:   # looking along y
        ax.set_yticks([])
        ax.set_ylabel("")
    elif azim % 180 == 0:    # looking along x
        ax.set_xticks([])
        ax.set_xlabel("")


def plot_views(result, drone, arena, gates, views=None, prefix="trajectory"):
    """Save one PNG per camera angle, e.g. trajectory_top.png. Returns the file names."""
    views = DEFAULT_VIEWS if views is None else views
    files = []
    for name, (elev, azim) in views.items():
        fig = plt.figure(figsize=(9, 8))
        ax = fig.add_subplot(projection="3d")
        sc = _scene(ax, result, drone, arena, gates)
        fig.colorbar(sc, ax=ax, shrink=0.6, label="speed [m/s]")
        ax.view_init(elev=elev, azim=azim)
        _clean_flat_view(ax, elev, azim)
        ax.set_title(f"{name} view, order {result['order']}, lap {result['lap_time']:.2f} s")
        fname = f"{prefix}_{name}.png"
        fig.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close(fig)
        files.append(fname)
    return files


# ---------------------------------------------------------------------------
# Animation
# ---------------------------------------------------------------------------


def sample_trajectory(result, times):
    """Exact positions, velocities, accelerations at arbitrary times.

    Between nodes the jerk is constant, so the motion is an exact cubic in time.
    """
    t_nodes = result["t"]
    k = np.clip(np.searchsorted(t_nodes, times, side="right") - 1, 0, len(t_nodes) - 2)
    tau = (times - t_nodes[k])[:, None]
    p, v, a, j = result["p"][k], result["v"][k], result["a"][k], result["jerk"][k]
    P = p + v * tau + a * tau**2 / 2 + j * tau**3 / 6
    V = v + a * tau + j * tau**2 / 2
    A = a + j * tau
    return P, V, A


def animate(result, drone, arena, gates, filename="flight.gif",
            fps=20, slow_motion=4.0, view=(25, -60), follow=False, follow_size=2.5,
            dpi=72):
    """Save a GIF of the box flying the trajectory.

    slow_motion: 4.0 means the GIF lasts 4x the real lap time.
    follow:      True keeps the camera centered on the drone (zoomed in).
    fps, dpi:    lower values give smaller files and faster rendering.
    """
    n_frames = int(np.ceil(result["lap_time"] * slow_motion * fps)) + 1
    times = np.linspace(0.0, result["lap_time"], n_frames)
    P, V, A = sample_trajectory(result, times)
    Rs = [np.array(orientation_from_casadi(V[i], A[i], drone, result.get("fallback_yaw", 0.0)))
          for i in range(n_frames)]

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(projection="3d")
    plot_track(arena, gates, ax)
    p = result["p"]
    ax.plot(p[:, 0], p[:, 1], p[:, 2], color="lightgray", lw=0.8)   # full path, faint
    trail, = ax.plot([], [], [], color="tab:blue", lw=1.5)          # path flown so far
    box_lines = draw_box(ax, P[0], Rs[0], drone, "tab:red", lw=1.5)
    title = ax.set_title("")
    ax.view_init(*view)

    def update(i):
        trail.set_data(P[: i + 1, 0], P[: i + 1, 1])
        trail.set_3d_properties(P[: i + 1, 2])
        c = corners_world(P[i], Rs[i], drone)
        for line, (a_, b_) in zip(box_lines, BOX_EDGES):
            line.set_data([c[a_, 0], c[b_, 0]], [c[a_, 1], c[b_, 1]])
            line.set_3d_properties([c[a_, 2], c[b_, 2]])
        if follow:
            h = follow_size / 2
            ax.set_xlim(P[i, 0] - h, P[i, 0] + h)
            ax.set_ylim(P[i, 1] - h, P[i, 1] + h)
            ax.set_zlim(P[i, 2] - h, P[i, 2] + h)
            ax.set_box_aspect((1, 1, 1))
        speed = np.linalg.norm(V[i])
        title.set_text(f"t = {times[i]:.2f} s   speed = {speed:.1f} m/s")
        return [trail, *box_lines, title]

    anim = FuncAnimation(fig, update, frames=n_frames, interval=1000 / fps)
    anim.save(filename, writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    return filename
