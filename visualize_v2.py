# Plots and animation for point-mass planner results.
#
#   plot_views(...)   saves the 3D scene from several camera angles, one PNG each
#   animate(...)      saves a GIF of the point flying the trajectory
#
# Camera angles in matplotlib: elev = degrees above the xy plane (90 = straight
# down), azim = rotation around the z axis (-90 = looking along +y).

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from checks_v2 import sample_trajectory
from track_v2 import plot_track

DEFAULT_VIEWS = {
    "iso": (25, -60),    # angled overview
    "top": (90, -90),    # looking straight down
    "side": (0, -90),    # looking along +y, shows x and height
}


def _scene(ax, result, arena, gates):
    """Track, path colored by speed, start point and gate centers."""
    plot_track(arena, gates, result.get("walls", []), ax)
    p = result["p"]
    speed = np.linalg.norm(result["v"], axis=1)
    sc = ax.scatter(p[:, 0], p[:, 1], p[:, 2], c=speed, cmap="viridis", s=8)
    ax.plot(p[:, 0], p[:, 1], p[:, 2], color="black", lw=0.6)
    ax.scatter(*p[0], color="tab:green", s=40, marker="o")
    gk = result["gate_nodes"]
    ax.scatter(p[gk, 0], p[gk, 1], p[gk, 2], color="tab:red", s=30, marker="x")
    return sc


def _clean_flat_view(ax, elev, azim):
    """For straight top or side views: no perspective, and hide the axis we look along."""
    if abs(elev) == 90:
        ax.set_proj_type("ortho")
        ax.set_zticks([])
        ax.set_zlabel("")
    elif elev == 0:
        ax.set_proj_type("ortho")
        if azim % 180 == 90:
            ax.set_yticks([])
            ax.set_ylabel("")
        elif azim % 180 == 0:
            ax.set_xticks([])
            ax.set_xlabel("")


def plot_views(result, arena, gates, views=None, prefix="trajectory"):
    """Save one PNG per camera angle, e.g. trajectory_top.png. Returns the file names."""
    views = DEFAULT_VIEWS if views is None else views
    files = []
    for name, (elev, azim) in views.items():
        fig = plt.figure(figsize=(9, 8))
        ax = fig.add_subplot(projection="3d")
        sc = _scene(ax, result, arena, gates)
        fig.colorbar(sc, ax=ax, shrink=0.6, label="speed [m/s]")
        ax.view_init(elev=elev, azim=azim)
        _clean_flat_view(ax, elev, azim)
        ax.set_title(f"{name} view, order {result['order']}, lap {result['lap_time']:.2f} s")
        fname = f"{prefix}_{name}.png"
        fig.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close(fig)
        files.append(fname)
    return files


def animate(result, arena, gates, filename="flight.gif",
            fps=20, slow_motion=4.0, view=(25, -60), follow=False, follow_size=2.5, dpi=72):
    """Save a GIF of the point flying the trajectory.

    slow_motion: 4.0 means the GIF lasts 4x the real lap time.
    follow:      True keeps the camera centered on the drone (zoomed in).
    fps, dpi:    lower values give smaller files and faster rendering.
    """
    n_frames = int(np.ceil(result["lap_time"] * slow_motion * fps)) + 1
    times = np.linspace(0.0, result["lap_time"], n_frames)
    P, V, _, _ = sample_trajectory(result, times)

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(projection="3d")
    plot_track(arena, gates, result.get("walls", []), ax)
    p = result["p"]
    ax.plot(p[:, 0], p[:, 1], p[:, 2], color="lightgray", lw=0.8)    # full path, faint
    trail, = ax.plot([], [], [], color="tab:blue", lw=1.5)           # path flown so far
    dot, = ax.plot([], [], [], "o", color="tab:red", markersize=7)   # the drone
    title = ax.set_title("")
    ax.view_init(*view)

    def update(i):
        trail.set_data(P[: i + 1, 0], P[: i + 1, 1])
        trail.set_3d_properties(P[: i + 1, 2])
        dot.set_data([P[i, 0]], [P[i, 1]])
        dot.set_3d_properties([P[i, 2]])
        if follow:
            h = follow_size / 2
            ax.set_xlim(P[i, 0] - h, P[i, 0] + h)
            ax.set_ylim(P[i, 1] - h, P[i, 1] + h)
            ax.set_zlim(P[i, 2] - h, P[i, 2] + h)
            ax.set_box_aspect((1, 1, 1))
        title.set_text(f"t = {times[i]:.2f} s   speed = {np.linalg.norm(V[i]):.1f} m/s")
        return [trail, dot, title]

    anim = FuncAnimation(fig, update, frames=n_frames, interval=1000 / fps)
    anim.save(filename, writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    return filename

def sample_trajectory(result, times):
    """Exact positions, velocities, accelerations at arbitrary times.

    Between nodes the acceleration is constant, so the motion is an exact
    parabola in time.
    """
    t_nodes = result["t"]
    k = np.clip(np.searchsorted(t_nodes, times, side="right") - 1, 0, len(t_nodes) - 2)
    tau = (times - t_nodes[k])[:, None]
    p, v, a = result["p"][k], result["v"][k], result["a"][k]
    P = p + v * tau + a * tau**2 / 2
    V = v + a * tau
    A = a.copy()
    return P, V, A, k
