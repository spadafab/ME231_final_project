# This file defines the track: an arena (a 3D box with four walls, floor and
# ceiling), interior walls, and gates. Plain functions and dictionaries.
#
# Every solid object is a BOX OBSTACLE: {"center", "half_extents", "R", "corners", "kind"}.
#
# Gates are obstacles too, except the one being flown to:
#   target gate (the one this segment ends at)  -> not an obstacle
#   previous gate (the one just flown through)  -> its 4 frame bars are obstacles
#   every other gate                            -> a solid panel (can't fly through it)
#
# Gate frame convention (columns of the gate's rotation matrix R):
#   n (normal)  : the direction you fly THROUGH the gate
#   t (tangent) : along the gate's width, horizontal
#   u (up)      : along the gate's height, world z (gates are vertical planes)

from itertools import product

import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# Arena: the box the drone must stay inside
# ---------------------------------------------------------------------------


def make_arena(x_lim=(0.0, 10.0), y_lim=(0.0, 10.0), z_lim=(0.0, 5.0)):
    """Four walls at x_lim and y_lim, floor and ceiling at z_lim (meters)."""
    lower = np.array([x_lim[0], y_lim[0], z_lim[0]], dtype=float)
    upper = np.array([x_lim[1], y_lim[1], z_lim[1]], dtype=float)
    if np.any(upper <= lower):
        raise ValueError("each upper limit must be larger than its lower limit")
    return {"lower": lower, "upper": upper}


# ---------------------------------------------------------------------------
# Box obstacles: the building block for walls and gates
# ---------------------------------------------------------------------------


def _yaw_matrix(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def make_box(center, half_extents, R=None, kind="box"):
    """A solid box. R is its orientation (identity = aligned with the world axes)."""
    center = np.asarray(center, dtype=float)
    half_extents = np.asarray(half_extents, dtype=float)
    R = np.eye(3) if R is None else np.asarray(R, dtype=float)
    offsets = np.array([np.array(s) * half_extents for s in product((-1, 1), repeat=3)])
    return {
        "center": center,
        "half_extents": half_extents,
        "R": R,
        "corners": center + offsets @ R.T,  # (8, 3)
        "kind": kind,
    }


def make_wall(start, end, z_range=(0.0, 5.0), thickness=0.1):
    """A vertical wall from point `start` to point `end` in the xy plane.

    start, end: [x, y] of the wall's two ends (its centerline)
    z_range:    (bottom, top) height of the wall
    thickness:  wall thickness (m)
    """
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    along = end - start
    length = np.linalg.norm(along)
    if length <= 0:
        raise ValueError("wall start and end must differ")
    yaw = np.arctan2(along[1], along[0])
    z0, z1 = z_range
    center = [*(start + end) / 2, (z0 + z1) / 2]
    half = [length / 2, thickness / 2, (z1 - z0) / 2]
    return make_box(center, half, _yaw_matrix(yaw), kind="wall")


# ---------------------------------------------------------------------------
# Gates
# ---------------------------------------------------------------------------


def default_gate_size(drone, scale=2.0):
    """Gate opening = scale x the drone's largest dimension, for width and height."""
    return scale * drone["size"], scale * drone["size"]


def make_gate(gate_id, center, yaw, drone, width=None, height=None,
              frame_thickness=0.05, frame_depth=0.05):
    """A vertical rectangular gate with a frame around the opening.

    gate_id: label used in the gate order, e.g. 1, 2, 3
    center:  [x, y, z] of the opening's center (the planner's target point)
    yaw:     direction you fly through it, in the xy plane (rad).
             0 = along +x, pi/2 = along +y.
    width, height:   opening size (m). None = 2x the drone's size.
    frame_thickness: width of the frame bars around the opening (m)
    frame_depth:     thickness of the frame along the fly-through direction (m)
    """
    default_w, default_h = default_gate_size(drone)
    width = default_w if width is None else width
    height = default_h if height is None else height
    center = np.asarray(center, dtype=float)

    n = np.array([np.cos(yaw), np.sin(yaw), 0.0])   # normal (fly-through direction)
    t = np.array([-np.sin(yaw), np.cos(yaw), 0.0])  # width direction
    u = np.array([0.0, 0.0, 1.0])                   # height direction
    R = np.column_stack((n, t, u))

    hw, hh, th, dp = width / 2, height / 2, frame_thickness, frame_depth
    frame = [  # two posts, then top and bottom bars
        make_box(center + s * (hw + th / 2) * t, [dp / 2, th / 2, hh + th], R, "gate_frame")
        for s in (-1, 1)
    ] + [
        make_box(center + s * (hh + th / 2) * u, [dp / 2, hw, th / 2], R, "gate_frame")
        for s in (-1, 1)
    ]
    panel = make_box(center, [dp / 2, hw + th, hh + th], R, "gate_panel")  # opening filled in

    return {
        "id": gate_id,
        "center": center,
        "yaw": yaw,
        "width": width,
        "height": height,
        "R": R,
        "normal": n,
        "frame": frame,
        "panel": panel,
    }


def get_gate(gates, gate_id):
    """Look up a gate by its label."""
    for g in gates:
        if g["id"] == gate_id:
            return g
    raise KeyError(f"no gate with id {gate_id}")


def obstacles_for_phase(gates, walls, target_id, previous_id=None):
    """Everything to avoid while flying to gate `target_id`.

    walls          -> obstacles
    target gate    -> not an obstacle (we are flying to its center)
    previous gate  -> frame bars only (we start in its opening and fly out)
    other gates    -> solid panels (no flying through a gate out of order)
    """
    obstacles = list(walls)
    for g in gates:
        if g["id"] == target_id:
            continue
        if g["id"] == previous_id:
            obstacles += g["frame"]
        else:
            obstacles.append(g["panel"])
    return obstacles


# ---------------------------------------------------------------------------
# Example track: two gates on a diagonal, a third higher and further ahead,
# and one interior wall
# ---------------------------------------------------------------------------


def example_track(drone):
    arena = make_arena(x_lim=(0, 10), y_lim=(0, 10), z_lim=(0, 5))
    diagonal = np.radians(45)  # flying toward +x, +y
    gates = [
        make_gate(1, center=[2.5, 2.5, 1.5], yaw=diagonal, drone=drone),
        make_gate(2, center=[4.5, 4.5, 1.5], yaw=diagonal, drone=drone),
        make_gate(3, center=[7.5, 6.5, 3.0], yaw=np.radians(30), drone=drone),
        make_gate(4, center=[9.5, 8.5, 2.0], yaw=np.radians(30), drone=drone)
    ]
    walls = [
        make_wall(start=[6.0, 3.5], end=[6.0, 5.8], z_range=(0.0, 2.6), thickness=0.1),
        make_wall(start=[6.0, 5.8], end=[7.5, 5.8], z_range=(1.0, 4.0), thickness=0.1),
    ]
    return arena, gates, walls


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

BOX_EDGES = [(i, j) for i in range(8) for j in range(i + 1, 8) if (i ^ j) in (1, 2, 4)]


def draw_box_edges(ax, corners, color, lw=1.0):
    return [ax.plot(*zip(corners[i], corners[j]), color=color, lw=lw)[0] for i, j in BOX_EDGES]


def plot_track(arena, gates, walls=(), ax=None):
    """Arena as a wireframe box, walls in brown, gate frames in orange."""
    if ax is None:
        fig = plt.figure(figsize=(8, 7))
        ax = fig.add_subplot(projection="3d")

    lo, hi = arena["lower"], arena["upper"]
    xs, ys, zs = (lo[0], hi[0]), (lo[1], hi[1]), (lo[2], hi[2])
    for y in ys:
        for z in zs:
            ax.plot(xs, (y, y), (z, z), color="gray", lw=0.8)
    for x in xs:
        for z in zs:
            ax.plot((x, x), ys, (z, z), color="gray", lw=0.8)
    for x in xs:
        for y in ys:
            ax.plot((x, x), (y, y), zs, color="gray", lw=0.8)

    for w in walls:
        draw_box_edges(ax, w["corners"], "saddlebrown", lw=1.2)

    for g in gates:
        for bar in g["frame"]:
            draw_box_edges(ax, bar["corners"], "tab:orange", lw=1.2)
        ax.quiver(*g["center"], *g["normal"], length=0.8, color="tab:blue")
        ax.text(*(g["center"] + [0, 0, g["height"] / 2 + 0.3]), f"gate {g['id']}")

    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.set_box_aspect(hi - lo)  # equal scale on all axes
    return ax


if __name__ == "__main__":
    from Old.drone_parameters import make_drone

    drone = make_drone(v_max=15.0, a_max=30.0)
    arena, gates, walls = example_track(drone)
    for g in gates:
        print(f"gate {g['id']}: center {g['center']}, opening {g['width']:.2f} x {g['height']:.2f} m")
    obs = obstacles_for_phase(gates, walls, target_id=3, previous_id=1)
    print("obstacles while flying 1 -> 3:", [o["kind"] for o in obs])
    plot_track(arena, gates, walls)
    plt.savefig("track.png", dpi=150, bbox_inches="tight")
    print("saved track.png")
