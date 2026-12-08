# This file defines the track: an arena (a 3D box with four walls, floor and
# ceiling) and a set of gates. Plain functions and dictionaries, same style as
# drone_parameters.py.
#
# Gate frame convention (columns of the gate's rotation matrix R):
#   n (normal)  : the direction you fly THROUGH the gate
#   t (tangent) : along the gate's width, horizontal
#   u (up)      : along the gate's height, world z (gates are vertical planes)

import casadi as ca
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
# Gates
# ---------------------------------------------------------------------------


def default_gate_size(drone, scale=2.0):
    """Gate opening = scale x the drone's largest dimension, for both width and height.

    The largest dimension is used (not each axis separately) because the drone
    tilts and yaws, so its thin side won't always face the gate.
    """
    largest = 2.0 * np.max(drone["half_extents"])  # full size, not half
    return scale * largest, scale * largest


def make_gate(gate_id, center, yaw, drone, width=None, height=None):
    """A vertical rectangular gate.

    gate_id: label used for sequencing, e.g. 1, 2, 3
    center:  [x, y, z] of the opening's center
    yaw:     direction of the gate normal in the xy plane (rad), i.e. the
             direction you fly through it. 0 = along +x, pi/2 = along +y.
    width, height: opening size (m). Leave as None for 2x the drone's size.
    """
    default_w, default_h = default_gate_size(drone)
    width = default_w if width is None else width
    height = default_h if height is None else height

    n = np.array([np.cos(yaw), np.sin(yaw), 0.0])   # normal
    t = np.array([-np.sin(yaw), np.cos(yaw), 0.0])  # width direction (left of normal)
    u = np.array([0.0, 0.0, 1.0])                   # height direction
    R = np.column_stack((n, t, u))

    return {
        "id": gate_id,
        "center": np.asarray(center, dtype=float),
        "yaw": yaw,
        "width": width,
        "height": height,
        "R": R,
    }


def gate_coords(p, gate):
    """Position p expressed in the gate's frame: [d_n, d_t, d_u].

    d_n: distance from the gate plane (positive = past the gate)
    d_t: sideways offset from the center, along the width
    d_u: vertical offset from the center, along the height
    Passing the gate means d_n = 0 with |d_t| <= width/2 and |d_u| <= height/2.

    Works with NumPy arrays and with CasADi symbols (for the planner).
    """
    if isinstance(p, (ca.SX, ca.MX)):
        return ca.mtimes(ca.DM(gate["R"]).T, p - ca.DM(gate["center"]))
    return gate["R"].T @ (np.asarray(p, dtype=float) - gate["center"])


def gate_corners(gate):
    """Four corners of the opening in world coordinates, shape (4, 3), in drawing order."""
    _, t, u = gate["R"].T
    hw, hh = gate["width"] / 2, gate["height"] / 2
    c = gate["center"]
    return np.array([c + hw * t + hh * u, c - hw * t + hh * u,
                     c - hw * t - hh * u, c + hw * t - hh * u])


def get_gate(gates, gate_id):
    """Look up a gate by its label."""
    for g in gates:
        if g["id"] == gate_id:
            return g
    raise KeyError(f"no gate with id {gate_id}")


# ---------------------------------------------------------------------------
# Example track: two gates on a diagonal, a third higher and further ahead
# ---------------------------------------------------------------------------


def example_track(drone):
    arena = make_arena(x_lim=(0, 10), y_lim=(0, 10), z_lim=(0, 5))
    diagonal = np.radians(45)  # flying toward +x, +y
    gates = [
        make_gate(1, center=[2.5, 2.5, 1.5], yaw=diagonal, drone=drone),
        make_gate(2, center=[4.5, 4.5, 1.5], yaw=diagonal, drone=drone),
        make_gate(3, center=[7.5, 6.5, 3.0], yaw=np.radians(30), drone=drone),
        make_gate(4, center=[9.5, 8.5, 2.0], yaw=np.radians(30), drone=drone),
    ]
    return arena, gates


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def plot_track(arena, gates, ax=None):
    """Draw the arena as a wireframe box and each gate as a labeled rectangle."""
    if ax is None:
        fig = plt.figure(figsize=(8, 7))
        ax = fig.add_subplot(projection="3d")

    lo, hi = arena["lower"], arena["upper"]
    xs, ys, zs = (lo[0], hi[0]), (lo[1], hi[1]), (lo[2], hi[2])
    # 12 edges of the box: vary one coordinate, hold the other two at a corner
    for y in ys:
        for z in zs:
            ax.plot(xs, (y, y), (z, z), color="gray", lw=0.8)
    for x in xs:
        for z in zs:
            ax.plot((x, x), ys, (z, z), color="gray", lw=0.8)
    for x in xs:
        for y in ys:
            ax.plot((x, x), (y, y), zs, color="gray", lw=0.8)

    for g in gates:
        corners = gate_corners(g)
        loop = np.vstack((corners, corners[0]))
        ax.plot(loop[:, 0], loop[:, 1], loop[:, 2], color="tab:orange", lw=2)
        n = g["R"][:, 0]
        ax.quiver(*g["center"], *n, length=0.8, color="tab:blue")  # fly-through direction
        ax.text(*(g["center"] + [0, 0, g["height"] / 2 + 0.2]), f"gate {g['id']}")

    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.set_box_aspect(hi - lo)  # equal scale on all axes
    return ax


if __name__ == "__main__":
    from Old.drone_parameters import make_drone

    drone = make_drone(v_max=15.0, a_max=30.0,
                       tilt_max=np.radians(60), tilt_rate_max=np.radians(360))
    arena, gates = example_track(drone)

    for g in gates:
        print(f"gate {g['id']}: center {g['center']}, "
              f"opening {g['width']:.2f} x {g['height']:.2f} m")

    p_test = get_gate(gates, 1)["center"] + [0.1, -0.1, 0.05]
    print("test point in gate 1 frame [d_n, d_t, d_u]:", gate_coords(p_test, get_gate(gates, 1)).round(3))

    plot_track(arena, gates)
    plt.savefig("track.png", dpi=150, bbox_inches="tight")
    print("saved track.png")
