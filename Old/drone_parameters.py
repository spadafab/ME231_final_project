# This file defines drone parameters 
from itertools import product
import numpy as np
import casadi as ca

E_Z = np.array([0.0, 0.0, 1.0])  # world "up" unit vector
_TINY = 1e-12  # keeps square roots away from zero so their slopes stay finite
def make_drone(v_max, a_max, tilt_max, tilt_rate_max,
               half_extents=(0.15, 0.15, 0.05),  # distance from center to outer edge along each body axis
               gravity=9.81,
               heading_eps=1e-3,
               heading_blend_speed=0.5):  # below this horizontal speed, heading falls back to a given yaw
    """Collect the drone's parameters into one dictionary."""
    half_extents = np.asarray(half_extents, dtype=float)

    # produce vertices of the bounding box (drone), shape (8, 3)
    corner_offsets = np.array(
        [np.array(signs) * half_extents for signs in product((-1, 1), repeat=3)]
    )

    return {
        "v_max": v_max,
        "a_max": a_max,
        "tilt_max": tilt_max,
        "tilt_rate_max": tilt_rate_max,
        "half_extents": half_extents,
        "gravity": gravity,
        "heading_eps": heading_eps,
        "heading_blend_speed": heading_blend_speed,
        "corner_offsets": corner_offsets,
    }
    # Collect the drone's parameters into one dictionary.
    # a_max limits the thrust acceleration |a + g*e_z|, so it must exceed gravity.
    if a_max <= gravity:
        raise ValueError("a_max must exceed gravity, otherwise the drone cannot hover")

def thrust_accel(a, drone):
    """Thrust acceleration vector a + g*e_z. Its norm is what a_max limits.

    Works with NumPy arrays and CasADi symbols alike (only + and * are used).
    """
    return a + drone["gravity"] * E_Z

def orientation_from(v, a, drone, fallback_yaw=0.0):
    """Rotation matrix R = [x_body, y_body, z_body] from velocity and acceleration."""
    v = np.asarray(v, dtype=float)
    a = np.asarray(a, dtype=float)

    # tilt rule: body z points along a + g*e_z
    thrust_dir = thrust_accel(a, drone)
    thrust_norm = np.linalg.norm(thrust_dir)
    if thrust_norm < 1e-9:
        raise ValueError("Invalid thrust direction")
    z_body = thrust_dir / thrust_norm

    # heading rule: body x follows horizontal velocity, or fallback yaw if hovering
    v_horizontal = np.array([v[0], v[1], 0.0])
    if np.linalg.norm(v_horizontal) > drone["heading_eps"]:
        heading = v_horizontal
    else:
        heading = np.array([np.cos(fallback_yaw), np.sin(fallback_yaw), 0.0])

    # make heading perpendicular to z_body
    x_body = heading - np.dot(heading, z_body) * z_body
    x_norm = np.linalg.norm(x_body)
    if x_norm < 1e-9:
        raise ValueError("Invalid heading direction")
    x_body = x_body / x_norm

    y_body = np.cross(z_body, x_body)
    return np.column_stack((x_body, y_body, z_body))


def corners_world(p, R, drone):
    """Eight box corners in world coordinates, shape (8, 3)."""
    return np.asarray(p, dtype=float) + drone["corner_offsets"] @ np.asarray(R).T

def _safe_normalize(x):
    """x / |x|, smooth everywhere (sqrt never sees exactly zero)."""
    return x / ca.sqrt(ca.sumsqr(x) + _TINY)


def orientation_from_casadi(v, a, drone, fallback_yaw=0.0):
    """CasADi rotation matrix R = [x_body, y_body, z_body] (3x3 symbolic).

    v, a: 3x1 CasADi expressions (or numbers).
    Instead of switching to the fallback yaw below a speed threshold, the
    heading BLENDS smoothly: weight w goes from 0 (at rest, use fallback yaw)
    to ~1 (well above heading_blend_speed, follow the velocity).
    """
    v = ca.vec(ca.DM(v)) if not isinstance(v, (ca.SX, ca.MX)) else v
    a = ca.vec(ca.DM(a)) if not isinstance(a, (ca.SX, ca.MX)) else a

    # tilt rule
    z_body = _safe_normalize(thrust_accel(a, drone))

    # heading rule with smooth blend
    v_h = ca.vertcat(v[0], v[1], 0)
    speed_sq = ca.sumsqr(v_h)
    w = speed_sq / (speed_sq + drone["heading_blend_speed"] ** 2)  # 0 at rest, -> 1 when fast
    fallback = ca.DM([np.cos(fallback_yaw), np.sin(fallback_yaw), 0.0])
    heading = w * _safe_normalize(v_h) + (1 - w) * fallback

    # make heading perpendicular to z_body, then complete the frame
    x_body = _safe_normalize(heading - ca.dot(heading, z_body) * z_body)
    y_body = ca.cross(z_body, x_body)
    return ca.horzcat(x_body, y_body, z_body)


def corners_world_casadi(p, R, drone):
    """List of 8 corners, each a 3x1 CasADi expression p + R * s."""
    return [p + ca.mtimes(R, ca.DM(s)) for s in drone["corner_offsets"]]


# ---------------------------------------------------------------------------
# Drone state: kinematic state at one instant (position, velocity,
# acceleration, and the orientation derived from them)
# ---------------------------------------------------------------------------


def make_state(p, v, a, drone, fallback_yaw=0.0):
    p = np.asarray(p, dtype=float)
    v = np.asarray(v, dtype=float)
    a = np.asarray(a, dtype=float)
    return {"p": p, "v": v, "a": a, "R": orientation_from(v, a, drone, fallback_yaw)}


def hover_state(p, drone, yaw=0.0):
    """At rest, level, facing the given yaw angle (rad)."""
    return make_state(p, np.zeros(3), np.zeros(3), drone, fallback_yaw=yaw)


if __name__ == "__main__":
    drone = make_drone(v_max=15.0, a_max=30.0,
                       tilt_max=np.radians(60), tilt_rate_max=np.radians(360))

    start = hover_state([0.0, 0.0, 1.0], drone, yaw=np.radians(90))
    print("Hover forward axis:", start["R"][:, 0].round(3))

    moving = make_state([2.0, 0.0, 1.5], [5.0, 0.0, 0.0], [0.0, 8.0, 0.0], drone)
    tilt_deg = np.degrees(np.arccos(moving["R"][2, 2]))
    print("Turning tilt (deg):", round(tilt_deg, 1))
    print("Corners:\n", corners_world(moving["p"], moving["R"], drone).round(3))