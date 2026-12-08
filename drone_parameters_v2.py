# This file defines the drone for the kinematic planner.
#
# The drone is a POINT MASS: the planner only decides where it is, how fast it
# moves and how it accelerates. Orientation and the drone's box shape are left
# to the controllers downstream. The drone's size is still stored, but only to
# set default gate sizes and how much clearance the point keeps from obstacles.

import numpy as np

E_Z = np.array([0.0, 0.0, 1.0])  # world "up" unit vector


def make_drone(v_max, a_max,
               tilt_max=np.radians(60),  # max angle of the thrust direction from vertical; None = no limit
               size=0.3,                 # largest dimension of the real drone (m)
               gravity=9.81):
    """Collect the drone's parameters into one dictionary.

    v_max:    speed limit (m/s)
    a_max:    thrust acceleration limit |a + g*e_z| (m/s^2). It includes
              gravity, so hovering already uses g of the budget. Must exceed g.
    tilt_max: limit on the DIRECTION of a + g*e_z (how far the push may lean
              from vertical). This is a limit on acceleration, not on an
              orientation variable. Set to None to remove it.
    size:     used for the default gate size (2x) and default clearance (1/2).
    """
    if a_max <= gravity:
        raise ValueError("a_max must exceed gravity, otherwise the drone cannot hover")
    if tilt_max is not None and not 0 < tilt_max < np.pi / 2:
        raise ValueError("tilt_max must be between 0 and pi/2, or None")
    if size <= 0:
        raise ValueError("size must be positive")
    return {
        "v_max": v_max,
        "a_max": a_max,
        "tilt_max": tilt_max,
        "size": size,
        "gravity": gravity,
    }


def thrust_accel(a, drone):
    """Thrust acceleration a + g*e_z: what the drone must supply itself.

    Works with NumPy arrays and CasADi symbols alike (only + and * are used).
    """
    return a + drone["gravity"] * E_Z


def thrust_tilt(a, drone):
    """Angle of a + g*e_z from vertical (rad), NumPy only. a can be (3,) or (n, 3)."""
    f = thrust_accel(np.asarray(a, dtype=float), drone)
    return np.arccos(np.clip(f[..., 2] / np.linalg.norm(f, axis=-1), -1.0, 1.0))


# ---------------------------------------------------------------------------
# Drone state: position, velocity, acceleration at one instant
# ---------------------------------------------------------------------------


def make_state(p, v, a):
    return {"p": np.asarray(p, dtype=float),
            "v": np.asarray(v, dtype=float),
            "a": np.asarray(a, dtype=float)}


def hover_state(p):
    """At rest at position p."""
    return make_state(p, np.zeros(3), np.zeros(3))


if __name__ == "__main__":
    drone = make_drone(v_max=15.0, a_max=30.0)
    start = hover_state([1.0, 1.0, 1.5])
    print("start:", start)
    print("thrust at hover:", thrust_accel(start["a"], drone))
    print("tilt when pushing 8 m/s^2 sideways (deg):",
          round(np.degrees(thrust_tilt([0.0, 8.0, 0.0], drone)), 1))
