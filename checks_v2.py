# Independent checks of a planned point-mass trajectory, separate from the optimizer.
#
# The planner enforces constraints at nodes (and obstacle avoidance on the
# straight segments between them). The real motion between nodes is a
# parabola, so these checks sample it finely and measure the exact distance from
# the point to every obstacle that applies in that phase.

import numpy as np

from drone_parameters_v2 import thrust_accel, thrust_tilt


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


def point_box_distance(p, box):
    """Distance from point p to a box (m). Negative = inside, by that depth."""
    q = box["R"].T @ (p - box["center"])          # point in the box's own frame
    outside = np.abs(q) - box["half_extents"]
    if np.all(outside <= 0):
        return float(outside.max())               # inside: depth to nearest face
    return float(np.linalg.norm(np.maximum(outside, 0.0)))


def check_trajectory(result, drone, arena, samples_per_step=10):
    """Worst-case numbers over the whole flight, sampled between nodes."""
    n_steps = len(result["t"]) - 1
    N = n_steps // len(result["order"])
    times = np.linspace(0.0, result["lap_time"], n_steps * samples_per_step + 1)
    P, V, A, step_idx = sample_trajectory(result, times)
    phase = np.minimum(step_idx // N, len(result["order"]) - 1)

    min_obs, min_obs_t, min_obs_kind = np.inf, None, None
    for i in range(len(times)):
        for obs in result["phase_obstacles"][phase[i]]:
            d = point_box_distance(P[i], obs)
            if d < min_obs:
                min_obs, min_obs_t, min_obs_kind = d, times[i], obs["kind"]

    arena_clear = min((P - arena["lower"]).min(), (arena["upper"] - P).min())
    speed = np.linalg.norm(V, axis=1)
    thrust = np.linalg.norm(thrust_accel(A, drone), axis=1)
    tilt = np.degrees(thrust_tilt(A, drone))

    return {
        "min_obstacle_distance": min_obs,
        "min_obstacle_time": min_obs_t,
        "min_obstacle_kind": min_obs_kind,
        "min_arena_clearance": float(arena_clear),
        "max_speed": float(speed.max()),
        "max_thrust": float(thrust.max()),
        "max_tilt_deg": float(tilt.max()),
        "clearance": result["clearance"],
    }


def print_check(report, drone):
    c = report["clearance"]
    d = report["min_obstacle_distance"]
    if np.isfinite(d):
        flag = "OK" if d >= 0.9 * c else ("below planned clearance" if d > 0 else "COLLISION")
        print(f"closest obstacle ({report['min_obstacle_kind']}): {d * 100:.1f} cm "
              f"at t = {report['min_obstacle_time']:.3f} s  [{flag}, planned {c * 100:.0f} cm]")
    print(f"closest arena boundary: {report['min_arena_clearance'] * 100:.1f} cm")
    print(f"between nodes: max speed {report['max_speed']:.2f} (limit {drone['v_max']}), "
          f"max thrust {report['max_thrust']:.2f} (limit {drone['a_max']}), "
          f"max tilt {report['max_tilt_deg']:.1f} deg")
