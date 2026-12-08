# Builds the drone and track, runs the planner, prints a summary and plots.

import matplotlib.pyplot as plt
import numpy as np

from Old.drone_parameters import hover_state, make_drone
from Old.kinematic_planner import plan_trajectory
from Old.track import example_track, get_gate
from Old.visualize import animate, plot_views

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

drone = make_drone(v_max=15.0, a_max=30.0,
                   tilt_max=np.radians(60), tilt_rate_max=np.radians(360))
arena, gates = example_track(drone)

ORDER = [4, 2, 3, 1]                       # gate sequence
START = np.array([1.0, 1.0, 1.5])

first_gate = get_gate(gates, ORDER[0])
to_gate = first_gate["center"] - START
start_yaw = np.arctan2(to_gate[1], to_gate[0])  # face the first gate
start = hover_state(START, drone, yaw=start_yaw)

# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------

result = plan_trajectory(drone, arena, gates, ORDER, start,
                         nodes_per_phase=20,
                         smoothing_weight=1e-4,   # 0 = pure minimum time
                         fallback_yaw=start_yaw)

print(f"solver status: {result['status']}")
print(f"lap time: {result['lap_time']:.3f} s")
for gid, Ti in zip(result["order"], result["phase_times"]):
    print(f"  segment to gate {gid}: {Ti:.3f} s")

speed = np.linalg.norm(result["v"], axis=1)
thrust = np.linalg.norm(result["a"] + drone["gravity"] * np.array([0, 0, 1]), axis=1)
tilt = np.degrees([np.arccos(np.clip(R[2, 2], -1, 1)) for R in result["R"]])
print(f"max speed {speed.max():.2f} m/s, max thrust accel {thrust.max():.2f} m/s^2, "
      f"max tilt {tilt.max():.1f} deg")

# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

# 3D scene from several camera angles: name -> (elev, azim) in degrees.
# Add or change entries to get other viewpoints.
VIEWS = {
    "iso": (25, -60),
    "top": (90, -90),
    "side": (0, -90),
}
print("saved", plot_views(result, drone, arena, gates, views=VIEWS))

# Animation. Set MAKE_GIF = False to skip it (it takes the longest).
MAKE_GIF = True
if MAKE_GIF:
    print("saved", animate(result, drone, arena, gates, "flight.gif",
                           fps=30, slow_motion=4.0, view=(25, -60)))
    print("saved", animate(result, drone, arena, gates, "flight_follow.gif",
                           fps=30, slow_motion=4.0, view=(25, -60), follow=True))

t = result["t"]
fig2, axs = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
axs[0].plot(t, speed)
axs[0].axhline(drone["v_max"], ls="--", color="gray")
axs[0].set_ylabel("speed [m/s]")
axs[1].plot(t, thrust)
axs[1].axhline(drone["a_max"], ls="--", color="gray")
axs[1].set_ylabel("|a + g e_z| [m/s²]")
axs[2].plot(t, tilt)
axs[2].axhline(np.degrees(drone["tilt_max"]), ls="--", color="gray")
axs[2].set_ylabel("tilt [deg]")
axs[2].set_xlabel("time [s]")
for ax_i in axs:
    for k in result["gate_nodes"]:
        ax_i.axvline(t[k], color="tab:red", lw=0.6)
fig2.tight_layout()
fig2.savefig("profiles.png", dpi=150, bbox_inches="tight")
print("saved profiles.png")
