# Builds the drone and track, runs the planner, prints a summary and plots.

import matplotlib.pyplot as plt
import numpy as np

from drone_parameters_v2 import hover_state, make_drone, thrust_accel, thrust_tilt
from kinematic_planner_v2 import plan_trajectory
from track_v2 import example_track
from visualize_v2 import animate, plot_views

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

drone = make_drone(v_max=15.0, a_max=30.0,
                   tilt_max=np.radians(60),  # None = no tilt limit
                   size=0.3)                 # sets default gate size and clearance
arena, gates, walls = example_track(drone)

ORDER = [4, 2, 3, 1]                       # gate sequence, change freely
START = np.array([1.0, 1.0, 1.5])
start = hover_state(START)

# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------

result = plan_trajectory(drone, arena, gates, ORDER, start,
                         walls=walls,
                         avoid_obstacles=True,    # False = ignore walls and other gates
                         clearance=None,          # None = drone size / 2
                         nodes_per_phase=20,
                         smoothing_weight=1e-4)   # 0 = pure minimum time (may not converge)

print(f"solver status: {result['status']}")
print(f"lap time: {result['lap_time']:.3f} s")
for gid, Ti in zip(result["order"], result["phase_times"]):
    print(f"  segment to gate {gid}: {Ti:.3f} s")

# Summary of the planned motion (from the planner's own nodes and steps)
t = result["t"]
speed = np.linalg.norm(result["v"], axis=1)
thrust = np.linalg.norm(thrust_accel(result["a"], drone), axis=1)
tilt = np.degrees(thrust_tilt(result["a"], drone))
print(f"max speed {speed.max():.2f} m/s, max thrust {thrust.max():.2f} m/s^2, "
      f"max tilt {tilt.max():.1f} deg")

# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

# 3D scene from several camera angles: name -> (elev, azim) in degrees.
VIEWS = {
    "iso": (25, -60),
    "top": (90, -90),
    "side": (0, -90),
}
print("saved", plot_views(result, arena, gates, views=VIEWS))

# Animations take the longest to render. Turn either off with False.
MAKE_GIF = True          # whole track, fixed camera
MAKE_FOLLOW_GIF = False  # camera zoomed in and following the drone
if MAKE_GIF:
    print("saved", animate(result, arena, gates, "flight.gif", fps=20, slow_motion=4.0))
if MAKE_FOLLOW_GIF:
    print("saved", animate(result, arena, gates, "flight_follow.gif",
                           fps=20, slow_motion=4.0, follow=True))

fig, axs = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
axs[0].plot(t, speed)
axs[0].axhline(drone["v_max"], ls="--", color="gray")
axs[0].set_ylabel("speed [m/s]")
axs[1].step(t[:-1], thrust, where="post")   # acceleration is constant over each step
axs[1].axhline(drone["a_max"], ls="--", color="gray")
axs[1].set_ylabel("|a + g e_z| [m/s²]")
axs[2].step(t[:-1], tilt, where="post")
if drone["tilt_max"] is not None:
    axs[2].axhline(np.degrees(drone["tilt_max"]), ls="--", color="gray")
axs[2].set_ylabel("thrust tilt [deg]")
axs[2].set_xlabel("time [s]")
for ax_i in axs:
    for k in result["gate_nodes"]:
        ax_i.axvline(t[k], color="tab:red", lw=0.6)
fig.tight_layout()
fig.savefig("profiles.png", dpi=150, bbox_inches="tight")
print("saved profiles.png")