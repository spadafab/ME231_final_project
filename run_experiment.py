from nmpc import NMPCTracker, compute_stats
from simulate_mujoco import simulate_mujoco
from MPCCTracker import MPCCTracker
from test_trajectories import LOADERS
import numpy as np

# LOADERS = {"setpoint": load_setpoint, "toy": load_toy_track, "cpc": load_cpc}


# FOR NMPC
# CASE = "cpc"
# ref, x0, gates, t_final = LOADERS[CASE]()
# nmpc_tracker = NMPCTracker(ref)
# nmpc_tracker.reset(x0)

# # closed loop with the MuJoCo plant
# log = simulate_mujoco(nmpc_tracker, x0, t_final=t_final + 1.0)

# if gates is None:   # setpoint case: just check the final error
#     print("final position error [m]:", np.linalg.norm(log["x"][-1, 0:3] - ref.p))
# else:
#     stats, events = compute_stats(log, gates, reference=ref)
#     for k, v in stats.items():
#         print(f"{k:28s} {v}")

# #### replay the simulation
# from replay import replay
# replay(log, f"results/{CASE}_follow.gif",   gates=gates, ref=ref)
# replay(log, f"results/{CASE}_overview.gif", gates=gates, ref=ref, view="overview")

# FOR MPCC
ref, x0, gates, t_final = LOADERS["cpc_mpcc"]()
tracker = MPCCTracker(ref)
tracker.reset(x0)
log = simulate_mujoco(tracker, x0, t_final=2.0)        # short runs for now
from replay import replay
replay(log, "results/cpc_mpcc_follow.gif", gates=gates, ref=ref["traj"])