# NMPC (Gia)

Tracking NMPC for the 6-DOF quadrotor. Takes the planner trajectory, outputs the 4 rotor thrusts.

Model: x = [p, q, v, w] (13 states), u = [T1, T2, T3, T4]. Same state order and torque map as
the CPC planner (torque_allocation in params.json). No drag. Vehicle parameters from ../params.json.
Reference: position and velocity from the planner (CPC p, v, tN, or waypoints at a constant speed).
Attitude and thrust are left to the NMPC.
Cost: position + velocity tracking, small weights on body rates, yaw, thrust and thrust change.
Constraints: initial state, RK4 dynamics, 0 <= Ti <= rotor_thrust_max, |w| <= omega_max.
No gate constraints (gates are the planner's job).
Solver: CasADi + IPOPT, multiple shooting, N = 20, dt = 0.05 s (1 s horizon), warm start.

In code:
    ref = nmpc.TrajectoryReference.from_cpc(pOpt, vOpt, tNOpt)
    ctrl = nmpc.NMPCTracker(ref)
    u = ctrl.step(x, t)          # [T1, T2, T3, T4]

Run (from the repo root):
    pip install -r nmpc/requirements.txt
    python nmpc/examples/cpc_race_track.py    NMPC on main_result_dyn/main_cpc_solution_dyn.npz
    python nmpc/examples/toy_gate_track.py    4-gate toy track
    python nmpc/examples/sweep.py horizon     solve time vs horizon length
    python -m pytest nmpc/tests -q
Plots and logs go to nmpc/results/.

Race track with the CPC solution on master (Dec 9): 9/10 gates (the CPC path itself misses
gate 7), RMSE 0.48 m, solve time 19 ms mean. Rotors are saturated 25% of the time because that
CPC was solved with collective thrust + torque bounds, not per-rotor bounds.

Note: cpc_race_track.py shifts the CPC path by (2.5, 0, 2.5) to the real gate centers
(common.py). Use --offset 0 0 0 once the CPC is solved with the real centers.
