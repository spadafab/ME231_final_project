# NMPC controller

Tracking NMPC for the quadrotor. It follows the planner trajectory and outputs the four rotor thrusts.

## Model

The state is x = [p, q, v, w] (13 states) and the input is u = [T1, T2, T3, T4]. The state order and torque map are the same as in the CPC planner (`torque_allocation` in `params.json`), and the vehicle parameters are read from `../params.json`.

The reference is the planner position and velocity (CPC `p`, `v`, `tN`, or waypoints flown at a constant speed). The planner inputs are not used; attitude and thrust are left to the NMPC.

The cost penalizes position and velocity tracking error, with small weights on body rates, yaw, thrust and thrust change. The constraints are the initial state, the RK4 dynamics, `0 <= Ti <= rotor_thrust_max` and `|w| <= omega_max`. There are no gate constraints, since the gates are handled by the planner.

It is solved with CasADi + IPOPT (multiple shooting, N = 20, dt = 0.05 s, warm start).

## Usage

From `run_experiment.py`, with the CPC solution:

```python
from nmpc.run import run_nmpc
nmpc_log, nmpc_stats = run_nmpc(pOpt, qOpt, vOpt, wOpt, tNOpt)
```

Or step the controller directly:

```python
ref = nmpc.TrajectoryReference.from_cpc(pOpt, vOpt, tNOpt)
ctrl = nmpc.NMPCTracker(ref)
u = ctrl.step(x, t)    # [T1, T2, T3, T4]
```

## Running

Run everything from the repo root:

```bash
python -m pip install -r nmpc/requirements.txt
python nmpc/examples/cpc_race_track.py
python nmpc/examples/toy_gate_track.py
python nmpc/examples/sweep.py horizon
python -m pytest nmpc/tests -q
```

`cpc_race_track.py` runs the NMPC on `main_result_dyn/main_cpc_solution_dyn.npz`, `toy_gate_track.py` uses a small 4-gate track, and `sweep.py` compares solve time across horizon lengths. Plots and logs are saved in `nmpc/results/`.

## Results

On the current master CPC solution (Dec 10, updated inertia), the NMPC passes 9 of 10 gates (the CPC path itself misses gate 7), with a tracking RMSE of 0.47 m and a mean solve time of 20 ms. The rotors are saturated about 23% of the time because this CPC was solved with collective thrust and torque bounds instead of per-rotor bounds.

## Notes

The CPC path is currently shifted by (2.5, 0, 2.5) to match the gate centers in `common.py`. Once the planner uses the same gate centers, pass `offset=(0, 0, 0)` to `run_nmpc` (or `--offset 0 0 0` to `cpc_race_track.py`).
