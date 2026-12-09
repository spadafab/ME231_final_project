# NMPC — waypoint-tracking controller

Low-level controller for rows 1 and 3 of the team pipeline:

```
Track layout ─► Planner (kinematic / dynamics) ─► 3D waypoints ─► NMPC ─► T1..T4 ─► Simulator ─► stats
```

The NMPC takes the planner's 3D waypoints and, every control step, solves a
nonlinear optimal-control problem on the full quadrotor model. It outputs the
four rotor thrusts. The MPCC plugs into the same slot (rows 2 and 4), so
both controllers share the model, the simulator loop and the metrics.

## Quick start

```bash
pip install -r nmpc/requirements.txt
python -m pytest nmpc/tests -q                        # 8 sanity tests (~6 s)
python nmpc/examples/toy_gate_track.py --speed 8      # toy problem + plots
python nmpc/examples/toy_gate_track.py --track race --speed 15 --laps 2 --approach 2.5
python nmpc/examples/cpc_race_track.py                # track the saved CPC trajectory (needs master's main_result_dyn/)
python nmpc/examples/sweep.py horizon                 # solve time vs horizon N
python nmpc/examples/sweep.py speed                   # how fast can NMPC go?
```

Outputs (PNG / CSV / NPZ logs) go to `nmpc/results/`.

On Windows, if IPOPT fails to load (`Plugin 'ipopt' is not found`), install
`casadi==3.6.7`.

## Common variables

Vehicle parameters and the race track are shared by all planners and
controllers. Do not change them only in this folder.

| what | where | used here as |
|---|---|---|
| Vehicle parameters (mass, inertia, arm length, `c_tau`, rotor thrust limits, body-rate limits, gravity) | `params.json` (repository root) | `QuadParams` defaults, `quadrotor.COMMON` |
| Torque allocation | `params.json` → `torque_allocation` | `QuadParams.allocation_matrix()` (checked by a test) |
| Race track (10 gates, 5 m × 5 m, start point) | `common.py` → `_RAW_GATE_CENTERS`, `GATE_NORMALS` | `track.race_track()`, `track.RACE_START` |

Current values: m = 1 kg, l = 0.15 m, J = diag(4.58, 4.58, 7.5)·10⁻³ kg m²,
0 ≤ Ti ≤ 25 N per rotor (100 N total, thrust-to-weight ≈ 10), |ω| ≤ 10 rad/s.
Drag is not agreed yet, so `c_drag = 0`.

## Folder layout

| file | contents |
|---|---|
| `quadrotor.py` | 13-state rigid-body model, parameters, rotor layout, RK4 (CasADi) |
| `reference.py` | `WaypointReference` (waypoints → p_ref(t), v_ref(t)) and `TrajectoryReference` (time-stamped planner output, e.g. CPC) |
| `controller.py` | `NMPC` (the optimisation) and `NMPCTracker` (NMPC + reference, `step(x, t)`) |
| `track.py` | `Gate`, common race track, 4-gate toy track, placeholder waypoints, gate-passage check |
| `simulator.py` | closed-loop simulator stand-in + team metrics (`compute_stats`) |
| `examples/` | toy problem, CPC trajectory tracking, parameter sweeps |
| `tests/` | pytest checks (hover equilibrium, torque map = `params.json`, CPC reference, convergence, gates) |

## Interface contract (please check before merging)

These conventions match the dynamics (CPC) planner (`solve_cpc.py`,
`dynamic_helper.py`), so a planner state or thrust vector can be passed to the
controller unchanged:

* **State** `x` (13): `[px py pz, qw qx qy qz, vx vy vz, wx wy wz]` (same order as
  `x_dyn = vertcat(p, q, v, w)` in `solve_cpc.py`). World frame is z-up, gravity is
  `[0, 0, -9.81]`, and the quaternion is body→world (Hamilton, scalar first). Body
  rates are in the body frame. Use the slices `nmpc.P, nmpc.Q, nmpc.V, nmpc.W`
  instead of hard-coded indices.
* **Input** `u` (4): rotor thrusts `[T1, T2, T3, T4]` in newtons, `0 ≤ Ti ≤ 25`. The
  torque map is identical to `torque_allocation` in `params.json` and `calc_tau()`
  in the planner:
  `tau_x = l/√2 (T1+T2−T3−T4)`, `tau_y = l/√2 (−T1+T2+T3−T4)`, `tau_z = c_tau (T1−T2+T3−T4)`.
  Unit tests check both.
* **Planner → controller**, two options:
  * Time-stamped trajectory (dynamics/CPC planner):
    `TrajectoryReference.from_cpc(pOpt, vOpt, tNOpt)`. It accepts `(3, N+1)` or
    `(N+1, 3)` arrays.
  * Waypoints only (kinematic planner): `WaypointReference(waypoints, speed=...)`,
    or pass `times=` if the planner provides timestamps.
* **Controller → simulator:** any object with `step(x, t) -> np.array([T1..T4])`
  (`NMPCTracker` implements it; it also exposes `last_info["solve_time"]`).
* **Vehicle parameters:** common variables from `params.json` (see above).
* **State order differs from `common.py`:** `common.py` uses `[p, v, q, ω]`, this
  code (and the CPC planner) uses `[p, q, v, ω]`. Convert when exchanging full
  state vectors with the MPCC until the order is agreed.

## Optimal-control problem

Horizon N = 20 at dt = 0.05 s (1 s look-ahead), multiple shooting, RK4.

```
min  Σ_k  ‖p_k − p_ref,k‖²_Qp + ‖v_k − v_ref,k‖²_Qv + ‖ω_k‖²_Qω + Q_yaw·q_z,k²
        + R‖u_k − u_hover‖² + R_Δ‖u_k − u_{k−1}‖²
   + terminal: 5·(position + velocity terms)
s.t. x_0 = x_meas,  x_{k+1} = RK4(f, x_k, u_k),  0 ≤ T_i ≤ 25 N,  |ω| ≤ ω_max
```

**Objective-function decision (for discussion):**
* The planners only give positions, so the NMPC tracks **position and velocity**.
  The velocity comes from the spline derivative. Attitude is left free: the
  optimiser chooses the tilt it needs to produce the acceleration, which is
  what lets it fly aggressively.
* `Q_yaw` keeps the heading near zero. Without it yaw is unobservable from the
  cost and drifts.
* `R_Δ` (input-rate penalty) removes chattering between solves. `R` keeps
  thrusts near hover when tracking is easy.
* Weights live in `NMPCConfig`.

## Results (common vehicle parameters)

Waypoints are placeholders (`naive_waypoints`: a point before, at and after
each gate) timed at a constant speed. They will be replaced by the planners'
output. Steady state means everything after the first lap.

**Toy track** (4 gates, 1 m × 1 m openings, ~25 m loop, 1.5 m height change), N = 20:

| ref speed | lap time | gates through opening (3 laps) | RMSE (steady) | mean solve | thrust-saturated |
|---|---|---|---|---|---|
| 4 m/s  | 6.32 s | 12/12 | 0.02 m | 18 ms | 0 % |
| 8 m/s  | 3.16 s | 12/12 | 0.05 m | 19 ms | 0 % |
| 12 m/s | 2.11 s | 11/12 (miss during take-off lap) | 0.07 m | 20 ms | 1 % |
| 16 m/s | 1.58 s | 10/12 (misses during take-off lap) | 0.09 m | 15 ms | 1 % |
| 18 m/s | 1.40 s | 10/12 | 0.11 m | 15 ms | 6 % |
| 20 m/s | — (gate missed) | 9/12 | 0.25 m | 34 ms | 55 % |

**Horizon length** (toy track, 8 m/s reference):

| N | 5 | 10 | 15 | 20 | 30 | 40 |
|---|---|---|---|---|---|---|
| mean solve [ms] | 5.1 | 7.9 | 10.1 | 11.3 | 17.7 | 23.5 |
| RMSE [m] | 0.041 | 0.043 | 0.047 | 0.046 | 0.047 | 0.047 |

**Race track** (common 10-gate track, 2 laps, `--approach 2.5`), N = 20:

| ref speed | lap time | RMSE (steady) | mean solve |
|---|---|---|---|
| 10 m/s | 42.84 s | 0.03 m | 16 ms |
| 15 m/s | 28.56 s | 0.07 m | 17 ms |
| 20 m/s | 21.42 s | 0.17 m | 18 ms |

On the race track every gate is passed through its opening. After gate 7 the
placeholder reference passes 0.3 m outside the frame of gate 6 on its way to
gate 8, which `gate_crossings` reports as a miss of gate 6. This is a
reference (planner) issue, not a tracking error.

**CPC trajectory** (`cpc_race_track.py`, saved CPC solution on master, one pass
start → gate 9, 8.27 s, up to 68 m/s):

* The CPC was solved with `_RAW_GATE_CENTERS` as gate centers, without the
  (2.5, 0, 2.5) offset that gives the real centers. The script shifts the whole
  path by this offset (same for every gate, position-independent dynamics).
* NMPC passes 9/10 gates through the opening, RMSE 0.48 m, mean solve 31 ms,
  rotors saturated 25 % of the time (expected for a time-optimal reference).
* Gate 7 is missed by the CPC path itself: it reaches the gate and turns back,
  since the CPC does not constrain the crossing direction.
* The error spike just before the end comes from the reference stopping at tN.

Exact values vary slightly between runs and machines. CSVs are in `results/`.

**Takeaways:**
1. A tracking NMPC follows a feasible reference very closely (a few cm).
   Its lap time is the reference's lap time: **the NMPC cannot be faster than
   the planner**. Lap-time gains must come from the planner, or from MPCC,
   which trades tracking accuracy for progress.
2. When the constant-speed reference stops being dynamically feasible (about
   20 m/s on the toy track), the rotors saturate and the drone cuts corners and
   misses gates. This is where a **dynamics-aware planner** should pay off over
   a kinematic one, which is the comparison in the proposal.
3. With a smooth reference, a longer horizon costs solve time and gives
   essentially no tracking gain. A longer horizon should matter more with
   aggressive time-optimal references, so the sweep should be repeated with
   the real planner outputs.
4. Solve times are with IPOPT and no code generation. A few solves take
   100–400 ms. For a real-time-rate comparison, move to acados (SQP-RTI);
   see below.

## Research notes: implementation options

| option | what it is | pros | cons |
|---|---|---|---|
| **CasADi + IPOPT** (used here) | symbolic NLP + interior point | one `pip install`, readable, easy to change cost/constraints | ~5–30 ms/solve, not real-time optimised |
| CasADi `sqpmethod` + `qrqp` | SQP | same code (`NMPCConfig(solver="sqp")`) | less robust here, needs tuning |
| **acados** (proposal link) | generated C code, SQP-RTI, HPIPM | ~1 ms/solve, used by Romero et al. | C build step; harder to install on Windows |
| OpenSCvx (proposal link) | successive convexification for trajectory optimisation | handles free final time and gate constraints | built for planning (offline), not a fast feedback controller |

Plan: keep CasADi for development and comparisons. If solver time becomes a
reported metric, port the same model and cost to acados (the CasADi
expressions can be reused directly).

## Open questions

1. **Planner output format:** waypoints only, or waypoints with time stamps or
   velocities? Time stamps from the dynamics planner would make the reference
   time-optimal instead of constant-speed.
2. **Shared simulator:** use `simulator.py` here as the common one, or another
   one? Both MPC and MPCC need the same plant and the same `step(x, t)`.
3. **State vector order and drag:** still open in the common variables
   (`[p, q, v, ω]` here vs `[p, v, q, ω]` in `common.py`).
4. **Gate constraints in the NMPC:** currently the controller only tracks
   waypoints and relies on the planner for gate clearance. Adding gate
   corridor constraints near each gate is possible if needed.
5. **Time-based vs progress-based reference:** if the drone falls behind, a
   time-indexed reference makes it chase. MPCC avoids this by design, which is
   worth highlighting in the comparison.

## References
* A. Romero, S. Sun, P. Foehn, D. Scaramuzza, *Model Predictive Contouring
  Control for Time-Optimal Quadrotor Flight*, IEEE T-RO 38(6), 2022.
* acados: https://docs.acados.org · OpenSCvx: https://openscvx.github.io/OpenSCvx/
* CasADi: https://web.casadi.org
