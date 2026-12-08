# NMPC — waypoint-tracking controller (Gia)

Low-level controller for rows 1 and 3 of the team pipeline:

```
Track layout ─► Planner (kinematic / dynamics) ─► 3D waypoints ─► NMPC ─► T1..T4 ─► Simulator ─► stats
```

The NMPC takes the planner's 3D waypoints and, every control step, solves a
nonlinear optimal-control problem on the full quadrotor model. It outputs the
four rotor thrusts. Fabio's MPCC plugs into the same slot (rows 2 and 4), so
both controllers share the model, the simulator loop and the metrics.

## Quick start

```bash
pip install -r nmpc/requirements.txt
python -m pytest nmpc/tests -q                        # 7 sanity tests (~8 s)
python nmpc/examples/toy_gate_track.py --speed 8      # toy problem + plots
python nmpc/examples/sweep.py horizon                 # solve time vs horizon N
python nmpc/examples/sweep.py speed                   # how fast can NMPC go?
```

Outputs (PNG / CSV / NPZ logs) go to `nmpc/results/`.

## Folder layout

| file | contents |
|---|---|
| `quadrotor.py` | 13-state rigid-body model, parameters, rotor layout, RK4 (CasADi) |
| `reference.py` | `WaypointReference` (waypoints → p_ref(t), v_ref(t)) and `TrajectoryReference` (time-stamped planner output, e.g. CPC) |
| `controller.py` | `NMPC` (the optimisation) and `NMPCTracker` (NMPC + reference, `step(x, t)`) |
| `track.py` | `Gate`, 4-gate toy track, placeholder waypoints, gate-passage check |
| `simulator.py` | closed-loop simulator stand-in + team metrics (`compute_stats`) |
| `examples/` | toy problem and parameter sweeps |
| `tests/` | pytest checks (hover equilibrium, torque map = planner's, CPC reference, convergence, gates) |

## Interface contract (please check before merging)

These conventions match Brittany's dynamics planner (branch `cpc-dyn-planner`,
`utils/common.py` and `dynamic_helper.py`), so a planner state or thrust vector
can be passed to the controller unchanged:

* **State** `x` (13): `[px py pz, qw qx qy qz, vx vy vz, wx wy wz]` (same order as
  `x_dyn = vertcat(p, q, v, w)` in `solve_cpc.py`). World frame is z-up, gravity is
  `[0, 0, -9.81]`, and the quaternion is body→world (Hamilton, scalar first). Body
  rates are in the body frame. Use the slices `nmpc.P, nmpc.Q, nmpc.V, nmpc.W`
  instead of hard-coded indices.
* **Input** `u` (4): rotor thrusts `[T1, T2, T3, T4]` in newtons, `0 ≤ Ti ≤ 7`. The
  torque map is identical to `calc_tau()` in the planner:
  `tau_x = l/√2 (T1+T2−T3−T4)`, `tau_y = l/√2 (−T1+T2+T3−T4)`, `tau_z = c_tau (T1−T2+T3−T4)`.
  A unit test checks this.
* **Planner → controller**, two options:
  * Time-stamped trajectory (dynamics/CPC planner):
    `TrajectoryReference.from_cpc(pOpt, vOpt, tNOpt)`. It accepts `(3, N+1)` or
    `(N+1, 3)` arrays.
  * Waypoints only (kinematic planner): `WaypointReference(waypoints, speed=...)`,
    or pass `times=` if the planner provides timestamps.
* **Controller → simulator:** any object with `step(x, t) -> np.array([T1..T4])`
  (`NMPCTracker` implements it; it also exposes `last_info["solve_time"]`).
* **Vehicle parameters:** the race quad from Romero et al. 2022. Mass is 0.85 kg,
  arm length 0.15 m, J = diag(1, 1, 1.7)·10⁻³ kg m², and each rotor gives up to
  7 N. `c_drag = 0` by default; the planner uses a linear drag `cD`. The planner's
  values are still placeholders, so **we need to agree on one parameter set**
  (see the open questions).

## Optimal-control problem

Horizon N = 20 at dt = 0.05 s (1 s look-ahead), multiple shooting, RK4.

```
min  Σ_k  ‖p_k − p_ref,k‖²_Qp + ‖v_k − v_ref,k‖²_Qv + ‖ω_k‖²_Qω + Q_yaw·q_z,k²
        + R‖u_k − u_hover‖² + R_Δ‖u_k − u_{k−1}‖²
   + terminal: 5·(position + velocity terms)
s.t. x_0 = x_meas,  x_{k+1} = RK4(f, x_k, u_k),  0 ≤ T_i ≤ 7 N,  |ω| ≤ ω_max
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

## Toy-problem results

The track has 4 gates (1 m × 1 m openings) on a loop of about 25 m with 1.5 m
of height change. Waypoints are placeholders (`naive_waypoints`: a point before,
at and after each gate) timed at a constant speed. They will be replaced by
the planners' output.

**Reference speed** (N = 20). Steady state means everything after the first lap:

| ref speed | lap time | gates through opening (3 laps) | RMSE (steady) | mean solve | thrust-saturated |
|---|---|---|---|---|---|
| 4 m/s  | 6.32 s | 12/12 | 0.02 m | 10 ms | 0 % |
| 6 m/s  | 4.21 s | 12/12 | 0.04 m | 10 ms | 1 % |
| 8 m/s  | 3.16 s | 12/12 | 0.04 m | 13 ms | 4 % |
| 10 m/s | 2.53 s | 10/12 (2 misses during take-off lap) | 0.06 m | 24 ms | 14 % |
| 11 m/s | 2.29 s | 10/12 | 0.15 m | 30 ms | 51 % |
| ≥ 12 m/s | — (gates missed) | ≤ 4/12 | > 0.8 m | ~34 ms | ~61 % |

**Horizon length** (8 m/s reference):

| N | 5 | 10 | 15 | 20 | 30 | 40 |
|---|---|---|---|---|---|---|
| mean solve [ms] | 5.0 | 7.7 | 9.9 | 12.4 | 18.8 | 22.3 |
| RMSE [m] | 0.039 | 0.041 | 0.045 | 0.044 | 0.045 | 0.045 |

Exact values vary slightly between runs and machines. CSVs are in `results/`.

**Takeaways:**
1. A tracking NMPC follows a feasible reference very closely (~4 cm at 8 m/s).
   Its lap time is the reference's lap time: **the NMPC cannot be faster than
   the planner**. Lap-time gains must come from the planner, or from MPCC,
   which trades tracking accuracy for progress.
2. Above ~11 m/s on this track the constant-speed reference is no longer
   dynamically feasible. The rotors saturate and the drone cuts corners and
   misses gates. This is where a **dynamics-aware planner** should pay off over
   a kinematic one, which is the comparison in the proposal.
3. With a smooth reference, a longer horizon costs solve time and gives
   essentially no tracking gain. A longer horizon should matter more with
   aggressive time-optimal references, so the sweep should be repeated with
   the real planner outputs.
4. Solve times are with IPOPT and no code generation. A few cold-start solves
   take 100–300 ms (mostly the first one). For a real-time-rate comparison,
   move to acados (SQP-RTI); see below.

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

## Open questions for the meeting

1. **Planner output format:** waypoints only, or waypoints with time stamps or
   velocities? Time stamps from the dynamics planner would make the reference
   time-optimal instead of constant-speed.
2. **Shared simulator:** use `simulator.py` here as the common one, or does
   someone own it? Both MPC and MPCC need the same plant and the same `step(x, t)`.
3. **Vehicle parameters:** agree on one set. NMPC currently uses Romero 2022;
   the planner's `utils/common.py` still has placeholders (m = 1, l = 1,
   Tmax = 10). Ideally there is one shared params file that both import.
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
