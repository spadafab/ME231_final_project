# ME231_final_project
The project considers:
- A high-level planner
    Inputs:
        - Waypoints and location
        - Drone parameters (dynamic planner)
    Outputs:
        - Order of waypoints
        - Trajectory (dynamic planner)
- A low-level MPC controller:
    Inputs: 
        - Initial state
        - Planner outputs
    Outputs:
        - Thrust outputs

- A simulator
    Refactor an open source simulator.

## Simulator submodule

The project uses [MuJoCo-drones-gym_accel](https://github.com/spadafab/MuJoCo-drones-gym_accel),
forked from [MuJoCo-drones-gym](https://github.com/tau-intelligence/MuJoCo-drones-gym),
as a Git submodule in `MuJoCo-drones-gym_accel/`. From the project root, run
the following command to check out the simulator version pinned by this project:

```sh
git submodule update --init -- MuJoCo-drones-gym_accel
```

## Controller setup

Use Python 3.12 or newer for the pinned dependencies. From this folder, create a virtual environment on the target platform:

```bash
python3 -m venv .venv
```

Activate it on macOS/Linux with `source .venv/bin/activate`, or on Windows PowerShell with `.venv\Scripts\Activate.ps1`. Then install the controller dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -c "import openscvx, numpy, scipy, matplotlib; print('Dependencies OK')"
```

`mpcc/mpcc.py` is a library: `solve()` solves the MPCC over the full horizon and `step()` returns the first input segment (ZOH rotor thrust rates). The bundled `planner_orbit.pkl` supplies the reference, so the planner does not need to run first. CasADi/IPOPT is the default. To use OpenSCvx, pass `solver="openscvx"` to `build_mpcc()`. Run the closed-loop experiment (MPCC + MuJoCo simulator) with `python run_experiment.py` from this folder. To use acados, install [acados v0.5.5 and its Python interface](https://docs.acados.org/installation/index.html), then pass `solver="acados"` to `build_mpcc()` or set `MPCC_SOLVER = "acados"` in `run_experiment.py`.
