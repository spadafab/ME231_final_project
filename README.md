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

