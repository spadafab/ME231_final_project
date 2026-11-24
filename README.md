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

