from multi_drone_mujoco.plugins.quad_sim import QuadSim
import numpy as np


def simulate_mujoco(controller, x0, t_final, dt_ctrl=0.05, dt_sim=0.001,
                    noise_std=0.0, seed=0):

    """
    Inputs to the simulator: controller, x0, t_final
    Ouputs of the simulator: states visited, inputs, solver info
    Overall idea is to repeat a loop of 'controller decides, simulator moves the drone' until time runs out

    Arguments of simulate_mujoco: controller object, x0 [13 states], t_final [seconds], controller step size, simulator step size

    Clocks:
    Control step dt_ctrl: how often the controller needs to generate a new u. Will set equal to NMPCConfig.dt (0.05 seconds)
    Physics step dt_sim: how finely Mujoco integrates sim forward. Set by QuadSim as sim_freq = 1/dt_sim

    Number of control steps in t_final = t_final/dt_ctrl
    What does sim.run() do with duration? sim.run() uses duration to calculate the number of SIM_steps. Since we're running all the sim steps over the course of one
    time step of the controller, we set duration = dt_ctrl
    The run() function in quad_sim does does n sim-steps into the future for 1 ctrl-step, so the simulate_mujoco only needs one loop which is looping over the number of controller steps
    """

    dt_ctrl = getattr(controller, "dt", dt_ctrl)

    # build QuadSim
    q_sim = QuadSim(sim_freq=int(round(1/dt_sim)), clip=True)

    # calculate the number of control steps
    n_ctrl = int(round(t_final / dt_ctrl))

    x_curr = np.array(x0, dtype=float)
    t = 0.0

    Ts = []
    Xs = []
    Us = []
    T_hold = []
    solve_times = []
    ok = []

    Xs.append(x_curr.copy())
    Ts.append(t)

    rng = np.random.default_rng(seed)

    # closed loop
    for k in range(n_ctrl):
        x_measured = x_curr.copy()

        if noise_std > 0:
            x_measured[0:3] += rng.normal(0, noise_std, 3)
        # get u from the controller
        u = controller.step(x_measured, t)  # Can either return NMPC (4,) one thrust held fpr dt_ctrl or MPCC (n,4) n thrusts, each held for dt_ctrl/n
        info = getattr(controller, "last_info", None) or {}

        solve_times.append(info.get("solve_time", np.nan))
        ok.append(info.get("success", True))
       
        # stack thrusts in shape (n,4) for both controllers
        U = np.atleast_2d(u) 

        # n and the hold time for each row
        n = U.shape[0]
        hold_time = dt_ctrl / n

        # (once) check that the hold time is a whole number of physics steps
        n_phys = hold_time / dt_sim
        if abs(n_phys - round(n_phys)) > 1e-9:
            raise ValueError(f" hold time {hold_time} s is not a whole number "
                             f" of physics steps (dt_sim = {dt_sim} s)")

        for i in range(n):  # hold each row
            # run the sim for one hold with row i
            # hold u for one hold in the simulator and get new x
            times, states = q_sim.run(x_curr, U[i,:], hold_time, return_traj=True)

            x_curr = states[-1]
            
            # logging x and u
            Xs.extend(states[1:])
            Ts.extend(t + times[1:])
            Us.append(U[i,:].copy())
            T_hold.append(t)
            # advance t
            t += hold_time
            
        

    # package the log
    return {'t': np.array(Ts), 'x': np.array(Xs), 'u':np.array(Us),
            't_u': dt_ctrl * np.arange(n_ctrl), 't_hold': np.array(T_hold),
            'solve_time': np.array(solve_times), 'solver_ok': np.array(ok)}
