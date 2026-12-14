# solve_cpc_nodrag: copy of solve_cpc_hint8.py without the linear drag term, plus a speed limit.
# Warm-started from the hint8 solution; drag is removed in stages (CD_SCHEDULE) so every
# solve starts close to a feasible point. All outputs go to results_nodrag/.
# Run with:  python solve_cpc_nodrag.py
import casadi as ca
from utils.constants import *
import dynamic_helper     # calc_v_rate reads dynamic_helper.cD; solve_cpc() replaces it with
                          # an opti parameter so drag can be stepped down between solves

# drag coefficient per stage: each solve warm-starts the next (a homotopy from the hint8
# dynamics to no drag). cD here is the original value from utils.constants (~0.995).
CD_SCHEDULE = [0.0]
EPS = 1e-4                # gate complementarity tolerance; the hint8 warm start already meets it
import numpy as np
import time
import os
dtol = 2.5
####### CONSTRUCT P_GUESS ##################################################################################
# define k_gate as a time variable. It's a list of M node indices saying
# at which node you guess each gate gets passed. Only an initial guess
# the optimizer is free to move the passing times with CPC

# loop over the M gates, j+1/M is the fraction of the way through the lap at which j is reached
# do +1 so the first gate isn't at fraction 0 which is where the start is. N converts the fraction
# into a node index. round() converts to integer and min caps the index at N-1.

def build_initial_guess(approach=3.0):
    """Initial guess for p, v, mu, prog and tN that passes every gate in its direction.

    The guessed path is straight lines through these knots:
        start,  c0 - a*d0, c0, c0 + a*d0,  c1 - a*d1, c1, c1 + a*d1,  ...
    (c_j = P_w[:, j] gate center, d_j = D_w[:, j] direction of travel, a = approach [m]),
    so the path crosses each gate along d_j, and the hairpins (gates 2->3, 6->7)
    become loops. Nodes are spread along the path in proportion to distance
    (constant speed), and tN is scaled by the path length.
    """
    # knots: start, then (approach, center, exit) for every gate   -> (npos, 1 + 3M)
    knots = [x0[:npos]]
    for j in range(M):
        c, d = P_w[:, j], D_w[:, j]
        knots += [c - approach * d, c, c + approach * d]
    knot_pos = np.column_stack(knots)

    # node "position" of each knot, proportional to the distance along the path
    seg = np.linalg.norm(np.diff(knot_pos, axis=1), axis=0)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    knot_nodes = cum / cum[-1] * N                  # fractional node index of each knot

    # node index at which gate j is passed: its center knot (index 2 + 3j)
    k_gate = [min(int(round(knot_nodes[2 + 3 * j])), N - 1) for j in range(M)]

    # snap each center knot onto its (integer) pass node, so the guess is exactly at the
    # gate center at node k_gate[j] and before the gate plane at node k_gate[j]-1; this
    # satisfies the gate-plane crossing constraints in solve_cpc(). (Without the snap,
    # rounding can put the pass node just before the plane.) Neighbouring knots are
    # ~3 m (several nodes) away, so the knot order is unchanged.
    for j in range(M):
        knot_nodes[2 + 3 * j] = k_gate[j]

    # path and velocity guess
    nodes = np.arange(N + 1)
    p_guess = np.vstack([np.interp(nodes, knot_nodes, knot_pos[i, :]) for i in range(npos)])

    # the old guess went straight from gate center to gate center; keep the same
    # average speed on the longer path by scaling tN_guess with the path length
    L_straight = np.sum(np.linalg.norm(np.diff(np.column_stack([x0[:npos], P_w]), axis=1), axis=0))
    tN_g = tN_guess * cum[-1] / L_straight
    v_guess = np.gradient(p_guess, tN_g / N, axis=1)

    # mu: 1 at the node where each gate is passed
    mu_guess = np.zeros((M, N))
    for j, kj in enumerate(k_gate):
        mu_guess[j, kj] = 1.0

    # progress: 1 until gate j is passed, 0 from the node after
    prog_guess = np.ones((M, N + 1))
    for j, kj in enumerate(k_gate):
        prog_guess[j, kj + 1:] = 0.0

    return {"p": p_guess, "v": v_guess, "mu": mu_guess, "prog": prog_guess,
            "tN": tN_g, "k_gate": k_gate, "knot_pos": knot_pos}

# Warm start: path to a saved solution (.npz from an earlier run) to start IPOPT from,
# or None to use the straight-line guess from build_initial_guess().
# It can have a different N: everything is resampled onto the current N.
# WARM_START = os.path.join(os.path.dirname(os.path.abspath(__file__)),
#                           'results', 'cpc_solution_N500_11p98.npz')
WARM_START = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          'results_nodrag_dtol1.5', 'cpc_solution.npz')   ### SOLVE_CPC_HINT8 ###: loop cut out by make_noloop_guess.py

def load_warm_start(path):
    """Load a saved CPC solution and resample it onto the current N nodes.

    States (p, q, v, w) are interpolated in normalized time tau = t/tN in [0, 1];
    inputs u (one per interval) are interpolated at the interval midpoints.
    mu is resampled by moving each old node's mass to the nearest new node, so each
    gate still sums to 1, and prog is rebuilt from mu so prog[k+1] = prog[k] - mu[k]
    holds exactly. Returns the same keys as build_initial_guess() plus q, w, u.
    """
    d = np.load(path)
    N_old = d["mu"].shape[1]
    tau_old = np.linspace(0, 1, N_old + 1)            # old node times / tN
    tau_new = np.linspace(0, 1, N + 1)                 # new node times / tN

    def resample(X, t_old, t_new):                     # row-wise linear interpolation
        return np.vstack([np.interp(t_new, t_old, row) for row in X])

    p_ws = resample(d["p"], tau_old, tau_new)
    v_ws = resample(d["v"], tau_old, tau_new)
    w_ws = resample(d["w"], tau_old, tau_new)
    q_ws = resample(d["q"], tau_old, tau_new)
    q_ws /= np.linalg.norm(q_ws, axis=0, keepdims=True)   # interpolation shrinks the norm

    mid_old = (tau_old[:-1] + tau_old[1:]) / 2         # input u[k] acts over [t_k, t_k+1]
    mid_new = (tau_new[:-1] + tau_new[1:]) / 2
    u_ws = resample(d["u"], mid_old, mid_new)

    # mu: move the mass at old node k to new node round(k * N / N_old)
    mu_ws = np.zeros((M, N))
    for k_old in range(N_old):
        k_new = min(int(round(k_old * N / N_old)), N - 1)
        mu_ws[:, k_new] += np.maximum(d["mu"][:, k_old], 0.0)

    # prog from mu: starts at 1, drops by mu at every node
    prog_ws = np.ones((M, N + 1))
    prog_ws[:, 1:] = 1.0 - np.cumsum(mu_ws, axis=1)

    print(f"Warm start from {path}: N {N_old} -> {N}, tN = {float(d['tN']):.3f} s")
    return {"p": p_ws, "v": v_ws, "q": q_ws, "w": w_ws, "u": u_ws,
            "mu": mu_ws, "prog": prog_ws, "tN": float(d["tN"])}

def gate_bar_corners(center, normal, half_w=2.5, half_h=2.5, th=0.05, dp=0.05):
    """Return a list of 4 bars; each bar = (center (3,), corners(8,3))"""
    n = np.asarray(normal, float)
    lat = np.array([-n[1], n[0], 0.0])  # sideways in the gate plane
    up = np.array([0.0, 0.0, 1.0])
    R = np.column_stack([n, lat, up])   # box axes (box's version of x,y,z unit vectors)
    bars = []

    top_box_center = center + (half_h + th/2) * up
    bottom_box_center = center - (half_h + th/2) * up
    left_box_center = center - (half_w + th/2) * lat
    right_box_center = center + (half_w + th/2) * lat

    bar_offsets = np.array([
                    [-dp/2, -half_w, +th/2],
                    [-dp/2, +half_w, +th/2],
                    [-dp/2, -half_w, -th/2],
                    [-dp/2, +half_w, -th/2],
                    [dp/2, -half_w, +th/2],
                    [dp/2, +half_w, +th/2],
                    [dp/2, -half_w, -th/2],
                    [dp/2, +half_w, -th/2],
                ])
    post_offsets = np.array([
                    [-dp/2, +th/2, -half_h-th],
                    [-dp/2, +th/2, +half_h+th],
                    [-dp/2, -th/2, -half_h-th],
                    [-dp/2, -th/2, +half_h+th],
                    [dp/2, +th/2, -half_h-th],
                    [dp/2, +th/2, +half_h+th],
                    [dp/2, -th/2, -half_h-th],
                    [dp/2, -th/2, +half_h+th],
                ])
    
    corners_top = top_box_center + bar_offsets @ R.T
    corners_bottom = bottom_box_center + bar_offsets @ R.T
    corners_left = left_box_center + post_offsets @ R.T
    corners_right = right_box_center + post_offsets @ R.T

    bars = [(top_box_center, corners_top), (bottom_box_center, corners_bottom),
                (left_box_center, corners_left), (right_box_center, corners_right)]

    return bars

def gate_panel_corners(center, normal, half_w=2.5, half_h=2.5, dp=0.05):
    """The gate opening as a thin box: returns (8,3) corners."""
    n = np.asarray(normal, float)
    lat = np.array([-n[1], n[0], 0.0])  # sideways in the gate plane
    up = np.array([0.0, 0.0, 1.0])
    R = np.column_stack([n, lat, up])   # box axes (box's version of x,y,z unit vectors)

    offsets = np.array([
                    [-dp/2, -half_w, +half_h],
                    [-dp/2, +half_w, +half_h],
                    [-dp/2, -half_w, -half_h],
                    [-dp/2, +half_w, -half_h],
                    [dp/2, -half_w, +half_h],
                    [dp/2, +half_w, +half_h],
                    [dp/2, -half_w, -half_h],
                    [dp/2, +half_w, -half_h],
                ])
    return center + offsets @ R.T

def solve_cpc(warm_start=WARM_START):
    print(f"N = {N}")
    print(f"gates made foe less than {gate_plane_dist} meters, used to be 15m")
    ####### INITIAL GUESS (passes every gate in its direction of travel) ###########################
    # warm start from a saved solution if one is given and exists, else the straight-line guess.
    # p_guess also decides which bars get separating planes (bars within 15 m of p_guess),
    # so a warm start puts the planes where the solution actually flies.
    if warm_start is not None and os.path.exists(warm_start):
        guess = load_warm_start(warm_start)
    else:
        if warm_start is not None:
            print(f"Warm start file {warm_start} not found, using the straight-line guess")
        guess = build_initial_guess()
    p_guess, v_guess = guess["p"], guess["v"]
    mu_guess, prog_guess = guess["mu"], guess["prog"]
    tN_g = guess["tN"]

    ####### DEFINE OPTI, VARIABLES, AND COST FUNCTION ####################################################################
    # define the modeller
    opti = ca.Opti()

    # drag as a parameter: set before the dynamics constraints are built, so rk4_step_dyn ->
    # calc_v_rate uses it; its value is set per stage in the solve loop (CD_SCHEDULE)
    cD_par = opti.parameter()
    dynamic_helper.cD = cD_par

    # define the optimization variables
    p = opti.variable(npos, N+1)
    q = opti.variable(nq, N+1)
    v = opti.variable(nv, N+1)
    w = opti.variable(nw, N+1)
    u = opti.variable(n_input, N)
    prog = opti.variable(n_prog, N+1)
    mu = opti.variable(n_prog, N) # this is the variable for progress change, used to update progress
    # nu = opti.variable(n_prog, N)
    tN = opti.variable(1) #tN is also an optimization variable
    x_init = opti.parameter(13)
    eps = opti.parameter()

    opti.set_value(x_init, x0)

    # define time step
    dt = tN/N

    # define the cost function
    cost = tN # yeah...that's it. Want to minimize tN
    opti.minimize(cost)

    x_dyn = ca.vertcat(p, q, v, w)
   ##################### DEFINE CONSTRAINTS ########################################################################
    
    ################### DYNAMICS CONSTRAINTS #######################################################################
    #initial state constraint
    opti.subject_to(x_dyn[:,0] == x_init)

    # initial progress constraint
    opti.subject_to(prog[:,0] == np.full(n_prog, 1))

    # final progress constraint
    opti.subject_to(prog[:,N] == np.zeros((n_prog,1)))

    # add lower bound for tN
    opti.subject_to(tN >= 1)

    for k in range(0,N):
        # satisfy drone dynamics
        opti.subject_to(x_dyn[:,k+1] == x_dyn[:,k] + dt * dynamic_helper.rk4_step_dyn(x_dyn[:,k], u[:,k], dt))

        # limits on thrusts
        opti.subject_to(opti.bounded(np.full(n_input, Tmin), u[:,k], np.full(n_input, Tmax)))

        # satisfy progress evolution dynamics
        opti.subject_to(prog[:,k+1] == prog[:,k] - mu[:,k])

        # bounds on omega
        opti.subject_to(opti.bounded(-wmax, w[:,k], wmax))


        # quaternion norm constraint, RK4 doesn't preserve norm
        # opti.subject_to(ca.sumsqr(q[:,k]) == 1)

        # speed ||v_k||, smoothed so its derivative exists at v = 0 (the drone starts at rest)
        speed_k = ca.sqrt(ca.sumsqr(v[:,k]) + 1e-4)

        opti.subject_to(ca.sumsqr(v[:,k]) <= vmax**2) # DIFFERENCE BETWEEN THIS AND HINT8

        # for each waypoint/gate
        for j in range(0, M):

            # satisfy the complementarity constraint
            opti.subject_to(mu[j,k] * (ca.sumsqr(p[:,k] - P_w[:,j]) - dtol**2) <= eps)

            # gate direction: where gate j is passed (mu[j,k] > 0), the angle between the
            # velocity and the gate's direction of travel D_w[:,j] is at most theta_max_gate:
            #   D_w[:,j] . v_k >= cos(theta_max_gate) * ||v_k||
            opti.subject_to(mu[j,k] * (np.cos(theta_max_gate)*speed_k - ca.dot(D_w[:,j], v[:,k])) <= eps)

            # gate plane crossing: the direction constraint alone has a loophole: v = 0
            # satisfies D_w . v >= 0, and the dtol ball does not require crossing the gate
            # plane, so the solver could fly up to a gate, stop 0.7 m from its center and
            # leave (it did this at gate 7). These two constraints require the drone to
            # actually cross the gate plane, forwards, between nodes k-1 and k.
            #
            # Signed distance from gate j's plane: D_w[:,j] . (p - P_w[:,j])
            #   < 0 : before the gate (approach side)      > 0 : past the gate (exit side)
            #
            # (a) at the passing node k, the drone is at or past the plane:
            #       D_w . (p_k - c) >= 0      <=>   mu * ( -D_w . (p_k - c) ) <= eps
            opti.subject_to(mu[j,k] * (-ca.dot(D_w[:,j], p[:,k] - P_w[:,j])) <= eps)

            # ensure that the progress change is always positive
            opti.subject_to(mu[j,k] >= 0)

            # ensure that previous progress is less than future progress, progress sequence constraint
            if j < M-1:
                opti.subject_to(prog[j, k] <= prog[j + 1, k])

    ############ GATE CONSTRAINTS ########################################################################################
    all_bars = [b for j in range(M) for b in gate_bar_corners(P_w[:,j], D_w[:,j])]
    clearance = 0.25    # drone radius
    planes = []
    for k in range(N):
        for bc, corners in all_bars:
            if np.linalg.norm(p_guess[:,k] - bc) <= gate_plane_dist:
                s = opti.variable(3)
                b = opti.variable()
                opti.subject_to(ca.sumsqr(s) <= 1)
                opti.subject_to(ca.dot(s, p[:,k]) <= b)
                opti.subject_to(ca.dot(s, p[:,k+1]) <= b)
                opti.subject_to(ca.mtimes(ca.DM(corners), s) >= b + clearance)
                planes.append((k, bc, s, b))

    BIG = 10
    lag = 3
    panel_planes = []
    for j in range(M):
        corners = gate_panel_corners(P_w[:,j], D_w[:,j])
        for k in range(lag, N):
            if np.linalg.norm(p_guess[:,k] - P_w[:,j]) <= 5:
                s = opti.variable(3)
                b = opti.variable()
                opti.subject_to(ca.sumsqr(s) <= 1)
                opti.subject_to(ca.dot(s, p[:,k]) <= b)
                opti.subject_to(ca.dot(s, p[:,k+1]) <= b)
                # relaxed by BIG while gate j is not yet passed (prog = 1), enforced once
                # it is passed (prog = 0); lag nodes later, so the drone can get clear first
                opti.subject_to(ca.mtimes(ca.DM(corners), s) >= b + clearance - BIG * prog[j, k - lag]**2)
                panel_planes.append((k, P_w[:,j], s, b))

    ### SOLVE_CPC_HINT8 ###
    # Temporary hint: gate 8 must be passed on the FIRST approach (no mu after HINT_NODE),
    # so the solver cannot use the loop around gate 8. HINT_NODE is 30 nodes (~0.4 s) after
    # the node where the warm start passes gate 8 (~728 for the no-loop guess at N = 800).
    HINT_NODE = int(np.argmax(mu_guess[8])) + 30
    opti.subject_to(mu[8, HINT_NODE:] == 0)

    ############# DEFINE SOLVER AND SET INITIAL GUESSES ##################################################################
    # Solve
    # opti.solver('ipopt', {'print_time':False, 'expand':True},
    #             {'print_level':5, 'max_iter':3000, 'mu_strategy':'adaptive'})

    opti.solver('ipopt', {'print_time':False, 'expand':True},
                {'print_level':5, 'max_iter':1500, 
                'mu_strategy':'monotone', 'acceptable_tol':1e-3, 'acceptable_iter':5,
                # warm start: small barrier that only decreases (monotone), and no pushing of
                # the starting point away from its bounds
                'mu_init':1e-4, 'bound_push':1e-6, 'bound_frac':1e-6})  #'max_cpu_time': 7200,


    # set initial guesses
    opti.set_initial(p, p_guess)
    opti.set_initial(mu, mu_guess)
    opti.set_initial(prog, prog_guess)
    opti.set_initial(q, np.tile(q_guess, (1, N+1)))
    opti.set_initial(u, np.tile(u_guess.reshape(-1,1), (1,N)))
    opti.set_initial(tN, tN_g)
    opti.set_initial(v, v_guess)
    if "q" in guess:                    # warm start: also use its attitude, rates and thrusts
        opti.set_initial(q, guess["q"])
        opti.set_initial(w, guess["w"])
        opti.set_initial(u, guess["u"])

    for k, bc, s, b in planes:
        mid = (p_guess[:,k] + p_guess[:,k+1])/2
        s0 = (bc - mid)/np.linalg.norm(bc - mid)
        b0 = np.dot(s0, (bc + mid)/2)
        opti.set_initial(s, s0)
        opti.set_initial(b, b0)

    for k, bc, s, b in panel_planes:
        mid = (p_guess[:,k] + p_guess[:,k+1])/2
        s0 = (bc - mid)/np.linalg.norm(bc - mid)
        b0 = np.dot(s0, (bc + mid)/2)
        opti.set_initial(s, s0)
        opti.set_initial(b, b0)
        

    ############### SOLVE THE OPTIMIZATION PROBLEM ######################################################################
    solved = False
    sol = None
    try:
        tic = time.perf_counter()
        opti.set_value(eps, EPS)
        for c in CD_SCHEDULE:                     # removes the drag step by step
            print(f"Currently at cD = {c:.4f} (eps = {EPS:g})")
            opti.set_value(cD_par, c)
            sol = opti.solve()
            toc = time.perf_counter()

            # save this stage's solution right away, so a crash or Ctrl+C in a later
            # (tighter) stage can't lose it; reload with np.load('results/cpc_eps_<e>.npz')
            stage_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results_nodrag_dtol2.5')
            os.makedirs(stage_dir, exist_ok=True)
            stage_path = os.path.join(stage_dir, f'cpc_cD_{c:.3f}.npz')
            np.savez(stage_path, p=sol.value(p), q=sol.value(q), v=sol.value(v),
                     w=sol.value(w), u=sol.value(u), prog=sol.value(prog), mu=sol.value(mu),
                     tN=sol.value(tN), eps=EPS, cD=c, P_w=P_w, dtol=dtol)
            print(f"cD = {c:.4f} solved: tN = {sol.value(tN):.3f} s ({toc - tic:.1f} s so far), saved to {stage_path}")

            opti.set_initial(sol.value_variables())     # warm start the next, lower-drag solve
            opti.set_initial(opti.lam_g, sol.value(opti.lam_g))   # warm start the duals too
        solved = True
        

    # RuntimeError: IPOPT failed (infeasible, max_iter, ...)
    # KeyboardInterrupt: you pressed Ctrl+C (CasADi raises KeyboardInterrupt, not RuntimeError);
    # either way, show the debug info and keep the last eps stage that did solve
    except (RuntimeError, KeyboardInterrupt) as err:
        print('Solve failed: ', (str(err).splitlines() or ['stopped with Ctrl+C'])[0])
        try:
            st = opti.stats()
            dbg_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results_nodrag_dtol2.5', 'debug')
            os.makedirs(dbg_dir, exist_ok=True)

            # the violation list can be thousands of lines: write it to a file instead of
            # the terminal, so the status lines below stay visible
            import contextlib
            infeas_path = os.path.join(dbg_dir, 'infeasibilities.txt')
            with open(infeas_path, 'w') as fh, contextlib.redirect_stdout(fh):
                opti.debug.show_infeasibilities(1e-4)   # only constraints violated by more than 1e-4
            print(f"Constraint violations (> 1e-4) written to {infeas_path}")
            print("IPOPT status: ", st['return_status'], "| iterations: ", st['iter_count'])
            print("tN at stop: ", opti.debug.value(tN))

            # save the last iterate (absolute path, so it works from any working directory)
            np.savez(os.path.join(dbg_dir, 'cpc_debug_dyn2.npz'),
                    p=opti.debug.value(p), q=opti.debug.value(q), v=opti.debug.value(v),
                    w=opti.debug.value(w), u=opti.debug.value(u), prog=opti.debug.value(prog),
                    mu=opti.debug.value(mu), tN=opti.debug.value(tN), P_w=P_w, dtol=dtol)
        except RuntimeError:
            print("IPOPT never started (there is a setup error)")

        if sol is not None:                             # an earlier, looser episode step did solve
            print("Keeping the last successful solve")
            solved = True
            

    if solved:
        pOpt = sol.value(p).reshape(p.shape)
        qOpt = sol.value(q).reshape(q.shape)
        vOpt = sol.value(v).reshape(v.shape)
        wOpt = sol.value(w).reshape(w.shape)
        uOpt = sol.value(u).reshape(u.shape)
        progOpt = sol.value(prog).reshape(prog.shape)
        muOpt = sol.value(mu).reshape(mu.shape)
        tNOpt = sol.value(tN)
        JOpt = sol.value(cost)

        print(f"Optimal trajectory: {pOpt}")
        print(f"Optimal thrusts: {uOpt}")
        print(f"Optimal tN: {tNOpt}")
        print(f"Optimal lap time: {JOpt}")
        print(f"Solved nlp in {toc - tic:.4f} seconds")

    else:
        pOpt = None
        uOpt = None
        tNOpt = None

    ####### SAVE + PLOT ###############################################################################
    # Save the solution so it can be re-plotted without re-solving:  python plot_cpc.py
    if solved:
        # (os is imported at the top of the file; an "import os" here would make os a
        #  local variable of solve_cpc() and break the per-stage save in the eps loop)
        from plot_cpc import plot_results

        out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results_nodrag_dtol2.5')
        os.makedirs(out_dir, exist_ok=True)
        npz_path = os.path.join(out_dir, 'cpc_solution.npz')
        np.savez(npz_path, p=pOpt, q=qOpt, v=vOpt, w=wOpt, u=uOpt,
                prog=progOpt, mu=muOpt, tN=tNOpt, P_w=P_w, dtol=dtol)
        print(f"Solution saved to {npz_path}")

        plot_results(npz_path)

    return pOpt, uOpt, tNOpt


if __name__ == '__main__':
    solve_cpc()
