import casadi as ca
from utils.constants import *
from dynamic_helper import *
import numpy as np
import time
import os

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


def solve_cpc():
    ####### INITIAL GUESS (passes every gate in its direction of travel) ###########################
    guess = build_initial_guess()
    p_guess, v_guess = guess["p"], guess["v"]
    mu_guess, prog_guess = guess["mu"], guess["prog"]
    tN_g = guess["tN"]

    ####### DEFINE OPTI, VARIABLES, AND COST FUNCTION ####################################################################
    # define the modeller
    opti = ca.Opti()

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
    # constraints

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
        opti.subject_to(x_dyn[:,k+1] == x_dyn[:,k] + dt * rk4_step_dyn(x_dyn[:,k], u[:,k], dt))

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

        # for each waypoint/gate
        for j in range(0, M):

            # satisfy the complementarity constraint
            opti.subject_to(mu[j,k] * (ca.sumsqr(p[:,k] - P_w[:,j]) - dtol**2) <= eps)

            # gate direction: where gate j is passed (mu[j,k] > 0), the angle between the
            # velocity and the gate's direction of travel D_w[:,j] is at most theta_max_gate:
            #   D_w[:,j] . v_k >= cos(theta_max_gate) * ||v_k||
            # opti.subject_to(mu[j,k] * (np.cos(theta_max_gate) * speed_k       #TODO: checking if the runs will stop slowing down by removing this constraint
            #                            - ca.dot(D_w[:,j], v[:,k])) <= eps)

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

            # (b) one node earlier, the drone is at or before the plane:
            #       D_w . (p_{k-1} - c) <= 0  <=>   mu * (  D_w . (p_{k-1} - c) ) <= eps
            #     (k = 0 has no previous node; no gate is passed at the start anyway)
            # Together, (a) and (b) put a forward crossing of the plane between k-1 and k;
            # the dtol ball keeps that crossing near the gate center (inside the opening).
            if k >= 1:
                opti.subject_to(mu[j,k] * ca.dot(D_w[:,j], p[:,k-1] - P_w[:,j]) <= eps)

            # ensure slack is positive and less than squared-tolerance
            # opti.subject_to(opti.bounded(0, nu[j,k], dtol**2)) 

            # ensure that the progress change is always positive
            opti.subject_to(mu[j,k] >= 0)

            # ensure that previous progress is less than future progress, progress sequence constraint
            if j < M-1:
                opti.subject_to(prog[j, k] <= prog[j + 1, k])

    # quaternion norm constraint, RK4 doesn't preserve norm
    # opti.subject_to(ca.sumsqr(q[:,N]) == 1)
    ############# DEFINE SOLVER AND SET INITIAL GUESSES ##################################################################
    # Solve
    # opti.solver('ipopt', {'print_time':False, 'expand':True},
    #             {'print_level':5, 'max_iter':3000, 'mu_strategy':'adaptive'})

    opti.solver('ipopt', {'print_time':False, 'expand':True},
                    {'print_level':5, 'max_iter':3000, 'max_cpu_time': 1800, 
                     'mu_strategy':'adaptive'})


    # set initial guesses
    opti.set_initial(p, p_guess)
    opti.set_initial(mu, mu_guess)
    opti.set_initial(prog, prog_guess)
    opti.set_initial(q, np.tile(q_guess, (1, N+1)))
    opti.set_initial(u, np.tile(u_guess.reshape(-1,1), (1,N)))
    opti.set_initial(tN, tN_g)
    opti.set_initial(v, v_guess)

    ############### SOLVE THE OPTIMIZATION PROBLEM ######################################################################
    solved = False
    sol = None
    try:
        tic = time.perf_counter()
        for e in [1e-1, 1e-2, 1e-3, 3e-4, 1e-4]:              # tightens the gate condition step by step
            print(f"Currently at eps = {e}")
            opti.set_value(eps, e)
            sol = opti.solve()
            toc = time.perf_counter()

            # save this stage's solution right away, so a crash or Ctrl+C in a later
            # (tighter) stage can't lose it; reload with np.load('results/cpc_eps_<e>.npz')
            stage_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
            os.makedirs(stage_dir, exist_ok=True)
            stage_path = os.path.join(stage_dir, f'cpc_eps_{e:g}.npz')
            np.savez(stage_path, p=sol.value(p), q=sol.value(q), v=sol.value(v),
                     w=sol.value(w), u=sol.value(u), prog=sol.value(prog), mu=sol.value(mu),
                     tN=sol.value(tN), eps=e, P_w=P_w, dtol=dtol)
            print(f"eps = {e:g} solved: tN = {sol.value(tN):.3f} s ({toc - tic:.1f} s so far), saved to {stage_path}")

            opti.set_initial(sol.value_variables())     # warm start the next, tighter solve
            opti.set_initial(opti.lam_g, sol.value(opti.lam_g))   # warm start the duals too
        solved = True
        

    # RuntimeError: IPOPT failed (infeasible, max_iter, ...)
    # KeyboardInterrupt: you pressed Ctrl+C (CasADi raises KeyboardInterrupt, not RuntimeError);
    # either way, show the debug info and keep the last eps stage that did solve
    except (RuntimeError, KeyboardInterrupt) as err:
        print('Solve failed: ', (str(err).splitlines() or ['stopped with Ctrl+C'])[0])
        try:
            st = opti.stats()
            print("IPOPT status: ", st['return_status'], "| iterations: ", st['iter_count'])
            print("tN at stop: ", opti.debug.value(tN))
            opti.debug.show_infeasibilities(1e-4)       # only constraints violated by more than 1e-4

            # save the last iterate
            np.savez('results_dyn2/cpc_debug_dyn2.npz',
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

        out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
        os.makedirs(out_dir, exist_ok=True)
        npz_path = os.path.join(out_dir, 'cpc_solution.npz')
        np.savez(npz_path, p=pOpt, q=qOpt, v=vOpt, w=wOpt, u=uOpt,
                prog=progOpt, mu=muOpt, tN=tNOpt, P_w=P_w, dtol=dtol)
        print(f"Solution saved to {npz_path}")

        plot_results(npz_path)

    return pOpt, uOpt, tNOpt
