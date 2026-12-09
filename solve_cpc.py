""""
Building the CPC solver but with u = [T, tau1, tau2, tau3] instead of
u = [T1, T2, T3, T4]

Haven't yet set constraints and initial guesses for tau values
"""

import casadi as ca
from dynamic_helper import *
import numpy as np
import time 
from constants import * 
import os, sys


def solve_cpc():

    knot_pos = np.column_stack([x0[:npos], P_w])    # npos x (M+1): start, then gates (the P_w checkpoints)

    # length of each segment and the cumulative distance to each gate
    seg = np.linalg.norm(np.diff(knot_pos, axis=1), axis=0)
    cum = np.cumsum(seg)

    # give each gate a node index proportional to how far long the lap it is
    k_gate = [min(int(round(c/cum[-1] * N)), N-1) for c in cum]

    knot_nodes = [0] + k_gate   # node indices
    nodes = np.arange(N+1)      # define N+1 nodes
    p_guess = np.vstack([np.interp(nodes, knot_nodes, knot_pos[i,:])
                        for i in range(npos)])
    v_guess = np.gradient(p_guess, tN_guess/N, axis=1)

    ####### CONSTRUCT MU_GUESS ##################################################################################
    # use k_gate to seed mu, so the progress guess agrees with the path
    mu_guess = np.zeros((M,N))

    # populate mu_guess (1.0) with positions based on the ith index (for ith row) and jth element
    # (for the jth column) of k_gate
    for j, kj in enumerate(k_gate): #[size M {0 to M-1}, elements of M {from first element of k_gate to M-1}]
        mu_guess[j, kj] = 1.0

    ####### CONSTRUCT PROGESS_GUESS ##################################################################################
    prog_guess = np.ones((M, N+1))
    for j, kj in enumerate(k_gate): #[size M+1 {0 to M}, elements of M {from first element of k_gate to M}]
        prog_guess[j, kj + 1:] = 0.0 #change the progress to 0 in the time-step AFTER the gate has been crossed


    ####### DEFINE OPTI, VARIABLES, AND COST FUNCTION ####################################################################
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
    cost = tN 
    opti.minimize(cost)

    x_dyn = ca.vertcat(p, q, v, w)

    ##################### DEFINE CONSTRAINTS ########################################################################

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

        # limits on collective thrusts
        opti.subject_to(opti.bounded(Tcoll_min, u[0,k], Tcoll_max))

        # satisfy progress evolution dynamics
        opti.subject_to(prog[:,k+1] == prog[:,k] - mu[:,k])

        # bounds on omega
        opti.subject_to(opti.bounded(-wmax, w[:,k], wmax))

        # bounds on tau
        for i in range(3):
            opti.subject_to(opti.bounded(-tau_max[i], u[i+1,k], tau_max[i]))

        # for each waypoint/gate
        for j in range(0, M):

            # satisfy the complementarity constraint
            opti.subject_to(mu[j,k] * (ca.sumsqr(p[:,k] - P_w[:,j]) - dtol**2) <= eps)

            # ensure slack is positive and less than squared-tolerance
            # opti.subject_to(opti.bounded(0, nu[j,k], dtol**2)) 

            # ensure that the progress change is always positive
            opti.subject_to(mu[j,k] >= 0)

            # ensure that previous progress is less than future progress, progress sequence constraint
            if j < M-1:
                opti.subject_to(prog[j, k] <= prog[j + 1, k])

    ############# DEFINE SOLVER AND SET INITIAL GUESSES ##################################################################
    # Solve
    opti.solver('ipopt', {'print_time':False, 'expand':True},
                {'print_level':5, 'max_iter':3000, 'mu_strategy':'adaptive'})

    # set initial guesses
    opti.set_initial(p, p_guess)
    opti.set_initial(mu, mu_guess)
    opti.set_initial(prog, prog_guess)
    opti.set_initial(q, np.tile(q_guess, (1, N+1)))
    opti.set_initial(u, np.vstack([np.full((1, N), m*g), np.zeros((3, N))]))
    opti.set_initial(tN, tN_guess)
    opti.set_initial(v, v_guess)



    ############### SOLVE THE OPTIMIZATION PROBLEM ######################################################################
    solved = False
    sol = None
    try:
        tic = time.perf_counter()
        for e in [1e-1, 1e-2, 1e-3, 1e-5]:              # tightens the gate condition step by step
            opti.set_value(eps, e)
            sol = opti.solve()
            opti.set_initial(sol.value_variables())     # warm start the next, tighter solve
        
        solved = True
        toc = time.perf_counter()

    except RuntimeError as err:
        print('Solve failed: ', str(err).splitlines()[0])
        try:
            st = opti.stats()
            print("IPOPT status: ", st['return_status'], "| iterations: ", st['iter_count'])
            print("tN at stop: ", opti.debug.value(tN))
            opti.debug.show_infeasibilities(1e-4)       # only constraints violated by more than 1e-4

            # save the last iterate
            os.makedirs('results_dyn', exist_ok=True)
            np.savez('results_dyn2/cpc_debug_dyn2.npz',
                    p=opti.debug.value(p), q=opti.debug.value(q), v=opti.debug.value(v),
                    w=opti.debug.value(w), u=opti.debug.value(u), prog=opti.debug.value(prog),
                    mu=opti.debug.value(mu), tN=opti.debug.value(tN), P_w=P_w, dtol=dtol)
        except RuntimeError:
            print("IPOPT never started (there is a setup error)")

        if sol is not None:                             # an earlier, looser episode step did solve
            print("Keeping the last successful solve")
            solved = True
            toc = time.perf_counter()

        else:
            pOpt = qOpt = vOpt = wOpt = uOpt = tNOpt = JOpt = None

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

    # Save the solution so it can be re-plotted without re-solving:  python plot_cpc.py
    if solved:
        import os
        from plot_cpc import plot_results

        out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'main_result_dyn') # ME231_final_project\results_dyn2
        os.makedirs(out_dir, exist_ok=True)
        npz_path = os.path.join(out_dir, 'main_cpc_solution_dyn.npz')
        np.savez(npz_path, p=pOpt, q=qOpt, v=vOpt, w=wOpt, u=uOpt,
                prog=progOpt, mu=muOpt, tN=tNOpt, P_w=P_w, dtol=dtol)
        print(f"Solution saved to {npz_path}")

        plot_results(npz_path)

    return pOpt, uOpt, tNOpt




























# ####### SAVE + PLOT ###############################################################################
# # Save the solution so it can be re-plotted without re-solving:  python plot_cpc.py
# if solved:
#     import os
#     from plot_cpc import plot_results

#     out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results_dyn2') # ME231_final_project\results_dyn2
#     os.makedirs(out_dir, exist_ok=True)
#     npz_path = os.path.join(out_dir, 'cpc_solution_dyn2.npz')
#     np.savez(npz_path, p=pOpt, q=qOpt, v=vOpt, w=wOpt, u=uOpt,
#              prog=progOpt, mu=muOpt, tN=tNOpt, P_w=P_w, dtol=dtol)
#     print(f"Solution saved to {npz_path}")

#     plot_results(npz_path)
