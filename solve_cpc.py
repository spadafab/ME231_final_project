import casadi as ca
from utils.common import *
from dynamic_helper import *
import numpy as np
import time 

# define path sequence to follow
P_w = np.zeros((npos, M))


# this is just where the gates are right now, assuming M=3
P_w = np.array([
    [0, 4, 8],
    [3, 5, 8],
    [1, 3, 12]
])

####### CONSTRUCT P_GUESS ##################################################################################
# define k_gate as a time variable. It's a list of M node indices saying
# at which node you guess each gate gets passed. Only an initial guess
# the optimizer is free to move the passing times with CPC

# loop over the M gates, j+1/M is the fraction of the way through the lap at which j is reached
# do +1 so the first gate isn't at fraction 0 which is where the start is. N converts the fraction
# into a node index. round() converts to integer and min caps the index at N-1.
k_gate = [min(round((j+1)/M*N), N-1) for j in range(M)]

knot_nodes = [0] + k_gate                       # node indices
knot_pos = np.column_stack([x0[:npos], P_w])    # npos x (M+1): start, then gates (the P_w checkpoints)

nodes = np.arange(N+1)                          # define N+1 nodes
p_guess = np.vstack([np.interp(nodes, knot_nodes, knot_pos[i,:])
                     for i in range(npos)])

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
nu = opti.variable(n_prog, N)
tN = opti.variable(1) #tN is also an optimization variable
x_init = opti.parameter(13)

opti.set_value(x_init, x0)

# define time step
dt = tN/N

# define the cost function
cost = tN # yeah...that's it. Want to minimize tN
opti.minimize(cost)

x_dyn = ca.vertcat(p, q, v, w)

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

    # quaternion norm constraint, RK4 doesn't preserve norm
    # opti.subject_to(ca.sumsqr(q[:,k]) == 1)

    # for each waypoint/gate
    for j in range(0, M):

        # satisfy the complementarity constraint
        opti.subject_to(mu[j,k] * (ca.sumsqr(p[:,k] - P_w[:,j]) - nu[j,k]) == 0)

        # ensure slack is positive and less than squared-tolerance
        opti.subject_to(opti.bounded(0, nu[j,k], dtol**2)) 

        # ensure that the progress change is always positive
        opti.subject_to(mu[j,k] >= 0)

        # ensure that previous progress is less than future progress, progress sequence constraint
        if j < M-1:
            opti.subject_to(prog[j, k] <= prog[j + 1, k])

# quaternion norm constraint, RK4 doesn't preserve norm
# opti.subject_to(ca.sumsqr(q[:,N]) == 1)

# Solve
opti.solver('ipopt', {'print_time':False}, {'print_level':0, 'max_iter':3000})
# set initial guesses
opti.set_initial(p, p_guess)
opti.set_initial(mu, mu_guess)
opti.set_initial(prog, prog_guess)
opti.set_initial(q, np.tile(q_guess, (1, N+1)))
opti.set_initial(u, np.tile(u_guess.reshape(-1,1), (1,N)))
opti.set_initial(tN, tN_guess)

solved = False
try:
    tic = time.perf_counter()
    sol = opti.solve()
    pOpt = sol.value(p).reshape(p.shape)
    qOpt = sol.value(q).reshape(q.shape)
    vOpt = sol.value(v).reshape(v.shape)
    wOpt = sol.value(w).reshape(w.shape)
    uOpt = sol.value(u).reshape(u.shape)
    progOpt = sol.value(prog).reshape(prog.shape)
    muOpt = sol.value(mu).reshape(mu.shape)
    tNOpt = sol.value(tN)
    JOpt = sol.value(cost)
    solved = True
    toc = time.perf_counter()

    print(f"Optimal trajectory: {pOpt}")
    print(f"Optimal thrusts: {uOpt}")
    print(f"Optimal tN: {tNOpt}")
    print(f"Optimal lap time: {JOpt}")
    print(f"Solved nlp in {toc - tic:.4f} seconds")

except RuntimeError:
    print('Solve infeasible')
    print(opti.debug.value(tN))
    print(opti.debug.show_infeasibilities())


####### SAVE + PLOT ###############################################################################
# Save the solution so it can be re-plotted without re-solving:  python plot_cpc.py
if solved:
    import os
    from plot_cpc import plot_results

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
    os.makedirs(out_dir, exist_ok=True)
    npz_path = os.path.join(out_dir, 'cpc_solution.npz')
    np.savez(npz_path, p=pOpt, q=qOpt, v=vOpt, w=wOpt, u=uOpt,
             prog=progOpt, mu=muOpt, tN=tNOpt, P_w=P_w, dtol=dtol)
    print(f"Solution saved to {npz_path}")

    plot_results(npz_path)
