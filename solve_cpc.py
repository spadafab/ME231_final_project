import casadi as ca
from utils.common import *
from dynamic_helper import *
import numpy as np

# define path sequence to follow
P_w = np.zeros((npos, M))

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
    opti.subject_to(ca.sumsqr(q[:,k]) == 1)

    # for each waypoint/gate
    for j in range(0, M-1):

        # satisfy progress sequence constraint
        opti.subject_to(prog[j,k] <= prog[j+1, k])

        # satisfy the complementarity constraint
        opti.subject_to(mu[j,k] * (ca.sumsqr(p[:,k] - P_w[:,j]) - nu[j,k]) == 0)

        # ensure slack is positive and less than squared-tolerance
        opti.subject_to(opti.bounded(0, nu[j,k], dtol**2)) 

        # ensure that the progress change is always positive
        opti.subject_to(mu[j,k] >= 0)

# Solve
opti.solver('ipopt', {'print_time':False}, {'print_level':0, 'max_iter':3000})
try:
    sol = opti.solve()
    pOpt = sol.value(p).reshape(p.shape)
    uOpt = sol.value(u).reshape(u.shape)
    tNOpt = sol.value(tN)
    JOpt = sol.value(cost)

    print(f"Optimal trajectory: {pOpt}")
    print(f"Optimal thrusts: {uOpt}")
    print(f"Optimal tN: {tNOpt}")
    print(f"Optimal lap time: {JOpt}")

except RuntimeError:
    print('Solve infeasible')

    



# dyanmics constraints
