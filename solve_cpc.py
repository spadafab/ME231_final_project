import casadi as ca
from utils.common import *
from dynamic_helper import *
import numpy as np

# define path sequence to follow
P_w = np.zeros((npos, M))

# define the modeller
opti = ca.Opti()

# define the optimization variables
p = opti.variable(npos, N)
q = opti.variable(nq, N)
v = opti.variable(nv, N)
w = opti.variable(nw, N)
u = opti.variable(n_input, N-1)
prog = opti.variable(n_prog, N)
mu = opti.variable(n_prog, N) # this is the variable for progress change, used to update progress
nu = opti.variable(n_prog, N)
tN = opti.variable(1) #tN is also an optimization variable
x_init = opti.parameter(npos)

opti.set_value(x_init, x0)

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


for k in range(0,N):
    # satisfy drone dynamics
    opti.subject_to(x_dyn[:,k+1] == x_dyn[:,k] + dt * rk4_step_dyn(x_dyn[:,k], u[:,k]))

    # limits on torque
    opti.subject_to(opti.bounded(np.full(n_input, Tmin), u[:,k], np.full(n_input, Tmin)))

    # satisfy progress evolution dynamics
    opti.subject_to(prog[:,k+1] == prog[:,k] - mu[:,k])

    # for each waypoint/gate
    for j in range(0, M):

        # satisfy progress sequence constraint
        opti.subject_to(prog[j,k] <= prog[j+1, k])

        # satisfy the complementarity constraint
        opti.subject_to(mu[j,k] * ca.sumsqr(p[:,k] - P_w[j,k] - nu[j,k]) <= 1e-4) # should be 0 but added tolerance in case of calc error

        # ensure slack is positive and less than squared-tolerance
        opti.subject_to(opti.bounded(0, nu[j,k], dtol**2)) 

    



# dyanmics constraints
