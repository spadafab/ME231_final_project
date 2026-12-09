import numpy as np
import casadi as ca

m = 1 # filler value, mass
g = 9.81 # filler value, gravity
g_mat = ca.DM([0, 0, -g])
J = np.diag([0.004175, 0.009687, 0.013837]) #filler moments of inertia
Jinv = ca.DM(np.linalg.inv(J))
l = 0.15 # filler armature length
ct = 0.01 # filler, rotor's torque constant

amin = 1 # filler, acceleration minimum
amax = 20 # filler, acceleration maximum
wmax = 10 # filler, maximum bodyrate
Tmin = 1 # filler, thrust minimum
Tmax = 25 # filler, thrust maximum
Tcoll_min = Tmin * 4
Tcoll_max = Tmax * 4
vmax = 20 # filler, maximum linear velocity

cD = np.sqrt((4*Tmax/m)**2 - g**2)/vmax # aprrocimate of drag coefficient from Scaramuzza CPC paper

dtol = 0.7 # filler, waypoint distance tolerance [m]

N = 500 # filler, number of nodes
M = 10 # filler, number of waypoints/gates

# define count for state dimensions
npos = 3
nq = 4
nv = 3
nw = 3

# define count for control input dimensions
n_input = 4

# for the progress variable
n_prog = M

x0 = np.zeros(npos+nq+nv+nw)
x0[3] = 1

q_guess = np.array([[1],[0], [0], [0]])
u_guess = np.full(4, m*g/4)
tN_guess = 174

# found optitmal lap time of around 6.17 seconds

#### Plot the resulting trajectories and control inputs