import numpy as np
import casadi as ca

m = 1 # filler value, mass
g = 9.81 # filler value, gravity
g_mat = np.array([[0], [0], [-9.81]])
J = np.diag([0.004175, 0.009687, 0.013837]) #filler moments of inertia
Jinv = ca.DM(np.linalg.inv(J))
l = 1 # filler armature length
ct = 1 # filler, rotor's torque constant

amin = 1 # filler, acceleration minimum
amax = 20 # filler, acceleration maximum
wmax = 10 # filler, maximum bodyrate
Tmin = 1 # filler, thrust minimum
Tmax = 10 # filler, thrust maximum
vmax = 5 # filler, maximum linear velocity

cD = np.sqrt((4*Tmax/m)**2 - g**2)/vmax # aprrocimate of drag coefficient from Scaramuzza CPC paper

dtol = 0.4 # filler, waypoint distance tolerance [m]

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
u_guess = np.fill(4, m*g/4)
tN_guess = 4
mu_guess = 1