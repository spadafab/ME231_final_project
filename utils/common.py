import numpy as np

m = 1 # filler value, mass
g = 9.81 # filler value, gravity
g_mat = np.array([[0], [0], [-9.81]])
J = np.diag([0.004175, 0.009687, 0.013837]) #filler moments of inertia
l = 1 # filler armature length
ct = 1 # filler, rotor's torque constant

amin = 1 # filler, acceleration minimum
amax = 20 # filler, acceleration maximum
wmax = 10 # filler, maximum bodyrate
Tmin = 1 # filler, thrust minimum
Tmax = 10 # filler, thrust maximum
vmax = 5 # filler, maximum linear velocity

cD = np.sqrt((4*Tmax/m)**2 - g**2/vmax) # aprrocimate of drag coefficient from Scaramuzza CPC paper

dtol = 0.4 # filler, waypoint distance tolerance [m]
