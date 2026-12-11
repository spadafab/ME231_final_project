from constants import *
from solve_cpc import solve_cpc
from reference_for_mpcc import load_reference_xyz
import os

from mpcc.mpcc import load_reference, build_reference, build_mpcc, step, DT_MPC
from sampler import sample

# Calling CPC Planner


# pOpt, uOpt, tNOpt = solve_cpc()


npz_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'main_result_dyn', 'main_cpc_solution_dyn.npz')

d = np.load(npz_path)
pOpt, qOpt, vOpt, wOpt, uOpt = d['p'], d['q'], d['v'], d['w'], d['u']
progOpt, muOpt, P_w = d['prog'], d['mu'], d['P_w']
tNOpt, dtol = float(d['tN']), float(d['dtol'])

print(f"Optimal trajectory: {pOpt}")
print(f"Optimal thrusts: {uOpt}")
print(f"Optimal tN: {tNOpt}")

# modifying data for MPCC
t_cpc = np.linspace(0.0, tNOpt, pOpt.shape[1])
ref = load_reference_xyz(pOpt, t=t_cpc)

print(f"ref is {ref}")