"""Cut the loop around gate 8 out of a saved CPC solution, to use as a warm start.

The saved solution passes gate 8 forward twice, with a loop in between. The loop
cannot be optimized away from that warm start: removing it would mean the path
sweeping through gate 8's frame, which the separating planes never allow. So we
remove it by hand:

    keep nodes 0 .. k1          (k1 = first node past the plane, first pass)
    keep nodes k2+1 .. N        (k2+1 = first node past the plane, second pass)

and join node k1 straight to node k2+1. Both are just past gate 8's plane, close
together, so the position is nearly continuous; the velocity jumps at the cut
(IPOPT repairs the dynamics there). dt is kept, so tN shrinks by the cut time.
All of gate 8's mu goes onto the first pass, and prog is rebuilt from mu.

Usage:
    python make_noloop_guess.py [input.npz] [output.npz]
then point WARM_START at the output (solve_cpc_hint8.py does by default).
"""
import sys
import numpy as np
from utils.constants import P_w, D_w

GATE = 8
SRC = sys.argv[1] if len(sys.argv) > 1 else "results/cpc_N800_panels_eps1e-4_11p97.npz"
DST = sys.argv[2] if len(sys.argv) > 2 else "results/cpc_noloop_guess.npz"

d = np.load(SRC)
p, q, v, w, u, mu = d["p"], d["q"], d["v"], d["w"], d["u"], d["mu"]
tN = float(d["tN"])
N = mu.shape[1]
dt = tN / N

# forward crossings of gate 8's plane inside the opening: s[k] < 0 <= s[k+1]
c, n = P_w[:, GATE], D_w[:, GATE]
lat_dir = np.array([-n[1], n[0], 0.0])
s = (p.T - c) @ n
crossings = []
for k in np.nonzero((s[:-1] < 0) & (s[1:] >= 0))[0]:
    a = -s[k] / (s[k + 1] - s[k])
    x = p[:, k] + a * (p[:, k + 1] - p[:, k])
    if abs((x - c) @ lat_dir) < 2.5 and abs(x[2] - c[2]) < 2.5:
        crossings.append(k)
if len(crossings) != 2:
    sys.exit(f"expected 2 forward crossings of gate {GATE}, found {len(crossings)}: {crossings}")

k1 = crossings[0] + 1           # first node past the plane, first pass
k2 = crossings[1]               # last node before the plane, second pass
print(f"gate {GATE} crossed after nodes {crossings}: cutting nodes {k1 + 1}..{k2} "
      f"(t {(k1 + 1) * dt:.2f}..{k2 * dt:.2f} s)")
print(f"  join: p {np.round(p[:, k1], 2)} -> {np.round(p[:, k2 + 1], 2)}, "
      f"v {np.round(v[:, k1], 1)} -> {np.round(v[:, k2 + 1], 1)}")

# the cut must not remove any other gate's pass
removed = mu[:, k1 + 1:k2 + 1]
others = np.delete(removed.sum(axis=1), GATE)
assert np.all(others < 1e-3), f"other gates have mu inside the cut: {others}"

# states: nodes 0..k1 and k2+1..N; intervals: 0..k1 (k1 becomes the joining
# interval k1 -> k2+1) and k2+1..N-1
keep_s = np.r_[0:k1 + 1, k2 + 1:N + 1]
keep_i = np.r_[0:k1 + 1, k2 + 1:N]
assert len(keep_i) == len(keep_s) - 1

p_n, q_n, v_n, w_n = p[:, keep_s], q[:, keep_s], v[:, keep_s], w[:, keep_s]
u_n, mu_n = u[:, keep_i], mu[:, keep_i].copy()

# all of gate 8's progress on the first pass (new node k1, which is the same index)
mu_n[GATE, :] = 0.0
mu_n[GATE, k1] = 1.0

# prog from mu: starts at 1, drops by mu at each node
N_new = mu_n.shape[1]
prog_n = np.ones((mu_n.shape[0], N_new + 1))
prog_n[:, 1:] = 1.0 - np.cumsum(mu_n, axis=1)

tN_new = dt * N_new
print(f"N {N} -> {N_new}, tN {tN:.3f} -> {tN_new:.3f} s; "
      f"mu sums {np.round(mu_n.sum(axis=1), 3)}")

np.savez(DST, p=p_n, q=q_n, v=v_n, w=w_n, u=u_n, prog=prog_n, mu=mu_n,
         tN=tN_new, P_w=P_w, dtol=d["dtol"])
print(f"saved {DST}")
