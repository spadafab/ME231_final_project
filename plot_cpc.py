"""
Plot a saved CPC solution: 3D trajectory with gates, velocities / body rates / thrusts / progress
vs time, a time breakdown of the gate crossings, and an animation of the drone.

Usage:
    python plot_cpc.py                          # plots results/cpc_solution.npz
    python plot_cpc.py path/to/solution.npz     # plots another saved solution

solve_cpc.py writes results/cpc_solution.npz after every successful solve and then calls plot_results().
Figures and the animation are saved next to the .npz file.
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from constants import vmax, wmax, Tmin, Tmax, n_input

# DEFAULT_NPZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'cpc_eps_0.001.npz')

# DEFAULT_NPZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results_hint8', 'cpc_eps_0.001.npz')

DEFAULT_NPZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results_hint8', 'cpc_solution.npz')



def plot_results(npz_path=DEFAULT_NPZ, show=True):
    d = np.load(npz_path)
    pOpt, qOpt, vOpt, wOpt, uOpt = d['p'], d['q'], d['v'], d['w'], d['u']
    progOpt, muOpt, P_w = d['prog'], d['mu'], d['P_w']
    tNOpt, dtol = float(d['tN']), float(d['dtol'])
    N = uOpt.shape[1]           # number of intervals, taken from the data
    M = P_w.shape[1]            # number of gates
    out_dir = os.path.dirname(os.path.abspath(npz_path))

    dt_opt = tNOpt / N
    t = np.arange(N+1) * dt_opt     # time of each node
    t_u = t[:N]                     # input u[:,k] is held over [t_k, t_k+1)

    # ---- time breakdown: when does the drone pass each gate? --------------------------------
    # progress of gate j drops from 1 to 0 where mu[j,k] > 0, so the node with the
    # largest drop is taken as the crossing node
    k_pass = np.argmax(muOpt, axis=1)
    t_pass = t[k_pass]
    d_pass = np.linalg.norm(pOpt[:, k_pass] - P_w, axis=0)   # distance to gate centre at crossing

    print("\n===== Time breakdown =====")
    print(f"{'segment':<20}{'t_pass [s]':>12}{'split [s]':>12}{'dist to gate [m]':>18}")
    t_prev = 0.0
    for j in range(M):
        label = f"start -> gate {j}" if j == 0 else f"gate {j-1} -> gate {j}"
        print(f"{label:<20}{t_pass[j]:>12.3f}{t_pass[j] - t_prev:>12.3f}{d_pass[j]:>18.3f}")
        t_prev = t_pass[j]
    print(f"{f'gate {M-1} -> end':<20}{tNOpt:>12.3f}{tNOpt - t_prev:>12.3f}")
    print(f"(gate tolerance dtol = {dtol} m)")

    q_norm = np.linalg.norm(qOpt, axis=0)
    print(f"max | |q| - 1 | over trajectory: {np.max(np.abs(q_norm - 1)):.2e}")

    # ---- helpers ---------------------------------------------------------------------------
    def quat_to_R(qv):
        """Rotation matrix (body -> world) of quaternion [qw, qx, qy, qz], same as calc_v_rate"""
        qw, qx, qy, qz = qv / np.linalg.norm(qv)
        return np.array([
            [1 - 2*(qy**2 + qz**2), 2*(qx*qy - qw*qz),     2*(qx*qz + qw*qy)],
            [2*(qx*qy + qw*qz),     1 - 2*(qx**2 + qz**2), 2*(qy*qz - qw*qx)],
            [2*(qx*qz - qw*qy),     2*(qy*qz + qw*qx),     1 - 2*(qx**2 + qy**2)]])

    # gate frames: same bar geometry the planner avoids (gate_bar_corners in solve_cpc.py)
    from solve_cpc import gate_bar_corners
    from constants import D_w
    def box_edges(center, corners, normal):
        """The 12 edges of a box: corner pairs that differ along exactly one box axis"""
        n = normal / np.linalg.norm(normal)
        R = np.column_stack([n, [-n[1], n[0], 0.0], [0.0, 0.0, 1.0]])   # gate axes
        side = np.sign((corners - center) @ R)                          # (8, 3) of +-1
        return [(corners[a], corners[b]) for a in range(8) for b in range(a + 1, 8)
                if np.sum(side[a] != side[b]) == 1]

    gate_edges = np.array([edge
                           for j in range(M)
                           for bc, corners in gate_bar_corners(P_w[:, j], D_w[:, j])
                           for edge in box_edges(bc, np.asarray(corners), D_w[:, j])])

    def draw_gates(ax):
        """Gate frames (4 bars each), gate centres, and a faint sphere of radius dtol (the pass tolerance)"""
        ax.add_collection(Line3DCollection(gate_edges, colors='tab:orange', linewidths=1.2,
                                           label='gate frames'))
        uu, vv = np.mgrid[0:2*np.pi:16j, 0:np.pi:9j]
        for j in range(M):
            c = P_w[:, j]
            ax.plot_wireframe(c[0] + dtol*np.cos(uu)*np.sin(vv),
                              c[1] + dtol*np.sin(uu)*np.sin(vv),
                              c[2] + dtol*np.cos(vv), color='tab:red', alpha=0.15, linewidth=0.5)
        ax.scatter(*P_w, color='tab:red', s=15, depthshade=False, label='gate centres')

    def set_equal_3d(ax, pts, pad=1.0):
        """Equal axis scaling so the trajectory isn't distorted"""
        lo, hi = pts.min(axis=1) - pad, pts.max(axis=1) + pad
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
        ax.set_box_aspect(hi - lo)
        ax.set_xlabel('x [m]'); ax.set_ylabel('y [m]'); ax.set_zlabel('z [m]')

    all_pts = np.hstack([pOpt, P_w, gate_edges.reshape(-1, 3).T])   # include the frames in the axis limits

    # ---- figure 1: 3D trajectory, coloured by time ------------------------------------------
    fig3d = plt.figure(figsize=(9, 7))
    ax3d = fig3d.add_subplot(projection='3d')
    pts = pOpt.T.reshape(-1, 1, 3)
    traj = Line3DCollection(np.concatenate([pts[:-1], pts[1:]], axis=1), cmap='viridis', linewidth=2.5)
    traj.set_array(t[:-1])
    ax3d.add_collection(traj)
    fig3d.colorbar(traj, ax=ax3d, shrink=0.6, pad=0.12, label='time [s]')
    draw_gates(ax3d)
    ax3d.scatter(*pOpt[:, k_pass], color='k', marker='x', s=40, depthshade=False, label='crossing point')
    ax3d.scatter(*pOpt[:, 0], color='tab:green', s=40, depthshade=False, label='start')
    for j in range(M):
        ax3d.text(*(P_w[:, j] + 0.5), f'G{j}  t={t_pass[j]:.2f}s', fontsize=9)
    set_equal_3d(ax3d, all_pts)
    ax3d.set_title(f'CPC time-optimal trajectory, tN = {tNOpt:.3f} s')
    ax3d.legend(loc='upper left')
    fig3d.tight_layout()
    fig3d.savefig(os.path.join(out_dir, 'trajectory_3d.png'), dpi=150)

    # ---- figure 2: velocity, body rates, thrusts, progress vs time ---------------------------
    figts, axs = plt.subplots(4, 1, figsize=(10, 11), sharex=True)

    for i, lbl in enumerate(['$v_x$', '$v_y$', '$v_z$']):
        axs[0].plot(t, vOpt[i], label=lbl)
    axs[0].plot(t, np.linalg.norm(vOpt, axis=0), 'k', lw=2, label=r'$\|v\|$')
    axs[0].axhline(vmax, color='gray', ls=':', label='vmax (drag-limited)')
    axs[0].set_ylabel('velocity [m/s]')

    for i, lbl in enumerate([r'$\omega_x$', r'$\omega_y$', r'$\omega_z$']):
        axs[1].plot(t, wOpt[i], label=lbl)
    for s in (-1, 1):
        axs[1].axhline(s*wmax, color='gray', ls=':', label='±wmax (not constrained)' if s == 1 else None)
    axs[1].set_ylabel('body rate [rad/s]')

    for i in range(n_input):
        axs[2].step(t_u, uOpt[i], where='post', label=f'$T_{i+1}$')
    axs[2].axhline(Tmin, color='gray', ls=':'); axs[2].axhline(Tmax, color='gray', ls=':', label='Tmin/Tmax')
    axs[2].set_ylabel('rotor thrust [N]')

    for j in range(M):
        axs[3].plot(t, progOpt[j], label=rf'$\lambda_{j}$ (gate {j})')
    axs[3].set_ylabel('progress λ')
    axs[3].set_xlabel('time [s]')

    for ax in axs:
        for j in range(M):
            ax.axvline(t_pass[j], color='tab:red', ls='--', lw=0.8)
        ax.grid(alpha=0.3)
        ax.legend(loc='center left', bbox_to_anchor=(1.01, 0.5), fontsize=8)
    for j in range(M):
        axs[0].text(t_pass[j], 1.02, f'G{j}', color='tab:red', ha='center',
                    transform=axs[0].get_xaxis_transform())
    figts.suptitle('States and inputs (red dashed lines: gate crossings)')
    figts.tight_layout()
    figts.savefig(os.path.join(out_dir, 'states_inputs.png'), dpi=150)

    # ---- figure 3: animation of the drone flying the trajectory ------------------------------
    # Rotor layout follows calc_tau: T1 (+x,+y), T2 (-x,+y), T3 (-x,-y), T4 (+x,-y).
    # The real arm (l = 0.1 m) is invisible at this scale, so the drone is drawn ARM_VIS long.
    ARM_VIS = 0.6
    rotors_b = ARM_VIS/np.sqrt(2) * np.array([[1, -1, -1, 1], [1, 1, -1, -1], [0, 0, 0, 0]])

    figan = plt.figure(figsize=(8, 7))
    axan = figan.add_subplot(projection='3d')
    draw_gates(axan)
    axan.plot(*pOpt, color='gray', lw=0.8, alpha=0.4)                  # full path, faint
    trail, = axan.plot([], [], [], color='tab:blue', lw=2)
    arm13, = axan.plot([], [], [], color='k', lw=2.5)
    arm24, = axan.plot([], [], [], color='k', lw=2.5)
    rotor_pts, = axan.plot([], [], [], 'o', color='tab:orange', ms=5)
    thrust_ln, = axan.plot([], [], [], color='tab:red', lw=2)            # body z-axis, length ~ collective thrust
    time_txt = axan.text2D(0.02, 0.95, '', transform=axan.transAxes)
    set_equal_3d(axan, all_pts)
    axan.set_title('CPC trajectory (red: collective thrust direction)')

    def update(k):
        c = pOpt[:, k]
        R = quat_to_R(qOpt[:, k])
        r = c[:, None] + R @ rotors_b
        arm13.set_data_3d([r[0, 0], r[0, 2]], [r[1, 0], r[1, 2]], [r[2, 0], r[2, 2]])
        arm24.set_data_3d([r[0, 1], r[0, 3]], [r[1, 1], r[1, 3]], [r[2, 1], r[2, 3]])
        rotor_pts.set_data_3d(r[0], r[1], r[2])
        T_sum = uOpt[:, min(k, N-1)].sum()
        tip = c + R[:, 2] * 1.5 * T_sum / (n_input*Tmax)
        thrust_ln.set_data_3d([c[0], tip[0]], [c[1], tip[1]], [c[2], tip[2]])
        trail.set_data_3d(pOpt[0, :k+1], pOpt[1, :k+1], pOpt[2, :k+1])
        passed = int(np.sum(t_pass <= t[k] + 1e-9))
        time_txt.set_text(f't = {t[k]:.2f} / {tNOpt:.2f} s   gates passed: {passed}/{M}')
        return arm13, arm24, rotor_pts, thrust_ln, trail, time_txt

    # interval = dt so the animation plays in real time
    anim = animation.FuncAnimation(figan, update, frames=N+1, interval=1000*dt_opt, blit=False)
    anim.save(os.path.join(out_dir, 'trajectory.gif'), writer=animation.PillowWriter(fps=round(1/dt_opt)))

    print(f"\nPlots and animation saved to {out_dir}")
    if show:
        plt.show()
    return anim     # keep a reference so the animation isn't garbage-collected while shown


if __name__ == '__main__':
    plot_results(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_NPZ)
