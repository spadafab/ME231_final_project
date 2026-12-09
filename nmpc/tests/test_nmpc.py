"""Quick checks:  python -m pytest nmpc/tests -q"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import nmpc  # noqa: E402


def test_hover_is_equilibrium():
    p = nmpc.QuadParams()
    xdot = np.array(nmpc.dynamics_casadi(p)(nmpc.hover_state((0, 0, 1)), [p.hover_thrust] * 4)).ravel()
    assert np.allclose(xdot, 0, atol=1e-9)


def test_rear_thrust_pitches_forward():
    # more thrust on the rear rotors (T2, T3) must give +tau_y -> accelerate +x
    p = nmpc.QuadParams()
    tau = p.allocation_matrix() @ np.array([1.0, 2.0, 2.0, 1.0])
    assert tau[2] > 0 and abs(tau[1]) < 1e-12


def test_allocation_matches_common_params():
    # common variables: torque map must equal torque_allocation in params.json
    p = nmpc.QuadParams()
    common = nmpc.quadrotor.COMMON
    assert np.allclose(p.allocation_matrix()[1:], common["torque_allocation"])
    assert np.isclose(4 * p.thrust_max, common["thrust_max"])


def test_torque_map_matches_cpc_planner():
    # same formula as calc_tau() in the CPC planner (dynamic_helper.py)
    p = nmpc.QuadParams()
    T1, T2, T3, T4 = T = np.array([1.3, 2.1, 0.7, 1.9])
    l, ct = p.arm_length, p.c_tau
    planner = [l / np.sqrt(2) * (T1 + T2 - T3 - T4),
               l / np.sqrt(2) * (-T1 + T2 + T3 - T4),
               ct * (T1 - T2 + T3 - T4)]
    assert np.allclose(p.allocation_matrix()[1:] @ T, planner)


def test_trajectory_reference_from_cpc_output():
    tN, n = 2.0, 41
    t = np.linspace(0, tN, n)
    p = np.vstack([np.cos(t), np.sin(t), 1 + 0 * t])          # (3, N+1) like pOpt
    v = np.vstack([-np.sin(t), np.cos(t), 0 * t])
    ref = nmpc.TrajectoryReference.from_cpc(p, v, tN)
    assert np.allclose(ref.position(0.77), [np.cos(0.77), np.sin(0.77), 1], atol=1e-4)
    assert np.allclose(ref.velocity(0.77), [-np.sin(0.77), np.cos(0.77), 0], atol=1e-3)


def test_reference_closed_loop_is_periodic():
    ref = nmpc.WaypointReference(nmpc.naive_waypoints(nmpc.toy_track()), speed=5.0)
    assert np.allclose(ref.position(0.3), ref.position(0.3 + ref.period))


def test_setpoint_converges():
    class Fixed:
        def horizon(self, t, N, dt):
            return np.tile([1.0, -1.0, 2.0], (N + 1, 1)), np.zeros((N + 1, 3))

    ctrl = nmpc.NMPCTracker(Fixed())
    log = nmpc.simulate(ctrl, nmpc.hover_state((0, 0, 1)), 3.0)
    assert np.linalg.norm(log["x"][-1, nmpc.P] - [1, -1, 2]) < 0.02
    assert np.all(log["u"] <= nmpc.QuadParams().thrust_max + 1e-6)


def test_toy_track_passes_all_gates():
    gates = nmpc.toy_track()
    ref = nmpc.WaypointReference(nmpc.naive_waypoints(gates), speed=5.0)
    ctrl = nmpc.NMPCTracker(ref)
    x0 = nmpc.hover_state(ref.position(0.0))
    ctrl.reset(x0)
    log = nmpc.simulate(ctrl, x0, 2 * ref.period)
    stats, _ = nmpc.compute_stats(log, gates, ref)
    assert stats["gates_through_opening"] == stats["gates_crossed"] >= 8
    assert stats["track_rmse_steady"] < 0.1
