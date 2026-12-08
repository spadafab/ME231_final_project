"""Turn planner waypoints into a time-indexed reference the NMPC can track.

This is the hand-off point between the planners (Nimran / Brittany) and the
NMPC. The planners output 3D waypoints; the NMPC needs p_ref(t) and v_ref(t)
at every node of its horizon. Two cases are supported:

* waypoints WITH timestamps (e.g. a dynamics-based / time-optimal planner):
  the timestamps are used as-is.
* waypoints WITHOUT timestamps (e.g. a purely geometric planner): times are
  assigned from arc length at a constant nominal speed.

A C2 cubic spline is fitted through the waypoints (periodic if the track is a
closed loop) and evaluated for position and velocity.
"""
import numpy as np
from scipy.interpolate import CubicSpline


class WaypointReference:
    def __init__(self, waypoints, times=None, speed=None, closed=True):
        """
        waypoints : (M, 3) array of positions [m]
        times     : (M,) increasing timestamps [s] or None
        speed     : nominal speed [m/s], used only if times is None
        closed    : True for a lap track (reference repeats every lap)
        """
        wps = np.asarray(waypoints, dtype=float)
        if wps.ndim != 2 or wps.shape[1] != 3:
            raise ValueError("waypoints must have shape (M, 3)")
        self.closed = closed

        if closed and not np.allclose(wps[0], wps[-1]):
            wps = np.vstack([wps, wps[0]])           # close the loop

        if times is None:
            # drop repeated consecutive waypoints (zero-length segments)
            keep = np.concatenate([[True], np.linalg.norm(np.diff(wps, axis=0), axis=1) > 1e-9])
            wps = wps[keep]
            if len(wps) < 2:
                raise ValueError("need at least two distinct waypoints")
            if speed is None:
                raise ValueError("give either times or a nominal speed")
            seg = np.linalg.norm(np.diff(wps, axis=0), axis=1)
            times = np.concatenate([[0.0], np.cumsum(seg) / speed])
        else:
            times = np.asarray(times, dtype=float)
            if closed and len(times) == len(wps) - 1:
                raise ValueError("closed track with timestamps: also give the "
                                 "time at which the loop returns to waypoint 0")
            times = times - times[0]

        self.waypoints = wps
        self.times = times
        self.period = times[-1]
        bc = "periodic" if closed else "natural"
        self._spline = CubicSpline(times, wps, axis=0, bc_type=bc)
        self._dspline = self._spline.derivative()

    def _wrap(self, t):
        t = np.asarray(t, dtype=float)
        if self.closed:
            return np.mod(t, self.period)
        return np.clip(t, 0.0, self.period)

    def position(self, t):
        return self._spline(self._wrap(t))

    def velocity(self, t):
        v = self._dspline(self._wrap(t))
        if not self.closed:
            v = np.where((np.asarray(t) > self.period)[..., None], 0.0, v)
        return v

    def horizon(self, t0, N, dt):
        """Reference over an NMPC horizon: arrays of shape (N+1, 3)."""
        ts = t0 + dt * np.arange(N + 1)
        return self.position(ts), self.velocity(ts)


class TrajectoryReference:
    """Reference from a time-stamped planner trajectory (e.g. the CPC planner).

    The CPC planner returns positions p (3, N+1), velocities v (3, N+1) and
    a final time tN on a uniform grid  t_k = k * tN / N.  Use:

        ref = TrajectoryReference.from_cpc(pOpt, vOpt, tNOpt)

    Positions and velocities are interpolated with a cubic Hermite spline so
    the reference is consistent with the planner's own velocities.
    """

    def __init__(self, times, positions, velocities=None, closed=False):
        from scipy.interpolate import CubicHermiteSpline

        t = np.asarray(times, dtype=float)
        p = _as_rows(positions, len(t))
        if velocities is None:
            v = np.gradient(p, t, axis=0)
        else:
            v = _as_rows(velocities, len(t))
        self.times = t - t[0]
        self.period = self.times[-1]
        self.closed = closed
        self.waypoints = p
        self._spline = CubicHermiteSpline(self.times, p, v, axis=0)
        self._dspline = self._spline.derivative()
        self._v_end = v[-1]

    @classmethod
    def from_cpc(cls, p, v, tN, closed=False):
        n = np.asarray(p).shape[1] if np.asarray(p).shape[0] == 3 else len(p)
        return cls(np.linspace(0.0, float(tN), n), p, v, closed)

    def _wrap(self, t):
        t = np.asarray(t, dtype=float)
        return np.mod(t, self.period) if self.closed else np.clip(t, 0.0, self.period)

    def position(self, t):
        return self._spline(self._wrap(t))

    def velocity(self, t):
        v = self._dspline(self._wrap(t))
        if not self.closed:              # hold the last point after the end
            v = np.where((np.asarray(t) > self.period)[..., None], 0.0, v)
        return v

    def horizon(self, t0, N, dt):
        ts = t0 + dt * np.arange(N + 1)
        return self.position(ts), self.velocity(ts)


def _as_rows(a, n):
    """Accept (n, 3) or (3, n) arrays and return (n, 3)."""
    a = np.asarray(a, dtype=float)
    if a.shape == (n, 3):
        return a
    if a.shape == (3, n):
        return a.T
    raise ValueError(f"expected shape ({n}, 3) or (3, {n}), got {a.shape}")
