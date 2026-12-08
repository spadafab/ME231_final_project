"""Gates, a toy race track, and gate-passage checking.

Track layout (pipeline input) = list of gates, each with a center, an
orientation (yaw of the gate normal = direction of travel) and an opening size.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Gate:
    center: tuple            # (x, y, z) [m]
    yaw: float               # rad, direction the drone should fly through
    width: float = 1.0       # m, inner opening
    height: float = 1.0      # m, inner opening

    @property
    def normal(self):
        return np.array([np.cos(self.yaw), np.sin(self.yaw), 0.0])

    @property
    def lateral(self):
        return np.array([-np.sin(self.yaw), np.cos(self.yaw), 0.0])


def toy_track():
    """4-gate loop (~25 m lap) with height changes. Gate order 0 -> 1 -> 2 -> 3."""
    return [
        Gate(center=(4.0, 0.0, 1.5), yaw=np.pi / 2),
        Gate(center=(0.0, 4.0, 2.5), yaw=np.pi),
        Gate(center=(-4.0, 0.0, 1.5), yaw=-np.pi / 2),
        Gate(center=(0.0, -4.0, 1.0), yaw=0.0),
    ]


def naive_waypoints(gates, approach=1.0):
    """Placeholder 'planner': a point before, at and after each gate centre.

    Stands in for the kinematic / dynamics planners until they are merged.
    """
    wps = []
    for gt in gates:
        c = np.asarray(gt.center, dtype=float)
        wps += [c - approach * gt.normal, c, c + approach * gt.normal]
    return np.array(wps)


def gate_crossings(traj_t, traj_p, gates):
    """Find every time the trajectory crosses a gate plane near the gate.

    Returns a list of (time, gate_index, passed_through_opening, offset_lat, offset_z)
    sorted by time. Only forward crossings within 2 m of the centre count.
    """
    events = []
    for i, gt in enumerate(gates):
        c = np.asarray(gt.center, dtype=float)
        s = (traj_p - c) @ gt.normal
        for k in np.nonzero((s[:-1] < 0) & (s[1:] >= 0))[0]:
            a = -s[k] / (s[k + 1] - s[k])
            p = traj_p[k] + a * (traj_p[k + 1] - traj_p[k])
            t = traj_t[k] + a * (traj_t[k + 1] - traj_t[k])
            lat = (p - c) @ gt.lateral
            dz = p[2] - c[2]
            if abs(lat) > 2.0 or abs(dz) > 2.0:
                continue                      # crossed the plane far away
            inside = abs(lat) < gt.width / 2 and abs(dz) < gt.height / 2
            events.append((t, i, inside, lat, dz))
    events.sort(key=lambda e: e[0])
    return events
