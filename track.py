"""Gates, race tracks, and gate-passage checking.

Track layout (pipeline input) = list of gates, each with a center, an
orientation (yaw of the gate normal = direction of travel) and an opening size.

`race_track()` is the team's common track (same gates as common.py).
`toy_track()` is a small loop for quick tests.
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


# Common variables: race track (same values as common.py)
RACE_START = (10.0, 0.0, 20.0)                 # params.json "p_start"
RACE_GATE_SIZE = 5.0                           # m, square opening (2 * GATE_HALF_WIDTH)
_RACE_GATE_CORNERS = [                         # _RAW_GATE_CENTERS in common.py
    (59.436, 0.000, 20.000),
    (92.964, -23.750, 25.524),
    (92.964, -29.274, 20.000),
    (92.964, -23.750, 20.000),
    (130.150, -23.750, 20.000),
    (152.400, -73.152, 20.000),
    (92.964, -75.080, 20.000),
    (92.964, -68.556, 20.000),
    (59.436, -81.358, 20.000),
    (22.250, -42.672, 20.000),
]
# Direction of travel through each gate (+1: +x, -1: -x), i.e. -GATE_NORMALS
_RACE_GATE_DIRECTION = [+1, +1, -1, +1, +1, -1, -1, +1, -1, -1]


def race_track():
    """Common 10-gate race track. Gate order 0 -> 9, then back to RACE_START."""
    half = RACE_GATE_SIZE / 2
    return [
        Gate(center=(x + half, y, z + half), yaw=0.0 if d > 0 else np.pi,
             width=RACE_GATE_SIZE, height=RACE_GATE_SIZE)
        for (x, y, z), d in zip(_RACE_GATE_CORNERS, _RACE_GATE_DIRECTION)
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
    sorted by time. Only forward crossings near the gate (within
    max(2 m, gate width) of the centre) count.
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
            reach = max(2.0, gt.width)
            if abs(lat) > reach or abs(dz) > reach:
                continue                      # crossed the plane far away
            inside = abs(lat) < gt.width / 2 and abs(dz) < gt.height / 2
            events.append((t, i, inside, lat, dz))
    events.sort(key=lambda e: e[0])
    return events