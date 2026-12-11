"""Sample a control profile u(t) for a simulator with piecewise-constant inputs.

Controller-agnostic: the profile is any callable u(t) -> (m,) defined on [0, T].
The simulator holds a constant input over each substep [a, b] of length dt; the
returned value is the average of u over that substep (Simpson's rule, exact for
profiles up to cubic in t within a substep).

Simpson's rule: evaluate u at the start, middle, and end of the step and weight 
them as 1:4:1 such that average of u over [a,b] = (u(a)+4u(mid)+u(b))/6
"""

import numpy as np


def sample(u, T, dt):
    """Piecewise-constant samples of the profile u over [0, T].

    u: callable, u(t) -> array (m,), for t in [0, T]
    T: profile length [s];  dt: simulator substep [s] (T multiple of dt)
    Returns (n, m) array, n = T / dt: the input to hold on each substep.
    """
    n = int(round(T / dt))
    a = np.arange(n) * dt
    b = a + dt
    ua = np.array([u(t) for t in a])
    um = np.array([u(t) for t in 0.5 * (a + b)])
    ub = np.array([u(t) for t in b])
    return (ua + 4.0 * um + ub) / 6.0
