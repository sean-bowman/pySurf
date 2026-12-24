# -- pySurf: Drag of a Narrow Tank's Front and Back Walls -- #

'''

The laminar drag that two plates `gap` apart put on a two-dimensional flow between them: a wave
flume's or a sloshing tank's front and back walls, which a run in the plane of the flow leaves out.

    PlateDrag           the drag per unit mass on the flow's mean across the gap, from the
                        velocity's history (`SimulationConfig.plateGap`)
    plateMobility       F(s), the mean velocity's answer to a driving acceleration over the
                        inviscid one, in the Laplace variable s

For a flow whose profile across the gap obeys u_t = G(t) + nu u_zz, at rest on both plates, the mean
W over the gap b answers the driving acceleration G as

    s W = F(s) G,    F(s) = 1 - tanh(q) / q,    q = (b / 2) sqrt(s / nu)

so the plates' drag is G - s W = K(s) W with K = s (1 / F - 1). F's zeros are s = -lambda_n,
lambda_n = 4 nu x_n^2 / b^2 with x_n the positive roots of tan x = x, and K in partial fractions is

    K(s) = 12 nu / b^2 + (8 nu / b^2) sum_n s / (s + lambda_n)

In time, with y_n a copy of W that follows it at the rate lambda_n, y_n' = lambda_n (W - y_n),

    drag = (12 nu / b^2) W + (8 nu / b^2) sum_n (W - y_n)

which is Poiseuille's drag for a steady flow and the Stokes layers' 2 sqrt(nu / (pi t)) / b after a
sudden start. The first `terms` roots are carried exactly and the rest as one term with their
sum_n 1 / lambda_n and sum_n 1 / lambda_n^2, from sum 1 / x_n^2 = 1 / 10 and sum 1 / x_n^4 = 1 / 350.

Assumptions: laminar layers; the drag linear in the velocity, so the profile's effect on the mean
momentum flux is left out (6/5 of W^2 for Poiseuille flow, less for thin layers); each
particle carries its own history; every particle wets both plates.

----------------------------------------------------------------------
                            Validation status
----------------------------------------------------------------------

The carried K(s) stays within 0.42 percent of |s| of the exact one from 0.01 to 10^4 rad/s, and the
drag's flow from rest follows the closed form of plane Poiseuille flow's start-up, first order in the
step (tests/testPlateDrag.py). In the particle model (validation/wallPressure/plateFlow.py): 0.89
percent RMS from that start-up, and a gently rolled tank between plates 62 and 20 mm apart within 0.6
percent RMS of linear sloshing between plates. Not validated on breaking or impacting flows.

Sean Bowman [12/23/2026]

'''

# Standard library imports
from __future__ import annotations

import math

# Third-party imports
import numpy as np
from scipy.optimize import brentq

def plateMobility(s: np.ndarray, gap: float, viscosity: float) -> np.ndarray:

    '''

    F(s) = 1 - tanh(q) / q, q = (gap / 2) sqrt(s / nu): the mean acceleration between plates over
    the driving one.

    Parameters:
    -----------
    s : np.ndarray
        The Laplace variable, complex, off the negative real axis and zero [1/s]
    gap : float
        The distance between the plates [m]
    viscosity : float
        nu [m^2/s]

    '''

    q = 0.5 * gap * np.sqrt(np.asarray(s, dtype = complex) / viscosity)
    # tanh(q) by exp(-2 q), Re q > 0, which cannot overflow
    fall = np.exp(-2.0 * q)

    return 1.0 - (1.0 - fall) / (1.0 + fall) / q

class PlateDrag:

    '''

    The drag of two plates on the flow between them, from each particle's velocity and its lagged
    copies.

    Parameters:
    -----------
    gap : float
        The distance between the plates b [m]
    viscosity : float
        The fluid's kinematic viscosity nu [m^2/s]
    terms : int
        Roots carried exactly; one term more holds the rest

    '''

    def __init__(self, gap: float, viscosity: float, terms: int = 12) -> None:

        if gap <= 0.0 or viscosity <= 0.0:
            raise ValueError(f'Plates {gap} m apart in a fluid of {viscosity} m^2/s: both must be positive.')
        self.gap = float(gap)                                          # [m]
        self.viscosity = float(viscosity)                              # [m^2/s]
        # tan x = x once in each (n pi, (n + 1/2) pi), as x cos x = sin x, which has no pole there
        roots = np.array([brentq(lambda x: x * math.cos(x) - math.sin(x), n * math.pi, (n + 0.5) * math.pi, xtol = 1e-13)
                          for n in range(1, terms + 1)])
        restInverse = 0.1 - float(np.sum(roots**-2.0))                 # sum of 1 / x_n^2 past the carried roots
        restSquare = 1.0 / 350.0 - float(np.sum(roots**-4.0))          # and of 1 / x_n^4
        scale = 4.0 * self.viscosity / self.gap**2                     # lambda_n / x_n^2 [1/s]
        restRate = scale * restInverse / restSquare
        self.steady = 3.0 * scale                                      # 12 nu / b^2 [1/s]
        self.rates = np.append(scale * roots**2, restRate)             # lambda_n [1/s]
        self.weights = np.append(np.full(terms, 2.0 * scale), 2.0 * restInverse * restRate)   # [1/s]

    @property
    def terms(self) -> int:
        '''How many lagged copies of the velocity each particle carries.'''
        return len(self.rates)

    def resistance(self, s: np.ndarray) -> np.ndarray:

        '''The K(s) the terms carry [1/s], for comparison with s (1 / plateMobility - 1).'''

        s = np.asarray(s, dtype = complex)[..., None]

        return self.steady + np.sum(self.weights * s / (s + self.rates), axis = -1)

    def acceleration(self, velocities: np.ndarray, lagged: np.ndarray) -> np.ndarray:

        '''

        The plates' drag per unit mass [m/s^2].

        Parameters:
        -----------
        velocities : np.ndarray
            Velocities relative to the plates, shape (N, dim) [m/s]
        lagged : np.ndarray
            Their lagged copies y_n, shape (N, terms, dim) [m/s]; zeros for a fluid that starts from rest

        '''

        return -(self.steady + float(self.weights.sum())) * velocities + np.einsum('n,knd->kd', self.weights, lagged)

    def followed(self, timeStep: float) -> np.ndarray:

        '''The share of W - y_n each copy closes in `timeStep` [s] with W held through it, 1 - exp(-lambda_n dt).'''

        return -np.expm1(-self.rates * timeStep)

    def follow(self, lagged: np.ndarray, velocities: np.ndarray, timeStep: float) -> None:

        '''Advance the lagged copies in place through `timeStep` [s] toward `velocities` [m/s].'''

        lagged += self.followed(timeStep)[None, :, None] * (velocities[:, None, :] - lagged)
