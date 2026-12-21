# -- pySurf: Pressure on the Particle Model's Surface -- #

'''

A pressure on the free surface of the particle model: what `WcsphSolver.attachSurfacePressure` takes,
and the water's mass in a stretch of the channel, which an air chamber's volume follows from.

----------------------------------------------------------------------
                               The pressure
----------------------------------------------------------------------

The fluid's Tait pressure p is gauge. The symmetric pair sum has no particles to sum over past a free
surface, which leaves p = 0 there. Under a pressure P the missing air would add

    2 P / rho_i times the kernel gradient's integral over the air,  -(2 P / rho_i) sum_j V_j grad W_ij

the sum running over the particles there are, since the gradient's integral over a whole support is
zero (Zhang et al. 2024, eqs. 8 to 11). Written into the pair sum, particle i takes both pressures of
each pair over the pressure above it:

    a_i = -sum_j m_j [(p_i - P_i) / rho_i^2 + (p_j - P_i) / rho_j^2] grad W_ij,    P_i = P(x_i, t)

No particle has to be found to lie on the surface: inside the water and beside walls filled with
boundary particles the gradient's sum is near zero, and P_i adds nothing. P depends on the place along
the channel alone and reaches down to the bed; where it changes along the channel, as under a chamber's
lip, the supports are full on both sides. Each particle takes its own P_i in every pair, so a pair's
two forces no longer cancel where P changes: the sum of what is left over is the force P puts on the
water.

Where the solver holds the pressure at zero or over (the fluid's, against clumping, and the walls'), it
holds it at P_i or over, so water under a uniform P moves as it would under none.

Zhu et al. (2020) and Mina et al. (2025) press on the water in an oscillating water column's chamber
with the same term on surface particles they detect.

----------------------------------------------------------------------
                                 Sources
----------------------------------------------------------------------

`WcsphSolver.attachSurfacePressure` takes any object with

    pressure(x, time)                           P at places along the channel [Pa], at the start of each
                                                step; held through the step
    stretches                                   (start, end) pairs [m] whose water it wants weighed, or ()
    stepped(time, timeStep, stretchMasses)      called at the end of each step with those masses [kg],
                                                or [kg/m] in 2D, when it has stretches

`PrescribedPressure` is one for a pressure known in advance, such as `waveMakers.MovingPressure`;
`particleGenerator.ParticleGenerator` is one whose air the water compresses.

Validation status: fails its one validation as set (validation/particleGenerators, 2026-12-20). Under
Wu's patch of pressure 60 h long, P = 0.1 rho g h, moved at 1.5 sqrt(gh), the level at the patch's center
stands 4.7 percent under the fully nonlinear closed form at 64 particles per depth (band 3; -6.0 at 32),
where the boundary element model stands 0.8 percent under. Against the boundary element model, a
cross-check, short patches pass: the surface within 2.7 percent rms of the highest at 64 particles per
depth and 1.3 at 128 (P = 0.02, F = 0.6, t' = 30), and within 1.9 percent before an overturn (P = 0.2,
F = 1), with the crests 4 to 10 percent low. A still tank under half its head keeps to the still tank's
gate, and a pressure held behind a lip holds the two levels P / (rho g) apart within 1.1 percent.
tests/testSurfacePressure.py checks the pressure's force on water of one density within 0.3 percent of P
times its width, the device against the host, and a tank under a uniform pressure against one under none.

References:
-----------
Zhang, S., Fan, Y., Wu, D., Zhang, C. & Hu, X. (2024) -- Dynamical pressure boundary condition for
    weakly-compressible smoothed particle hydrodynamics, arXiv 2403.09485.
Zhu, G., Graham, D., Zheng, S., Hughes, J. & Greaves, D. (2020) -- Hydrodynamics of onshore oscillating
    water column devices: a numerical study using smoothed particle hydrodynamics, Ocean Engineering
    218, 108226.
Mina, B., Tagliafierro, B., Martinez-Estevez, I., Malara, G., Arena, F. & Gomez-Gesteira, M. (2025) --
    SPH chamber model towards pneumatic PTO representation for floating OWC devices, 19th International
    SPHERIC Workshop, Barcelona.

Sean Bowman [12/19/2026]

'''

# Standard library imports
from __future__ import annotations

from typing import Callable

# Third-party imports
import numpy as np

# A stretch's ends are smooth steps this many particle spacings wide, so a particle crossing one does
# not move the mass by its whole self
endWidth = 4.0

class PrescribedPressure:

    '''

    A pressure on the surface known in advance.

    Parameters:
    -----------
    function : Callable
        P(x, t) [Pa], x an array of places along the channel [m] and t the time [s], such as
        `waveMakers.MovingPressure.pressure`

    '''

    stretches: tuple = ()

    def __init__(self, function: Callable[[np.ndarray, float], np.ndarray]) -> None:
        self.function = function

    def pressure(self, x: np.ndarray, time: float) -> np.ndarray:
        '''P at the places x [m] and the time [s], shape of x [Pa].'''
        return np.broadcast_to(np.asarray(self.function(x, time), dtype = float), np.shape(x))

    def stepped(self, time: float, timeStep: float, stretchMasses: np.ndarray) -> None:
        '''Nothing follows from the water.'''

def stretchMasses(x: np.ndarray, masses: np.ndarray, stretches: np.ndarray) -> np.ndarray:

    '''

    The mass of the particles in each stretch of the channel, each end a smooth step s^2 (3 - 2 s)
    centered on it.

    The step is odd about its middle, so over water that fills it evenly the mass is the mass up to
    the end itself.

    Parameters:
    -----------
    x : np.ndarray
        The fluid's places along the channel, shape (N,) [m]
    masses : np.ndarray
        Its particles' masses, shape (N,) [kg]
    stretches : np.ndarray
        (start, end, width of the step at each end), shape (K, 3) [m]

    Returns:
    --------
    np.ndarray : shape (K,) [kg]

    '''

    totals = np.zeros(len(stretches))
    for k, (start, end, width) in enumerate(np.asarray(stretches, dtype = float)):
        rise = np.clip((x - start) / width + 0.5, 0.0, 1.0)
        fall = np.clip((end - x) / width + 0.5, 0.0, 1.0)
        totals[k] = np.sum(masses * rise**2 * (3.0 - 2.0 * rise) * fall**2 * (3.0 - 2.0 * fall))

    return totals
