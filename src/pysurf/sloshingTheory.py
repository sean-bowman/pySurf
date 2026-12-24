# -- pySurf: Linear Sloshing in a Rolling Tank -- #

'''

Linear potential flow in a two-dimensional rectangular tank rolled about the center of its floor:
the reference the rolling frame (`pysurf.rollingTank`) is judged against.

    LinearRollTank      the tank's modes, the rotating rectangle's potential, the modal response to
                        a roll, and the surface and pressure it gives

The tank spans -a <= x <= a, the floor at y = 0, the still level at y = H, and rolls by a small
angle theta(t), counterclockwise positive, about (0, 0). In the ground's frame the flow is
irrotational, Phi harmonic, with the walls and floor moving at theta' J(r), J(r) = (-y, x), and the
surface zeta measured from y = H in the tank's axes. Linearized, the surface conditions are

    zeta_t = Phi_y - theta' x,    Phi_t + g (zeta + x theta) = 0    on y = H

and Phi = theta' Psi + sum_n R_n' phi_n, with Psi the Stokes-Joukowski potential of the rectangle
turning as a rigid body (dPsi/dn = J(r) . n on all four sides) and phi_n = cos(k_n (x + a))
cosh(k_n y) / cosh(k_n H), k_n = n pi / (2a), the sloshing modes. For the rectangle

    Psi = x y - H x + sum_(j odd) c_j sinh(mu_j x) / cosh(mu_j a) cos(mu_j y),   mu_j = j pi / H,
    c_j = 8 H^2 / (j pi)^3

The surface is zeta = sum_n beta_n cos(k_n (x + a)), beta_n = R_n sigma_n^2 / g, sigma_n^2 =
g k_n tanh(k_n H). Projecting the dynamic condition on each mode leaves the odd modes forced,

    beta_n'' + sigma_n^2 beta_n = -(sigma_n^2 / (g a)) (theta'' Psi_n - 2 g theta / k_n^2)
    Psi_n = int Psi(x, H) cos(k_n (x + a)) dx = sum_(j odd) 16 H / ((j pi)^2 (mu_j^2 + k_n^2))

and the even modes at rest. Held at a fixed angle, beta_n = 2 theta / (a k_n^2), the cosine series of
-theta x: the level stays level in the ground. The pressure at a point of the tank is

    p = rho g (H - y) - rho g x theta - rho theta'' Psi(x, y) - rho sum_n R_n'' phi_n(x, y)

Between a front and a back wall b apart (`solveBetweenPlates`) the mean flow relative to the tank, w,
answers its driving acceleration through F(s) = 1 - tanh(q) / q, q = (b / 2) sqrt(s / nu), in the Laplace
variable s (`plateDrag.plateMobility`). w / F + theta' J is then the gradient of a potential with the
inviscid problem's walls, so the shapes Psi and phi_n stand, zeta_t takes F, and each mode obeys

    beta_n (s^2 / F + sigma_n^2) = the same forcing,    R_n'' = (g / sigma_n^2) s^2 beta_n / F

The laminar layers on the floor and end walls, thin beside the depth, are left out.

----------------------------------------------------------------------
                            Validation status
----------------------------------------------------------------------

A closed form derived here, so it is checked as a solution of its own problem
(tests/testSloshingTheory.py): Psi is harmonic and meets its four Neumann conditions; Psi_n
matches quadrature of Psi(x, H); the assembled potential and surface meet the linearized kinematic
and dynamic surface conditions under a roll; held at an angle the surface is the tilted level and the
pressure hydrostatic in the ground; and a slow roll's surface follows the tilt. Between plates, the Laplace inversion returns the
time integration's response as the plates part, and a mode's free decay the rate of the root of
s^2 / F + sigma^2 = 0. Linear: valid while the surface's slope and the roll stay small.

Sean Bowman [12/22/2026]

'''

# Standard library imports
from __future__ import annotations

import math

# Third-party imports
import numpy as np
from scipy.integrate import solve_ivp

# Local imports
from pysurf import constants
from pysurf.plateDrag import plateMobility

#----------------------------------------------------------------------#
# -- Linear Roll Tank -- #
#----------------------------------------------------------------------#

def _sinhOverCosh(mu: np.ndarray, x: np.ndarray, a: float) -> np.ndarray:

    '''sinh(mu x) / cosh(mu a) for |x| <= a, written without overflow.'''

    return (np.exp(mu * (x - a)) - np.exp(-mu * (x + a))) / (1.0 + np.exp(-2.0 * mu * a))

def _coshOverCosh(mu: np.ndarray, x: np.ndarray, a: float) -> np.ndarray:

    '''cosh(mu x) / cosh(mu a) for |x| <= a, written without overflow.'''

    return (np.exp(mu * (x - a)) + np.exp(-mu * (x + a))) / (1.0 + np.exp(-2.0 * mu * a))

class LinearRollTank:

    '''

    A rectangular tank of length L and still depth H rolled about the center of its floor.

    Parameters:
    -----------
    length : float
        L = 2a [m]
    depth : float
        H [m]
    modes : int
        Odd sloshing modes kept, n = 1, 3, ..., 2 modes - 1
    terms : int
        Odd terms j kept in the rotating rectangle's series
    gravity : float
        g [m/s^2]

    '''

    def __init__(self, length: float, depth: float, modes: int = 40, terms: int = 400,
                 gravity: float = constants.gravity) -> None:

        self.halfLength = 0.5 * length          # [m]
        self.depth = depth                      # [m]
        self.gravity = gravity                  # [m/s^2]
        self.orders = 2 * np.arange(modes) + 1
        self.wavenumbers = self.orders * math.pi / length                                       # [1/m]
        self.frequencies = np.sqrt(gravity * self.wavenumbers * np.tanh(self.wavenumbers * depth))   # [rad/s]
        self.terms = 2 * np.arange(terms) + 1
        self.verticalNumbers = self.terms * math.pi / depth                                   # [1/m]
        self.coefficients = 8.0 * depth**2 / (self.terms * math.pi)**3                        # [m^2]
        # Psi_n, the rotating rectangle's potential on the still level projected on each mode
        self.projections = np.array([np.sum(16.0 * depth / ((self.terms * math.pi)**2 * (self.verticalNumbers**2 + k**2)))
                                     for k in self.wavenumbers])                            # [m^3]

    @property
    def firstPeriod(self) -> float:
        '''T1 = 2 pi / sigma_1 [s].'''
        return 2.0 * math.pi / float(self.frequencies[0])

    def rotationPotential(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:

        '''Psi(x, y), the potential of the rectangle turning at unit rate about (0, 0) [m^2].'''

        x, y = np.broadcast_arrays(np.asarray(x, dtype = float), np.asarray(y, dtype = float))
        series = np.zeros(x.shape)
        for mu, c in zip(self.verticalNumbers, self.coefficients):
            series += c * _sinhOverCosh(mu, x, self.halfLength) * np.cos(mu * y)

        return x * y - self.depth * x + series

    def modeShapes(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:

        '''phi_n(x, y) = cos(k_n (x + a)) cosh(k_n y) / cosh(k_n H), shape (modes, ...) [-].'''

        x, y = np.broadcast_arrays(np.asarray(x, dtype = float), np.asarray(y, dtype = float))
        k = self.wavenumbers.reshape((-1,) + (1,) * x.ndim)

        return np.cos(k * (x + self.halfLength)) * _coshOverCosh(k, y, self.depth)

    def solve(self, motion, times: np.ndarray, maxStep: float | None = None) -> dict:

        '''

        The modal response to a roll from rest, sampled at `times`.

        Parameters:
        -----------
        motion : rollingTank.RollMotion
            theta(t) with its rate and acceleration
        times : np.ndarray
            Increasing sample times from 0 [s]
        maxStep : float | None
            The integrator's largest step [s]; a fiftieth of the highest mode's period by default

        Returns:
        --------
        dict : 'times', 'angles', 'rates', 'accelerations' (K,), and 'amplitudes', 'amplitudeRates',
            'amplitudeAccelerations' (K, modes): beta_n and its derivatives [m, m/s, m/s^2], and
            'drivingAccelerations' (K, modes), what the pressure reads, here beta_n''

        '''

        times = np.asarray(times, dtype = float)
        sigma2 = self.frequencies**2
        k2 = self.wavenumbers**2
        scale = sigma2 / (self.gravity * self.halfLength)
        count = len(self.orders)

        def forcing(time: float) -> np.ndarray:
            angle, _, acceleration = motion.state(time)
            return -scale * (acceleration * self.projections - 2.0 * self.gravity * angle / k2)

        def rates(time: float, state: np.ndarray) -> np.ndarray:
            beta, betaRate = state[:count], state[count:]
            return np.concatenate([betaRate, -sigma2 * beta + forcing(time)])

        step = maxStep or (2.0 * math.pi / float(self.frequencies[-1])) / 50.0
        solution = solve_ivp(rates, (0.0, float(times[-1])), np.zeros(2 * count), method = 'DOP853', t_eval = times,
                             rtol = 1e-10, atol = 1e-13, max_step = step)
        if not solution.success:
            raise RuntimeError(f'The modal integration failed: {solution.message}')
        beta, betaRate = solution.y[:count].T, solution.y[count:].T
        states = np.array([motion.state(time) for time in times])
        betaAcceleration = -sigma2 * beta + np.array([forcing(time) for time in times])

        return {'times': times, 'angles': states[:, 0], 'rates': states[:, 1], 'accelerations': states[:, 2],
                'amplitudes': beta, 'amplitudeRates': betaRate, 'amplitudeAccelerations': betaAcceleration,
                'drivingAccelerations': betaAcceleration}

    def solveBetweenPlates(self, motion, times: np.ndarray, gap: float, viscosity: float, step: float = 1e-3) -> dict:

        '''

        The modal response to a roll from rest with the laminar drag of a front and a back wall.

        The forcing goes to s = c + i omega by an FFT over twice the record, c = 12 over that span, which
        leaves e^-12 of the response's end wrapped onto its start.

        Parameters:
        -----------
        motion : rollingTank.RollMotion
            theta(t) with its rate and acceleration
        times : np.ndarray
            Increasing sample times from 0 [s]
        gap : float
            The distance between the walls b [m]
        viscosity : float
            nu [m^2/s]
        step : float
            The transform's sample interval [s]

        Returns:
        --------
        dict : 'times', 'angles', 'rates', 'accelerations' (K,), 'amplitudes' (K, modes) [m] and
            'drivingAccelerations' (K, modes), s^2 beta_n / F [m/s^2], as `surface` and `pressure` take them

        '''

        times = np.asarray(times, dtype = float)
        samples = np.arange(2 * math.ceil(float(times[-1]) / step) + 2) * step
        states = np.array([motion.state(time) for time in samples])
        sigma2 = self.frequencies**2
        forcing = -sigma2 / (self.gravity * self.halfLength) * (
            states[:, 2:3] * self.projections - 2.0 * self.gravity * states[:, 0:1] / self.wavenumbers**2)
        shift = 12.0 / (len(samples) * step)
        s = shift + 2j * np.pi * np.fft.fftfreq(len(samples), step)
        transformed = np.fft.fft(forcing * np.exp(-shift * samples)[:, None], axis = 0)
        beta = transformed / ((s**2 / plateMobility(s, gap, viscosity))[:, None] + sigma2)
        beta = np.fft.ifft(beta, axis = 0).real * np.exp(shift * samples)[:, None]
        driving = forcing - sigma2 * beta
        sampled = lambda values: np.column_stack([np.interp(times, samples, column) for column in values.T])
        states = sampled(states)

        return {'times': times, 'angles': states[:, 0], 'rates': states[:, 1], 'accelerations': states[:, 2],
                'amplitudes': sampled(beta), 'drivingAccelerations': sampled(driving)}

    def surface(self, x: np.ndarray, solution: dict) -> np.ndarray:

        '''zeta at each `x` and sample time, shape (K, len(x)) [m], from the tank's still level in its axes.'''

        x = np.atleast_1d(np.asarray(x, dtype = float))
        shapes = np.cos(self.wavenumbers[:, None] * (x[None, :] + self.halfLength))

        return solution['amplitudes'] @ shapes

    def pressure(self, x: float, y: float, solution: dict, density: float = constants.freshwaterDensity) -> np.ndarray:

        '''The pressure at the tank's point (x, y) at each sample time [Pa], linear in the roll.'''

        shapes = self.modeShapes(np.array(x), np.array(y))
        modal = (self.gravity / self.frequencies**2) * solution['drivingAccelerations'] @ shapes

        return density * (self.gravity * (self.depth - y) - self.gravity * x * solution['angles']
                          - solution['accelerations'] * float(self.rotationPotential(x, y)) - modal)
