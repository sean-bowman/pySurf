# -- pySurf: Rolling Tank -- #

'''

A tank rolled about a horizontal axis, solved in the tank's own axes: the walls stay where they
are and the water feels the frame's forces.

    RollMotion          the roll angle, its rate and acceleration in time, from a record or a harmonic
    frameGravity        gravity written in the tank's axes at a roll angle
    rotationTerms       the frame's Euler, centrifugal and, given velocities, Coriolis accelerations

The roll turns the tank in the plane of its first axis (x, horizontal) and its last (vertical),
about a pivot fixed in the tank. The angle theta is counterclockwise positive seen with x to the
right and the vertical up, so a positive angle raises the +x end. In the tank's axes a particle
at r from the pivot, moving at v relative to the tank, feels

    a_frame = R(theta)^T g - theta'' J(r) + theta'^2 r - 2 theta' J(v),   J(r) = (-r_v, r_x)

with g = (0, -g) in the ground's axes, so R(theta)^T g = (-g sin theta, -g cos theta): gravity
turned into the tank's axes, then the Euler, centrifugal and Coriolis terms of the rotating
frame. In 3D the roll axis is y, and the terms act in x and z alone. A wall particle is fixed in
the tank, so a wall's extrapolated pressure (Adami et al. 2012, g - a_w in the ground's axes)
takes the same body force without the Coriolis term.

----------------------------------------------------------------------
                            Validation status
----------------------------------------------------------------------

The frame's terms are checked against their closed form, and a free particle under them circles
the pivot at -theta' as a particle at rest in the ground must (tests/testRollingTank.py). The
solver with the frame on is judged against linear sloshing theory for SPHERIC test 10's tank rolled
0.5 degrees about the center of its floor (`pysurf.sloshingTheory`, roadmap item 30c): at L / 484
the dynamic pressure at two wall sensors is within 1.05 and 1.62 percent RMS of the theory's
largest value (band 5 percent). Against the benchmark's measured impacts (item 30d) it has no
verdict, and is not validated for impact pressure (validation/wallPressure/README.md).

Sean Bowman [12/22/2026]

'''

# Standard library imports
from __future__ import annotations

import math
from typing import Callable

# Third-party imports
import numpy as np

# Local imports
from pysurf import constants

#----------------------------------------------------------------------#
# -- Roll Motion -- #
#----------------------------------------------------------------------#

class RollMotion:

    '''

    The roll angle theta(t) [rad], its rate [rad/s] and its acceleration [rad/s^2].

    Parameters:
    -----------
    state : Callable[[float], tuple[float, float, float]]
        Time [s] to (theta, theta', theta'')

    '''

    def __init__(self, state: Callable[[float], tuple[float, float, float]]) -> None:

        self._state = state

    def state(self, time: float) -> tuple[float, float, float]:

        '''(theta [rad], theta' [rad/s], theta'' [rad/s^2]) at `time` [s].'''

        return tuple(float(value) for value in self._state(time))

    @classmethod
    def fromRecord(cls, times: np.ndarray, angles: np.ndarray, rates: np.ndarray | None = None,
                   accelerations: np.ndarray | None = None) -> RollMotion:

        '''

        A roll from a record, each quantity interpolated linearly in time and held at its first and
        last values outside the record.

        Parameters:
        -----------
        times : np.ndarray
            Increasing sample times [s]
        angles : np.ndarray
            theta at those times [rad]
        rates, accelerations : np.ndarray | None
            theta' [rad/s] and theta'' [rad/s^2] at those times; None takes them from the record by
            central differences (`np.gradient`)

        '''

        times = np.asarray(times, dtype = float)
        angles = np.asarray(angles, dtype = float)
        if times.ndim != 1 or times.size < 2 or np.any(np.diff(times) <= 0.0):
            raise ValueError('A roll record needs at least two strictly increasing times.')
        if angles.shape != times.shape:
            raise ValueError('The roll record\'s angles must match its times.')
        rates = np.gradient(angles, times) if rates is None else np.asarray(rates, dtype = float)
        accelerations = np.gradient(rates, times) if accelerations is None else np.asarray(accelerations, dtype = float)

        def state(time: float) -> tuple[float, float, float]:
            return (np.interp(time, times, angles), np.interp(time, times, rates), np.interp(time, times, accelerations))

        return cls(state)

    @classmethod
    def harmonic(cls, amplitude: float, period: float, rampTime: float = 0.0) -> RollMotion:

        '''

        theta = A r(t) sin(omega t), with r rising as 1/2 (1 - cos(pi t / t_r)) over `rampTime` and 1
        after, so theta, theta' and theta'' all start from zero.

        Parameters:
        -----------
        amplitude : float
            A [rad]
        period : float
            2 pi / omega [s]
        rampTime : float
            t_r [s]; 0 for none

        '''

        omega = 2.0 * math.pi / period

        def state(time: float) -> tuple[float, float, float]:
            if time <= 0.0:
                return (0.0, 0.0, 0.0)
            ramp, rampRate, rampAcceleration = 1.0, 0.0, 0.0
            if rampTime > 0.0 and time < rampTime:
                phase = math.pi * time / rampTime
                ramp = 0.5 * (1.0 - math.cos(phase))
                rampRate = 0.5 * math.pi / rampTime * math.sin(phase)
                rampAcceleration = 0.5 * (math.pi / rampTime)**2 * math.cos(phase)
            sine, cosine = math.sin(omega * time), math.cos(omega * time)
            return (amplitude * ramp * sine,
                    amplitude * (rampRate * sine + ramp * omega * cosine),
                    amplitude * (rampAcceleration * sine + 2.0 * rampRate * omega * cosine - ramp * omega**2 * sine))

        return cls(state)

#----------------------------------------------------------------------#
# -- Frame Forces -- #
#----------------------------------------------------------------------#

def frameGravity(angle: float, dimensions: int = 2, gravity: float = constants.gravity) -> np.ndarray:

    '''Gravity in the tank's axes at roll angle `angle` [rad]: (-g sin theta, -g cos theta) in x and the vertical [m/s^2].'''

    vector = np.zeros(dimensions)
    vector[0] = -gravity * math.sin(angle)
    vector[-1] = -gravity * math.cos(angle)

    return vector

def rotationTerms(positions: np.ndarray, pivot: np.ndarray, rate: float, acceleration: float,
                  velocities: np.ndarray | None = None) -> np.ndarray:

    '''

    The rotating frame's accelerations on each particle [m/s^2]: -theta'' J(r) + theta'^2 r, and
    -2 theta' J(v) given velocities, with r = position - pivot in the roll plane (x and the last
    axis) and J(r) = (-r_v, r_x).

    Parameters:
    -----------
    positions : np.ndarray
        Particle positions, shape (N, dim) [m]
    pivot : np.ndarray
        The roll axis's point, shape (dim,) [m]
    rate, acceleration : float
        theta' [rad/s] and theta'' [rad/s^2]
    velocities : np.ndarray | None
        Velocities relative to the tank, shape (N, dim) [m/s], for the Coriolis term; None leaves it out

    Returns:
    --------
    np.ndarray : shape (N, dim) [m/s^2]

    '''

    positions = np.asarray(positions, dtype = float)
    offset = positions - np.asarray(pivot, dtype = float)
    horizontal, vertical = offset[:, 0], offset[:, -1]
    result = np.zeros_like(positions)
    result[:, 0] = acceleration * vertical + rate**2 * horizontal
    result[:, -1] = -acceleration * horizontal + rate**2 * vertical
    if velocities is not None:
        velocities = np.asarray(velocities, dtype = float)
        result[:, 0] += 2.0 * rate * velocities[:, -1]
        result[:, -1] -= 2.0 * rate * velocities[:, 0]

    return result
