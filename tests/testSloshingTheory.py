# -- pySurf: Linear Sloshing Theory Tests -- #

'''

Checks of `sloshingTheory.LinearRollTank`, linear potential flow in a rectangular tank rolled about
the center of its floor (particle methods roadmap, item 30c). The theory is derived in the module,
so it is checked as a solution of its own problem: the rotating rectangle's potential is harmonic
and meets its four Neumann conditions, its projection on each mode matches quadrature, the
assembled solution meets the linearized dynamic surface condition under a roll, a tank held at an
angle keeps its level and hydrostatic pressure in the ground, a slow roll's surface follows the
tilt, and the first period matches SPHERIC test 10's T1 for both fills.

Sean Bowman [12/22/2026]

'''

import math

import numpy as np
import pytest
from scipy.integrate import quad

from pysurf import constants
from pysurf.rollingTank import RollMotion
from pysurf.sloshingTheory import LinearRollTank

length, depth = 0.9, 0.3556
tank = LinearRollTank(length, depth)
a = 0.5 * length

def testTheFirstPeriodsMatchTheBenchmarks():

    # SPHERIC test 10: T1 = 2 pi (pi g / L tanh(pi H / L))^(-1/2), 1.1676 s at 355.6 mm and 1.9191 s at
    # 93 mm. The formula gives 1.9174 s at 93 mm with g = 9.80665 (1.9181 s with 9.8); the package's
    # figure sits 0.09 percent above it, a difference no stated g closes
    assert tank.firstPeriod == pytest.approx(1.1676, abs = 2e-4)
    assert LinearRollTank(length, 0.093).firstPeriod == pytest.approx(1.9191, rel = 1e-3)

def testTheRotationPotentialIsHarmonicAndMeetsItsWalls():

    step = 1e-4
    x, y = np.meshgrid(np.linspace(-0.4, 0.4, 9), np.linspace(0.03, 0.32, 7))
    laplacian = (tank.rotationPotential(x + step, y) + tank.rotationPotential(x - step, y) + tank.rotationPotential(x, y + step)
                 + tank.rotationPotential(x, y - step) - 4.0 * tank.rotationPotential(x, y)) / step**2
    assert np.max(np.abs(laplacian)) < 1e-4

    def derivative(axis: int, x0: np.ndarray, y0: np.ndarray) -> np.ndarray:
        dx, dy = (step, 0.0) if axis == 0 else (0.0, step)
        return (tank.rotationPotential(x0 + dx, y0 + dy) - tank.rotationPotential(x0 - dx, y0 - dy)) / (2.0 * step)

    # dPsi/dn = J(r) . n, J(r) = (-y, x): dPsi/dx = -y on both side walls, dPsi/dy = x on the floor and the lid
    heights = np.linspace(0.02, 0.33, 12)
    places = np.linspace(-0.4, 0.4, 12)
    edge = 2.0 * step
    assert derivative(0, np.full(12, a - edge), heights) == pytest.approx(-heights, abs = 2e-3 * depth)
    assert derivative(0, np.full(12, -a + edge), heights) == pytest.approx(-heights, abs = 2e-3 * depth)
    assert derivative(1, places, np.full(12, edge)) == pytest.approx(places, abs = 2e-3 * depth)
    assert derivative(1, places, np.full(12, depth - edge)) == pytest.approx(places, abs = 2e-3 * depth)

def testTheModalProjectionsMatchQuadrature():

    for index in (0, 1, 4):
        k = tank.wavenumbers[index]
        value, _ = quad(lambda x: float(tank.rotationPotential(x, depth)) * math.cos(k * (x + a)), -a, a, limit = 200)
        assert tank.projections[index] == pytest.approx(value, rel = 1e-5)

def testASolutionMeetsTheDynamicSurfaceCondition():

    # Phi_t + g (zeta + x theta) = 0 on y = H, which the modal equations meet in projection
    motion = RollMotion.harmonic(math.radians(1.0), 1.5 * tank.firstPeriod, rampTime = tank.firstPeriod)
    times = np.linspace(0.0, 3.0 * tank.firstPeriod, 31)
    solution = tank.solve(motion, times)
    x = np.linspace(-0.9 * a, 0.9 * a, 41)
    shapes = np.cos(tank.wavenumbers[:, None] * (x[None, :] + a))
    modal = (constants.gravity / tank.frequencies**2) * solution['drivingAccelerations'] @ shapes
    potential = solution['accelerations'][:, None] * tank.rotationPotential(x, depth)[None, :] + modal
    zeta = tank.surface(x, solution)
    residual = potential + constants.gravity * (zeta + x[None, :] * solution['angles'][:, None])
    assert np.max(np.abs(residual)) < 2e-3 * constants.gravity * np.max(np.abs(zeta))

def testAHeldTankKeepsItsLevelInTheGround():

    angle = math.radians(2.0)
    static = 2.0 * angle / (a * tank.wavenumbers**2)
    held = {'angles': np.array([angle]), 'accelerations': np.zeros(1), 'amplitudes': static[None, :],
            'drivingAccelerations': np.zeros((1, len(static)))}
    x = np.linspace(-0.9 * a, 0.9 * a, 19)
    assert tank.surface(x, held)[0] == pytest.approx(-angle * x, abs = 1e-3 * angle * a)
    for point in ((-a, 0.093), (a, 0.222), (0.2, 0.1)):
        expected = constants.freshwaterDensity * constants.gravity * (depth - point[1] - point[0] * angle)
        assert tank.pressure(*point, held)[0] == pytest.approx(expected, rel = 1e-12)

def testASlowRollsSurfaceFollowsTheTilt():

    period = 20.0 * tank.firstPeriod
    motion = RollMotion.harmonic(math.radians(1.0), period, rampTime = period)
    times = np.linspace(1.25 * period, 1.75 * period, 11)
    solution = tank.solve(motion, np.concatenate([[0.0], times]))
    wall = tank.surface([-0.999 * a], solution)[1:, 0]
    # zeta = -theta x at the left wall, x = -a, to within the series' slow convergence at the wall
    assert wall == pytest.approx(a * solution['angles'][1:], abs = 0.01 * a * math.radians(1.0))
