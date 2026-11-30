# -- Tests for the semi-analytical walls' geometry (roadmap item 4) -- #

'''

gamma and its gradient from `pysurf.sphWalls`, for both 2D kernels. gamma is checked against an
independent quadrature of the kernel over the solid: on each circle about the particle, the arc
inside the solid comes from the circle's crossings with the polygon's edges and a point-in-polygon
test of each arc's midpoint, and the arcs are integrated over the radius by adaptive quadrature.
The cases: beside a straight bed, in the right-angled corner of a tank, near the top of its wall,
and at the kink where a flat bed meets a 1:10 slope. gamma's limits are checked exactly (1 beyond
the support, 1/2 on a straight wall, 1/4 in a right-angled corner), and grad gamma against a
central difference of gamma. In the solver, under a uniform pressure the 'difference' gradient
gives no force beside the walls and Ferrand et al.'s symmetric one does; the solver refuses the
semi-analytical walls off the numpy backend, without the extrapolated wall pressure, with
shifting, or without a boundary that carries their geometry.

Sean Bowman [11/29/2026]

'''

import numpy as np
import pytest
from matplotlib.path import Path
from scipy.integrate import quad

from pysurf.sphKernels import CubicSplineKernel, WendlandC2Kernel
from pysurf.sphParticles import ParticleSystem
from pysurf.sphSolver import SimulationConfig, WcsphSolver
from pysurf.sphWalls import SemiAnalyticalTank, WallGeometry, closedWalls, openTankWalls

h = 1.0
kernels = {'cubicSpline': CubicSplineKernel(2), 'wendlandC2': WendlandC2Kernel(2)}

def tank():
    '''A tank 20 h wide with walls 10 h high, segments of 0.3 h, closed 5 h outside.'''
    return openTankWalls(20.0, 10.0, 0.3, 5.0)

def kinkedBed():
    '''A flat bed meeting a 1:10 slope at x = 10 h, walled at both ends.'''
    return closedWalls(np.array([[0.0, 5.0], [0.0, 0.0], [10.0, 0.0], [20.0, 1.0], [20.0, 6.0]]), 0.3, 5.0)

def solidShareByRings(point: np.ndarray, walls, kernel) -> float:

    '''The kernel's integral over the solid, ring by ring, from the circle's crossings with the edges.'''

    polygon = Path(walls.starts)
    starts, ends = walls.starts, walls.ends

    def solidAngle(rho: float) -> float:
        # Crossings of the circle |r - point| = rho with each edge
        along = ends - starts
        relative = starts - point
        a = np.sum(along * along, axis = 1)
        b = 2.0 * np.sum(along * relative, axis = 1)
        c = np.sum(relative * relative, axis = 1) - rho**2
        disc = b**2 - 4.0 * a * c
        angles = []
        for k in np.nonzero(disc >= 0.0)[0]:
            for sign in (-1.0, 1.0):
                t = (-b[k] + sign * np.sqrt(disc[k])) / (2.0 * a[k])
                if 0.0 <= t <= 1.0:
                    crossing = starts[k] + t * along[k] - point
                    angles.append(np.arctan2(crossing[1], crossing[0]))
        if not angles:
            probe = point + np.array([rho, 0.0])
            return 2.0 * np.pi if polygon.contains_point(probe) else 0.0
        angles = np.sort(np.mod(np.array(angles), 2.0 * np.pi))
        arcs = np.diff(np.append(angles, angles[0] + 2.0 * np.pi))
        middles = angles + 0.5 * arcs
        probes = point + rho * np.column_stack([np.cos(middles), np.sin(middles)])
        return float(np.sum(arcs[polygon.contains_points(probes)]))

    # Breakpoints where the crossings change: the distances to the corners and to each edge's foot
    corners = np.linalg.norm(starts - point, axis = 1)
    along = ends - starts
    fraction = np.clip(np.sum((point - starts) * along, axis = 1) / np.sum(along * along, axis = 1), 0.0, 1.0)
    feet = np.linalg.norm(starts + fraction[:, None] * along - point, axis = 1)
    breaks = np.concatenate([corners, feet, [h]])
    breaks = np.unique(breaks[(breaks > 0.0) & (breaks < 2.0 * h)])
    value, _ = quad(lambda rho: kernel.evaluate(rho, h) * rho * solidAngle(rho), 0.0, 2.0 * h, points = breaks,
                    limit = 400, epsabs = 1e-12, epsrel = 1e-11)
    return value

cases = {
    'bed': (tank, [[10.0, 0.05], [10.0, 0.7], [10.3, 1.5], [9.85, 1.95]]),
    'corner': (tank, [[0.4, 0.9], [1.2, 0.3], [0.25, 0.25], [1.7, 1.1]]),
    'wallTop': (tank, [[0.3, 10.5], [0.6, 9.4], [19.5, 10.2]]),
    'kink': (kinkedBed, [[10.0, 0.5], [10.5, 1.0], [9.0, 0.4], [11.0, 0.15]]),
}

# The reference quadrature warns near some breakpoints where the solid's arc changes slope; its value
# still agrees with the divergence form to 1e-7 in every case, which two independent methods would not by chance
@pytest.mark.filterwarnings('ignore::scipy.integrate.IntegrationWarning')
@pytest.mark.parametrize('kernelName', list(kernels))
@pytest.mark.parametrize('case', list(cases))
def testGammaMatchesTheKernelIntegratedOverTheSolid(kernelName, case):

    build, points = cases[case]
    walls, kernel = build(), kernels[kernelName]
    gamma, _, _ = WallGeometry(walls, kernel, h).evaluate(np.array(points))
    for point, value in zip(np.array(points), gamma):
        assert value == pytest.approx(1.0 - solidShareByRings(point, walls, kernel), abs = 1e-7)

@pytest.mark.parametrize('kernelName', list(kernels))
def testGammaTakesItsLimits(kernelName):

    geometry = WallGeometry(tank(), kernels[kernelName], h)
    points = np.array([[10.0, 3.0], [10.0, 1e-12], [1e-12, 1e-12], [1e-12, 5.0]])
    gamma, gradient, _ = geometry.evaluate(points)
    assert gamma[0] == 1.0 and np.all(gradient[0] == 0.0)
    assert gamma[1] == pytest.approx(0.5, abs = 1e-10)
    assert gamma[2] == pytest.approx(0.25, abs = 1e-10)
    assert gamma[3] == pytest.approx(0.5, abs = 1e-10)

@pytest.mark.parametrize('kernelName', list(kernels))
@pytest.mark.parametrize('case', list(cases))
def testTheGradientIsGammasDerivative(kernelName, case):

    build, points = cases[case]
    geometry = WallGeometry(build(), kernels[kernelName], h)
    points = np.array(points)
    _, gradient, (particle, _, pairGradients) = geometry.evaluate(points)
    step = 1e-5 * h
    for axis in range(2):
        shift = np.zeros(2)
        shift[axis] = step
        ahead, _, _ = geometry.evaluate(points + shift)
        behind, _, _ = geometry.evaluate(points - shift)
        assert gradient[:, axis] == pytest.approx((ahead - behind) / (2.0 * step), abs = 1e-7)
    # The pairs carry the whole gradient
    total = np.zeros_like(gradient)
    np.add.at(total, particle, pairGradients)
    assert total == pytest.approx(gradient, abs = 1e-14)

def testBesideAStraightWallTheGradientPointsIntoTheFluid():

    geometry = WallGeometry(tank(), kernels['wendlandC2'], h)
    gamma, gradient, _ = geometry.evaluate(np.array([[10.0, 0.5], [0.5, 5.0], [19.5, 5.0]]))
    assert gradient[0, 1] > 0.0 and abs(gradient[0, 0]) < 1e-12
    assert gradient[1, 0] > 0.0 and abs(gradient[1, 1]) < 1e-12
    assert gradient[2, 0] < 0.0 and abs(gradient[2, 1]) < 1e-12
    assert gamma[0] == pytest.approx(gamma[1], abs = 1e-12) and gamma[1] == pytest.approx(gamma[2], abs = 1e-12)

def testTheSolverOnlyTakes2D():

    with pytest.raises(ValueError, match = '2D'):
        WallGeometry(tank(), WendlandC2Kernel(3), h)

def uniformBox(gradient: str, spacing: float = 0.01):

    '''A tank of fluid at a uniform density above the reference, no gravity, stepped once from rest.'''

    tank = SemiAnalyticalTank(0.1, 0.1, spacing, WendlandC2Kernel(2), 3.0 * spacing)
    particles = ParticleSystem.assemble(tank.fluidLattice(8), tank.positions(), spacing, 1000.0)
    particles.masses[~particles.isFluid] = 1000.0 * tank.volumes()
    config = SimulationConfig(domainMin = np.array([0.0, 0.0]), domainMax = np.array([0.1, 0.1]), particleSpacing = spacing,
                              smoothingLengthRatio = 3.0, kernelType = 'wendlandC2', gravity = np.zeros(2), dimensions = 2,
                              speedOfSound = 20.0, maxTimeStep = 1e-6, wallModel = 'semiAnalytical', wallGradient = gradient,
                              wallPressure = 'extrapolated', densityDiffusion = 'hydrostatic', densityFilterInterval = 0,
                              xsphEpsilon = 0.0, alphaViscosity = 0.01, continuityCorrection = True)
    solver = WcsphSolver(config, boundary = tank)
    solver.initialize(particles)
    particles.densities[:] = 1010.0
    solver.step()
    return particles, solver

def testUnderUniformPressureTheDifferenceFormGivesNoForceBesideTheWalls():

    difference, solver = uniformBox('difference')
    symmetric, _ = uniformBox('symmetric')
    fluid = difference.isFluid
    # The force scale beside a wall: p / (rho h)
    scale = float(difference.pressures[fluid].max()) / (1010.0 * solver._config.smoothingLength)
    assert np.abs(difference.accelerations[fluid]).max() < 1e-10 * scale
    assert np.abs(symmetric.accelerations[fluid]).max() > 1e-3 * scale

def testTheBlendedFormIsTheDifferenceFormBesideTheWallsAndTheSymmetricAtTheSurface():

    blended, solver = uniformBox('blended')
    symmetric, _ = uniformBox('symmetric')
    weight = solver._wallBlend
    near = blended.isFluid & (solver._wallGamma < 1.0)
    full, none = near & (weight == 1.0), near & (weight == 0.0)
    # The deep rows beside the walls take the difference form, the top rows beside the side walls the symmetric
    assert full.sum() > 30 and none.sum() > 20
    assert blended.positions[none, 1].min() > blended.positions[full, 1].max()
    scale = float(blended.pressures[blended.isFluid].max()) / (1010.0 * solver._config.smoothingLength)
    assert np.abs(blended.accelerations[full]).max() < 1e-10 * scale
    assert np.abs(blended.accelerations[none] - symmetric.accelerations[none]).max() < 1e-10 * scale

def testTheSemiAnalyticalWallsRefuseWhatTheyAreNotBuiltFor():

    spacing = 0.01
    tank = SemiAnalyticalTank(0.1, 0.1, spacing, WendlandC2Kernel(2), 3.0 * spacing)
    base = dict(domainMin = np.array([0.0, 0.0]), domainMax = np.array([0.1, 0.1]), particleSpacing = spacing,
                smoothingLengthRatio = 3.0, kernelType = 'wendlandC2', dimensions = 2, wallModel = 'semiAnalytical',
                wallPressure = 'extrapolated')
    for change, message in (({'backend': 'gpu'}, 'numpy backend'), ({'wallPressure': 'continuity'}, 'extrapolated'),
                            ({'particleShifting': True}, 'shifting'), ({'wallGradient': 'mirrored'}, 'Wall gradient'),
                            ({'wallBlendLimits': (0.1, 0.02)}, 'blend limits')):
        with pytest.raises(ValueError, match = message):
            WcsphSolver(SimulationConfig(**dict(base, **change)), boundary = tank)
    with pytest.raises(ValueError, match = 'geometry'):
        WcsphSolver(SimulationConfig(**base), boundary = None)
    with pytest.raises(ValueError, match = 'whole number'):
        SemiAnalyticalTank(0.1005, 0.1, spacing, WendlandC2Kernel(2), 3.0 * spacing)
