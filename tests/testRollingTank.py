# -- pySurf: Rolling Tank Tests -- #

'''

Checks of the rolling tank (`pysurf.rollingTank`, `WcsphSolver.attachRoll`) and the wall probes
(`probedWallPressure`, `WcsphSolver.attachProbes`), particle methods roadmap items 30a and 30b.

The frame's terms match their closed form, and a free particle under them circles the pivot at
-theta', as a particle at rest in the ground does seen from the turning tank. The harmonic roll's
rate and acceleration are its angle's derivatives through the ramp, and a recorded roll
interpolates and holds. In the solver, a roll that stays at zero changes nothing; the device rolls
the water as the host does; a probe on a still tank's wall reads the hydrostatic pressure and a dry
one reads none; and a tank held at a 4 degree tilt with its water level in the ground stays at rest,
its probe reading the hydrostatic pressure along the turned gravity: the hydrostatic diffusion
leaves such a field alone, the walls read it, and the coarse tank stays as near rest as the upright
tank does. The container's standoff force runs alike on the device, the host-driven device and the
host; a dam break in test 10's scheme leaves fluid on the tank's faces without it and none within a
quarter spacing of them with it. The energy budget closes in the rolling tank with the standoff
force on, on the host and on the device, and its frame work in a tank held at an angle is the turned
gravity's. The walls' friction runs alike on the three paths, and the energy budget and a scheme
without viscosity refuse it. Water lying level in the ground while its tank is tilted holds no wave energy
by the budget study's split (`validation/wallPressure/rollEnergy.py`).

Sean Bowman [12/22/2026]

'''

import math

import numpy as np
import pytest
from scipy.spatial import cKDTree

from pysurf import constants
from pysurf.rollingTank import RollMotion, frameGravity, rotationTerms
from pysurf.sphBoundaries import ContainerBoundary
from pysurf.sphEnergy import budgetGroups, energyTerms
from pysurf.sphKernels import createKernel
from pysurf.sphParticles import ParticleSystem, fillRegion, latticePoints
from pysurf.sphSolver import (SimulationConfig, WcsphSolver, densityDiffusionRate, hydrostaticDensity,
                              noSlipWallVelocities, probedWallPressure)

try:
    import warp as wp
except ImportError:
    wp = None
needsCuda = pytest.mark.skipif(wp is None or wp.get_cuda_device_count() == 0, reason = 'needs a CUDA device')

halfLength, height, fill, spacing = 0.15, 0.15, 0.06, 0.005
density, gravity = constants.freshwaterDensity, constants.gravity
soundSpeed = 10.0 * math.sqrt(gravity * fill)
pivot = np.array([0.0, 0.0])

def closedTank(inside = None, standoff: float = 0.0) -> tuple[ContainerBoundary, ParticleSystem]:

    '''A closed tank [-0.15, 0.15] x [0, 0.15] m with water below `inside`, level at 0.06 m by default.'''

    low, high = np.array([-halfLength, 0.0]), np.array([halfLength, height])
    boundary = ContainerBoundary(low, high, spacing, nLayers = 3, openTop = False, standoffStrength = standoff)
    inside = inside or (lambda points: points[:, 1] < fill)
    particles = ParticleSystem.assemble(fillRegion(inside, low, high, spacing), boundary.positions(), spacing, density)

    return boundary, particles

def solverFor(boundary: ContainerBoundary, particles: ParticleSystem, backend: str, surface = fill, **options) -> WcsphSolver:

    '''The δ-SPH scheme of the breaking runs on the small tank, its step fixed below the CFL step so two runs keep one clock.'''

    margin = 4.0 * spacing
    config = SimulationConfig(domainMin = np.array([-halfLength - margin, -margin]),
                              domainMax = np.array([halfLength + margin, height + margin]), particleSpacing = spacing,
                              smoothingLengthRatio = 1.3, referenceDensity = density, maxTimeStep = 1e-4,
                              speedOfSound = soundSpeed, alphaViscosity = 0.01, backend = backend, initialSurface = surface,
                              kernelType = 'wendlandC2', densityFilterInterval = 0, densityDiffusion = 'hydrostatic',
                              xsphEpsilon = 0.0, wallPressure = 'extrapolated', continuityCorrection = True,
                              densityFloor = 0.9, viscosityLimiter = True, **options)
    solver = WcsphSolver(config, boundary = boundary)
    solver.initialize(particles)

    return solver

def run(solver: WcsphSolver, untilTime: float, resident: bool) -> None:

    '''Step to `untilTime` [s] on the device (`advance`) or one step at a time from the host.'''

    if resident:
        solver.advance(untilTime)
        return
    while solver.time < untilTime - 1e-12:
        solver.step()

def testTheFrameTermsMatchTheirClosedForm():

    angle = math.radians(4.0)
    assert frameGravity(angle) == pytest.approx([-gravity * math.sin(angle), -gravity * math.cos(angle)], rel = 1e-15)
    assert frameGravity(0.3, dimensions = 3)[1] == 0.0

    positions = np.array([[0.3, 0.2], [-0.45, 0.093]])
    velocities = np.array([[1.0, -0.5], [0.2, 0.7]])
    rate, acceleration, center = 0.4, -1.5, np.array([0.1, -0.05])
    r = positions - center
    expected = np.column_stack([acceleration * r[:, 1] + rate**2 * r[:, 0] + 2.0 * rate * velocities[:, 1],
                                -acceleration * r[:, 0] + rate**2 * r[:, 1] - 2.0 * rate * velocities[:, 0]])
    assert rotationTerms(positions, center, rate, acceleration, velocities) == pytest.approx(expected, rel = 1e-14)
    # In 3D the roll axis is y: nothing acts along it
    spatial = rotationTerms(np.array([[0.3, 5.0, 0.2]]), np.zeros(3), rate, acceleration, np.array([[1.0, 9.0, -0.5]]))
    assert spatial[0, 1] == 0.0
    assert spatial[0, [0, 2]] == pytest.approx(rotationTerms(np.array([[0.3, 0.2]]), np.zeros(2), rate, acceleration,
                                                             np.array([[1.0, -0.5]]))[0], rel = 1e-14)

def testAFreeParticleCirclesThePivot():

    # At rest in the ground, a particle seen from a tank turning at Omega circles the pivot at -Omega
    omega, start = 1.3, np.array([0.4, 0.25])
    position, velocity = start.copy(), -omega * np.array([-start[1], start[0]])

    def rates(x: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return v, rotationTerms(x[None, :], np.zeros(2), omega, 0.0, v[None, :])[0]

    period = 2.0 * math.pi / omega
    count = 4000
    dt = period / count
    for _ in range(count):
        k1 = rates(position, velocity)
        k2 = rates(position + 0.5 * dt * k1[0], velocity + 0.5 * dt * k1[1])
        k3 = rates(position + 0.5 * dt * k2[0], velocity + 0.5 * dt * k2[1])
        k4 = rates(position + dt * k3[0], velocity + dt * k3[1])
        position = position + dt / 6.0 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
        velocity = velocity + dt / 6.0 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
        if _ == count // 4 - 1:
            quarter = position.copy()

    # A quarter turn back, then the full circle home
    assert quarter == pytest.approx([start[1], -start[0]], abs = 1e-9)
    assert position == pytest.approx(start, abs = 1e-9)

def testTheHarmonicRollsDerivativesAgree():

    motion = RollMotion.harmonic(math.radians(4.0), 1.2, rampTime = 1.2)
    assert motion.state(0.0) == (0.0, 0.0, 0.0)
    step = 1e-6
    for time in (0.05, 0.6, 1.1, 1.2, 1.7, 3.3):
        angle, rate, acceleration = motion.state(time)
        assert (motion.state(time + step)[0] - motion.state(time - step)[0]) / (2.0 * step) == pytest.approx(rate, abs = 1e-8)
        assert (motion.state(time + step)[1] - motion.state(time - step)[1]) / (2.0 * step) == pytest.approx(acceleration,
                                                                                                          abs = 1e-6)
    # Past the ramp, a plain sine
    assert motion.state(2.0)[0] == pytest.approx(math.radians(4.0) * math.sin(2.0 * math.pi * 2.0 / 1.2), rel = 1e-14)

def testARecordedRollInterpolatesAndHolds():

    times = np.linspace(0.0, 2.0, 201)
    motion = RollMotion.fromRecord(times, 0.05 * np.sin(times))
    angle, rate, acceleration = motion.state(0.987)
    assert angle == pytest.approx(0.05 * math.sin(0.987), abs = 1e-6)
    assert rate == pytest.approx(0.05 * math.cos(0.987), abs = 1e-5)
    assert acceleration == pytest.approx(-0.05 * math.sin(0.987), abs = 1e-4)
    assert motion.state(5.0) == motion.state(2.0)
    given = RollMotion.fromRecord(times, times, np.ones_like(times), np.zeros_like(times))
    assert given.state(1.234) == pytest.approx((1.234, 1.0, 0.0), abs = 1e-14)
    with pytest.raises(ValueError):
        RollMotion.fromRecord(times[::-1], times)

@pytest.mark.parametrize('backend', ['numpy', pytest.param('gpu', marks = needsCuda)])
def testAZeroRollChangesNothing(backend):

    finals = []
    for attach in (False, True):
        boundary, particles = closedTank(lambda points: points[:, 1] < fill + 0.3 * points[:, 0])
        solver = solverFor(boundary, particles, backend, surface = lambda x: fill + 0.3 * x)
        if attach:
            solver.attachRoll(RollMotion(lambda time: (0.0, 0.0, 0.0)), pivot)
        run(solver, 0.02, backend == 'gpu')
        finals.append(particles.positions[particles.isFluid].copy())

    assert np.max(np.abs(finals[0] - finals[1])) <= 1e-12

@needsCuda
def testTheDeviceRollsAsTheHostDoes():

    runs = {}
    for name, backend, resident in (('device', 'gpu', True), ('hostDriven', 'gpu', False), ('host', 'numpy', False)):
        boundary, particles = closedTank()
        solver = solverFor(boundary, particles, backend)
        solver.attachRoll(RollMotion.harmonic(math.radians(8.0), 0.6), pivot)
        run(solver, 0.1, resident)
        runs[name] = (solver.clock['step'], particles.positions[particles.isFluid].copy())

    assert runs['device'][0] == runs['host'][0] == runs['hostDriven'][0]
    assert np.max(np.abs(runs['device'][1] - runs['host'][1])) < 1e-5
    assert np.max(np.abs(runs['hostDriven'][1] - runs['host'][1])) < 1e-5
    # The roll moved the water: against the same run with no roll
    boundary, particles = closedTank()
    still = solverFor(boundary, particles, 'gpu')
    run(still, 0.1, True)
    assert np.max(np.abs(runs['device'][1] - particles.positions[particles.isFluid])) > 0.1 * spacing

@pytest.mark.parametrize('backend', ['numpy', pytest.param('gpu', marks = needsCuda)])
def testAStillTankProbeReadsHydrostatic(backend):

    boundary, particles = closedTank()
    solver = solverFor(boundary, particles, backend)
    heights = np.array([0.01, 0.03, 0.045, 0.1])
    solver.attachProbes(np.column_stack([np.full(heights.size, -halfLength), heights]))
    for _ in range(3):
        solver.step()
    record = solver.probeRecord

    assert record['pressures'].shape == (3, 4) and record['times'][0] == 0.0
    last = record['pressures'][-1]
    expected = density * gravity * (fill - heights[:3])
    assert last[:3] == pytest.approx(expected, rel = 0.01)
    # The dry probe: no fluid in its support
    assert last[3] == 0.0 and record['volumes'][-1, 3] == 0.0
    # A wet point on a flat wall holds about half a support of water
    assert record['volumes'][-1, :2] == pytest.approx([0.5, 0.5], abs = 0.08)

def testProbesStayAKernelsSupportFromAPeriodicSeam():

    spacing, width = 0.01, 0.2
    solver = WcsphSolver(SimulationConfig(particleSpacing = spacing, dimensions = 3, domainMin = np.zeros(3),
                                          domainMax = np.array([0.2, width, 0.2]), gravity = np.array([0.0, 0.0, -gravity]),
                                          periodicWidth = width))
    support = solver._config.supportRadius
    solver.attachProbes(np.array([[0.0, 0.5 * width, 0.05], [0.0, 1.01 * support, 0.05]]))
    for y in (0.5 * support, width - 0.5 * support):
        with pytest.raises(ValueError, match = 'periodic seam'):
            solver.attachProbes(np.array([[0.0, y, 0.05]]))
    # A refused call leaves the probes as they were
    assert len(solver.probeRecord['points']) == 2

@needsCuda
def testTakingOffNoRollLeavesTheDeviceAsItWas():

    # Gravity off the vertical, as a sloped channel's: the diffusion's height stays the last axis's
    boundary, particles = closedTank()
    solver = solverFor(boundary, particles, 'gpu')
    solver._config.gravity = np.array([1.0, -gravity])
    before = np.array(solver._gpu._upward)
    solver.attachRoll(None, pivot)
    assert np.array_equal(np.array(solver._gpu._upward), before)

def testTheHostProbeCarriesTheBodyForce():

    # Two fluid particles at one pressure: the probe adds rho g . (x - r) through the kernel average
    kernel = createKernel('wendlandC2', 2)
    positions = np.array([[0.0, 0.004], [0.002, 0.003]])
    densities, pressures = np.full(2, 1000.0), np.full(2, 50.0)
    point = np.array([[0.0, 0.0]])
    body = np.array([0.3, -9.8])
    pressure, volume = probedWallPressure(point, positions, densities, pressures, 1e-3, np.array([True, True]), kernel,
                                          0.003, body)
    weights = kernel.evaluateBatch(np.linalg.norm(point - positions, axis = 1), 0.003)
    expected = np.sum(weights * (50.0 + 1000.0 * ((point - positions) @ body))) / np.sum(weights)
    assert pressure[0] == pytest.approx(expected, rel = 1e-13)
    assert volume[0] == pytest.approx(np.sum(weights * 1e-3 / 1000.0), rel = 1e-13)

def tiltedTank(backend: str, angle: float) -> tuple[WcsphSolver, ParticleSystem, np.ndarray, float]:

    '''

    The tank held at `angle` [rad] with its water level in the ground: the surface tilts by -theta
    in the tank's axes through (0, fill), and the density is hydrostatic along the turned gravity.
    Returns the solver, the particles, the unit vector against the turned gravity, and the level
    along it [m].

    '''

    upward = np.array([math.sin(angle), math.cos(angle)])
    level = fill * upward[1]
    boundary, particles = closedTank(lambda points: points @ upward < level)
    solver = solverFor(boundary, particles, backend, surface = None)
    particles.densities = hydrostaticDensity(level - particles.positions @ upward, density, soundSpeed, gravity)
    solver.attachRoll(RollMotion(lambda time: (angle, 0.0, 0.0)), pivot)

    return solver, particles, upward, level

def testTheDiffusionMeasuresHeightAlongTheTurnedGravity():

    # A lattice patch under a level surface, hydrostatic along gravity. A full support cancels any
    # linear field by symmetry; under the surface, where the support is cut, the hydrostatic
    # subtraction must remove the field pair by pair. Turned 4 degrees, the subtraction along the
    # turned gravity leaves the water as nearly alone as upright water is left; along the tank's
    # vertical it diffuses the field's horizontal part, rho0 g sin(theta) / c0^2 across a pair
    kernel = createKernel('wendlandC2', 2)
    h = 1.3 * spacing
    lattice = np.stack(np.meshgrid(np.arange(-15, 16), np.arange(-15, 16)), axis = -1).reshape(-1, 2) * spacing
    rates = {}
    for name, angle, turned in (('upright', 0.0, True), ('turned', 4.0, True), ('vertical', 4.0, False)):
        upward = np.array([math.sin(math.radians(angle)), math.cos(math.radians(angle))])
        points = lattice[lattice @ upward < 0.0]
        densities = hydrostaticDensity(-points @ upward, density, soundSpeed, gravity)
        i, j = (np.array(side) for side in zip(*cKDTree(points).query_pairs(2.0 * h)))
        separation = points[i] - points[j]
        distance = np.linalg.norm(separation, axis = 1)
        gradients = kernel.gradientBatch(separation, distance, h)
        rate = densityDiffusionRate(density * spacing**2, densities, i, j, separation, distance, gradients, len(points), h,
                                    soundSpeed, 0.1, density, gravity, upward = upward if turned else None)
        inner = np.all(np.abs(points) < 10.0 * spacing, axis = 1)
        rates[name] = np.max(np.abs(rate[inner]))

    assert rates['turned'] < 1.2 * rates['upright']
    assert rates['turned'] < 0.1 * rates['vertical']

def testATiltedTanksWallsReadTheTurnedHydrostatic():

    angle = math.radians(4.0)
    solver, particles, upward, level = tiltedTank('numpy', angle)
    solver.step()
    walls = ~particles.isFluid
    below = walls & (particles.positions @ upward < level - 3.0 * spacing) & (particles.pressures > 0.0)
    expected = density * gravity * (level - particles.positions[below] @ upward)
    head = density * gravity * fill
    assert np.max(np.abs(particles.pressures[below] - expected)) < 0.02 * head
    # Read along the tank's vertical instead, the side walls would be off by rho g x sin(theta), 10 percent of the head
    assert np.max(np.abs(density * gravity * particles.positions[below, 0] * math.sin(angle))) > 0.08 * head

@needsCuda
def testATiltedTankStaysNearRest():

    # The coarse tank is not quiet upright either: it stirs to about 0.02 sqrt(g d) by 0.3 s and its
    # probes settle 4 percent above the lattice's hydrostatic head. Tilted, the stepped surface stirs
    # it twice as much, and its probes must read the turned head as the upright probes read theirs.
    # A frame term with the wrong sign, or walls reading the untilted gravity, drive the water at
    # g sin(theta) and stir it ten times more
    probes = np.array([[-halfLength, 0.02], [halfLength, 0.02]])
    ratios, speeds = {}, {}
    for angle in (0.0, 4.0):
        solver, particles, upward, level = tiltedTank('gpu', math.radians(angle))
        solver.attachProbes(probes)
        solver.advance(0.3)
        record = solver.probeRecord
        late = record['times'] > 0.2
        ratios[angle] = record['pressures'][late].mean(axis = 0) / (density * gravity * (level - probes @ upward))
        speeds[angle] = np.max(np.linalg.norm(particles.velocities[particles.isFluid], axis = 1)) / math.sqrt(gravity * fill)

    assert speeds[4.0] < 0.1
    assert ratios[4.0] == pytest.approx(ratios[0.0], abs = 0.01)

#----------------------------------------------------------------------#
# -- The container's standoff force -- #
#----------------------------------------------------------------------#

@needsCuda
def testTheStandoffForceRunsAlikeOnEveryPath():

    # The water starts a quarter spacing low, so the floor's force acts on its bottom row from the first step
    runs = {}
    for name, backend, resident, standoff in (('device', 'gpu', True, 0.1), ('hostDriven', 'gpu', False, 0.1),
                                              ('host', 'numpy', False, 0.1), ('none', 'gpu', True, 0.0)):
        boundary, particles = closedTank(standoff = standoff)
        particles.positions[particles.isFluid, 1] -= 0.25 * spacing
        solver = solverFor(boundary, particles, backend)
        run(solver, 0.1, resident)
        runs[name] = (solver.clock['step'], particles.positions[particles.isFluid].copy())

    assert runs['device'][0] == runs['host'][0] == runs['hostDriven'][0]
    assert np.max(np.abs(runs['device'][1] - runs['host'][1])) < 1e-5
    assert np.max(np.abs(runs['hostDriven'][1] - runs['host'][1])) < 1e-5
    # The force moved the bottom row: against the same run without it
    assert np.max(np.abs(runs['device'][1] - runs['none'][1])) > 0.02 * spacing

def damBreak(standoff: float) -> tuple[ParticleSystem, float]:

    '''A 0.3 m square column released in test 10's closed tank (0.9 x 0.508 m) at L / 121 on test 10's scheme, run
    0.3 s on the device; the particles and the spacing [m].'''

    halfWidth, roof, column = 0.45, 0.508, 0.3
    dx = 2.0 * halfWidth / 121
    low, high = np.array([-halfWidth, 0.0]), np.array([halfWidth, roof])
    boundary = ContainerBoundary(low, high, dx, nLayers = 6, openTop = False, standoffStrength = standoff)
    water = latticePoints([-halfWidth, 0.0], [-halfWidth + column - 0.25 * dx, column - 0.25 * dx], dx)
    particles = ParticleSystem.assemble(water, boundary.positions(), dx, density)
    margin = 7.0 * dx
    config = SimulationConfig(domainMin = low - margin, domainMax = high + margin, particleSpacing = dx,
                              smoothingLengthRatio = 3.0, referenceDensity = density, maxTimeStep = 1.0,
                              speedOfSound = 20.0 * math.sqrt(gravity * column), alphaViscosity = 0.01, backend = 'gpu',
                              initialSurface = column, kernelType = 'wendlandC2', densityFilterInterval = 0,
                              densityDiffusion = 'hydrostatic', xsphEpsilon = 0.0, wallPressure = 'extrapolated',
                              continuityCorrection = True, densityFloor = 0.9, viscosityLimiter = True,
                              kinematicViscosity = 8.96e-7)
    solver = WcsphSolver(config, boundary = boundary)
    solver.initialize(particles)
    solver.advance(0.3)

    return particles, dx

@needsCuda
def testADamBreakLeavesNoFluidOnTheFacesWithTheStandoffForce():

    gaps = {}
    for standoff in (0.0, 0.1):
        particles, dx = damBreak(standoff)
        x, y = particles.positions[particles.isFluid].T
        gaps[standoff] = np.minimum.reduce([x + 0.45, 0.45 - x, y, 0.508 - y]) / dx

    # Without it the surge's toe and the water pressed on the floor stay on the faces (64 particles at 0.3 s)
    assert np.sum(gaps[0.0] <= 1e-9) > 20
    assert np.min(gaps[0.1]) > 0.25

def budgetRun(backend: str, motion: RollMotion, steps: int = 400) -> tuple[WcsphSolver, dict, float]:

    '''A small tank rolled for `steps` steps with the budget on: the solver, its terms, and the change of K + P + E_C [J/m].'''

    boundary, particles = closedTank(standoff = 0.1)
    solver = solverFor(boundary, particles, backend)
    solver.attachRoll(motion, np.zeros(2))
    solver.trackEnergy()
    energy = lambda: solver.currentState.kineticEnergy + solver.currentState.potentialEnergy + solver.elasticEnergy
    start = energy()
    if backend == 'gpu':
        solver.advance(10.0, maxSteps = steps)
    else:
        for _ in range(steps):
            solver.step()

    return solver, solver.energyBudget, energy() - start

fastRoll = RollMotion.harmonic(math.radians(8.0), 0.2)

def testTheEnergyBudgetClosesInARollingTank():

    _, budget, change = budgetRun('numpy', fastRoll)
    moved = sum(abs(value) for value in budget.values())

    assert sum(budget.values()) == pytest.approx(change, abs = 1e-9 * moved)
    # The roll does work on the water, and the water pressed on the walls works against the standoff force
    assert budget['frameWork'] != 0.0 and budget['standoffWork'] != 0.0
    assert budgetGroups(budget)['frame'] == budget['frameWork']

@needsCuda
def testTheDeviceBudgetFollowsTheHostsInARollingTank():

    _, expected, _ = budgetRun('numpy', fastRoll)
    _, budget, change = budgetRun('gpu', fastRoll)
    moved = sum(abs(value) for value in expected.values())

    assert sum(budget.values()) == pytest.approx(change, abs = 1e-5 * moved)
    for name in energyTerms:
        assert budget[name] == pytest.approx(expected[name], abs = 1e-3 * moved), name

@pytest.mark.parametrize('backend', ['numpy', pytest.param('gpu', marks = needsCuda)])
def testTheFramesWorkInATankHeldAtAnAngleIsTheTurnedGravitys(backend):

    # No rate: the frame's work is that of g (0, 1) turned less at rest over the fluid's displacement
    angle = math.radians(4.0)
    held = RollMotion.fromRecord(np.array([0.0, 1.0]), np.full(2, angle), np.zeros(2), np.zeros(2))
    boundary, particles = closedTank(standoff = 0.1)
    start = particles.positions[particles.isFluid].copy()
    solver = solverFor(boundary, particles, backend)
    solver.attachRoll(held, np.zeros(2))
    solver.trackEnergy()
    if backend == 'gpu':
        solver.advance(10.0, maxSteps = 200)
    else:
        for _ in range(200):
            solver.step()
    moved = np.sum(particles.positions[particles.isFluid] - start, axis = 0) * particles.masses[0]
    turned = frameGravity(angle) - np.array([0.0, -gravity])

    # The velocity's mean over a step against its end, a first-order difference
    assert solver.energyBudget['frameWork'] == pytest.approx(float(turned @ moved), rel = 0.02)

def testANoSlipWallReflectsTheFluidsMeanVelocity():

    # A moving wall particle beside two fluid ones, one pair in each order, and a wall particle out of reach
    velocities = np.array([[1.0, 0.0], [3.0, 2.0], [0.5, -0.5], [0.2, 0.1]])
    isFluid = np.array([True, True, False, False])
    reflected = noSlipWallVelocities(velocities, np.array([0, 2, 0]), np.array([2, 1, 1]), np.array([1.0, 3.0, 5.0]), isFluid)
    assert reflected[2] == pytest.approx([2.0 * 0.5 - 2.5, 2.0 * -0.5 - 1.5], rel = 1e-14)
    assert np.array_equal(reflected[[0, 1, 3]], velocities[[0, 1, 3]])

@needsCuda
def testTheWallsFrictionRunsAlikeOnEveryPath():

    runs = {}
    for name, backend, resident, friction in (('host', 'numpy', False, True), ('driven', 'gpu', False, True),
                                              ('device', 'gpu', True, True), ('none', 'gpu', True, False)):
        boundary, particles = closedTank()
        water = particles.isFluid
        # A shear over the floor, with an oil's viscosity to act on it
        particles.velocities[water, 0] = 0.1 * np.cos(np.pi * particles.positions[water, 0] / (2.0 * halfLength))
        solver = solverFor(boundary, particles, backend, kinematicViscosity = 5e-5, wallFriction = friction)
        run(solver, 0.05, resident)
        runs[name] = particles.velocities[water].copy()

    for name in ('driven', 'device'):
        assert np.max(np.abs(runs[name] - runs['host'])) < 1e-4
    assert np.max(np.abs(runs['device'] - runs['none'])) > 0.01

def testTheEnergyBudgetAndAnInviscidSchemeRefuseTheWallsFriction():

    boundary, particles = closedTank()
    solver = solverFor(boundary, particles, 'numpy', kinematicViscosity = 5e-5, wallFriction = True)
    with pytest.raises(ValueError, match = 'friction'):
        solver.trackEnergy()
    with pytest.raises(ValueError, match = 'kinematicViscosity'):
        solverFor(boundary, particles, 'numpy', wallFriction = True)

def testLevelWaterInATiltedTankHoldsNoWaveEnergy(wallPressureModule):

    # The split's level potential against the centroid of level water found by quadrature
    rollEnergy = wallPressureModule('rollEnergy')
    spec = rollEnergy.test10.reference['cases']['roofWater']
    spacing = rollEnergy.tankSpacing(242)
    depth, length = rollEnergy.latticeDepth(spec['fill'], spacing), rollEnergy.tankLength
    angles = np.radians([0.0, 1.0, -2.5, 4.0])
    x = (np.arange(20000) + 0.5) / 20000 * length - 0.5 * length
    tops = depth - np.tan(angles)[:, None] * x
    centers = np.stack([(x * tops).mean(axis = 1), (0.5 * tops**2).mean(axis = 1)]) / depth
    columns = {name: np.zeros(len(angles)) for name in [*rollEnergy.stateColumns, *energyTerms]}
    columns.update(angle = angles, centerX = centers[0], centerY = centers[1], time = np.arange(len(angles)))
    parts = rollEnergy.split({'case': 'roofWater', 'spacing': spacing, 'columns': columns})
    potential = 998.0 * constants.gravity * length * depth**2 / 2
    assert np.max(np.abs(parts['wave'])) < 1e-8 * potential
    # Lifting the water's center by a millimeter holds the lift's work
    columns['centerY'] = centers[1] + np.array([0.0, 1e-3, 1e-3, 1e-3])
    lifted = rollEnergy.split({'case': 'roofWater', 'spacing': spacing, 'columns': columns})['wave'][1:]
    assert np.allclose(lifted, 998.0 * constants.gravity * length * depth * 1e-3 * np.cos(angles[1:]), rtol = 1e-6)
