# -- pySurf: Pressure on the Particle Model's Surface Tests -- #

'''

Checks of `WcsphSolver.attachSurfacePressure` and `surfacePressure` (particle methods roadmap, item 22h,
criterion 1, set before the build):

- nothing attached, or a pressure of zero, leaves a run bit for bit as it was, on the host and the device;
- the device's accelerations under a pressure that varies along the channel within 1e-5 of the host's
  largest;
- the pressure's net force on water of even density within 1 percent of its integral along the surface;
- water under a uniform pressure moves as it does under none.

The still tank's gate and the two levels across a lip take longer runs: validation/particleGenerators/checks.py.

Sean Bowman [12/19/2026]

'''

import copy
import math

import numpy as np
import pytest

from pysurf import constants
from pysurf.bathymetry import Bathymetry
from pysurf.sphBoundaries import BedBoundary
from pysurf.sphParticles import ParticleSystem, latticePoints
from pysurf.sphSolver import SimulationConfig, WcsphSolver, pairAccelerations
from pysurf.surfacePressure import PrescribedPressure, stretchMasses

try:
    import warp as wp
except ImportError:
    wp = None
needsWarp = pytest.mark.skipif(wp is None, reason = 'needs warp')

depth, spacing, length = 0.5, 1.0 / 32.0, 2.0
head = constants.freshwaterDensity * constants.gravity * depth                   # [Pa]

def tank(backend: str = 'numpy', moving: bool = False, **options) -> WcsphSolver:

    '''A closed tank of water on the breaking runs' delta-SPH scheme, at rest or sloshing.'''

    bed = Bathymetry([0.0, length], [0.0, 0.0], stillWaterLevel = depth)
    boundary = BedBoundary(bed, spacing, nLayers = 6, wallTop = 2.0 * depth, endWallTop = 2.0 * depth)
    fluid = latticePoints([0.0, 0.0], [length, depth], spacing)
    speed = 0.2 * np.sin(math.pi * fluid[:, 0] / length) if moving else np.zeros(len(fluid))
    particles = ParticleSystem.assemble(fluid, boundary.positions(), spacing, constants.freshwaterDensity,
                                        np.column_stack([speed, np.zeros(len(fluid))]))
    margin = 7.0 * spacing
    settings = dict(smoothingLengthRatio = 3.0, referenceDensity = constants.freshwaterDensity, maxTimeStep = 1.0,
                    speedOfSound = 10.0 * math.sqrt(constants.gravity * depth), alphaViscosity = 0.01, backend = backend,
                    initialSurface = depth, kernelType = 'wendlandC2', densityFilterInterval = 0,
                    densityDiffusion = 'hydrostatic', xsphEpsilon = 0.0, wallPressure = 'extrapolated',
                    continuityCorrection = True, densityFloor = 0.9, viscosityLimiter = True)
    config = SimulationConfig(domainMin = np.array([-margin, -margin]), domainMax = np.array([length + margin, 2.0 * depth]),
                              particleSpacing = spacing, **{**settings, **options})
    solver = WcsphSolver(config, boundary = boundary)
    solver.initialize(particles)

    return solver

def state(solver: WcsphSolver) -> np.ndarray:
    '''Places, velocities and densities in one array.'''
    p = solver.particles
    return np.column_stack([p.positions, p.velocities, p.densities])

@pytest.mark.parametrize('backend, onDevice', [('numpy', False), pytest.param('gpu', False, marks = needsWarp),
                                               pytest.param('gpu', True, marks = needsWarp)])
def testNoPressureChangesNothing(backend: str, onDevice: bool) -> None:

    plain, pressed = tank(backend, moving = True), tank(backend, moving = True)
    pressed.attachSurfacePressure(PrescribedPressure(lambda x, t: 0.0 * x))
    for solver in (plain, pressed):
        if onDevice:
            solver.advance(0.05)
        else:
            for _ in range(25):
                solver.step()

    assert np.array_equal(state(plain), state(pressed))

def testDetachedPressureChangesNothing() -> None:

    plain, pressed = tank(moving = True), tank(moving = True)
    pressed.attachSurfacePressure(PrescribedPressure(lambda x, t: 0.2 * head + 0.0 * x))
    pressed.attachSurfacePressure(None)
    for solver in (plain, pressed):
        for _ in range(5):
            solver.step()

    assert np.array_equal(state(plain), state(pressed))

@needsWarp
def testDeviceMatchesHost() -> None:

    '''One evaluation of the rates on the same disturbed water: pressures and accelerations.'''

    wavy = PrescribedPressure(lambda x, t: 0.3 * head * (1.0 + np.sin(2.0 * math.pi * x / length)))
    host, device = tank('numpy', moving = True), tank('gpu', moving = True)
    for _ in range(40):
        host.step()
    device.restore(copy.deepcopy(host.particles), **host.clock)
    for solver in (host, device):
        solver.attachSurfacePressure(wavy)
        solver.step()
    expected, read = host.particles, device.particles

    scale = np.abs(expected.accelerations).max()
    assert np.abs(read.accelerations - expected.accelerations).max() < 1e-5 * scale
    assert np.abs(read.pressures - expected.pressures).max() < 1e-5 * np.abs(expected.pressures).max()

@pytest.mark.parametrize('even, shortfall', [(True, 0.0), (False, 0.02)])
def testNetForceIsPressureTimesWidth(even: bool, shortfall: float) -> None:

    '''

    The force a patch of pressure adds to still water: its integral along the surface, downward.

    On water of one density the sum is the integral. The solver lays its water on an even lattice with
    the density rising by 1 percent to the bed, so m / rho is not quite a particle's share of the space,
    and the term alone falls short by 2 P (delta rho / rho), 2 percent. Under a pressure the water has
    taken up, its own pressure sum carries the same error with the other sign, and the two cancel
    (`testUniformPressureMovesNothingMore`).

    '''

    pressure = 0.4 * head
    solver = tank()
    p = solver.particles
    if even:
        p.densities = np.full(p.nParticles, constants.freshwaterDensity)
    x = p.positions[:, 0]
    patch = np.where(np.abs(x - 1.0) < 0.5, 0.5 * pressure * (1.0 + np.cos(2.0 * math.pi * (x - 1.0))), 0.0)
    i, j = solver._pairs
    gradients = solver._kernel.gradientBatch(solver._separation, solver._distance, solver._pairLength)
    nothing = np.zeros(p.nParticles)
    accelerations = pairAccelerations(p.masses, p.densities, nothing, i, j, gradients, np.zeros(len(i)), p.nParticles,
                                      above = patch)
    added = np.sum(p.masses[p.isFluid, None] * accelerations[p.isFluid], axis = 0) / (0.5 * pressure)

    assert added[1] == pytest.approx(-1.0 + shortfall, abs = 0.003)
    assert abs(added[0]) < 0.003

@needsWarp
def testUniformPressureMovesNothingMore() -> None:

    '''Water laid down in equilibrium under a uniform pressure sloshes as it does under none.'''

    pressure = 0.5 * head
    plain, pressed = tank('gpu', moving = True), tank('gpu', moving = True)
    p, config = pressed.particles, pressed.config
    stiffness = config.referenceDensity * pressed.speedOfSound**2 / 7.0
    p.densities = config.referenceDensity * ((p.densities / config.referenceDensity)**7 + pressure / stiffness)**(1.0 / 7.0)
    pressed.attachSurfacePressure(PrescribedPressure(lambda x, t: pressure + 0.0 * x))
    for solver in (plain, pressed):
        solver.advance(0.5)
    fluid = p.isFluid
    moved = np.abs(plain.particles.positions[fluid] - pressed.particles.positions[fluid]).max()

    assert moved < 0.05 * spacing

def testStretchMasses() -> None:

    '''Even water holds its mass up to each stretch's ends, and the device weighs it as the host does.'''

    x = np.arange(0.5 * spacing, length, spacing)
    stretches = np.array([(-1.0, 0.75, 4.0 * spacing), (0.5, 1.2, 4.0 * spacing)])
    masses = stretchMasses(x, np.full(x.size, spacing), stretches)

    assert masses == pytest.approx([0.75, 0.7], rel = 2e-3)

@needsWarp
def testDeviceWeighsAsHost() -> None:

    host, device = tank('numpy', moving = True), tank('gpu', moving = True)
    source = PrescribedPressure(lambda x, t: 0.0 * x)
    source.stretches = ((-1.0, 0.75), (0.5, 1.23))
    for solver in (host, device):
        solver.attachSurfacePressure(source)

    assert device.weighStretches() == pytest.approx(host.weighStretches(), rel = 1e-6)

def testRefusals() -> None:

    source = PrescribedPressure(lambda x, t: 0.0 * x)
    with pytest.raises(ValueError, match = 'numpy or gpu'):
        tank(momentumCorrection = 'pairAverage').attachSurfacePressure(source)
    solver = tank()
    solver.trackEnergy()
    with pytest.raises(ValueError, match = 'energy budget'):
        solver.attachSurfacePressure(source)
    solver.trackEnergy(False)
    solver.attachSurfacePressure(source)
    with pytest.raises(ValueError, match = 'surface pressure'):
        solver.trackEnergy()
