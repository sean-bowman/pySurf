# -- pySurf: Towed Body in the Particle Model Tests -- #

'''

Checks of `waveMakers.TowedBody`, a rigid body of boundary particles towed along the channel in the
SPH solver (particle methods roadmap, item 21a), against its construction.

The tow (`TowMotion`) reaches its speed over a smooth ramp: its displacement's central difference
matches its velocity, it is continuous at the ramp's end, and it runs at the steady speed after.
A circular-arc bump (`arcBodyPoints`) holds the lattice centers under its arc, and laid on the
fluid's lattice it takes exactly the cells the fluid gives up under `arcSurface`. The body's
particles stand at their rest places moved by the tow and move at its velocity, from the host and
on the device; the device places them as the host does over a run, through the solver's
`attachBody`. Under a pressure on the surface (`attachSurfacePressure`) the body keeps its path, the
device moves the water as the host does, and an even pressure moves it as none does.

Lifted along the vertical (`axis`) by `BlockBedMotion`, a block of the bed follows its motion on the host and
the device, and the water over it rises with it. A ramped start is the same motion half a ramp late.

Sean Bowman [12/11/2026]

'''

import math

import numpy as np
import pytest

from pysurf import constants
from pysurf.bathymetry import Bathymetry
from pysurf.errors import InvalidInputError
from pysurf.sphBoundaries import BedBoundary
from pysurf.sphParticles import ParticleSystem, latticePoints
from pysurf.sphSolver import SimulationConfig, WcsphSolver
from pysurf.surfacePressure import PrescribedPressure
from pysurf.waveMakers import BlockBedMotion, TowedBody, TowMotion, arcBodyPoints, arcSurface

try:
    import warp as wp
except ImportError:
    wp = None
needsCuda = pytest.mark.skipif(wp is None or wp.get_cuda_device_count() == 0, reason = 'needs a CUDA device')

depth, spacing, length = 0.5, 1.0 / 32.0, 4.0
chord, height, leadingX = 0.5, 0.1, 0.5

def bumpChannel() -> tuple[BedBoundary, ParticleSystem, np.ndarray]:

    '''A flat walled channel of still water with a circular-arc bump on its bed: the boundary, the particles, the bump's indices.'''

    bed = Bathymetry([0.0, length], [0.0, 0.0], stillWaterLevel = depth)
    boundary = BedBoundary(bed, spacing, nLayers = 3, wallTop = 0.9, endWallTop = 0.9)
    fluid = latticePoints([0.0, 0.0], [length, depth], spacing)
    fluid = fluid[fluid[:, 1] > arcSurface(fluid[:, 0], chord, height, leadingX, 0.0)]
    body = arcBodyPoints(chord, height, leadingX, 0.0, spacing)
    walls = boundary.positions()
    particles = ParticleSystem.assemble(fluid, np.vstack([walls, body]), spacing, constants.freshwaterDensity)

    return boundary, particles, len(fluid) + len(walls) + np.arange(len(body))

def testTheTowReachesItsSpeedSmoothly():

    motion = TowMotion(1.2, rampTime = 0.8)
    times = np.linspace(0.0, 2.0, 81)[1:-1]
    step = 1e-6
    difference = (motion.displacement(times + step) - motion.displacement(times - step)) / (2.0 * step)

    assert difference == pytest.approx(motion.velocity(times), abs = 1e-7)
    assert float(motion.displacement(0.0)) == 0.0 and float(motion.velocity(0.0)) == 0.0
    # Continuous at the ramp's end, then steady: U (t - T / 2)
    assert float(motion.displacement(0.8 - 1e-12)) == pytest.approx(float(motion.displacement(0.8 + 1e-12)), abs = 1e-10)
    assert float(motion.displacement(1.5)) == pytest.approx(1.2 * (1.5 - 0.4), rel = 1e-14)
    assert float(motion.velocity(1.5)) == 1.2
    assert float(TowMotion(0.7).displacement(2.0)) == pytest.approx(1.4, rel = 1e-14)
    with pytest.raises(InvalidInputError):
        TowMotion(1.0, rampTime = -1.0)

def testTheBumpTilesTheFluidLattice():

    points = arcBodyPoints(chord, height, leadingX, 0.0, spacing)
    radius = (0.25 * chord**2 + height**2) / (2.0 * height)

    # Every point under the arc, on the lattice, and the cells' area that of the segment within its rim
    assert np.all(points[:, 1] < arcSurface(points[:, 0], chord, height, leadingX, 0.0))
    cells = points / spacing - 0.5
    assert np.allclose(cells, np.round(cells), atol = 1e-9)
    segment = radius**2 * math.asin(0.5 * chord / radius) - 0.5 * chord * (radius - height)
    perimeter = 2.0 * radius * math.asin(0.5 * chord / radius)
    assert abs(len(points) * spacing**2 - segment) <= 0.5 * perimeter * spacing

    # Laid on the fluid's lattice, the bump takes exactly the cells the fluid leaves
    lattice = latticePoints([0.0, 0.0], [length, depth], spacing)
    cut = lattice[lattice[:, 1] <= arcSurface(lattice[:, 0], chord, height, leadingX, 0.0)]
    key = lambda array: set(map(tuple, np.round(array / spacing, 6)))
    assert key(cut) == key(points)
    with pytest.raises(InvalidInputError):
        arcBodyPoints(chord, 0.6 * chord, leadingX, 0.0, spacing)

def testABodyMovesItsParticlesByTheTow():

    boundary, particles, indices = bumpChannel()
    start = particles.positions.copy()
    motion = TowMotion(0.8, rampTime = 0.5)
    body = TowedBody(particles, indices, motion)
    others = np.setdiff1d(np.arange(particles.nParticles), indices)

    for t in (0.2, 0.9):
        body.place(particles, t)
        shift, speed = float(motion.displacement(t)), float(motion.velocity(t))
        assert particles.positions[indices, 0] == pytest.approx(start[indices, 0] + shift, abs = 1e-15)
        assert np.array_equal(particles.positions[indices, 1], start[indices, 1])
        assert np.all(particles.velocities[indices, 0] == speed) and np.all(particles.velocities[indices, 1] == 0.0)
        assert np.array_equal(particles.positions[others], start[others])
    assert body.time == 0.9

    with pytest.raises(InvalidInputError):
        TowedBody(particles, np.flatnonzero(particles.isFluid)[:4], motion)
    with pytest.raises(InvalidInputError):
        TowedBody(particles, np.array([particles.nParticles]), motion)

def solverFor(boundary: BedBoundary, particles: ParticleSystem, backend: str) -> WcsphSolver:

    '''The channel's solver, its step fixed below the CFL step so two runs keep one clock.'''

    config = SimulationConfig(domainMin = np.array([-0.5, -0.5]), domainMax = np.array([length + 0.5, 1.0]),
                              particleSpacing = spacing, maxTimeStep = 2e-4,
                              speedOfSound = 10.0 * math.sqrt(constants.gravity * depth), alphaViscosity = 0.02,
                              backend = backend, initialSurface = lambda x: depth + 0.0 * x)
    solver = WcsphSolver(config, boundary = boundary)
    solver.initialize(particles)

    return solver

def testTheSolverPlacesTheBodyEachStep():

    boundary, particles, indices = bumpChannel()
    motion = TowMotion(0.5, rampTime = 0.05)
    solver = solverFor(boundary, particles, 'numpy')
    rest = particles.positions[indices].copy()
    solver.attachBody(TowedBody(particles, indices, motion))
    for _ in range(4):
        solver.step()

    assert particles.positions[indices, 0] == pytest.approx(rest[:, 0] + float(motion.displacement(solver.time)), abs = 1e-14)
    assert np.all(particles.velocities[indices, 0] == float(motion.velocity(solver.time)))

    class Fluid:
        indices = np.flatnonzero(particles.isFluid)[:3]

    with pytest.raises(ValueError):
        solver.attachBody(Fluid())

@needsCuda
def testTheDevicePlacesTheBodyAsTheHostDoes():

    runs = {}
    for mode in ('device', 'host'):
        boundary, particles, indices = bumpChannel()
        rest = particles.positions[indices].copy()
        motion = TowMotion(0.6, rampTime = 0.1)
        solver = solverFor(boundary, particles, 'gpu')
        solver.attachBody(TowedBody(particles, indices, motion))
        if mode == 'device':
            solver.advance(0.1)
        else:
            while solver.time < 0.1 - 1e-12:
                solver.step()
        runs[mode] = {'time': solver.time, 'steps': solver.clock['step'], 'fluid': particles.positions[particles.isFluid].copy(),
                      'shift': particles.positions[indices, 0] - rest[:, 0], 'speed': particles.velocities[indices, 0].copy(),
                      'expected': (float(motion.displacement(solver.time)), float(motion.velocity(solver.time)))}

    for run in runs.values():
        shift, speed = run['expected']
        assert run['shift'] == pytest.approx(np.full(run['shift'].size, shift), abs = 1e-12)
        assert run['speed'] == pytest.approx(np.full(run['speed'].size, speed), abs = 1e-12)
    # One clock, and the fluid the same to the device's float32 sums
    assert runs['device']['steps'] == runs['host']['steps']
    assert runs['device']['time'] == pytest.approx(runs['host']['time'], rel = 1e-12)
    assert np.max(np.abs(runs['device']['fluid'] - runs['host']['fluid'])) < 1e-5

@needsCuda
def testABodyTowsUnderASurfacePressure():

    head = constants.freshwaterDensity * constants.gravity * depth
    wavy, even = lambda x, time: 0.2 * head * (1.0 + np.sin(4.0 * x)), lambda x, time: 0.2 * head + 0.0 * x
    runs = {}
    for name, backend, pressure in (('device', 'gpu', wavy), ('host', 'numpy', wavy), ('even', 'gpu', even), ('none', 'gpu', None)):
        boundary, particles, indices = bumpChannel()
        rest = particles.positions[indices].copy()
        motion = TowMotion(0.6, rampTime = 0.1)
        solver = solverFor(boundary, particles, backend)
        solver.attachBody(TowedBody(particles, indices, motion))
        if pressure is not None:
            solver.attachSurfacePressure(PrescribedPressure(pressure))
        solver.advance(0.1)
        runs[name] = particles.positions[particles.isFluid].copy()
        shift = float(motion.displacement(solver.time))
        assert particles.positions[indices, 0] - rest[:, 0] == pytest.approx(np.full(len(indices), shift), abs = 1e-12)

    # The device against the host, and water under an even pressure against water under none
    assert np.max(np.abs(runs['device'] - runs['host'])) < 1e-5
    assert np.max(np.abs(runs['even'] - runs['none'])) < 0.05 * spacing
    assert np.max(np.abs(runs['device'] - runs['none'])) > 0.2 * spacing

def testARampedBlockRunsHalfARampLate():

    for history in ('exponential', 'halfSine'):
        plain, ramped = BlockBedMotion(1.0, 0.2, 0.3, history), BlockBedMotion(1.0, 0.2, 0.3, history, rampTime = 0.1)
        assert ramped.displacement(0.0) == 0.0 and ramped.velocity(0.0) == 0.0
        for t in (0.1, 0.15, 0.28, 1.0):
            assert ramped.displacement(t) == pytest.approx(plain.displacement(t - 0.05), rel = 1e-14)
            assert ramped.velocity(t) == pytest.approx(plain.velocity(t - 0.05), rel = 1e-14)
        # The velocity is the displacement's rate, over the ramp and past it
        for t in (0.02, 0.05, 0.09, 0.2):
            rate = (ramped.displacement(t + 1e-6) - ramped.displacement(t - 1e-6)) / 2e-6
            assert ramped.velocity(t) == pytest.approx(rate, rel = 1e-6)
    with pytest.raises(InvalidInputError):
        BlockBedMotion(1.0, 0.2, 0.3, rampTime = -0.1)

@needsCuda
def testABlockLiftsTheWaterOverIt():

    runs, edge, rise = {}, 1.0, 0.05
    for backend in ('gpu', 'numpy'):
        bed = Bathymetry([0.0, length], [0.0, 0.0], stillWaterLevel = depth)
        boundary = BedBoundary(bed, spacing, nLayers = 3, wallTop = 0.9, endWallTop = 0.9)
        walls = boundary.positions()
        walls = walls[~((walls[:, 0] > 0.0) & (walls[:, 0] < edge) & (walls[:, 1] < 0.0))]
        # Two layers deeper than the bed, the most it rises
        block = latticePoints([0.0, -5.0 * spacing], [edge, 0.0], spacing)
        fluid = latticePoints([0.0, 0.0], [length, depth], spacing)
        particles = ParticleSystem.assemble(fluid, np.vstack([walls, block]), spacing, constants.freshwaterDensity)
        indices = len(fluid) + len(walls) + np.arange(len(block))
        motion = BlockBedMotion(edge, rise, 0.1, rampTime = 0.09)
        solver = solverFor(boundary, particles, backend)
        solver.attachBody(TowedBody(particles, indices, motion, axis = 1))
        solver.advance(0.15)
        lifted = float(motion.displacement(solver.time))
        assert particles.positions[indices] == pytest.approx(block + np.array([0.0, lifted]), abs = 1e-12)
        assert particles.velocities[indices] == pytest.approx(np.tile([0.0, motion.velocity(solver.time)], (len(block), 1)), abs = 1e-12)
        runs[backend] = particles.positions[particles.isFluid].copy()

    assert np.max(np.abs(runs['gpu'] - runs['numpy'])) < 1e-5
    # The top row by the end wall, a depth from the edge, has risen with the block, and none of the water is inside it
    top = (fluid[:, 1] > depth - spacing) & (fluid[:, 0] < 0.3)
    assert np.mean(runs['gpu'][top, 1] - fluid[top, 1]) == pytest.approx(lifted, abs = 0.25 * lifted)
    over = runs['gpu'][:, 0] < edge - spacing
    assert np.min(runs['gpu'][over, 1]) > lifted - 0.5 * spacing
    with pytest.raises(InvalidInputError):
        TowedBody(particles, indices, motion, axis = 2)
