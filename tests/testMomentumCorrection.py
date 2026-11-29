# -- Tests for the momentum equation's kernel gradient correction (roadmap item 10) -- #

'''

The two corrected forms of `sphSolver.pairAccelerations`: 'pairAverage' (Zago et al. 2021,
weighted as Schulze et al. 2025 do) and 'reverse' (Zhang, Adams and Hu 2024, weighted as Ren et
al. 2023 do). Each conserves momentum to rounding on a disordered cloud. Inside a lattice each
gives a linear pressure field's gradient exactly, with a large constant pressure added: the pair
average scaled by the kernel sum it carries, the reverse form with its weighting off, while the
uncorrected sum misses by M - I. The boundary takes the identity and a kernel sum of one, and
without the walls' correction so do the fluid particles with a boundary particle in their support,
the rest unchanged. The GPU sums match the array formulation to float32 rounding, on Warp's CPU
device and on CUDA where present, with and without the walls' correction, and a short still-water
run on the GPU backend follows the numpy backend. The solver refuses a correction on the compiled
backend and with the energy budget.

Sean Bowman [11/28/2026]

'''

import numpy as np
import pytest

from pysurf.sphKernels import createKernel
from pysurf.sphNeighbors import neighborPairs
from pysurf.sphSolver import (SimulationConfig, WcsphSolver, artificialViscosity, momentMatrices, momentumMatrices,
                              pairAccelerations, pairMatrices, taitEquationOfState)
from pysurf.WaterSim.scenarios import sloshingTank
from pysurf.WaterSim.scenarios.sloshingTank import SloshingTankConfig, createSloshingTank

rho0, c0, alpha, spacing = 1000.0, 20.0, 0.02, 0.01
forms = ['pairAverage', 'reverse']

def lattice(shape: tuple, jitter: float = 0.0, seed: int = 5) -> np.ndarray:

    '''A square or cubic lattice of `spacing`, each point moved by up to `jitter` spacings.'''

    axes = [(np.arange(n) + 0.5) * spacing for n in shape]
    points = np.stack(np.meshgrid(*axes, indexing = 'ij'), axis = -1).reshape(-1, len(shape))
    if jitter:
        points = points + np.random.default_rng(seed).uniform(-jitter, jitter, size = points.shape) * spacing
    return points + 2.0

def pairsOf(positions: np.ndarray, h: float) -> dict:

    '''Pairs within 2h with their separations, distances, kernel values and gradients (Wendland C2).'''

    kernel = createKernel('wendlandC2', positions.shape[1])
    i, j = neighborPairs(positions, 2.0 * h, None)
    separation = positions[i] - positions[j]
    distance = np.linalg.norm(separation, axis = 1)
    return dict(i = i, j = j, separation = separation, distance = distance, values = kernel.evaluateBatch(distance, h),
                gradients = kernel.gradientBatch(separation, distance, h),
                selfValues = kernel.evaluateBatch(np.zeros(len(positions)), h))

def corrected(form: str, masses, densities, pressures, isFluid, pairs: dict, viscosity: np.ndarray,
              weighting: tuple | None = None) -> np.ndarray:

    '''The corrected pair accelerations of `form` (gravity left out).'''

    i, j = pairs['i'], pairs['j']
    extra = {} if weighting is None else {'weighting': weighting}
    matrices, sums = momentumMatrices(masses, densities, i, j, pairs['separation'], pairs['gradients'], pairs['values'],
                                      pairs['selfValues'], isFluid, form, **extra)
    return pairAccelerations(masses, densities, pressures, i, j, pairs['gradients'], viscosity, len(densities),
                             (form, matrices, sums))

def tankCloud(dimensions: int, seed: int = 7) -> dict:

    '''A jittered block of water over three rows of wall particles, its top a free surface, with its state and pairs.'''

    rng = np.random.default_rng(seed)
    shape = (24, 14) if dimensions == 2 else (10, 8, 9)
    positions = lattice(shape, 0.2, seed)
    height = positions[:, -1]
    isFluid = height >= height.min() + 3.0 * spacing - 0.2 * spacing - 1e-9
    count = len(positions)
    h = 1.5 * spacing
    densities = rho0 * (1.0 + rng.uniform(-0.005, 0.005, size = count))
    masses = rho0 * spacing**dimensions * (1.0 + rng.uniform(-0.02, 0.02, size = count))
    pressures = taitEquationOfState(densities, rho0, c0) + rho0 * 9.81 * (height.max() - height)
    velocities = rng.normal(0.0, 0.3, size = (count, dimensions))
    return dict(positions = positions, isFluid = isFluid, h = h, densities = densities, masses = masses,
                pressures = pressures, velocities = velocities, pairs = pairsOf(positions, h))

@pytest.mark.parametrize('form', forms)
@pytest.mark.parametrize('dimensions', [2, 3])
def testEveryFormConservesMomentum(form, dimensions):

    # All fluid, so every pair's two forces act on particles that move
    case = tankCloud(dimensions)
    fluid = np.ones(len(case['densities']), dtype = bool)
    pairs = case['pairs']
    viscosity = artificialViscosity(case['velocities'][pairs['i']] - case['velocities'][pairs['j']], pairs['separation'],
                                    pairs['distance'], 0.5 * (case['densities'][pairs['i']] + case['densities'][pairs['j']]),
                                    case['h'], c0, alpha)
    accelerations = corrected(form, case['masses'], case['densities'], case['pressures'], fluid, pairs, viscosity)
    forces = case['masses'][:, None] * accelerations
    assert np.abs(forces.sum(axis = 0)).max() < 1e-12 * np.abs(forces).sum()

@pytest.mark.parametrize('ratio', [1.3, 1.5, 2.0])
def testInsideALatticeTheCorrectedFormsGiveALinearPressureGradient(ratio):

    # p = p0 + G . x with p0 large: the constant tests the zero-order sum, G the first-order one
    positions = lattice((40, 40))
    count, h = len(positions), ratio * spacing
    pairs = pairsOf(positions, h)
    densities, masses = np.full(count, rho0), np.full(count, rho0 * spacing**2)
    fluid = np.ones(count, dtype = bool)
    slope = np.array([3.0e3, -9.81e3])
    pressures = 1.0e5 + positions @ slope
    lows, highs = positions.min(axis = 0), positions.max(axis = 0)
    # Four h from every edge, a particle's neighbors all have full support themselves
    inner = np.all((positions > lows + 4.0 * h) & (positions < highs - 4.0 * h), axis = 1)
    exact = -slope / rho0
    zero = np.zeros(len(pairs['i']))
    matrices, sums = momentumMatrices(masses, densities, pairs['i'], pairs['j'], pairs['separation'], pairs['gradients'],
                                      pairs['values'], pairs['selfValues'], fluid, 'pairAverage')
    averaged = corrected('pairAverage', masses, densities, pressures, fluid, pairs, zero)
    reverse = corrected('reverse', masses, densities, pressures, fluid, pairs, zero, weighting = (0.0, 2.0))
    plain = pairAccelerations(masses, densities, pressures, pairs['i'], pairs['j'], pairs['gradients'], zero, count)
    scale = np.linalg.norm(exact)
    assert np.abs(averaged[inner] - sums[inner, None] * exact).max() < 1e-9 * scale
    assert np.abs(reverse[inner] - exact).max() < 1e-9 * scale
    # The uncorrected sum gives M grad p / rho, M off the identity at this kernel width
    moments = momentMatrices(masses, densities, pairs['i'], pairs['j'], pairs['separation'], pairs['gradients'])
    assert np.abs(plain[inner] - np.einsum('nab,b->na', moments[inner], exact)).max() < 1e-9 * scale
    assert np.abs(plain[inner] - exact).max() > 1e-6 * scale

@pytest.mark.parametrize('form', forms)
def testTheBoundaryTakesTheIdentityAndTheSurfaceAThinnerSum(form):

    case = tankCloud(2)
    pairs, fluid = case['pairs'], case['isFluid']
    matrices, sums = momentumMatrices(case['masses'], case['densities'], pairs['i'], pairs['j'], pairs['separation'],
                                      pairs['gradients'], pairs['values'], pairs['selfValues'], fluid, form)
    assert np.all(matrices[~fluid] == np.eye(2))
    assert np.all(sums[~fluid] == 1.0)
    height = case['positions'][:, 1]
    top, middle = fluid & (height > height.max() - 0.5 * spacing), fluid & (np.abs(height - np.median(height[fluid])) < spacing)
    assert sums[top].mean() < 0.8 < 0.95 < sums[middle].mean() < 1.05

@pytest.mark.parametrize('form', forms)
def testWithoutTheWallsCorrectionTheParticlesBesideTheBoundaryTakeTheIdentity(form):

    case = tankCloud(2)
    pairs, fluid = case['pairs'], case['isFluid']
    i, j = pairs['i'], pairs['j']
    arguments = (case['masses'], case['densities'], i, j, pairs['separation'], pairs['gradients'], pairs['values'],
                 pairs['selfValues'], fluid, form)
    matrices, sums = momentumMatrices(*arguments)
    bare, bareSums = momentumMatrices(*arguments, atWalls = False)
    # Fluid particles with a wall particle inside their support
    beside = np.zeros(len(fluid), dtype = bool)
    inside = pairs['values'] > 0.0
    beside[i[inside & ~fluid[j]]] = True
    beside[j[inside & ~fluid[i]]] = True
    beside &= fluid
    interior = fluid & ~beside
    assert beside.sum() > 20 and interior.sum() > 100
    assert np.all(bare[beside | ~fluid] == np.eye(2)) and np.all(bareSums[beside | ~fluid] == 1.0)
    assert np.all(bare[interior] == matrices[interior]) and np.all(bareSums[interior] == sums[interior])
    assert np.abs(matrices[beside] - np.eye(2)).max() > 1e-3
    if form == 'pairAverage':
        # A pair of particles beside the wall takes the uncorrected gradient
        both = beside[i] & beside[j]
        assert both.sum() > 20
        assert np.all(pairMatrices(bare, bareSums, i[both], j[both]) == np.eye(2))

@pytest.mark.parametrize('atWalls', [True, False])
@pytest.mark.parametrize('dimensions', [2, 3])
@pytest.mark.parametrize('form', forms)
def testTheGpuSumsMatchTheArrayFormulation(dimensions, form, atWalls):

    wp = pytest.importorskip('warp')
    from pysurf import sphGpu
    case = tankCloud(dimensions)
    pairs, fluid = case['pairs'], case['isFluid']
    i, j = pairs['i'], pairs['j']
    factor = 0.3
    viscosity = artificialViscosity(case['velocities'][i] - case['velocities'][j], pairs['separation'], pairs['distance'],
                                    0.5 * (case['densities'][i] + case['densities'][j]), case['h'], c0, alpha)
    viscosity[~(fluid[i] & fluid[j])] *= factor
    gravity = np.zeros(dimensions)
    gravity[-1] = -9.81
    matrices, sums = momentumMatrices(case['masses'], case['densities'], i, j, pairs['separation'], pairs['gradients'],
                                      pairs['values'], pairs['selfValues'], fluid, form, atWalls = atWalls)
    expected = pairAccelerations(case['masses'], case['densities'], case['pressures'], i, j, pairs['gradients'],
                                 viscosity, len(fluid), (form, matrices, sums))
    expected[fluid] += gravity
    expected[~fluid] = 0.0
    devices = ['cpu'] + (['cuda:0'] if wp.get_cuda_device_count() > 0 else [])
    positions = case['positions']
    for device in devices:
        pairSums = sphGpu.PairSums(dimensions, case['h'], positions.min(axis = 0), positions.max(axis = 0), 0.0,
                                   'float64', device, 'wendlandC2')
        pairSums.setMomentumCorrection(form, atWalls)
        pairSums.update(positions, case['masses'], fluid)
        deviceMatrices, deviceSums = pairSums.momentumMatrices(case['densities'])
        assert deviceMatrices == pytest.approx(matrices, abs = 2e-5 * np.abs(matrices).max())
        assert deviceSums == pytest.approx(sums, abs = 2e-5)
        result = pairSums.pairAccelerations(case['velocities'], case['densities'], case['pressures'], c0, alpha, factor,
                                            gravity)
        assert result == pytest.approx(expected, abs = 2e-5 * np.abs(expected).max())

def stillTank(backend: str, form: str, atWalls: bool = True) -> WcsphSolver:

    '''A coarse still-water tank on the deltaSph scheme's settings with `form`, initialized.'''

    sloshingTank.boundaryLayers = 6
    tank = SloshingTankConfig(tankWidth = 0.2, tankHeight = 0.15, fillRatio = 0.5, initialTiltDeg = 0.0,
                              particleSpacing = 0.075 / 12)
    config, particles, boundary = createSloshingTank(tank)
    config.maxTimeStep = 1e-3
    config.kernelType, config.smoothingLengthRatio = 'wendlandC2', 1.5
    config.densityDiffusion, config.densityFilterInterval, config.xsphEpsilon = 'hydrostatic', 0, 0.0
    config.alphaViscosity, config.wallPressure, config.continuityCorrection = 0.01, 'extrapolated', True
    config.densityFloor, config.momentumCorrection, config.backend = 0.9, form, backend
    config.momentumCorrectionAtWalls = atWalls
    solver = WcsphSolver(config, boundary = boundary)
    solver.initialize(particles)
    return solver

@pytest.mark.parametrize('atWalls', [True, False])
@pytest.mark.parametrize('form', forms)
def testAStillTankOnTheGpuFollowsTheNumpyBackend(form, atWalls):

    pytest.importorskip('warp')
    reference, device = stillTank('numpy', form, atWalls), stillTank('gpu', form, atWalls)
    for solver in (reference, device):
        solver.advance(0.05)
    assert device.time == pytest.approx(reference.time, rel = 1e-3)
    fluid = reference.particles.isFluid
    gap = np.abs(device.particles.positions[fluid] - reference.particles.positions[fluid]).max()
    moved = np.abs(reference.particles.velocities[fluid]).max()
    assert gap < 1e-3 * 0.075 / 12
    assert moved > 0.0

def testTheSolverRefusesACorrectionItCannotCarry():

    tank = SloshingTankConfig(tankWidth = 0.2, tankHeight = 0.15, fillRatio = 0.5, initialTiltDeg = 0.0,
                              particleSpacing = 0.075 / 8)
    config, particles, boundary = createSloshingTank(tank)
    config.momentumCorrection = 'symmetric'
    with pytest.raises(ValueError, match = 'Momentum correction'):
        WcsphSolver(config, boundary = boundary)
    config.momentumCorrection, config.backend = 'reverse', 'compiled'
    with pytest.raises(ValueError, match = 'momentum correction'):
        WcsphSolver(config, boundary = boundary)
    config.backend = 'numpy'
    solver = WcsphSolver(config, boundary = boundary)
    solver.initialize(particles)
    with pytest.raises(ValueError, match = 'energy budget'):
        solver.trackEnergy()
