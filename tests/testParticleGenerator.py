# -- pySurf: Pneumatic Generator in the Particle Model Tests -- #

'''

Checks of `particleGenerator` (particle methods roadmap, item 22h, criterion 1): the tanks' particles stand
on one lattice with none on top of another; still water under an idle network stays as still as without
one; the air's balance closes within 1e-6 of the fan's work and its mass within 1e-9 over a firing; the
water's mass gives the air's volume; its energy over an idle tank's stays within the work on it; two
tanks in one solver move as one alone does.

Sean Bowman [12/19/2026]

'''

import math

import numpy as np
import pytest
from scipy.spatial import cKDTree

from pysurf import constants
from pysurf.airNetwork import AirNetwork, AirVolume, Fan, Valve, atmosphereName, firingSequence
from pysurf.bemChamber import ChamberGeometry
from pysurf.errors import InvalidInputError
from pysurf.particleGenerator import ChamberTanks, ParticleGenerator
from pysurf.sphSolver import SimulationConfig, WcsphSolver

try:
    import warp as wp
except ImportError:
    wp = None
needsWarp = pytest.mark.skipif(wp is None, reason = 'needs warp')

depth, spacing = 0.5, 0.5 / 24.0
geometry = ChamberGeometry(depth = depth, seaLength = 1.5 + 3.0 * spacing, chamberLength = 0.5 + 3.0 * spacing,
                           lipDraft = 0.25, lipThickness = 6.0 * spacing)
atmosphere = constants.atmosphericPressure

def waterSolver(tanks: ChamberTanks, backend: str = 'gpu') -> WcsphSolver:

    '''The tanks' water on the breaking runs' delta-SPH scheme.'''

    margin = 7.0 * spacing
    config = SimulationConfig(
        domainMin = np.array([-margin, -margin]), domainMax = np.array([tanks.length + margin, tanks.wallTop]),
        particleSpacing = spacing, smoothingLengthRatio = 3.0, referenceDensity = tanks.density, maxTimeStep = 1.0,
        speedOfSound = 10.0 * math.sqrt(constants.gravity * depth), alphaViscosity = 0.01, backend = backend,
        initialSurface = depth, kernelType = 'wendlandC2', densityFilterInterval = 0, densityDiffusion = 'hydrostatic',
        xsphEpsilon = 0.0, wallPressure = 'extrapolated', continuityCorrection = True, densityFloor = 0.9,
        viscosityLimiter = True)
    solver = WcsphSolver(config, boundary = tanks.boundary)
    solver.initialize(tanks.particles)

    return solver

def pneumatics(count: int = 1, pressure: float = 800.0, firing: float = 0.05) -> AirNetwork:

    '''A plenum, a fan and `count` chambers a quarter of a meter wide, fired together.'''

    area = 0.25 * 0.5
    programs = firingSequence(count, firing, 0.0, 0.15, 0.04, 1, 10.0)
    volumes = [AirVolume('plenum', 1.0 * count)]
    links = [Fan.linear(atmosphereName, 'plenum', max(pressure, 1.0), 0.5 * count)]
    for number, (inlet, exhaust) in enumerate(programs):
        volumes.append(AirVolume(f'chamber{number}', area * 0.5, waterPlaneArea = area))
        links += [Valve('plenum', f'chamber{number}', 0.01, inlet, name = f'inlet{number}'),
                  Valve(f'chamber{number}', atmosphereName, 0.004, exhaust, name = f'exhaust{number}')]

    return AirNetwork(volumes, links)

def testTanksStandOnOneLattice() -> None:

    tanks = ChamberTanks(geometry, spacing, count = 2)
    p = tanks.particles
    pairs = cKDTree(p.positions).query_pairs(0.999 * spacing)
    water = p.positions[p.isFluid]
    area = 2.0 * (depth * (geometry.chamberLength + geometry.seaLength) - geometry.lipDraft * geometry.lipThickness)

    assert not pairs
    assert len(water) * spacing**2 == pytest.approx(area, rel = 1e-9)
    inLip = (np.abs(water[:, 0] - tanks.lips[1]) < 0.5 * geometry.lipThickness) & (water[:, 1] > depth - geometry.lipDraft)
    assert not inLip.any()
    assert set(tanks.tankOf(water[:, 0])) == {0, 1}

def testTanksRefuseAnUnevenSpacing() -> None:

    with pytest.raises(InvalidInputError, match = 'does not divide'):
        ChamberTanks(geometry, 0.03)
    with pytest.raises(InvalidInputError, match = 'thinner'):
        ChamberTanks(ChamberGeometry(depth, 1.5 + 2.0 * spacing, 0.5 + 2.0 * spacing, 0.25, 4.0 * spacing), spacing)

@needsWarp
def testIdleNetworkLeavesWaterAlone() -> None:

    '''With no pressure in the plenum and the valves' programs running, the water keeps the rest it has without one.'''

    speeds = []
    for pressed in (False, True):
        tanks = ChamberTanks(geometry, spacing)
        solver = waterSolver(tanks)
        if pressed:
            generator = ParticleGenerator(pneumatics(pressure = 0.0), ['chamber0'], tanks)
            generator.attach(solver)
        solver.advance(0.1)
        speeds.append(float(np.sqrt(np.mean(np.sum(tanks.particles.velocities[tanks.particles.isFluid]**2, axis = 1)))))

    assert speeds[1] < 1.05 * speeds[0] + 1e-6

@needsWarp
def testFiringClosesItsBalances() -> None:

    # The water settles on its lattice with no pressure on it: that energy is not the air's
    idle = ChamberTanks(geometry, spacing)
    solver = waterSolver(idle)
    reader = ParticleGenerator(pneumatics(pressure = 0.0), ['chamber0'], idle)
    settling = -reader.waterEnergies(solver).sum()
    solver.advance(0.6)
    settling += reader.waterEnergies(solver).sum()

    tanks = ChamberTanks(geometry, spacing)
    solver = waterSolver(tanks)
    network = pneumatics()
    generator = ParticleGenerator(network, ['chamber0'], tanks, startPressures = {'plenum': atmosphere + 800.0})
    generator.attach(solver)
    start, rest = generator.totalMass(), solver.weighStretches()
    energyBefore = generator.waterEnergies(solver).sum()
    solver.advance(0.6)
    ledger = generator.ledger

    assert generator.time == solver.time and generator.steps == solver.clock['step']
    assert abs(generator.totalMass() / start - 1.0) < 1e-9
    assert abs(ledger.imbalance()) < 1e-6 * ledger.fanWork
    assert ledger.fanWork > 0.0 and np.all(ledger.valveLosses >= 0.0)
    # The level is the mass that has crossed under the lip
    level = (solver.weighStretches() - rest) / (tanks.density * 0.5)
    assert generator.chamberLevels() == pytest.approx(level, rel = 1e-9)
    assert level[0] < -0.005
    # The water holds no more than the air has given it, the settling known to about a percent of the work
    gained = generator.waterEnergies(solver).sum() - energyBefore - settling
    assert 0.9 * ledger.workOnWater.sum() < gained < 1.03 * ledger.workOnWater.sum()

@needsWarp
def testTanksSideBySideMoveAsOne() -> None:

    '''Two chambers on twice the plenum and fan against one on its own.'''

    levels = []
    for count in (1, 2):
        tanks = ChamberTanks(geometry, spacing, count = count)
        solver = waterSolver(tanks)
        generator = ParticleGenerator(pneumatics(count), [f'chamber{k}' for k in range(count)], tanks,
                                      startPressures = {'plenum': atmosphere + 800.0})
        generator.attach(solver)
        solver.advance(0.5)
        levels.append(generator.chamberLevels())

    assert levels[1] == pytest.approx([levels[0][0]] * 2, rel = 1e-3)

def testGeneratorTakesOneChamberPerTank() -> None:

    with pytest.raises(InvalidInputError, match = 'one chamber'):
        ParticleGenerator(pneumatics(2), ['chamber0', 'chamber1'], ChamberTanks(geometry, spacing))
    with pytest.raises(InvalidInputError, match = 'not a volume'):
        ParticleGenerator(pneumatics(1), ['plenum'], ChamberTanks(geometry, spacing))
