# -- Tests: Coupled Pneumatic Generator -- #

'''

The air network and the chambers' water stepped together (`coupledGenerator`), against the
implementation checks set before its build (particle methods roadmap, item 22g, criterion 1): still
water stays still, the air keeps its mass, the air's energy balance closes with no valve giving
energy, the step converges at third order or better, and chambers fired together equal one chamber on
its share of the plenum and fan.

Sean Bowman [12/19/2026]

'''

import math

import numpy as np
import pytest

from pysurf import constants
from pysurf.airNetwork import AirNetwork, AirVolume, Fan, Valve, atmosphereName, firingSequence
from pysurf.bemChamber import ChamberConfig, ChamberGeometry, ChamberSolver, surfaceAreaRate
from pysurf.coupledGenerator import CoupledGenerator, endpointCubic
from pysurf.errors import InvalidInputError

depth, chamberLength, lipThickness, width, freeboard = 2.0, 2.0, 0.2, 4.0, 2.0        # [m]
planeArea = width * (chamberLength - 0.5 * lipThickness)                              # [m^2]

def waterSlice(spacing: float = 0.2, interval: int = 10, seaLength: float = 6.0) -> ChamberSolver:
    '''One chamber's slice of water at a coarse spacing.'''
    geometry = ChamberGeometry(depth = depth, seaLength = seaLength, chamberLength = chamberLength, lipDraft = 1.0,
                               lipThickness = lipThickness)
    return ChamberSolver(geometry, ChamberConfig(surfaceSpacing = spacing, bedSpacing = 0.4, regridInterval = interval,
                                                 smoothingInterval = interval))

def firingGenerator(chambers: int, share: float = 1.0, interval: float = 0.0, workers: int = 1) -> CoupledGenerator:
    '''Chambers on one plenum of `share` of 100 m^3 and 20 m^3/s, charged to 5 kPa, each fired for half a second.'''
    programs = firingSequence(chambers, 0.1, interval, 0.5, 0.1)
    volumes = [AirVolume('plenum', 100.0 * share)]
    links = [Fan.linear(atmosphereName, 'plenum', 6000.0, 20.0 * share)]
    for j, (inlet, exhaust) in enumerate(programs):
        volumes.append(AirVolume(f'chamber{j}', planeArea * freeboard, waterPlaneArea = planeArea))
        links.append(Valve('plenum', f'chamber{j}', 0.4, inlet, name = f'inlet{j}'))
        links.append(Valve(f'chamber{j}', atmosphereName, 0.6, exhaust, name = f'exhaust{j}'))
    return CoupledGenerator(AirNetwork(volumes, links), {f'chamber{j}': waterSlice() for j in range(chambers)},
                            startPressures = {'plenum': constants.atmosphericPressure + 5000.0}, workers = workers)

def testTheCubicTakesItsFourConditions() -> None:
    cubic = np.polynomial.Polynomial(endpointCubic(1.0, -0.4, 0.7, 2.5, 0.3))
    assert cubic(0.0) == pytest.approx(1.0, abs = 1e-14) and cubic(0.3) == pytest.approx(2.5, abs = 1e-13)
    assert cubic.deriv()(0.0) == pytest.approx(-0.4, abs = 1e-13) and cubic.deriv()(0.15) == pytest.approx(0.7, abs = 1e-13)

def testTheAreaRateIsThePolygonsOwn() -> None:
    x = np.linspace(0.0, 1.0, 11)
    surface = np.column_stack([x + 0.02 * np.sin(5.0 * x), 0.1 * np.cos(3.0 * x)])
    velocity = np.column_stack([0.3 * x * (1.0 - x), 0.2 * np.sin(2.0 * x)])
    area = lambda t: np.trapezoid(surface[:, 1] + t * velocity[:, 1], surface[:, 0] + t * velocity[:, 0])
    assert surfaceAreaRate(surface, velocity) == pytest.approx((area(1e-4) - area(-1e-4)) / 2e-4, abs = 1e-10)

def testStillWaterUnderAirAtRestStaysStill() -> None:
    volumes = [AirVolume('plenum', 50.0), AirVolume('chamber', planeArea * freeboard, waterPlaneArea = planeArea)]
    links = [Valve('plenum', 'chamber', 0.4), Valve('chamber', atmosphereName, 0.6)]
    generator = CoupledGenerator(AirNetwork(volumes, links), {'chamber': waterSlice()})
    for _ in range(3):
        generator.step()
    solver = generator.slices[0]
    seaVelocity, _, chamberVelocity, _, _ = solver.surfaceRates(solver.sea, solver.seaPotential, solver.chamber,
                                                                solver.chamberPotential, generator.time)
    assert max(np.max(np.abs(seaVelocity)), np.max(np.abs(chamberVelocity))) <= 1e-10
    assert np.max(np.abs(generator.gaugePressures())) <= 1e-6

@pytest.fixture(scope = 'module')
def firedChamber() -> tuple:
    '''One chamber fired and vented, stepped for 1.5 s.'''
    generator = firingGenerator(1, share = 0.25)
    mass, losses, lowest = generator.totalMass(), [generator.ledger.valveLosses.copy()], math.inf
    startEnergy = float(np.sum(generator.waterEnergies()))
    while generator.time < 1.5:
        generator.step()
        losses.append(generator.ledger.valveLosses.copy())
        lowest = min(lowest, float(generator.chamberLevels()[0]))
    return generator, mass, np.array(losses), lowest, float(np.sum(generator.waterEnergies())) - startEnergy

def testTheFiringDrivesTheWaterDown(firedChamber) -> None:
    generator, _, _, lowest, _ = firedChamber
    assert lowest < -0.05
    assert generator.ledger.workOnWater[0] > 0.0

def testTheAirKeepsItsMass(firedChamber) -> None:
    generator, mass, _, _, _ = firedChamber
    assert abs(generator.totalMass() / mass - 1.0) <= 1e-9

def testTheAirsEnergyBalanceCloses(firedChamber) -> None:
    generator, _, losses, _, _ = firedChamber
    assert abs(generator.ledger.imbalance()) <= 1e-6 * generator.ledger.fanWork
    # No valve gives energy back over any step
    assert np.min(np.diff(losses, axis = 0)) >= -1e-9 * generator.ledger.fanWork

def testTheWaterTakesTheWorkTheAirDoes(firedChamber) -> None:
    '''The whole balance on this coarse slice (surfaces at h/10); the runs judge it at their own spacing.'''
    generator, _, _, _, waterEnergy = firedChamber
    assert waterEnergy == pytest.approx(float(generator.ledger.workOnWater[0]), rel = 0.02)

def testChambersFiredTogetherEqualOneOnItsShare() -> None:
    together, alone = firingGenerator(2, share = 0.5), firingGenerator(1, share = 0.25)
    for _ in range(12):
        dt = together.step()
        alone.step(dt)
    levels = together.chamberLevels()
    assert abs(levels[0] - levels[1]) <= 1e-12
    assert levels[0] == pytest.approx(float(alone.chamberLevels()[0]), rel = 1e-6)
    assert together.gaugePressures()[0] == pytest.approx(float(alone.gaugePressures()[0]), rel = 1e-6)

def testThreadsOverTheSlicesChangeNothing() -> None:
    serial, threaded = firingGenerator(2, share = 0.5, interval = 0.2), firingGenerator(2, share = 0.5, interval = 0.2, workers = 2)
    for _ in range(6):
        threaded.step(serial.step())
    assert np.array_equal(serial.masses, threaded.masses)
    assert all(np.array_equal(one.chamber, other.chamber) for one, other in zip(serial.slices, threaded.slices))

def springLevel(steps: int, passes: int = 2) -> float:
    '''A shut chamber at 1 kPa over the atmosphere, its water's level after 0.4 s, no smoothing or regridding.'''
    volumes = [AirVolume('chamber', planeArea * freeboard, waterPlaneArea = planeArea)]
    generator = CoupledGenerator(AirNetwork(volumes, []), {'chamber': waterSlice(interval = 0)},
                                 startPressures = {'chamber': constants.atmosphericPressure + 1000.0}, couplingPasses = passes)
    for _ in range(steps):
        generator.step(0.4 / steps)
    return float(generator.chamberLevels()[0])

def testHalvingTheStepConvergesAtThirdOrderOrBetter() -> None:
    coarse, middle, fine = springLevel(4), springLevel(8), springLevel(16)
    assert coarse < -0.005
    assert math.log2(abs(coarse - middle) / abs(middle - fine)) >= 3.0

def testAnAttachedPressureOrAnUnknownVolumeIsRefused() -> None:
    volumes = [AirVolume('plenum', 50.0), AirVolume('chamber', planeArea * freeboard, waterPlaneArea = planeArea)]
    network = AirNetwork(volumes, [Valve('plenum', 'chamber', 0.4)])
    pressed = waterSlice()
    pressed.imposePressure(lambda t: 100.0)
    for slices in ({}, {'plenum': waterSlice()}, {'other': waterSlice()}, {'chamber': pressed}):
        with pytest.raises(InvalidInputError):
            CoupledGenerator(network, slices)

def testAirOffTheAtmospheresLawIsRefused() -> None:
    warm = [AirVolume('chamber', planeArea * freeboard, waterPlaneArea = planeArea, temperature = 320.0)]
    mixed = [AirVolume('plenum', 50.0, 1.0), AirVolume('chamber', planeArea * freeboard, 1.4, waterPlaneArea = planeArea)]
    for volumes in (warm, mixed):
        with pytest.raises(InvalidInputError):
            CoupledGenerator(AirNetwork(volumes, []), {'chamber': waterSlice()})
