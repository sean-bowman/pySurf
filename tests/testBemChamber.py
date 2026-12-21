# -- Tests: Boundary Element Chamber -- #

'''

The chamber in the boundary element model (`bemChamber`), against the checks set before its runs
(particle methods roadmap, item 22e-ii, criterion 1): the closed-boundary solve reproduces
`bemSolver.solveBoundary` on a tank without a lip, a still tank with a lip stays still, and with the
chamber's pressure doing work the energy over still water changes by that work while the water's
volume holds.

Sean Bowman [12/18/2026]

'''

import math

import numpy as np
import pytest

from pysurf.bemChamber import ChamberConfig, ChamberGeometry, ChamberSolver, gradedDistances, solveClosedBoundary
from pysurf.bemSolver import solveBoundary
from pysurf.errors import InvalidInputError

def plainTank() -> tuple:
    '''A wavy surface over a sloping bed, the boundary as `solveBoundary` builds it.'''
    x = np.linspace(0.0, 4.0, 81)
    surface = np.column_stack([x, 0.05 * np.cos(math.pi * x / 2.0) + 0.02 * np.sin(3.0 * x)])
    potential = 0.1 * np.sin(math.pi * x / 4.0) + 0.03 * x
    bedX = np.linspace(0.0, 4.0, 41)
    bed = np.column_stack([bedX, -1.0 + 0.1 * bedX])
    return surface, potential, bed

def wall(bottom: np.ndarray, top: np.ndarray, spacing: float) -> np.ndarray:
    '''`solveBoundary`'s wall nodes.'''
    height = abs(top[1] - bottom[1])
    count = max(3, int(math.ceil(height / max(min(spacing, 0.5 * height), 1e-12))) + 1)
    return np.column_stack([np.full(count, bottom[0]), np.linspace(bottom[1], top[1], count)])

def testTheClosedSolveReproducesTheTanksOwn() -> None:
    surface, potential, bed = plainTank()
    reference = solveBoundary(surface, potential, bed, 0.05)
    polylines = [bed, wall(bed[-1], surface[-1], 0.05), surface[::-1], wall(bed[0], surface[0], 0.05)[::-1]]
    solution = solveClosedBoundary(polylines, {2: potential[::-1]})
    assert np.max(np.abs(solution.surfaceFluxes[2][::-1] - reference.normalDerivative)) <= 1e-12
    assert np.max(np.abs(solution.potentials[0] - reference.bedPotential)) <= 1e-12

def testAMovingWallGivesTheTanksOwnAnswerToo() -> None:
    surface, potential, bed = plainTank()
    reference = solveBoundary(surface, potential, bed, 0.05, leftWallSpeed = 0.3)
    leftWall = wall(bed[0], surface[0], 0.05)[::-1]
    polylines = [bed, wall(bed[-1], surface[-1], 0.05), surface[::-1], leftWall]
    velocity = np.column_stack([np.full(len(leftWall), 0.3), np.zeros(len(leftWall))])
    solution = solveClosedBoundary(polylines, {2: potential[::-1]}, {3: velocity})
    assert np.max(np.abs(solution.surfaceFluxes[2][::-1] - reference.normalDerivative)) <= 1e-12

def testPolylinesThatDoNotMeetAreRefused() -> None:
    surface, potential, bed = plainTank()
    polylines = [bed, wall(bed[-1], surface[-1], 0.05), surface[::-1] + [0.0, 0.01], wall(bed[0], surface[0], 0.05)[::-1]]
    with pytest.raises(InvalidInputError):
        solveClosedBoundary(polylines, {2: potential[::-1]})

def chamberSolver(**configOverrides) -> ChamberSolver:
    geometry = ChamberGeometry(depth = 1.0, seaLength = 3.0, chamberLength = 0.696, lipDraft = 0.25, lipThickness = 0.01)
    settings = dict(surfaceSpacing = 0.05, bedSpacing = 0.1)
    settings.update(configOverrides)
    return ChamberSolver(geometry, ChamberConfig(**settings))

def testAStillTankWithALipStaysStill() -> None:
    solver = chamberSolver()
    seaVelocity, seaRate, chamberVelocity, chamberRate, _, pressure, flux = solver._rates(
        solver.sea, solver.seaPotential, solver.chamber, solver.chamberPotential, 0.0, 0.0)
    assert np.max(np.abs(seaVelocity)) <= 1e-10 and np.max(np.abs(chamberVelocity)) <= 1e-10
    assert abs(flux) <= 1e-10 and pressure == 0.0

@pytest.fixture(scope = 'module')
def radiatingChamber() -> tuple:
    '''The chamber at the runs' layout (surfaces at h/25, faces graded 1.05), driven by its pressure for 2.6 periods.'''
    solver = chamberSolver(surfaceSpacing = 0.04)
    omega = math.sqrt(1.5 * 9.81)
    amplitude = 0.002 * 998.2 * 9.81
    solver.imposePressure(lambda t: amplitude * math.sin(omega * t) * min(t / 2.0, 1.0))
    startVolume = solver.volume()
    while solver.time < 4.3 - 1e-9:
        solver.step(min(solver.stableTimeStep(), 4.3 - solver.time))
    kinetic, potential = solver.energy()
    return solver, startVolume, kinetic + potential

def testTheChambersPressureLeavesTheVolumeAlone(radiatingChamber: tuple) -> None:
    solver, startVolume, energy = radiatingChamber
    assert abs(solver.volume() - startVolume) <= 1e-6
    assert energy > 0.0

@pytest.mark.xfail(strict = True, reason = 'Fails as set (particle methods roadmap, item 22e-ii, criterion 1): the energy '
                   'over still water departs from the pressure\'s work by 3.6e-4 of the energy after 2.6 periods, against '
                   '1e-4; with the lip\'s singular tip the layouts tried sit between -1.5e-4 and +5.4e-4 without converging '
                   'further, and at 5e-3 with the faces graded at 1.25.')
def testTheChambersPressureWorkGoesIntoTheWater(radiatingChamber: tuple) -> None:
    solver, _, energy = radiatingChamber
    # The air's work on the water is -int P Q dt, the turbine energy's negative
    assert abs(energy + solver.turbineEnergy) <= 1e-4 * energy

def testGradedNodesStartFineAndReachTheLength() -> None:
    distances = gradedDistances(0.25, 0.0025, 0.05, 1.25)
    gaps = np.diff(distances)
    assert distances[0] == 0.0 and distances[-1] == 0.25
    assert gaps[0] == pytest.approx(0.0025) and np.all(gaps <= 0.075 + 1e-12)

@pytest.mark.parametrize('arguments', [dict(lipDraft = 1.2), dict(lipThickness = 0.0), dict(chamberLength = 0.005)])
def testAGeometryOutsideItsRangeIsRefused(arguments: dict) -> None:
    settings = dict(depth = 1.0, seaLength = 3.0, chamberLength = 0.696, lipDraft = 0.25, lipThickness = 0.01)
    settings.update(arguments)
    with pytest.raises(InvalidInputError):
        ChamberGeometry(**settings)

def testATurbineNeedsAPositiveCoefficient() -> None:
    with pytest.raises(InvalidInputError):
        chamberSolver().attachTurbine(0.0)
