# -- Validation: SGN Breaking Closures on Steep Reefs -- #

'''

The SGN model's breaking closures against Blenkinsopp and Chaplin's (2008) reef flume, and the
exact linear reflection the comparison rests on (validation/sgnReefBreaking).

The exact solver, eigenfunction matching over flat steps, reflects from a single step what the
long-wave limit (1 - sqrt(h2/h1)) / (1 + sqrt(h2/h1)) gives as k h goes to zero, and conserves the
energy flux. At a twentieth of the flume's wave height, with breaking off, the SGN train over the
reef at hc = 77 mm reflects within 10 percent of that exact solution (a cross-check of the model's
linear reflection, since the steps approximate the reef's slopes).

Kazolea and Ricchiuto's (2018) turbulent kinetic energy closure, with their values for a reef in
Oregon State University's flume, at hc = 77 mm against the flume's points at H0/L0 = 0.0174: the
incident height within 5 percent passes, the transmission within 20 percent passes (-17 percent),
and the reflection within 20 percent fails (+24 percent). The failure is marked as expected so a
change that closes it shows up. The closure fails the full criteria (validation/sgnReefBreaking).

Run with `pytest -m slow`; each case takes about a minute.

Sean Bowman [12/11/2026]

'''

import functools
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'validation' / 'sgnReefBreaking'))

from linearReflection import reefSteps, reflection
from reefTrain import ClosureReef, flume, flumeIncidentHeight, variants

@pytest.mark.parametrize('stepDown', [0.25, 0.5])
def testTheExactSolverMatchesTheLongWaveStepAndConservesEnergy(stepDown):

    etaR, etaT, _, _ = reflection([1.0, stepDown], [], 0.05, modes = 10)
    longWave = (1.0 - math.sqrt(stepDown)) / (1.0 + math.sqrt(stepDown))

    assert etaR == pytest.approx(longWave, rel = 1e-3)
    # Long waves: c_g = sqrt(g h), so the flux balance is R^2 + T^2 sqrt(h2 / h1) = 1
    assert etaR**2 + etaT**2 * math.sqrt(stepDown) == pytest.approx(1.0, abs = 1e-3)

@functools.lru_cache(maxsize = None)
def reefCase(variant: str, crest: int) -> dict:

    '''Run one closure at one water level; return the train's incident height, Kr and Kt.'''

    overrides = dict(variants[variant])
    heightScale = overrides.pop('heightScale', 1.0)
    reef = ClosureReef(overrides, crestDepth = crest / 1000.0, deepWaterHeight = 0.0755 * heightScale, frequency = 0.6)
    reef.runWaveTrain()

    return reef.trainCoefficients()

@pytest.mark.slow
def testTheSgnTrainReflectsAsExactLinearTheoryBeforeBreaking():

    exact, _, _, _ = reflection(*reefSteps(0.077, faceSteps = 80, backSteps = 8), 2.0 * math.pi * 0.6, 20)
    model = reefCase('linear', 77)['reflectionCoefficient']

    assert model == pytest.approx(exact, rel = 0.10)

@pytest.mark.slow
def testTheTurbulentClosureSendsInTheFlumesWave():

    assert reefCase('tke', 77)['incidentHeight'] == pytest.approx(flumeIncidentHeight, rel = 0.05)

@pytest.mark.slow
def testTheTurbulentClosureTransmitsWithinTwentyPercentAtSeventySevenMillimeters():

    assert reefCase('tke', 77)['transmissionCoefficient'] == pytest.approx(flume[77][1], rel = 0.20)

@pytest.mark.slow
@pytest.mark.xfail(strict = True, reason = 'Reflects 24 percent more than the flume: the closure fails as published')
def testTheTurbulentClosureReflectsWithinTwentyPercentAtSeventySevenMillimeters():

    assert reefCase('tke', 77)['reflectionCoefficient'] == pytest.approx(flume[77][0], rel = 0.20)
