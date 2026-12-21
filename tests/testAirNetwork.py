# -- Tests: Air Network -- #

'''

The air side of a pneumatic generator (`airNetwork`): the five closed-form checks of
validation/bemGenerators/airNetworkChecks.py at their criteria, and the pieces they are built from
(the orifice law, the fan curve, opening programs, firing sequences and input checks).

Sean Bowman [12/18/2026]

'''

import math
import sys
from pathlib import Path

import numpy as np
import pytest

from pysurf import constants
from pysurf.airNetwork import (AirNetwork, AirVolume, Fan, OpeningProgram, Valve, atmosphereName, chokedFlowFactor,
                               criticalPressureRatio, firingSequence, orificeMassFlow, orificeMassFlux)
from pysurf.errors import GeometryError, InvalidInputError

checksDir = Path(__file__).resolve().parents[1] / 'validation' / 'bemGenerators'
sys.path.insert(0, str(checksDir))

import airNetworkChecks  # noqa: E402

pAtm, tAtm = constants.atmosphericPressure, constants.atmosphericTemperature
densityAtm = pAtm / (constants.airGasConstant * tAtm)

#----------------------------------------------------------------------#
# -- Closed-Form Checks -- #
#----------------------------------------------------------------------#

@pytest.mark.parametrize('index', [1.0, 1.4])
def testAChokedBlowdownFollowsItsClosedForm(index: float) -> None:
    result = airNetworkChecks.chokedBlowdown(index)
    assert result['error'] <= result['criterion']
    assert result['endPressureRatio'] == pytest.approx(1.0 / criticalPressureRatio(), rel = 2e-3)

def testASubsonicBlowdownFollowsAQuadratureOfItsLaw() -> None:
    result = airNetworkChecks.subsonicBlowdown()
    assert result['error'] <= result['criterion']
    assert abs(result['incompressibleDeviation']) <= result['incompressibleCriterion']
    assert result['chokeContinuity'] <= result['chokeCriterion']

@pytest.mark.parametrize('index', [1.0, 1.4])
def testALinearFanChargesAPlenumAsTheClosedFormSays(index: float) -> None:
    result = airNetworkChecks.fanCharge(index)
    assert result['error'] <= result['criterion']

@pytest.mark.parametrize('index', [1.0, 1.4])
def testAShutChamberOverAMovingColumnFollowsThePolytrope(index: float) -> None:
    result = airNetworkChecks.waterColumn(index)
    assert result['error'] <= result['criterion']

def testAFiringSequenceKeepsTheNetworksMass() -> None:
    record, run = airNetworkChecks.firingMass(np.linspace(0.0, 20.0, 201))
    assert record['error'] <= record['criterion']
    # The plenum stays between the atmosphere and the fan's shutoff
    plenumRise = run.pressure('plenum') - pAtm
    assert np.all(plenumRise >= -1e-9) and np.all(plenumRise < 12000.0)

#----------------------------------------------------------------------#
# -- Orifice Law -- #
#----------------------------------------------------------------------#

def testNoFlowPassesBetweenEqualPressures() -> None:
    assert orificeMassFlow(pAtm, densityAtm, pAtm, densityAtm, 1.0, linearBelow = 0.0) == 0.0
    assert orificeMassFlow(pAtm, densityAtm, pAtm, densityAtm, 1.0, linearBelow = 1.0) == 0.0

def testFlowRunsFromTheHigherPressureEitherWay() -> None:
    high, highDensity = 1.05 * pAtm, 1.05 * densityAtm
    forward = orificeMassFlow(high, highDensity, pAtm, densityAtm, 0.5)
    backward = orificeMassFlow(pAtm, densityAtm, high, highDensity, 0.5)
    assert forward > 0.0 and backward == -forward

def testTheLinearStretchMeetsTheLawAndScalesWithTheDifference() -> None:
    edge = 50.0
    atEdge = orificeMassFlow(pAtm + edge, densityAtm, pAtm, densityAtm, 1.0, linearBelow = edge)
    law = 1.0 * orificeMassFlux(pAtm + edge, densityAtm, edge)
    assert atEdge == pytest.approx(law, rel = 1e-15)
    # Inside the stretch, the law at the stretch's edge from the same upstream state, scaled by the difference
    inside = orificeMassFlow(pAtm + 0.2 * edge, densityAtm, pAtm, densityAtm, 1.0, linearBelow = edge)
    assert inside == pytest.approx(0.2 * orificeMassFlux(pAtm + 0.2 * edge, densityAtm, edge), rel = 1e-14)

def testTheFlowChokesAtTheCriticalRatio() -> None:
    choked = chokedFlowFactor() * math.sqrt(constants.airHeatRatio * 5.0 * pAtm * 5.0 * densityAtm)
    for drop in (0.5, 0.7, 0.9):
        flux = orificeMassFlux(5.0 * pAtm, 5.0 * densityAtm, drop * 5.0 * pAtm)
        assert flux == pytest.approx(choked, rel = 1e-14)
    assert criticalPressureRatio() == pytest.approx(0.5283, abs = 1e-4)

#----------------------------------------------------------------------#
# -- Fan, Programs and Sequences -- #
#----------------------------------------------------------------------#

def testAFanCurveStopsAtShutoffAndHoldsItsLargestFlow() -> None:
    fan = Fan(atmosphereName, 'plenum', (0.0, 20.0, 40.0), (8000.0, 6000.0, 1000.0))
    assert fan.volumeFlow(8000.0) == 0.0 and fan.volumeFlow(9000.0) == 0.0
    assert fan.volumeFlow(7000.0) == pytest.approx(10.0)
    assert fan.volumeFlow(500.0) == 40.0 and fan.volumeFlow(-200.0) == 40.0

@pytest.mark.parametrize('flows, rises', [((1.0, 2.0), (100.0, 0.0)), ((0.0, 0.0), (100.0, 0.0)),
                                          ((0.0, 1.0), (100.0, 100.0)), ((0.0,), (100.0,))])
def testAFanCurveMustStartAtShutoffAndFall(flows: tuple, rises: tuple) -> None:
    with pytest.raises(InvalidInputError):
        Fan(atmosphereName, 'plenum', flows, rises)

def testAnOpeningProgramRampsAlongACosine() -> None:
    program = OpeningProgram([(1.0, 1.0), (3.0, 0.25)], rampTime = 0.5)
    assert program(0.5) == 0.0 and program(1.0) == 0.0
    assert program(1.25) == pytest.approx(0.5)
    assert program(2.0) == 1.0
    assert program(3.25) == pytest.approx(0.625)
    assert program(10.0) == 0.25
    assert program.breakTimes() == [1.0, 1.5, 3.0, 3.5]

@pytest.mark.parametrize('transitions, initial', [([(1.0, 1.0), (1.2, 0.0)], 0.0), ([(1.0, 1.5)], 0.0),
                                                  ([(1.0, 1.0)], -0.1)])
def testAnOpeningProgramRefusesCrowdedOrOutOfRangeTransitions(transitions: list, initial: float) -> None:
    with pytest.raises(InvalidInputError):
        OpeningProgram(transitions, rampTime = 0.5, initial = initial)

def testAFiringSequenceNeverOpensAChambersInletAndExhaustTogether() -> None:
    programs = firingSequence(3, firstFiring = 1.0, interval = 0.7, driveTime = 1.5, rampTime = 0.3, cycles = 2,
                              period = 6.0)
    times = np.linspace(0.0, 16.0, 16001)
    for chamber, (inlet, exhaust) in enumerate(programs):
        inletOpening = np.array([inlet(t) for t in times])
        exhaustOpening = np.array([exhaust(t) for t in times])
        assert np.all(np.minimum(inletOpening, exhaustOpening) == 0.0)
        # Each chamber fires at its own time, fully open for its drive
        assert inlet(1.0 + chamber * 0.7 + 0.9) == 1.0 and inlet(1.0 + chamber * 0.7 + 6.9) == 1.0
        assert exhaust(0.0) == 1.0 and exhaust(16.0) == 1.0

def testAFiringSequenceRefusesAPeriodTooShortToReopenTheExhaust() -> None:
    with pytest.raises(InvalidInputError):
        firingSequence(2, firstFiring = 1.0, interval = 0.5, driveTime = 1.5, rampTime = 0.3, cycles = 2, period = 2.0)

#----------------------------------------------------------------------#
# -- Network -- #
#----------------------------------------------------------------------#

def testANetworkAtTheAtmosphereStaysStill() -> None:
    network = AirNetwork([AirVolume('plenum', 10.0), AirVolume('chamber', 5.0, waterPlaneArea = 2.0)],
                         [Valve('plenum', 'chamber', 1.0), Valve('chamber', atmosphereName, 1.0)])
    rates, toAtmosphere = network.massRates(0.0, network.initialMasses())
    assert np.all(rates == 0.0) and toAtmosphere == 0.0

def testTheWaterFillingAChamberIsRefused() -> None:
    network = AirNetwork([AirVolume('chamber', 5.0, waterPlaneArea = 2.0)], [])
    with pytest.raises(GeometryError):
        network.airVolumes(0.0, {'chamber': 2.5})

def testAWaterLevelGivenAtTheCallOverridesTheVolumesOwn() -> None:
    network = AirNetwork([AirVolume('chamber', 5.0, waterPlaneArea = 2.0, waterLevel = lambda t: 1.0)], [])
    assert network.airVolumes(0.0)[0] == 3.0
    assert network.airVolumes(0.0, {'chamber': -0.5})[0] == 6.0

@pytest.mark.parametrize('volumes, links', [
    ([AirVolume('a', 1.0), AirVolume('a', 2.0)], []),
    ([AirVolume('a', 1.0)], [Valve('a', 'b', 1.0)]),
    ([AirVolume('a', 1.0)], [Valve('a', 'a', 1.0)])])
def testANetworkRefusesBadNamesAndLinks(volumes: list, links: list) -> None:
    with pytest.raises(InvalidInputError):
        AirNetwork(volumes, links)

@pytest.mark.parametrize('arguments', [{'name': atmosphereName, 'volume': 1.0}, {'name': 'a', 'volume': 0.0},
                                       {'name': 'a', 'volume': 1.0, 'polytropicIndex': 1.6},
                                       {'name': 'a', 'volume': 1.0, 'waterPlaneArea': -1.0}])
def testAnAirVolumeRefusesBadInputs(arguments: dict) -> None:
    with pytest.raises(InvalidInputError):
        AirVolume(**arguments)
