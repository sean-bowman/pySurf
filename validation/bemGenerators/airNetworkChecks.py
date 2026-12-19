# -- Item 22d: the air network against closed forms -- #

'''

`airNetwork`, the air side of a pneumatic generator, checked against closed forms and quadratures of
its own equations. These check the implementation; fan curves and valve discharge areas are inputs,
not validated.

    chokedBlowdown      a rigid 1 m^3 volume at 288.15 K blowing down from 5 p_atm through C_d A =
                        1e-3 m^2: p / p_0 = (1 + (n - 1) t / (2 tau))^(-2n / (n - 1)) (exp(-t / tau)
                        at n = 1), tau = V / (C_d A Gamma (gamma R T_0)^(1/2)), at 41 times until the
                        flow unchokes, n = 1 and 1.4
    subsonicBlowdown    the same volume from 1.1 p_atm, n = 1.4: the pressure difference at 20 times,
                        until it falls to 2 percent of its start, against a quadrature of the scalar
                        equation dp/dt = -(n p / (rho V)) m'(p) (scipy quad, root-found in time); the
                        orifice law against C_d A (2 rho dp)^(1/2) at dp / p = 1e-4, and its subsonic
                        form at the critical ratio against the choked flow
    fanCharge           a rigid 100 m^3 plenum on a linear fan curve (shutoff 5 kPa, free flow 10 m^3/s)
                        from the atmosphere: dp_s (1 - e^(-t / tau)), tau = V dp_s / (p_atm Q_free), at
                        n = 1 over 5 tau; at n = 1.4 against a quadrature over the time dp takes to reach
                        98 percent of dp_s
    waterColumn         a shut 50 m^3 chamber of water-plane area 25 m^2 over a column rising as 0.5 m
                        sin(2 pi t / 8 s), over two periods: p_0 (V_0 / V)^n, n = 1 and 1.4
    firingMass          a fan (shutoff 12 kPa, free flow 60 m^3/s) charging a 500 m^3 plenum, four
                        60 m^3 chambers of 30 m^2 with inlet valves of C_d A 2 m^2 and exhaust valves of
                        3 m^2, fired 1 s apart from t = 3 s for 2 s with 0.3 s ramps, twice 8 s apart;
                        each chamber's water pushed down 0.6 m and back over 4 s from its firing: the
                        volumes' mass and the net mass sent to the atmosphere against the start

Criteria, set before the build (2026-12-18; particle methods roadmap, item 22d): (1) within 1e-6
relative while choked; (2) within 1e-6 of the starting difference; the law within 1e-4 of the
incompressible flow and continuous at the choke within 1e-12; (3) within 1e-6 of dp_s at both indices;
(4) within 1e-9 relative; (5) within 1e-9 of the total. Readings: the firing run's pressures, flows and
fan power.

    python airNetworkChecks.py      runs all five; writes results/airNetwork_checks.json

Sean Bowman [12/18/2026]

'''

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1] / 'src'))

from pysurf import constants  # noqa: E402
from pysurf.airNetwork import (AirNetwork, AirVolume, Fan, Valve, atmosphereName, chokedFlowFactor,  # noqa: E402
                               criticalPressureRatio, firingSequence, orificeMassFlow, orificeMassFlux)

resultsDir = here / 'results'
pAtm, tAtm = constants.atmosphericPressure, constants.atmosphericTemperature         # [Pa], [K]
gamma, gasConstant = constants.airHeatRatio, constants.airGasConstant                # [-], [J/(kg K)]
criteria = {'chokedBlowdown': 1e-6, 'subsonicBlowdown': 1e-6, 'incompressibleLimit': 1e-4, 'chokeContinuity': 1e-12,
            'fanCharge': 1e-6, 'waterColumn': 1e-9, 'firingMass': 1e-9}

# Each check's curves for figures, (times [s], model, reference) by (check, index), in the units of its error
curves: dict = {}

def chokedBlowdown(index: float) -> dict:
    '''Check 1: the largest relative pressure error against the closed form while the flow is choked.'''
    volume, area, startPressure = 1.0, 1e-3, 5.0 * pAtm                              # [m^3], [m^2], [Pa]
    network = AirNetwork([AirVolume('tank', volume, index, pressure = startPressure, temperature = tAtm)],
                         [Valve('tank', atmosphereName, area, name = 'orifice')])
    tau = volume / (area * chokedFlowFactor(gamma) * math.sqrt(gamma * gasConstant * tAtm))     # [s]
    unchoke = pAtm / criticalPressureRatio(gamma) / startPressure                    # p / p_0 where it unchokes
    if index == 1.0:
        closedForm = lambda t: np.exp(-t / tau)
        chokedTime = -tau * math.log(unchoke)
    else:
        closedForm = lambda t: (1.0 + (index - 1.0) * t / (2.0 * tau)) ** (-2.0 * index / (index - 1.0))
        chokedTime = (unchoke ** (-(index - 1.0) / (2.0 * index)) - 1.0) * 2.0 * tau / (index - 1.0)
    times = np.linspace(0.0, 0.999 * chokedTime, 41)
    run = network.run(times)
    error = float(np.max(np.abs(run.pressure('tank') / (startPressure * closedForm(times)) - 1.0)))
    curves[('chokedBlowdown', index)] = (times / tau, run.pressure('tank') / startPressure, closedForm(times))
    return {'index': index, 'tau': tau, 'chokedTime': chokedTime, 'endPressureRatio': float(run.pressure('tank')[-1] / pAtm),
            'error': error, 'criterion': criteria['chokedBlowdown'], 'passes': error <= criteria['chokedBlowdown']}

def subsonicBlowdown() -> dict:
    '''Check 2: the pressure difference against a quadrature of the same law, and the law's two limits.'''
    volume, area, index, startPressure, linearBelow = 1.0, 1e-3, 1.4, 1.1 * pAtm, 1.0
    startDensity = startPressure / (gasConstant * tAtm)
    network = AirNetwork([AirVolume('tank', volume, index, pressure = startPressure, temperature = tAtm)],
                         [Valve('tank', atmosphereName, area, linearBelow = linearBelow, name = 'orifice')])
    def pressureRate(pressure: float) -> float:
        density = startDensity * (pressure / startPressure) ** (1.0 / index)
        flow = orificeMassFlow(pressure, density, pAtm, constants.atmosphericPressure / (gasConstant * tAtm), area,
                               gamma, linearBelow)
        return -index * pressure / (density * volume) * flow
    def elapsed(pressure: float) -> float:
        return quad(lambda p: -1.0 / pressureRate(p), pressure, startPressure, epsabs = 0.0, epsrel = 1e-13, limit = 200)[0]
    startDrop = startPressure - pAtm
    endTime = elapsed(pAtm + 0.02 * startDrop)
    times = np.linspace(0.0, endTime, 21)
    reference = [startDrop] + [brentq(lambda p: elapsed(p) - t, pAtm + 0.01 * startDrop, startPressure, xtol = 1e-9,
                                      rtol = 1e-15) - pAtm for t in times[1:]]
    run = network.run(times)
    error = float(np.max(np.abs((run.pressure('tank') - pAtm) - np.array(reference)) / startDrop))
    curves[('subsonicBlowdown', index)] = (times, (run.pressure('tank') - pAtm) / startDrop, np.array(reference) / startDrop)
    # The law's limits: incompressible at dp / p = 1e-4, and the subsonic form equal to the choked flow at r_crit
    density = pAtm / (gasConstant * tAtm)
    drop = 1e-4 * pAtm
    incompressible = float(orificeMassFlux(pAtm, density, drop, gamma) / math.sqrt(2.0 * density * drop) - 1.0)
    ratio = criticalPressureRatio(gamma)
    subsonicAtChoke = math.sqrt(2.0 * gamma / (gamma - 1.0) * pAtm * density
                                * (ratio ** (2.0 / gamma) - ratio ** ((gamma + 1.0) / gamma)))
    choked = chokedFlowFactor(gamma) * math.sqrt(gamma * pAtm * density)
    continuity = abs(subsonicAtChoke / choked - 1.0)
    passes = (error <= criteria['subsonicBlowdown'] and abs(incompressible) <= criteria['incompressibleLimit']
              and continuity <= criteria['chokeContinuity'])
    return {'endTime': endTime, 'error': error, 'criterion': criteria['subsonicBlowdown'],
            'incompressibleDeviation': incompressible, 'incompressibleCriterion': criteria['incompressibleLimit'],
            'chokeContinuity': continuity, 'chokeCriterion': criteria['chokeContinuity'], 'passes': passes}

def fanCharge(index: float) -> dict:
    '''Check 3: a rigid plenum charged by a linear fan curve, against the exponential (n = 1) or a quadrature.'''
    volume, shutoff, freeFlow = 100.0, 5000.0, 10.0                                  # [m^3], [Pa], [m^3/s]
    network = AirNetwork([AirVolume('plenum', volume, index)], [Fan.linear(atmosphereName, 'plenum', shutoff, freeFlow)])
    tau = volume * shutoff / (pAtm * freeFlow)                                       # [s], at n = 1
    densityAtm = pAtm / (gasConstant * tAtm)
    if index == 1.0:
        times = np.linspace(0.0, 5.0 * tau, 51)
        reference = shutoff * -np.expm1(-times / tau)
    else:
        def pressureRate(pressure: float) -> float:
            density = densityAtm * (pressure / pAtm) ** (1.0 / index)
            return index * pressure / (density * volume) * densityAtm * freeFlow * (1.0 - (pressure - pAtm) / shutoff)
        def elapsed(pressure: float) -> float:
            return quad(lambda p: 1.0 / pressureRate(p), pAtm, pressure, epsabs = 0.0, epsrel = 1e-13, limit = 200)[0]
        endTime = elapsed(pAtm + 0.98 * shutoff)
        times = np.linspace(0.0, endTime, 51)
        reference = np.array([0.0] + [brentq(lambda p: elapsed(p) - t, pAtm, pAtm + 0.99 * shutoff, xtol = 1e-9,
                                             rtol = 1e-15) - pAtm for t in times[1:]])
    run = network.run(times)
    error = float(np.max(np.abs((run.pressure('plenum') - pAtm) - reference)) / shutoff)
    curves[('fanCharge', index)] = (times / tau, (run.pressure('plenum') - pAtm) / shutoff, reference / shutoff)
    return {'index': index, 'tau': tau, 'endTime': float(times[-1]), 'endRise': float(run.pressure('plenum')[-1] - pAtm),
            'error': error, 'criterion': criteria['fanCharge'], 'passes': error <= criteria['fanCharge']}

def waterColumn(index: float) -> dict:
    '''Check 4: a shut chamber over a rising and falling water column, against p_0 (V_0 / V)^n.'''
    restVolume, area, amplitude, period = 50.0, 25.0, 0.5, 8.0                       # [m^3], [m^2], [m], [s]
    level = lambda t: amplitude * math.sin(2.0 * math.pi * t / period)
    network = AirNetwork([AirVolume('chamber', restVolume, index, waterPlaneArea = area, waterLevel = level)], [])
    times = np.linspace(0.0, 2.0 * period, 81)
    run = network.run(times)
    airVolume = restVolume - area * amplitude * np.sin(2.0 * math.pi * times / period)
    closedForm = pAtm * (restVolume / airVolume) ** index
    error = float(np.max(np.abs(run.pressure('chamber') / closedForm - 1.0)))
    curves[('waterColumn', index)] = (times, run.pressure('chamber') / pAtm, closedForm / pAtm)
    return {'index': index, 'peakPressureRise': float(np.max(run.pressure('chamber')) - pAtm), 'error': error,
            'criterion': criteria['waterColumn'], 'passes': error <= criteria['waterColumn']}

def firingNetwork() -> AirNetwork:
    '''Check 5's network: a fan, a plenum and four chambers with inlet and exhaust valves, fired in sequence.'''
    chambers, firstFiring, interval, driveTime, rampTime, period = 4, 3.0, 1.0, 2.0, 0.3, 8.0
    depression, stroke = 0.6, 4.0                                                    # [m], [s]
    programs = firingSequence(chambers, firstFiring, interval, driveTime, rampTime, cycles = 2, period = period)
    def levelFor(chamber: int):
        firings = [firstFiring + chamber * interval + cycle * period for cycle in range(2)]
        def level(t: float) -> float:
            for firing in firings:
                if firing <= t <= firing + stroke:
                    return -depression * math.sin(math.pi * (t - firing) / stroke) ** 2
            return 0.0
        return level
    volumes = [AirVolume('plenum', 500.0)] + [AirVolume(f'chamber{j}', 60.0, waterPlaneArea = 30.0, waterLevel = levelFor(j))
                                              for j in range(chambers)]
    links = [Fan.linear(atmosphereName, 'plenum', 12000.0, 60.0)]
    for j, (inlet, exhaust) in enumerate(programs):
        links.append(Valve('plenum', f'chamber{j}', 2.0, inlet, name = f'inlet{j}'))
        links.append(Valve(f'chamber{j}', atmosphereName, 3.0, exhaust, name = f'exhaust{j}'))
    return AirNetwork(volumes, links)

def firingMass(times: np.ndarray = np.linspace(0.0, 20.0, 2001)):
    '''Check 5: the network's mass over the firing sequence; returns the record and the run.'''
    run = firingNetwork().run(times)
    total = run.masses.sum(axis = 1) + run.atmosphereMass
    error = float(np.max(np.abs(total - total[0])) / total[0])
    plenum = run.pressure('plenum') - pAtm
    firing = times >= 3.0
    chamberRises = [float(np.max(run.pressure(f'chamber{j}') - pAtm)) for j in range(4)]
    chamberFalls = [float(np.min(run.pressure(f'chamber{j}') - pAtm)) for j in range(4)]
    fanPower = run.fanPowers[:, 0]
    reading = {'plenumRiseBeforeFiring': float(plenum[np.searchsorted(times, 3.0) - 1]),
               'plenumRiseRangeFiring': [float(plenum[firing].min()), float(plenum[firing].max())],
               'chamberPeakRise': chamberRises, 'chamberLowest': chamberFalls,
               'inletPeakFlow': [float(np.max(run.flow(f'inlet{j}'))) for j in range(4)],
               'exhaustPeakFlow': [float(np.max(run.flow(f'exhaust{j}'))) for j in range(4)],
               'exhaustPeakInflow': [float(-np.min(run.flow(f'exhaust{j}'))) for j in range(4)],
               'fanMeanPower': float(np.trapezoid(fanPower, times) / (times[-1] - times[0])),
               'fanEnergy': float(np.trapezoid(fanPower, times))}
    record = {'error': error, 'criterion': criteria['firingMass'], 'passes': error <= criteria['firingMass'],
              'totalMass': float(total[0]), 'reading': reading}
    return record, run

def runAll() -> dict:
    '''All five checks, as the record written to results/airNetwork_checks.json.'''
    record = {'date': '2026-12-18',
              'chokedBlowdown': [chokedBlowdown(1.0), chokedBlowdown(1.4)],
              'subsonicBlowdown': subsonicBlowdown(),
              'fanCharge': [fanCharge(1.0), fanCharge(1.4)],
              'waterColumn': [waterColumn(1.0), waterColumn(1.4)],
              'firingMass': firingMass()[0]}
    flags = [entry['passes'] for key in ('chokedBlowdown', 'fanCharge', 'waterColumn') for entry in record[key]]
    record['allPass'] = bool(all(flags) and record['subsonicBlowdown']['passes'] and record['firingMass']['passes'])
    return record

if __name__ == '__main__':
    result = runAll()
    resultsDir.mkdir(parents = True, exist_ok = True)
    (resultsDir / 'airNetwork_checks.json').write_text(json.dumps(result, indent = 1), encoding = 'utf-8', newline = '\n')
    print(json.dumps(result, indent = 1))
