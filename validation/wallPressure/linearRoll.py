# -- Item 30c: the rolling frame against linear sloshing theory -- #

'''

SPHERIC test 10's closed tank, filled to its high level (355.6 mm), rolled gently about the center
of its floor in the particle model (`WcsphSolver.attachRoll`), against linear potential flow for
the same roll (`sloshingTheory.LinearRollTank`). The roll stays small and away from resonance, so
linear theory holds, and it tests the frame's turned gravity and its Euler term, the walls'
extrapolated pressure in the frame, and the wall probes.

    theta = 0.5 degrees r(t) sin(2 pi t / T),  T = 1.5 T1 (1.75 s),  r rising over one period,  four periods

The probes read sensors 2 (left wall, 299 mm) and 6 (right wall, 222 mm), each averaged over its
face. The particles' dynamic pressure is the rolled run's probe less a still run's under the same
settings, both averaged into 2 ms samples: the lattice's surface sits half a spacing above its top
row and the scheme drifts slowly at rest, neither of which the roll causes. The theory's is
p - rho g (H - y), with H the lattice's depth. Both are low-passed at 20 Hz (4th order
Butterworth, forward and back).

    roll, still     at L / 484 (1.86 mm, judged) and L / 242 (3.72 mm, a reading)

Criterion (set 2026-12-22 before any run; particle methods roadmap, item 30c): at 1.86 mm the
dynamic pressure at each sensor within 5 percent RMS of the theory's largest value over the run.

    python linearRoll.py <roll | still> [--cells 484]      one run; writes results/linearRoll_<case>_<cells>.json
    python linearRoll.py compare                           the criterion over the records

Sean Bowman [12/22/2026]

'''

import argparse
import json
import math
import time as timeModule

import numpy as np

from common import (binMeans, closedTank, facePressures, gravity, latticeDepth, lowPass, probePoints, readRecord,
                    rootMeanSquare, sensors, tankLength, tankScheme, tankSpacing, writeRecord)
from pysurf import constants
from pysurf.rollingTank import RollMotion
from pysurf.sloshingTheory import LinearRollTank
from pysurf.sphSolver import WcsphSolver

fill = 0.3556                                                                   # [m]
density = constants.freshwaterDensity                                           # [kg/m^3]
amplitude, periodRatio, periods = math.radians(0.5), 1.5, 4
judgedCells, readingCells = 484, 242
probed = [2, 6]
sampleInterval, cutoff, band = 2e-3, 20.0, 0.05                                 # [s], [Hz], share of the theory's largest

def rollFor(depth: float) -> tuple[RollMotion, float, float]:

    '''The roll, its period [s] and the run's end [s], for water `depth` deep [m].'''

    period = periodRatio * LinearRollTank(tankLength, depth).firstPeriod

    return RollMotion.harmonic(amplitude, period, rampTime = period), period, periods * period

def run(case: str, cells: int, **options) -> dict:

    '''One run, rolled or still: the sensors' face pressures in 2 ms samples. `options` replace the scheme's settings.'''

    spacing = tankSpacing(cells)
    depth = latticeDepth(fill, spacing)
    motion, period, end = rollFor(depth)
    soundSpeed = 10.0 * math.sqrt(gravity * fill)
    boundary, particles = closedTank(spacing, fill, density)
    solver = WcsphSolver(tankScheme(spacing, fill, density, soundSpeed, **options), boundary = boundary)
    solver.initialize(particles)
    if case == 'roll':
        solver.attachRoll(motion, np.zeros(2))
    solver.attachProbes(probePoints(probed))

    started = timeModule.perf_counter()
    stamps = np.arange(1, round(end / 0.05) + 1) * 0.05
    for k, stamp in enumerate(stamps, start = 1):
        solver.advance(float(stamp))
        if k % 10 == 0:
            print(f'{case} {cells}: t {solver.time:.2f} of {end:.2f} s, {solver.clock["step"]} steps, '
                  f'{timeModule.perf_counter() - started:.0f} s', flush = True)
    record = solver.probeRecord
    times, faces = binMeans(record['times'], facePressures(record['pressures'], len(probed)), sampleInterval, end)
    volumes = facePressures(record['volumes'], len(probed))

    return {'case': case, 'cells': cells, 'spacing': spacing, 'depth': depth, 'amplitude': amplitude, 'period': period,
            'end': end, 'soundSpeed': soundSpeed, 'sensors': probed, 'fluidParticles': int(particles.isFluid.sum()),
            'steps': solver.clock['step'], 'wallTime': timeModule.perf_counter() - started,
            'leastVolume': volumes.min(axis = 0).tolist(), 'times': np.round(times, 6).tolist(),
            'pressures': np.round(faces, 4).tolist()}

def dynamicSeries(cells: int) -> dict | None:

    '''

    One spacing's dynamic pressure at the probed sensors [Pa], none if a record is missing: the
    rolled run less the still run, raw and low-passed, and the theory's, low-passed, on the records'
    2 ms samples, with the roll angle [rad].

    '''

    rolled, still = readRecord(f'linearRoll_roll_{cells}'), readRecord(f'linearRoll_still_{cells}')
    if not rolled or not still:
        return None
    times = np.array(rolled['times'])
    dynamic = np.array(rolled['pressures']) - np.array(still['pressures'])
    depth = rolled['depth']
    motion, _, _ = rollFor(depth)
    theory = LinearRollTank(tankLength, depth)
    solution = theory.solve(motion, np.concatenate([[0.0], times]))
    expected = np.column_stack([theory.pressure(*sensors[number][0], solution, density)[1:]
                                - density * gravity * (depth - sensors[number][0][1]) for number in probed])

    angles = np.array([motion.state(float(t))[0] for t in times])

    return {'rolled': rolled, 'still': still, 'times': times, 'angles': angles, 'dynamic': dynamic,
            'filtered': lowPass(dynamic, sampleInterval, cutoff), 'theory': lowPass(expected, sampleInterval, cutoff)}

def compare() -> dict:

    '''The criterion over the records there are: each spacing's rolled run less its still run, against the theory.'''

    readings = {}
    for cells in (judgedCells, readingCells):
        series = dynamicSeries(cells)
        if series is None:
            continue
        rolled, still, depth = series['rolled'], series['still'], series['rolled']['depth']
        filtered, reference = series['filtered'], series['theory']
        errors = [rootMeanSquare(filtered[:, k] - reference[:, k]) / float(np.max(np.abs(reference[:, k])))
                  for k in range(len(probed))]
        amplitudes = [float(np.max(np.abs(filtered[:, k])) / np.max(np.abs(reference[:, k]))) - 1.0 for k in range(len(probed))]
        readings[cells] = {'spacing': rolled['spacing'], 'depth': depth, 'sensors': probed, 'rmsError': errors,
                           'largestTheory': np.max(np.abs(reference), axis = 0).tolist(), 'peakRatioLessOne': amplitudes,
                           'stillDrift': (np.array(still['pressures'])[-1] - np.array(still['pressures'])[0]).tolist(),
                           'passes': bool(cells != judgedCells or max(errors) < band)}

    return readings

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'The rolling frame against linear sloshing theory')
    parser.add_argument('case', choices = ['roll', 'still', 'compare'])
    parser.add_argument('--cells', type = int, default = judgedCells, help = 'lattice cells along the tank')
    arguments = parser.parse_args()
    if arguments.case == 'compare':
        print(json.dumps(compare(), indent = 1))
    else:
        result = run(arguments.case, arguments.cells)
        writeRecord(f'linearRoll_{arguments.case}_{arguments.cells}', result)
        print({key: value for key, value in result.items() if not isinstance(value, (list, dict))})
