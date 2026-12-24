# -- pySurf: The Front and Back Walls' Drag -- #

'''

The drag of a 2D tank's front and back walls (`SimulationConfig.plateGap`, `plateDrag.PlateDrag`)
in the particle model, against two closed forms.

    start   a fluid between plates b = 20 mm apart takes a body force g along them from t = 0. The
            particles, periodic along the force and between free-slip walls, move as a block, whose
            velocity is the mean of the flow across the gap: plane Poiseuille flow's start-up
            (Batchelor, An Introduction to Fluid Dynamics, 1967, sec. 4.3; `channelFlow.meanVelocity`),
            read at twenty times to nu t / b^2 = 0.6, at the scheme's own step and at a tenth of it
    roll    test 10's tank rolled gently (linearRoll.py, 3.72 mm) with the oil's viscosity and plates
            62 mm apart, the tank's own breadth, and 20 mm, against linear sloshing between plates
            (`LinearRollTank.solveBetweenPlates`), each less a still run between the same plates: the
            water column rings at c0 / 4H from its seeding, and the plates move that ring's phase

Criteria (set 2026-12-23 before any run): (start) the block's velocity within 1 percent RMS of the
steady mean; (roll) the dynamic pressure at sensors 2 and 6, low-passed at 20 Hz, within 5 percent RMS
of the theory's largest value, linearRoll.py's band. Beside it, the same record's distance from the
theory without plates, which shows how much of the pressure the plates decide.

Results (2026-12-23): start 0.89 percent, 0.25 at a tenth of the step. Roll, sensors 2 and 6: 0.43 and
0.58 percent at 62 mm, 0.44 and 0.48 at 20 mm; from the theory without plates, 15 to 34 percent.

    python plateFlow.py start                   writes results/plateFlow_start.json
    python plateFlow.py roll --gap 0.062        writes results/plateFlow_roll_62.json; and still, and both at --gap 0.02
    python plateFlow.py compare                 the criteria over the records

Sean Bowman [12/23/2026]

'''

import argparse
import json

import numpy as np

import channelFlow
import linearRoll
from common import gravity, lowPass, readRecord, rootMeanSquare, sensors, tankBreadth, tankLength, writeRecord
from pysurf.sloshingTheory import LinearRollTank

viscosity = 5e-5                                                                # [m^2/s], the oil's
rollCells, gaps = 242, (tankBreadth, 0.02)                                      # [m]
startBand, rollBand = 0.01, 0.05

def start(maxTimeStep: float = 1.0, cells: int = 20, readings: int = 20) -> dict:

    '''The block's velocity against the start-up of plane Poiseuille flow, the plates as far apart as the channel is wide.'''

    gap, end = channelFlow.width, 0.6 * channelFlow.width**2 / channelFlow.viscosity
    solver, particles = channelFlow.channel(cells, False, 'numpy', maxTimeStep, plateGap = gap)
    water = particles.isFluid
    rows = []
    for stamp in np.arange(1, readings + 1) * end / readings:
        channelFlow.advance(solver, stamp)
        along = particles.velocities[water, 1]
        rows.append((solver.time, float(along.mean()), channelFlow.meanVelocity(solver.time), float(np.ptp(along))))
    rows = np.array(rows)
    steady = channelFlow.force * gap**2 / (12.0 * channelFlow.viscosity)

    return {'gap': gap, 'viscosity': channelFlow.viscosity, 'steps': solver.clock['step'], 'steadyMean': steady,
            'rmsError': rootMeanSquare(rows[:, 1] - rows[:, 2]) / steady, 'spreadOverSteady': float(rows[:, 3].max() / steady),
            'times': rows[:, 0].tolist(), 'velocities': rows[:, 1].tolist(), 'exact': rows[:, 2].tolist()}

def rollSeries(gap: float) -> dict | None:

    '''The rolled tank's dynamic pressure between plates `gap` apart [Pa] and the theory's with and without them, low-passed.'''

    rolled, still = (readRecord(f'plateFlow_{case}_{1000 * gap:.0f}') for case in ('roll', 'still'))
    if not rolled or not still:
        return None
    times, depth, density = np.array(rolled['times']), rolled['depth'], linearRoll.density
    motion, _, _ = linearRoll.rollFor(depth)
    theory, stamps = LinearRollTank(tankLength, depth), np.concatenate([[0.0], times])
    series = {'times': times, 'rolled': rolled,
              'particles': lowPass(np.array(rolled['pressures']) - np.array(still['pressures']), linearRoll.sampleInterval, linearRoll.cutoff)}
    for name, solution in (('plates', theory.solveBetweenPlates(motion, stamps, gap, viscosity)), ('inviscid', theory.solve(motion, stamps))):
        pressures = np.column_stack([theory.pressure(*sensors[number][0], solution, density)[1:]
                                     - density * gravity * (depth - sensors[number][0][1]) for number in linearRoll.probed])
        series[name] = lowPass(pressures, linearRoll.sampleInterval, linearRoll.cutoff)

    return series

def compare() -> dict:

    '''The criteria over the records there are.'''

    readings = {}
    record = readRecord('plateFlow_start')
    if record:
        readings['start'] = {'rmsError': record['rmsError'], 'rmsErrorFineStep': record['fine']['rmsError'], 'passes': record['rmsError'] < startBand}
    for gap in gaps:
        series = rollSeries(gap)
        if series is None:
            continue
        largest = np.max(np.abs(series['plates']), axis = 0)
        errors = [rootMeanSquare(series['particles'][:, k] - series['plates'][:, k]) / float(largest[k]) for k in range(len(largest))]
        readings[f'roll {1000 * gap:.0f} mm'] = {
            'rmsError': errors, 'passes': max(errors) < rollBand,
            'peakRatioLessOne': [float(np.max(np.abs(series['particles'][:, k])) / largest[k]) - 1.0 for k in range(len(largest))],
            'rmsFromInviscid': [rootMeanSquare(series['particles'][:, k] - series['inviscid'][:, k]) / float(largest[k])
                                for k in range(len(largest))]}

    return readings

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'The front and back walls\' drag against closed forms')
    parser.add_argument('case', choices = ['start', 'roll', 'still', 'compare'])
    parser.add_argument('--gap', type = float, default = tankBreadth, help = 'the distance between the plates [m]')
    arguments = parser.parse_args()
    if arguments.case == 'compare':
        print(json.dumps(compare(), indent = 1))
    elif arguments.case == 'start':
        # At the scheme's own step, which is judged, and at a tenth of it: the drag is first order in the step
        result = start()
        result['fine'] = start(0.1 * 0.6 * channelFlow.width**2 / channelFlow.viscosity / result['steps'])
        writeRecord('plateFlow_start', result)
        print({key: value for key, value in result.items() if not isinstance(value, (list, dict))}, 'at a tenth of the step', result['fine']['rmsError'])
    else:
        result = linearRoll.run(arguments.case, rollCells, kinematicViscosity = viscosity, plateGap = arguments.gap)
        writeRecord(f'plateFlow_{arguments.case}_{1000 * arguments.gap:.0f}', {**result, 'gap': arguments.gap, 'viscosity': viscosity})
        print({key: value for key, value in result.items() if not isinstance(value, list)})
