# -- Item 30d: SPHERIC test 10 in the particle model -- #

'''

SPHERIC's sloshing wave impact benchmark (test 10) in the particle model: the closed tank rolled
about the center of its floor by each case's own measured roll (the package's smoothing spline of
the representative run, `WcsphSolver.attachRoll`), the pressure read on the walls at every step
(`WcsphSolver.attachProbes`) and judged against that run's record and the 102 runs' peaks
(sphericTest10.py, reference/sphericTest10.json).

    lateralWater    93 mm, 0.85 T1, sensor 1        lateralOil      93 mm, 0.80 T1, sensor 1
    roofWater       355.6 mm, T1, sensor 3          roofOil         355.6 mm, T1, sensor 3

2D, single phase, the δ-SPH scheme of the breaking runs (h = 3 spacings, Wendland C2, hydrostatic
diffusion, extrapolated walls), the tank closed, its faces carrying the container's standoff force
(`common.standoffStrength`). Water keeps the scheme's alpha 0.01 and carries nu 8.96e-7 m^2/s; oil
carries nu 5e-5 m^2/s with alpha 0, since alpha 0.01 would add about as much again (alpha h c0 / 8).
Spacings L / 484, L / 968 and L / 1936 (H/dx 50, 100 and 200 at the low fill); the finest is judged.

Every sensor is read, each averaged over its face (five points across `common.sensorDiameter`); a
point counts only while its support holds at least half a wet wall's fluid volume (V >= 0.25), so a
stray drop does not read as a wet sensor. The steps' face pressures are averaged into the
experiment's 50 microsecond samples before any peak is read, and an impact is found as the package's
record is (`sphericTest10.impacts`). Each run ends 0.3 s after the representative run's fourth impact.

Criteria (set 2026-12-22 before any run; particle methods roadmap, item 30d), per case at L / 1936:
(A) each of the first four impacts' peak within 0.02 T of the representative run's; (B) the first two
impacts' peaks inside the 102 runs' 5th to 95th percentiles; (C) the record low-passed at 20 Hz
(4th order Butterworth, forward and back) within 15 percent RMS of the representative run's low-passed
maximum, from t = 0 to 0.2 s past its fourth impact; (D) from L / 968 to L / 1936 the low-passed record
moves under 5 percent RMS of that maximum. Readings: impacts 3 and 4 against their percentiles; the
peaks at each spacing and at twice c0; the face's middle point alone; each impact's pressure impulse;
L / 484 against L / 968 as D measures it; timing, peaks and impulses with the impacts paired by time
(`pairedByTime`) beside A and B's pairing by order.

c0 by rule: ten times the largest fluid speed before the fourth impact in a run at L / 484 with
c0 = 40 m/s, rounded up to 5 m/s (`--soundSpeed`; the speed reading is the record's 'speeds').

    python test10.py <case> [--cells 1936] [--soundSpeed c0] [--tag name] [--frames file.npz] [--frameEvery 0.02]
                     [--frameWindow s] [--checkpoint file [--pauseFile file]] [--until s] [--wallFriction] [--plates]    one run; writes results/test10_<case>_<cells>[_<tag>].json
    python test10.py compare                                    the criteria over the records

Sean Bowman [12/22/2026]

'''

import argparse
import json
import os
import pickle
import time as timeModule
from dataclasses import fields
from pathlib import Path

import numpy as np

from common import (binMeans, closedTank, faceShares, lowPass, probePoints, readRecord, rootMeanSquare,
                    sensorDiameter, standoffStrength, tankBreadth, tankScheme, tankSpacing, writeRecord)
from pysurf.rollingTank import RollMotion
from pysurf.sphParticles import ParticleSystem
from pysurf.sphSolver import WcsphSolver
from sphericTest10 import impacts, loadRecord, referencePath

reference = json.loads(referencePath.read_text(encoding = 'utf-8'))
judgedCells, middleCells, coarseCells = 1936, 968, 484
sampleInterval, recordInterval, cutoff = 5e-5, 1e-3, 20.0                       # [s], [s], [Hz]
chunk = 0.01                                                                    # [s] between probe reads and speed readings
tail = 0.3                                                                      # [s] run past the fourth impact
wetVolume = 0.25                                                                # half a wet wall point's V
windowBefore, windowAfter = 0.02, 0.03                                          # [s] each impact's window about its peak
timingBand, recordBand, convergenceBand = 0.02, 0.15, 0.05
checkpointChunks = 10                                                           # 0.1 s of simulated time
wallTags = ('friction', 'plates')                                               # records with --wallFriction, and with --plates as well
allSensors = [1, 2, 3, 4, 5, 6]

def runSettings(case: str, cells: int, soundSpeed: float, wallFriction: bool = False, plates: bool = False) -> dict:
    '''The settings a checkpoint must have been written under to be taken up.'''
    return {'case': case, 'cells': cells, 'soundSpeed': soundSpeed, 'sensorDiameter': sensorDiameter, 'chunk': chunk,
            'standoffStrength': standoffStrength, 'wallFriction': wallFriction, 'plates': plates}

def saveCheckpoint(path: Path, state: dict) -> None:
    '''Pickle `state` to a partial file, then put it in place of any earlier checkpoint.'''
    partial = path.with_name(path.name + '.partial')
    with open(partial, 'wb') as handle:
        pickle.dump(state, handle, protocol = 5)
    os.replace(partial, path)

def wetFaces(pressures: np.ndarray, volumes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:

    '''Each sensor's face pressure, its points counted while wet, and its middle point alone [Pa].'''

    count = len(faceShares)
    wet = np.where(volumes >= wetVolume, pressures, 0.0).reshape(len(pressures), -1, count)

    return wet.mean(axis = 2), wet[:, :, count // 2]

def run(case: str, cells: int, soundSpeed: float, framesFile: str = '', frameEvery: float = 0.02,
        checkpoint: str = '', pauseFile: str = '', until: float = 0.0, frameWindow: float = 0.0,
        wallFriction: bool = False, plates: bool = False) -> dict | None:

    '''

    One run: every sensor's face pressure in 50 microsecond samples, and the fluid's speeds every
    10 ms. With `framesFile` the fluid's positions and speeds go to that .npz file every `frameEvery`
    seconds, only within `frameWindow` seconds of the representative run's impacts when it is set.
    `wallFriction` makes the walls no-slip to the fluid's own viscosity (`channelFlow.py`), and `plates`
    adds the drag of the tank's front and back walls (`plateFlow.py`), whose history no checkpoint holds.

    '''

    if plates and checkpoint:
        raise ValueError('A run with the front and back walls keeps no checkpoint; leave --checkpoint out.')
    spec = reference['cases'][case]
    fluid = reference['fluids'][spec['fluid']]
    density, fill = fluid['density'], spec['fill']
    roll = loadRecord(case)
    motion = RollMotion.fromRecord(roll['times'], roll['angles'], roll['rates'], roll['accelerations'])
    end = round((until or spec['impactTimes'][3] + tail) / chunk) * chunk
    spacing = tankSpacing(cells)
    oil = spec['fluid'] == 'oil'
    boundary, particles = closedTank(spacing, fill, density)
    config = tankScheme(spacing, fill, density, soundSpeed, kinematicViscosity = fluid['kinematicViscosity'],
                        alphaViscosity = 0.0 if oil else 0.01, wallFriction = wallFriction,
                        plateGap = tankBreadth if plates else None)
    solver = WcsphSolver(config, boundary = boundary)
    solver.initialize(particles)
    points = probePoints(allSensors)

    samples, middles, speeds, frames, frameTimes = [], [], [], [], []
    first, wallBefore = 1, 0.0
    checkpointPath = Path(checkpoint) if checkpoint else None
    if checkpointPath is not None and checkpointPath.exists():
        with open(checkpointPath, 'rb') as handle:
            saved = pickle.load(handle)
        if saved['settings'] != runSettings(case, cells, soundSpeed, wallFriction, plates):
            raise ValueError(f'{checkpointPath} was written for other settings: {saved["settings"]}')
        particles = ParticleSystem(**saved['particles'])
        solver.restore(particles, **saved['clock'])
        first, samples, middles, speeds, wallBefore = saved['index'] + 1, saved['samples'], saved['middles'], saved['speeds'], saved['wallTime']
        frames, frameTimes = saved['frames'], saved['frameTimes']
        print(f'{case} {cells}: taken up at t {solver.time:.2f} from {checkpointPath}', flush = True)
    solver.attachRoll(motion, np.zeros(2))

    count = round(end / chunk)
    framesPerChunk = max(1, round(frameEvery / chunk))
    started = timeModule.perf_counter()
    for index in range(first, count + 1):
        solver.attachProbes(points)
        solver.advance(index * chunk)
        record = solver.probeRecord
        faces, middle = wetFaces(record['pressures'], record['volumes'])
        start = (index - 1) * chunk
        times, binned = binMeans(record['times'] - start, np.hstack([faces, middle]), sampleInterval, chunk)
        samples.append(binned[:, :len(allSensors)].astype(np.float32))
        middles.append(binned[:, len(allSensors):].astype(np.float32))
        water = particles.isFluid
        speed = np.linalg.norm(particles.velocities[water], axis = 1)
        speeds.append((solver.time, float(speed.max()), float(np.percentile(speed, 99.9))))
        nearImpact = not frameWindow or min(abs(solver.time - t) for t in spec['impactTimes']) <= frameWindow + 1e-9
        if framesFile and index % framesPerChunk == 0 and nearImpact:
            frames.append(np.column_stack([particles.positions[water], speed]).astype(np.float32))
            frameTimes.append(solver.time)
        wall = wallBefore + timeModule.perf_counter() - started
        if index % 10 == 0:
            print(f'{case} {cells}: t {solver.time:.2f} of {end:.2f} s, {solver.clock["step"]} steps, '
                  f'largest speed {speed.max():.2f} m/s, {wall:.0f} s', flush = True)
        if checkpointPath is not None and index % checkpointChunks == 0 and index < count:
            saveCheckpoint(checkpointPath, {'settings': runSettings(case, cells, soundSpeed, wallFriction, plates), 'index': index,
                                            'clock': solver.clock, 'wallTime': wall,
                                            'particles': {f.name: getattr(particles, f.name) for f in fields(particles)},
                                            'samples': samples, 'middles': middles, 'speeds': speeds,
                                            'frames': frames, 'frameTimes': frameTimes})
            if pauseFile and Path(pauseFile).exists():
                print(f'{case} {cells}: paused at t {solver.time:.2f}, {wall:.0f} s', flush = True)
                return None
    if framesFile:
        np.savez_compressed(framesFile, times = np.array(frameTimes), spacing = spacing,
                            **{f'f{k}': frame for k, frame in enumerate(frames)})

    samples, middles = np.vstack(samples), np.vstack(middles)
    times = np.arange(1, len(samples) + 1) * sampleInterval
    sensorColumn = allSensors.index(spec['sensor'])
    found = impacts(times, samples[:, sensorColumn].astype(float), spec['threshold'], 0.5 * spec['period'])
    foundMiddle = impacts(times, middles[:, sensorColumn].astype(float), spec['threshold'], 0.5 * spec['period'])
    recordTimes, coarse = binMeans(times, samples.astype(float), recordInterval, end)
    windows = []
    for impactTime, _ in found[:4]:
        inside = (times > impactTime - windowBefore) & (times < impactTime + windowAfter)
        windows.append({'start': float(times[inside][0]), 'pressures': np.round(samples[inside, sensorColumn], 2).tolist()})
    speedRecord = np.array(speeds)
    beforeFourth = speedRecord[:, 0] <= spec['impactTimes'][3]

    return {'case': case, 'cells': cells, 'spacing': spacing, 'soundSpeed': soundSpeed, 'fill': fill, 'density': density,
            'kinematicViscosity': fluid['kinematicViscosity'], 'alpha': config.alphaViscosity, 'wallFriction': wallFriction,
            'plateGap': config.plateGap, 'end': end,
            'sensorDiameter': sensorDiameter, 'fluidParticles': int(particles.isFluid.sum()), 'steps': solver.clock['step'],
            'wallTime': wallBefore + timeModule.perf_counter() - started, 'sensors': allSensors, 'sensor': spec['sensor'],
            'impactTimes': [t for t, _ in found], 'impactPeaks': [p for _, p in found],
            'middleImpactPeaks': [p for _, p in foundMiddle], 'impactWindows': windows,
            'largestSpeed': float(speedRecord[beforeFourth, 1].max()), 'largestSpeed999': float(speedRecord[beforeFourth, 2].max()),
            'speeds': np.round(speedRecord, 4).tolist(), 'recordInterval': recordInterval,
            'recordTimes': np.round(recordTimes, 6).tolist(), 'pressures': np.round(coarse, 1).tolist()}

def representative(case: str) -> dict:

    '''The representative run's record on the runs' 1 ms grid, its low-passed sensor record, and its impacts.'''

    spec = reference['cases'][case]
    record = loadRecord(case)
    times, binned = binMeans(record['times'], record['pressures'], recordInterval, float(record['times'][-1]))

    return {'times': times, 'pressures': binned[:, 0], 'filtered': lowPass(binned[:, 0], recordInterval, cutoff),
            'impactTimes': spec['impactTimes'], 'impactPeaks': spec['impactPeaks']}

def nearestImpact(record: dict, measuredTime: float, period: float) -> int | None:
    '''The index of the record's impact nearest `measuredTime` [s], none farther than a quarter period.'''
    if not record['impactTimes']:
        return None
    index = int(np.argmin(np.abs(np.array(record['impactTimes']) - measuredTime)))
    return index if abs(record['impactTimes'][index] - measuredTime) <= 0.25 * period else None

def pairedByTime(case: str, record: dict) -> dict:

    '''

    Readings with each measured impact paired to the record's impact nearest it in time (within a
    quarter period), beside the criteria's pairing by order: the timing error, the peak and its band,
    and the pressure impulse, the integral of p from windowBefore ahead of each peak to windowAfter
    past it at 50 microseconds, for the record and the representative run alike [Pa s].

    '''

    spec = reference['cases'][case]
    measured = loadRecord(case)
    timing, peaks, inside, impulses, measuredImpulses = [], [], [], [], []
    for k, center in enumerate(spec['impactTimes'][:4]):
        window = (measured['times'] > center - windowBefore) & (measured['times'] < center + windowAfter)
        measuredImpulses.append(float(np.sum(measured['pressures'][window]) * sampleInterval))
        index = nearestImpact(record, center, spec['period'])
        if index is None:
            timing.append(None)
            peaks.append(None)
            inside.append(False)
            impulses.append(None)
            continue
        stats = spec['peakStatistics'][k]
        peak = record['impactPeaks'][index]
        timing.append(record['impactTimes'][index] - center)
        peaks.append(peak)
        inside.append(bool(stats['p5'] <= peak <= stats['p95']))
        # The record keeps windows for its first four impacts only
        hasWindow = index < len(record['impactWindows'])
        impulses.append(float(np.sum(record['impactWindows'][index]['pressures']) * sampleInterval) if hasWindow else None)

    return {'timingErrors': timing, 'timingErrorsOverPeriod': [None if t is None else t / spec['period'] for t in timing],
            'peaks': peaks, 'insideBand': inside, 'impulses': impulses, 'measuredImpulses': measuredImpulses}

def judge(case: str, record: dict, finer: dict | None = None) -> dict:

    '''Criteria A to D for one record (D with the next spacing's record), and the readings.'''

    spec = reference['cases'][case]
    measured = representative(case)
    column = record['sensors'].index(record['sensor'])
    simTimes = np.array(record['recordTimes'])
    filtered = lowPass(np.array(record['pressures'])[:, column], recordInterval, cutoff)
    window = measured['times'] <= spec['impactTimes'][3] + 0.2
    gridTimes = measured['times'][window]
    simulated = np.interp(gridTimes, simTimes, filtered)
    largest = float(np.max(np.abs(measured['filtered'][window])))
    found = len(record['impactTimes'])
    timing = [record['impactTimes'][k] - spec['impactTimes'][k] if k < found else None for k in range(4)]
    bands = [(stats['p5'], stats['p95']) for stats in spec['peakStatistics']]
    peaks = [record['impactPeaks'][k] if k < found else None for k in range(4)]
    inside = [peaks[k] is not None and bands[k][0] <= peaks[k] <= bands[k][1] for k in range(4)]
    result = {'cells': record['cells'], 'soundSpeed': record['soundSpeed'], 'impactsFound': found,
              'timingErrors': timing, 'timingErrorsOverPeriod': [None if t is None else t / spec['period'] for t in timing],
              'peaks': peaks, 'bands': bands, 'insideBand': inside,
              'peakOverMean': [None if p is None else p / stats['mean'] for p, stats in zip(peaks, spec['peakStatistics'])],
              'middlePeaks': record['middleImpactPeaks'][:4], 'recordError': rootMeanSquare(simulated - measured['filtered'][window]) / largest,
              # What a sensor that never read anything would score on criterion C
              'silentRecordError': rootMeanSquare(measured['filtered'][window]) / largest,
              'A': all(t is not None and abs(t) <= timingBand * spec['period'] for t in timing),
              'B': inside[0] and inside[1], 'pairedByTime': pairedByTime(case, record)}
    result['C'] = result['recordError'] <= recordBand
    if finer is not None:
        fine = np.interp(gridTimes, np.array(finer['recordTimes']),
                         lowPass(np.array(finer['pressures'])[:, column], recordInterval, cutoff))
        result['convergence'] = rootMeanSquare(fine - simulated) / largest
        result['D'] = result['convergence'] <= convergenceBand

    return result

def compare() -> dict:

    '''The criteria over the records there are, the judged spacing's verdicts, and the readings at the others and with the walls' drag (`wallTags`).'''

    readings = {}
    for case in reference['cases']:
        records = {cells: readRecord(f'test10_{case}_{cells}') for cells in (coarseCells, middleCells, judgedCells)}
        caseReadings = {}
        for cells, record in records.items():
            if record is None:
                continue
            # D compares L / 968 with L / 1936; L / 484 against L / 968 is a reading only
            finer = {middleCells: records.get(judgedCells), coarseCells: records.get(middleCells)}.get(cells)
            caseReadings[cells] = judge(case, record, finer)
            if cells == coarseCells:
                caseReadings[cells].pop('D', None)
        doubled = readRecord(f'test10_{case}_{middleCells}_doubleSound')
        if doubled is not None:
            caseReadings['doubleSound'] = judge(case, doubled)
        for tag in wallTags:
            tagged = {cells: readRecord(f'test10_{case}_{cells}_{tag}') for cells in (coarseCells, middleCells, judgedCells)}
            for cells, finerCells in ((coarseCells, middleCells), (middleCells, judgedCells), (judgedCells, None)):
                if tagged[cells] is not None:
                    caseReadings[f'{cells}_{tag}'] = judge(case, tagged[cells], tagged.get(finerCells))
        if judgedCells in caseReadings and middleCells in caseReadings and 'D' in caseReadings[middleCells]:
            verdict = caseReadings[judgedCells]
            verdict['D'] = caseReadings[middleCells]['D']
            verdict['passes'] = bool(verdict['A'] and verdict['B'] and verdict['C'] and verdict['D'])
        readings[case] = caseReadings

    return readings

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'SPHERIC test 10 in the particle model')
    parser.add_argument('case', choices = [*reference['cases'], 'compare'])
    parser.add_argument('--cells', type = int, default = judgedCells, help = 'lattice cells along the tank')
    parser.add_argument('--soundSpeed', type = float, default = 40.0, help = 'c0 [m/s]')
    parser.add_argument('--tag', default = '', help = 'a suffix for the record\'s name')
    parser.add_argument('--frames', default = '', help = 'an .npz file for the fluid every --frameEvery seconds')
    parser.add_argument('--frameEvery', type = float, default = 0.02, help = 'seconds between frames, a whole number of 0.01 s')
    parser.add_argument('--checkpoint', default = '', help = 'a file the run keeps its state in every 0.1 s')
    parser.add_argument('--pauseFile', default = '', help = 'with --checkpoint, stop after the next checkpoint while this file exists')
    parser.add_argument('--frameWindow', type = float, default = 0.0, help = 'keep frames only this close to the impacts [s]; 0 for all')
    parser.add_argument('--until', type = float, default = 0.0, help = 'end the run here [s], for trials; 0.3 s past the fourth impact by default')
    parser.add_argument('--wallFriction', action = 'store_true', help = 'no-slip walls to the fluid\'s own viscosity; give a --tag')
    parser.add_argument('--plates', action = 'store_true', help = 'the drag of the front and back walls; give a --tag')
    arguments = parser.parse_args()
    if arguments.case == 'compare':
        print(json.dumps(compare(), indent = 1))
    else:
        result = run(arguments.case, arguments.cells, arguments.soundSpeed, arguments.frames, arguments.frameEvery,
                     arguments.checkpoint, arguments.pauseFile, arguments.until, arguments.frameWindow,
                     arguments.wallFriction, arguments.plates)
        if result is not None:
            name = f'test10_{arguments.case}_{arguments.cells}' + (f'_{arguments.tag}' if arguments.tag else '')
            writeRecord(name, result)
            print({key: value for key, value in result.items() if not isinstance(value, (list, dict))})
