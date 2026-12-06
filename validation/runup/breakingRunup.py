# -- Item 14: breaking runup on Synolakis's beach -- #

'''

The runup of solitary waves on Synolakis's (1987) 1:19.85 beach, `SurfaceBreakingWave` with the
bed's friction against his table 1.

His beach was anodized aluminium panels with a hydrodynamically smooth surface, so the friction is
the smooth-bed law of `pysurf.sgnSolver` (`bedFriction = 'smooth'`): laminar or turbulent by the
Reynolds number, set by water's viscosity alone, with no coefficient to choose. Friction breaks
Froude similarity, so each run stands in its own depth, in meters. His H is the largest surface
measured L = arccosh(sqrt(20)) / gamma seaward of the toe, gamma = sqrt(3 H / 4 d); each run reads
the same gauge, and where it differs from the table's H by more than 1 percent the start height is
corrected once and the run repeated. R is the highest point the waterline reaches above still
water, the waterline the tip of water deeper than 1e-3 d.

Criteria, set before any run (2026-12-05), on the smooth law over the 43 breaking runs (H/d > 0.055,
where he reports breaking during runup), 50 cells per depth:

    mean of R_model / R_table - 1       within 10 percent
    every run                            within 20 percent
    resolution                           at H/d = 0.3, R/d at 50 cells per depth within 3 percent
                                         of 100; if not, the reading is made at 100

Reported, not judged: the same runs without friction and with Manning's n = 0.010 (Chow's normal
value for glass); the waterline at 1 mm of water (his runup gauge's probe tips stood 0.1 cm above
the bed); a fit R/d = a (H/d)^b against his 1.109 (H/d)^0.582 and 0.918 (H/d)^0.606 (the
shoreline's average position); the non-breaking rows; whether and where the model breaks.

    python breakingRunup.py check                       the non-breaking runup at d = 0.30 m (14a)
    python breakingRunup.py grid                        H/d = 0.298, d = 15.62 cm at 50 and 100 cells per depth
    python breakingRunup.py runs <law> [--manning n] [--workers 4] [--cells 50]
    python breakingRunup.py read

`runs` writes results/runup_<law>_<cells>.json with every row of the table; `read` judges the
criteria and writes results/breakingRunup.json.

Sean Bowman [12/05/2026]

'''

import argparse
import json
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

# One thread a run: the runs go in parallel
for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ.setdefault(variable, '1')

import numpy as np

here = Path(__file__).resolve().parent
root = here.parents[1]
sys.path.insert(0, str(root / 'src'))

from pysurf.SurfaceBreakingWave import SurfaceBreakingWave  # noqa: E402

slope = 1.0 / 19.85
breakingFrom = 0.055
meanBound, eachBound, gridBound = 0.10, 0.20, 0.03
glassManning = 0.010                     # [s/m^(1/3)], Chow (1959), glass, normal value
runupAllowance = 1.2                     # the beach's top above still water, in depths
gaugeDepth = 0.001                       # [m], his runup gauge's probe tips above the bed
results = here / 'results'

def reference() -> dict:
    return json.loads((here / 'reference' / 'synolakis1987Table1.json').read_text(encoding = 'utf-8'))

def gaugeDistance(heightRatio: float) -> float:

    '''Synolakis's L over d, where he measured H seaward of the toe.'''

    return math.acosh(math.sqrt(20.0)) / math.sqrt(0.75 * heightRatio)

def waterlineElevation(wave: SurfaceBreakingWave, wet: np.ndarray) -> float:

    '''Height above still water of the shoreward edge of the last wet cell [m].'''

    solver = wave.solver
    tip = float(solver.x[int(np.flatnonzero(wet)[-1])] + 0.5 * solver.cellSize)
    return float(wave.bathymetry.elevation(tip) - wave.bathymetry.stillWaterLevel)

def runOnce(depth: float, startHeight: float, targetHeight: float, law: str, cells: int, manning: float) -> dict:

    '''

    One wave up the beach until the waterline has fallen a fifth below its highest point, or four
    times the estimated arrival time.

    '''

    wave = SurfaceBreakingWave(depth = depth, waveHeight = startHeight * depth, beachSlope = slope, cellsPerDepth = cells,
                               runupAllowance = runupAllowance, bedFriction = law,
                               manningCoefficient = manning if law == 'manning' else 0.0)
    wave.build()
    solver, tracker = wave.solver, wave.tracker
    swl = wave.bathymetry.stillWaterLevel
    gaugeX = wave.toeX - gaugeDistance(targetHeight) * depth
    waterlineDepth = wave.waterlineDepthRatio * depth
    arrival = wave.estimatedArrivalTime()
    gaugeHeight, runup, runupTime, runupGauge = -math.inf, -math.inf, 0.0, -math.inf
    began = time.perf_counter()
    ending = 'receded'
    while True:
        solver.step()
        wet = solver.depth > waterlineDepth
        tracker.update(solver.time, solver.x, solver.surface, wet, solver.breaking)
        gaugeHeight = max(gaugeHeight, float(np.interp(gaugeX, solver.x, solver.surface)) - swl)
        now = waterlineElevation(wave, wet)
        if now > runup:
            runup, runupTime = now, solver.time
        runupGauge = max(runupGauge, waterlineElevation(wave, solver.depth > gaugeDepth))
        if solver.time > arrival and runup > 0.01 * depth and now < 0.8 * runup:
            break
        if solver.time > 4.0 * arrival:
            ending = 'end bound'
            break
        if not np.all(np.isfinite(solver.discharge)):
            ending = 'not finite'
            break

    point = tracker.breakingPoint
    return {'startHeightOverDepth': startHeight, 'gaugeHeightOverDepth': gaugeHeight / depth,
            'runupOverDepth': runup / depth, 'runupOverDepthAt1mm': runupGauge / depth,
            'runupTime': runupTime, 'arrivalTime': arrival, 'ending': ending, 'steps': solver.steps,
            'broke': point is not None,
            'breakingDepthOverDepth': point.depth / depth if point is not None else None,
            'breakingHeightOverDepth': point.crestHeight / depth if point is not None else None,
            'wallClockSeconds': time.perf_counter() - began}

def runCase(arguments: tuple) -> dict:

    '''One row of the table: run, and once more from a corrected start if the gauge misses the table's H by over 1 percent.'''

    depthCm, heightRatio, runupRatio, law, cells, manning = arguments
    depth = depthCm / 100.0
    record = runOnce(depth, heightRatio, heightRatio, law, cells, manning)
    corrected = False
    if abs(record['gaugeHeightOverDepth'] / heightRatio - 1.0) > 0.01:
        start = heightRatio * heightRatio / record['gaugeHeightOverDepth']
        record = runOnce(depth, start, heightRatio, law, cells, manning)
        corrected = True
    record.update({'depthCm': depthCm, 'heightOverDepth': heightRatio, 'tableRunupOverDepth': runupRatio,
                   'breaking': heightRatio > breakingFrom, 'startCorrected': corrected,
                   'ratio': record['runupOverDepth'] / runupRatio})
    print(f'  d {depthCm:5.2f} cm  H/d {heightRatio:.3f}  R/d {record["runupOverDepth"]:.3f} against {runupRatio:.3f} '
          f'({100.0 * (record["ratio"] - 1.0):+5.1f} %)  gauge H/d {record["gaugeHeightOverDepth"]:.4f}  '
          f'{"broke" if record["broke"] else "no break"}  {record["ending"]}  {record["wallClockSeconds"]:.0f} s', flush = True)
    return record

def writeRecord(name: str, record: dict) -> Path:
    results.mkdir(exist_ok = True)
    path = results / f'{name}.json'
    path.write_text(json.dumps(record, indent = 1), encoding = 'utf-8', newline = '\n')
    print(f'wrote {path}', flush = True)
    return path

def runs(law: str, cells: int, manning: float, workers: int) -> None:
    table = reference()['runs']
    jobs = [(depthCm, heightRatio, runupRatio, law, cells, manning) for depthCm, heightRatio, runupRatio in table]
    # The slowest (smallest waves, longest tanks) first, so the pool ends together
    jobs.sort(key = lambda job: job[1])
    began = time.perf_counter()
    with Pool(workers) as pool:
        records = pool.map(runCase, jobs, chunksize = 1)
    name = f'runup_{law}_{cells}' + (f'_n{manning:.3f}' if law == 'manning' else '')
    writeRecord(name, {'run': f'validation/runup/breakingRunup.py runs {law} --cells {cells}', 'law': law,
                       'manningCoefficient': manning if law == 'manning' else None, 'cellsPerDepth': cells,
                       'wallClockSeconds': time.perf_counter() - began, 'runs': records})

def check() -> dict:

    '''

    14a's third check: the non-breaking runup at H/d = 0.019 on 1:19.85, in 0.30 m of water, with the
    smooth bed within 10 percent of his two runs at that height (0.078 at 30.97 cm, 0.076 at 31.06
    cm). His inviscid law is reported beside them: his runs stand 12 and 15 percent under it.

    '''

    law = 2.831 * math.sqrt(19.85) * 0.019**1.25
    measured = (0.078, 0.076)
    record = {}
    for friction in ('none', 'smooth'):
        wave = SurfaceBreakingWave(depth = 0.30, waveHeight = 0.019 * 0.30, beachSlope = slope, cellsPerDepth = 50,
                                   runupAllowance = 0.3, bedFriction = friction)
        wave.run(endTime = 1.5 * wave.estimatedArrivalTime(), progress = False)
        summary = wave.summary()
        record[friction] = {'runupOverDepth': summary['maxRunupOverDepth'], 'broke': summary['broke'],
                            'error': summary['maxRunupOverDepth'] / law - 1.0}
        print(f'  {friction:6s}: R/d {summary["maxRunupOverDepth"]:.4f} against {law:.4f} '
              f'({100.0 * record[friction]["error"]:+.1f} %), {"broke" if summary["broke"] else "no break"}', flush = True)
    againstRuns = [record['smooth']['runupOverDepth'] / value - 1.0 for value in measured]
    record.update({'heightOverDepth': 0.019, 'depth': 0.30, 'law': law, 'measuredRuns': list(measured),
                   'smoothAgainstRuns': againstRuns, 'bound': 0.10,
                   'passes': all(abs(error) <= 0.10 for error in againstRuns),
                   'criterion': 'smooth bed within 10 percent of each measured run at H/d = 0.019 (revised 2026-12-05 '
                                'from the inviscid law, which the runs stand 12 and 15 percent under)'})
    print(f'  smooth against his runs: {", ".join(f"{100.0 * error:+.1f} %" for error in againstRuns)} '
          f'({"passes" if record["passes"] else "FAILS"})', flush = True)
    writeRecord('nonBreakingCheck', record)
    return record

def grid() -> dict:
    record = {}
    for cells in (50, 100):
        record[str(cells)] = runCase((15.62, 0.298, 0.551, 'smooth', cells, 0.0))
    change = record['100']['runupOverDepth'] / record['50']['runupOverDepth'] - 1.0
    record.update({'change50To100': change, 'bound': gridBound, 'passes': abs(change) <= gridBound})
    print(f'R/d at 50 against 100 cells per depth: {100.0 * -change:+.2f} %', flush = True)
    writeRecord('runupGrid', record)
    return record

def powerFit(heights: np.ndarray, runups: np.ndarray) -> tuple:
    exponent, logCoefficient = np.polyfit(np.log(heights), np.log(runups), 1)
    return float(math.exp(logCoefficient)), float(exponent)

def read(cells: int = 50) -> dict:
    load = lambda name: json.loads((results / f'{name}.json').read_text(encoding = 'utf-8'))
    smooth = load(f'runup_smooth_{cells}')
    breaking = [run for run in smooth['runs'] if run['breaking']]
    errors = np.array([run['ratio'] - 1.0 for run in breaking])
    meanError, worst = float(np.mean(errors)), float(np.max(np.abs(errors)))
    gridRecord = load('runupGrid')
    criteria = {'mean': {'model': meanError, 'bound': meanBound, 'passes': abs(meanError) <= meanBound},
                'each': {'model': worst, 'bound': eachBound, 'passes': worst <= eachBound,
                         'outside': [[run['depthCm'], run['heightOverDepth'], run['ratio'] - 1.0] for run in breaking
                                     if abs(run['ratio'] - 1.0) > eachBound]},
                'resolution': {'model': gridRecord['change50To100'], 'bound': gridBound, 'passes': gridRecord['passes']}}

    def summarize(record: dict) -> dict:
        chosen = [run for run in record['runs'] if run['breaking']]
        ratios = np.array([run['ratio'] for run in chosen])
        gaugeRatios = np.array([run['runupOverDepthAt1mm'] / run['tableRunupOverDepth'] for run in chosen])
        heights = np.array([run['heightOverDepth'] for run in chosen])
        runups = np.array([run['runupOverDepth'] for run in chosen])
        nonBreaking = [run for run in record['runs'] if not run['breaking']]
        # A tongue that reaches the top of the beach gives a lower bound, not a runup
        topped = int(sum(run['runupOverDepth'] >= runupAllowance - 1e-3 for run in chosen))
        return {'meanError': float(np.mean(ratios) - 1.0), 'worstError': float(np.max(np.abs(ratios - 1.0))),
                'reachedBeachTop': topped,
                'meanErrorAt1mm': float(np.mean(gaugeRatios) - 1.0), 'fit': powerFit(heights, runups),
                'broke': int(sum(run['broke'] for run in chosen)), 'runs': len(chosen),
                'nonBreakingMeanError': float(np.mean([run['ratio'] - 1.0 for run in nonBreaking])),
                'endBound': int(sum(run['ending'] != 'receded' for run in record['runs']))}

    reported = {'smooth': summarize(smooth)}
    for name in (f'runup_none_{cells}', f'runup_manning_{cells}_n{glassManning:.3f}'):
        if (results / f'{name}.json').exists():
            reported[name.split('_')[1]] = summarize(load(name))
    table = [run for run in reference()['runs'] if run[1] > breakingFrom]
    reported['tableFit'] = powerFit(np.array([run[1] for run in table]), np.array([run[2] for run in table]))
    reported['synolakisLaws'] = {'furthestPoint': [1.109, 0.582], 'averagePosition': [0.918, 0.606]}
    record = {'run': 'validation/runup/breakingRunup.py read', 'cellsPerDepth': cells, 'criteria': criteria,
              'passes': all(entry['passes'] for entry in criteria.values()), 'reported': reported}
    print(f'breaking runup, smooth bed, {len(breaking)} runs: mean {100.0 * meanError:+.1f} % '
          f'({"passes" if criteria["mean"]["passes"] else "FAILS"}), worst {100.0 * worst:.1f} % '
          f'({"passes" if criteria["each"]["passes"] else "FAILS"}), resolution {100.0 * gridRecord["change50To100"]:+.2f} % '
          f'({"passes" if gridRecord["passes"] else "FAILS"})', flush = True)
    for name, entry in reported.items():
        print(f'  {name}: {entry}', flush = True)
    writeRecord('breakingRunup', record)
    return record

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'Breaking runup on Synolakis\'s beach.')
    parser.add_argument('mode', choices = ('check', 'grid', 'runs', 'read'))
    parser.add_argument('law', nargs = '?', default = 'smooth', choices = ('none', 'smooth', 'manning'))
    parser.add_argument('--manning', type = float, default = glassManning)
    parser.add_argument('--workers', type = int, default = 4)
    parser.add_argument('--cells', type = int, default = 50)
    arguments = parser.parse_args()
    if arguments.mode == 'check':
        check()
    elif arguments.mode == 'grid':
        grid()
    elif arguments.mode == 'runs':
        runs(arguments.law, arguments.cells, arguments.manning, arguments.workers)
    else:
        read(arguments.cells)
