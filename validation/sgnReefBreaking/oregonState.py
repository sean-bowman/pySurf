# -- Validation: SGN Breaking Closures on the Oregon State Fringing Reef -- #

'''

A solitary wave over Quiroga and Cheung's (2013) smooth-bed reef (BF0) in Oregon State
University's Large Wave Flume, run with the SGN model at the flume's scale: offshore depth
h0 = 2.66 m, a 1:12 face rising 2.36 m to a flat under hf = 0.30 m, a rigid wall closing the flat
28.9 m past the reef edge, Manning's n = 0.013 (Chow's value for trowel-finished concrete). The
exact SGN solitary wave starts with its crest a half length from the seaward wall and the toe
7 h0 past it; ahead of the toe the water is at rest.

Gauges WG9 to WG14 stand at their distances from the edge. Each gauge's eta_max is the incident
bore's, by the rule of validation/gpuSph/reefFlat.py: the largest surface from the front's arrival
(eta above 0.1 H0) for 3 sqrt(h0/g), or until the bore reflected from the wall could return, less
0.2 sqrt(h0/g), whichever is sooner. The reference is the thesis's figure 25
(validation/gpuSph/reference/quiroga2012Fig25Bf0.json). The first start of breaking gives the
closure's breaking depth and height.

    python oregonState.py run [--ratios 0.3 0.4 0.45] [--cells 100] [--variants switch tke ...] [--workers 6]
    python oregonState.py read

The variants are reefTrain.py's. A run whose solve fails keeps a record of the time it reached.
Writes results/oregonState_<variant>_<cells>_r<100 H0/h0>.json.

Sean Bowman [12/11/2026]

'''

import argparse
import json
import math
import os
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1] / 'src'))

import numpy as np

from pysurf import waveTheory
from pysurf.bathymetry import Bathymetry
from pysurf.sgnSolver import SgnConfig, SgnSolver

from reefTrain import variants

results = here / 'results'
labDepth = 2.66         # [m] offshore depth h0
flatDepth = 0.30        # [m] hf
faceSlope = 1.0 / 12.0  # [-]
labEdge = 54.8          # [m] reef edge from the wavemaker
labWall = 83.7          # [m]
labGauges = {'WG9': 54.41, 'WG10': 58.05, 'WG11': 61.70, 'WG12': 65.38, 'WG13': 72.72, 'WG14': 80.03}
manning = 0.013         # [s/m^(1/3)]
referencePath = here.parents[1] / 'validation' / 'gpuSph' / 'reference' / 'quiroga2012Fig25Bf0.json'
judged = {0.3: ('WG12', 'WG14'), 0.4: ('WG12', 'WG13', 'WG14'), 0.45: ('WG12', 'WG13', 'WG14')}

def runCase(job: tuple) -> dict:

    '''Run one variant at one wave height and write its record.'''

    variant, ratio, cells = job
    started = time.perf_counter()
    h0, g = labDepth, 9.81
    H = ratio * h0
    halfLength = waveTheory.serreSolitaryWaveHalfLength(H, h0, 0.01)
    crestX = halfLength
    toeX = crestX + 7.0 * h0
    edgeX = toeX + (h0 - flatDepth) / faceSlope
    wallX = edgeX + (labWall - labEdge)
    gauges = {name: edgeX + (x - labEdge) for name, x in labGauges.items()}
    bed = Bathymetry.reefBreak(depth = h0, toeX = toeX, faceSlope = faceSlope, reefDepth = flatDepth,
                               reefLength = wallX - edgeX)
    settings = dict(cellSize = h0 / cells, dryDepth = 1e-5 * h0, dispersiveDepth = 0.05 * h0,
                    bedFriction = 'manning', manningCoefficient = manning)
    settings.update({key: value for key, value in variants[variant].items() if key not in ('heightScale', 'cellsPerDepth')})
    solver = SgnSolver(bed, SgnConfig(**settings))
    x = solver.x
    eta = waveTheory.serreSolitaryWaveProfile(x, H, h0, crestX)
    velocity = waveTheory.serreSolitaryWaveVelocity(x, H, h0, crestX)
    depth = np.maximum(h0 + eta - solver.bed, 0.0)
    solver.setState(depth, np.where(x < toeX, velocity, 0.0))

    names = list(gauges)
    indices = [int(np.argmin(np.abs(x - gauges[name]))) for name in names]
    scale = math.sqrt(h0 / g)
    endTime = 60.0
    times, records, starts, stops = [], [], [], []
    nextRecord = 0.0
    arrived14 = None
    failure = None
    try:
        while solver.time < endTime:
            solver.step()
            for frontX, stillDepth, height in solver.startedFronts:
                starts.append({'t': solver.time / scale, 'xFromEdge': frontX - edgeX,
                               'stillDepthOverH0': stillDepth / h0, 'heightOverH0': height / h0})
            for frontX, stillDepth, froude in solver.stoppedFronts:
                stops.append({'t': solver.time / scale, 'xFromEdge': frontX - edgeX, 'froude': froude})
            if solver.time >= nextRecord:
                surface = solver.surface - h0
                times.append(solver.time / scale)
                records.append([float(surface[i]) for i in indices])
                nextRecord += 0.005 * scale
                if arrived14 is None and records[-1][-1] > 0.1 * H:
                    arrived14 = solver.time
                if arrived14 is not None and solver.time > arrived14 + 4.0 * scale:
                    break
    except Exception:
        # Record how far the run got; the closure, not the harness, is what failed
        failure = {'tOverScale': solver.time / scale, 'error': traceback.format_exc(limit = 2).strip().splitlines()[-1]}

    reference = json.loads(referencePath.read_text(encoding = 'utf-8'))['points'].get(f'{ratio:g}', {})
    record = {'variant': variant, 'settings': variants[variant], 'heightOverDepth': ratio, 'cellsPerDepth': cells,
              'manning': manning, 'geometry': {'toeX': toeX, 'edgeX': edgeX, 'wallX': wallX},
              'firstBreaking': starts[0] if starts else None, 'starts': starts[:20], 'stops': stops[:20],
              'reference': reference, 'failure': failure}
    if failure is None:
        times, columns = np.array(times), np.array(records) / h0
        arrivals = {}
        for k, name in enumerate(names):
            above = np.flatnonzero(columns[:, k] > 0.1 * ratio)
            arrivals[name] = float(times[above[0]]) if above.size else math.nan
        speed = ((gauges['WG14'] - gauges['WG12']) / h0 / (arrivals['WG14'] - arrivals['WG12'])
                 if np.isfinite(arrivals['WG14']) and np.isfinite(arrivals['WG12']) else math.nan)
        readings = {}
        for k, name in enumerate(names):
            start = arrivals[name]
            if not np.isfinite(start):
                readings[name] = None
                continue
            back = 2.0 * (wallX - gauges[name]) / h0 / speed if np.isfinite(speed) and speed > 0 else math.inf
            stop = start + min(3.0, back - 0.2)
            window = (times >= start) & (times <= stop)
            readings[name] = {'arrival': start, 'windowEnd': stop, 'etaMaxOverH0': float(columns[window, k].max()) / ratio}
        record.update({'frontSpeed': speed, 'results': readings,
                       'series': {'t': times[::4].round(4).tolist(),
                                  **{name: columns[::4, k].round(5).tolist() for k, name in enumerate(names)}},
                       'errors': {name: readings[name]['etaMaxOverH0'] / value - 1.0 for name, value in reference.items()
                                  if readings.get(name)}})
    record['wallClockSeconds'] = time.perf_counter() - started
    results.mkdir(exist_ok = True)
    (results / f'oregonState_{variant}_{cells}_r{round(ratio * 100)}.json').write_text(json.dumps(record, indent = 1),
                                                                                       encoding = 'utf-8')

    return record

def load(variant: str, ratio: float, cells: int = 100) -> dict | None:

    '''A run's record, or None if it has not been run.'''

    path = results / f'oregonState_{variant}_{cells}_r{round(ratio * 100)}.json'

    return json.loads(path.read_text(encoding = 'utf-8')) if path.exists() else None

def read() -> None:

    '''Print criterion 2 for every variant run, and the resolution readings.'''

    print('Criterion 2: eta_max / H0 over the reef flat, 100 cells per h0; judged gauges within 10 %, '
          'the rest reported')
    reference = json.loads(referencePath.read_text(encoding = 'utf-8'))['points']
    for variant in variants:
        lines = []
        for key, points in reference.items():
            ratio = float(key)
            record = load(variant, ratio)
            if record is None:
                continue
            label = 'judged' if ratio in judged else 'reported'
            if record['failure']:
                lines.append(f"    H0/h0 {ratio:g} ({label}): failed at t' {record['failure']['tOverScale']:.1f}: "
                             f"{record['failure']['error']}")
                continue
            parts = [f"{name} {record['results'][name]['etaMaxOverH0']:.3f} ({value:.3f}, "
                     f"{100 * record['errors'][name]:+.1f} %)" for name, value in points.items()
                     if name in judged.get(ratio, points)]
            lines.append(f'    H0/h0 {ratio:g} ({label}): ' + '  '.join(parts))
        if lines:
            print(f'  {variant}')
            print('\n'.join(lines))

    print('Resolution, H0/h0 0.4: 200 against 100 cells per h0')
    for variant in variants:
        coarse, fine = load(variant, 0.4), load(variant, 0.4, 200)
        if coarse and fine and not coarse['failure'] and not fine['failure']:
            parts = [f"{name} {fine['results'][name]['etaMaxOverH0']:.3f} against {coarse['results'][name]['etaMaxOverH0']:.3f}"
                     for name in judged[0.4]]
            print(f'  {variant}: ' + '  '.join(parts))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = __doc__.split('\n\n')[0])
    parser.add_argument('command', choices = ('run', 'read'))
    parser.add_argument('--ratios', type = float, nargs = '+', default = [0.3, 0.4, 0.45])
    parser.add_argument('--cells', type = int, default = 100)
    parser.add_argument('--variants', nargs = '+', default = ['switch', 'tke', 'tkeShallowWater'])
    parser.add_argument('--workers', type = int, default = 6)
    args = parser.parse_args()
    if args.command == 'read':
        read()
        sys.exit()
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    jobs = [(variant, ratio, args.cells) for variant in args.variants for ratio in args.ratios]
    with Pool(args.workers) as pool:
        for record in pool.imap_unordered(runCase, jobs):
            if record['failure']:
                print(f"{record['variant']:>16} H0/h0 {record['heightOverDepth']:.2f}  failed at "
                      f"t' {record['failure']['tOverScale']:.1f}: {record['failure']['error']}", flush = True)
                continue
            gaugeText = '  '.join(f"{name} {reading['etaMaxOverH0']:.3f}" for name, reading in record['results'].items()
                                  if reading)
            print(f"{record['variant']:>16} H0/h0 {record['heightOverDepth']:.2f}  {gaugeText}  "
                  f"{record['wallClockSeconds']:.0f} s", flush = True)
