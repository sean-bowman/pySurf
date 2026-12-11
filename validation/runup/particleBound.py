# -- Item 14: the particle model's free-slip runup on Synolakis's beach -- #

'''

The runup of three of Synolakis's (1987) solitary waves on his 1:19.85 beach from `BreakingWave`,
pySurf's δ-SPH model ('deltaSph' scheme, GPU backend), whose bed is free-slip: no stress acts on
the water along it. Reported beside the table and the SGN model's readings
(`breakingRunup.py`), not judged: no criterion applies, since the model leaves out the friction the
beach put on the swash, and its readings after breaking are a limit of the scheme (`BreakingWave`).

Settled before any run (2026-12-05):

    heights             H/d = 0.097, 0.298 and 0.607, three of his breaking rows (9.81, 15.62 and
                        14.54 cm of water; the last has two rows, R/d 0.805 and 0.780)
    resolution          32 and 64 particles per depth, the 32 runs first
    beach               runs on 2.5 d above still water, so the tongue cannot reach its top (raised
                        to 4 d below)
    depth               1 m: with no physical viscosity the model is Froude-similar
    waterline           the tracker's, the third most landward particle within two spacings of
                        the bed (`waveBreaking.waterlineX`); R is its highest point above still water.
                        Particle centers sit about half a spacing under the surface, so the
                        waterline of the still water at the start is recorded beside R (revised below)
    height read         the crest's height as it passes Synolakis's gauge, L = arccosh(sqrt(20)) / gamma
                        seaward of the toe, gamma = sqrt(3 H / 4 d); no start is corrected
    ending              after the estimated arrival at the shoreline, once the waterline has
                        fallen a fifth below its highest point, or at four times the arrival (revised
                        below)

Reported: R/d against the table's row and the SGN model's without friction and with the smooth bed
at the same row; the change from 32 to 64 particles per depth; the gauge height against H; where
the wave breaks.

Revised twice after runs, since neither reading of the tracker's waterline measured the water. On
the thin tongue a frictionless bed leaves, the waterline particle changes from one tracker update to
the next and the waterline jumps by up to a tenth of a depth. The first six runs (2026-12-09) took R
as the highest of those readings and ended on it, so three stopped while the waterline was still
climbing and one topped the 2.5 d beach. The second six (2026-12-09) took R as the peak of the
waterline's running median over sqrt(d/g), which removed the jumps but not their cause: above about
0.3 d the beach held 0.02 to 0.3 particles per spacing of its length, particles that had slid up the
bed one by one, and at the median's peak the continuous water of the two breaking waves ended 2 to
4 d seaward of the still shoreline. Any three such particles set the tracker's waterline.

The water's own edge has no single reading either. A trial at H/d 0.607 and 32 particles per depth
(2026-12-10), walking up the beach to the first bin with fewer particles than a set fill per spacing
of its width, read R/d 0.44, 0.49, 0.61 and 0.71 with bins 4, 8, 16 and 32 spacings wide at one
particle per spacing, and 0.32 to 0.81 over fills of 0.5 to 2: the swash film is one or two
particles thick and holed at every scale. The runs therefore keep the fluid of the swash zone at
every frame and read the edge afterward over a grid of bins and fills:

    runup               the highest point of the landward end of continuous water: walking up the
                        beach from the toe in bins `edgeBin` spacings wide, the seaward side of the
                        first bin holding fewer than `edgeFill` particles per spacing of its width
                        (`continuousEdgeX`), read at every frame (0.25 s). R is reported over bins of
                        `gridBins` spacings and fills of `gridFills` per spacing, `edgeBin` by
                        `edgeFill` as the central reading. The edge of the still water at the start
                        is recorded beside R
    reach               the tracker's waterline, the peak of its running median over sqrt(d/g)
                        (`medianWindow`): how far the particles that slid up the bed one by one got,
                        recorded beside R with its highest raw reading
    ending              after the estimated arrival, once that median has fallen a fifth below its
                        peak, or at four times the arrival; the particles reach their highest after
                        the water has run back, so the swash record holds the whole of the water's
                        uprush
    beach               4 d above still water
    swash record        the fluid landward of `swashSeaward` d seaward of the still shoreline at every
                        frame

Read (2026-12-10). The particle model's free-slip runup is a bracket, not a single reading. The edge
of continuous water, at bins of 16 spacings and one particle per spacing, reads R/d 0.209, 0.511
and 0.612 at 32 particles per depth and 0.259, 0.524 and 0.725 at 64, against the table's 0.274,
0.551 and 0.7925: under it at every run. At the same physical definition 64 reads above 32 in 16
of 18 pairs (median +24 %), so the edge is not converged. The reach of the isolated particles is
1.7 to 4.1 times the table. Not validated, and these runs cannot validate it: the bed is
frictionless, the reading depends on the edge's definition, and it does not converge. At H/d 0.097
the 32 ppd reach, 0.553, sits within 0.2 % of the SGN model without friction (0.552): a cross-check
between two of pySurf's models. Readings in validation/runup/README.md.

    python particleBound.py run [--ppd 32 64] [--heights 0.097 0.298 0.607] [--backend gpu]
                                [--out results] [--maxTime <sqrt(d/g)>]
    python particleBound.py read

`run` writes results/particleBound_<ppd>_<H/d>.json for each run, with the edge's and the
waterline's histories; the fluid at breaking and at the highest runup to
temp/item14/particleBound/<name>.npz and the swash record to <name>_swash.npz there (gitignored).
`read` writes results/particleBound.json. Each run advances one frame interval at a time, so
`BreakingWave` records a frame at the end of each, and prints 'PROGRESS k/N' lines, N the whole
batch's work in units of a 32 particles per depth frame interval, for tools/runStatus.py.

Sean Bowman [12/05/2026]

'''

import argparse
import bisect
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
root = here.parents[1]
sys.path.insert(0, str(root / 'src'))

from pysurf import constants  # noqa: E402
from pysurf.BreakingWave import BreakingWave  # noqa: E402

slope = 1.0 / 19.85
depth = 1.0                                  # [m]
timeScale = math.sqrt(depth / constants.gravity)    # [s]
runupAllowance = 4.0                         # the beach's top above still water, in depths
medianWindow = 1.0                           # the waterline's running median, in sqrt(d/g)
edgeBin = 16                                 # the continuous edge's bins, in particle spacings: central reading
edgeFill = 1.0                               # particles per spacing a bin needs to count as water: central
gridBins = (4, 8, 16, 32)                    # the edge read again from the swash record with these bins
gridFills = (0.5, 1.0, 2.0)                  # and these fills
swashSeaward = 6.0                           # the swash record's seaward end, in depths from the shoreline
frameInterval = 0.25                         # [s], also the stretch between checks of the ending
endFactor = 4.0                              # the run's bound, in estimated arrival times
defaultHeights = (0.097, 0.298, 0.607)
defaultResolutions = (32, 64)
results = here / 'results'
snapshots = root / 'temp' / 'item14' / 'particleBound'

def gaugeDistance(heightRatio: float) -> float:

    '''Synolakis's L over d, where he measured H seaward of the toe.'''

    return math.acosh(math.sqrt(20.0)) / math.sqrt(0.75 * heightRatio)

def recordName(ppd: int, height: float) -> str:
    return f'particleBound_{ppd}_{height:.3f}'

def gaugeHeight(wave: BreakingWave, gaugeX: float) -> float:

    '''The crest's height above still water as it passed `gaugeX`, over d; NaN if it never reached it.'''

    crestX, crestHeight = np.array(wave.tracker.crestX), np.array(wave.tracker.crestHeight)
    # Only the approach over the flat: past the toe the crest climbs the beach
    before = crestX < wave.toeX
    crestX, crestHeight = crestX[before], crestHeight[before]
    if crestX.size < 2 or crestX.max() < gaugeX or crestX.min() > gaugeX:
        return float('nan')
    order = np.argsort(crestX)
    return float(np.interp(gaugeX, crestX[order], crestHeight[order])) / depth

def waterlineElevation(wave: BreakingWave, tip: float) -> float:
    return float(wave.bathymetry.elevation(tip) - wave.bathymetry.stillWaterLevel) if np.isfinite(tip) else float('nan')

def continuousEdgeX(x: np.ndarray, toeX: float, startX: float, endX: float, spacing: float,
                    fill: float = edgeFill, binSpacings: int = edgeBin) -> float:

    '''

    The landward end of continuous water [m]: walking up the beach in bins `binSpacings` spacings
    wide, anchored at the toe, the seaward side of the first bin that holds fewer than `fill`
    particles per spacing of its width. Each bin counts its whole column, so a plunging jet over
    water does not end the walk. `startX` must lie in water that stays continuous; the walk starts at
    the first bin edge landward of it.

    '''

    width = binSpacings * spacing
    first = toeX + math.ceil((startX - toeX) / width - 1e-9) * width
    edges = first + width * np.arange(int(math.ceil((endX - first) / width)) + 1)
    counts, _ = np.histogram(x, edges)
    thin = np.nonzero(counts < fill * binSpacings)[0]
    return float(edges[thin[0]] if thin.size else edges[-1])

class RunningMedian:

    '''

    The median of the waterline's elevation over the tracker updates of the last `window` seconds,
    one value per update, kept up to date as the tracker grows.

    '''

    def __init__(self, wave: BreakingWave, window: float) -> None:
        self.wave, self.window = wave, window
        self.times, self.elevations, self.medians = [], [], []

    def update(self) -> None:
        tracker = self.wave.tracker
        for index in range(len(self.times), len(tracker.times)):
            self.times.append(tracker.times[index])
            self.elevations.append(waterlineElevation(self.wave, tracker.waterline[index]))
            start = bisect.bisect_right(self.times, self.times[-1] - self.window)
            recent = np.array(self.elevations[start:])
            recent = recent[np.isfinite(recent)]
            self.medians.append(float(np.median(recent)) if recent.size else float('nan'))

    def peak(self) -> tuple[float, float]:

        '''The highest median and its time [m, s]; NaN before any.'''

        values = np.array(self.medians)
        if not np.isfinite(values).any():
            return float('nan'), float('nan')
        index = int(np.nanargmax(values))
        return float(values[index]), float(self.times[index])

def nearestFrame(wave: BreakingWave, moment: float):
    return min(wave.frames, key = lambda frame: abs(frame.time - moment)) if wave.frames else None

def runOnce(height: float, ppd: int, backend: str, maxTime: float | None, progress: dict) -> dict:

    '''One wave up the beach, to the ending set in the module docstring.'''

    wave = BreakingWave(depth = depth, waveHeight = height * depth, beachSlope = slope, particlesPerDepth = ppd,
                        scheme = 'deltaSph', backend = backend, frameInterval = frameInterval,
                        runupAllowance = runupAllowance)
    wave.build()
    solver = wave.solver
    arrival = wave.estimatedArrivalTime()
    stopTime = endFactor * arrival if maxTime is None else maxTime * timeScale
    # One frame interval a stretch: BreakingWave.run starts its frame clock at each call, so a
    # shorter stretch would never reach a frame
    stretch = frameInterval
    weight = (ppd / 32.0)**3
    began = time.perf_counter()
    print(f'H/d {height:.3f}  {ppd} ppd  {wave.particles.nFluid} fluid particles  arrival {arrival / timeScale:.1f} '
          f'sqrt(d/g)  bound {stopTime / timeScale:.1f}', flush = True)

    spacing = depth / ppd
    bathymetry = wave.bathymetry
    level = bathymetry.stillWaterLevel
    swashStartX = bathymetry.shorelineX() - swashSeaward * depth
    edgeTimes, edgeX, swash = [], [], []

    def readFrame(frame) -> None:
        # The edge, and the fluid of the swash zone for reading it again afterward
        x = frame.positions[:, 0]
        edgeTimes.append(frame.time)
        edgeX.append(continuousEdgeX(x, wave.toeX, wave.toeX, bathymetry.endX, spacing))
        keep = x > swashStartX
        swash.append((frame.positions[keep].astype(np.float32), frame.speeds[keep].astype(np.float32)))

    def edgeElevation(position: float) -> float:
        return float(bathymetry.elevation(position) - level)

    readFrame(wave.frames[-1])
    ending, lastPrint = 'receded', began
    median = RunningMedian(wave, medianWindow * timeScale)
    while True:
        wave.run(endTime = min(solver.time + stretch, stopTime), progress = False)
        progress['done'] += weight
        median.update()
        frame = wave.frames[-1]
        if frame.time > edgeTimes[-1] + 1e-9:
            readFrame(frame)
        runup = max(edgeElevation(position) for position in edgeX)
        reach, _ = median.peak()
        reachNow = median.medians[-1] if median.medians else float('nan')
        if time.perf_counter() - lastPrint > 30.0:
            lastPrint = time.perf_counter()
            print(f'PROGRESS {int(progress["done"])}/{int(progress["total"])}  t\' {solver.time / timeScale:.2f}  '
                  f'R/d {runup / depth:.3f}  edge {edgeElevation(edgeX[-1]) / depth:.3f}  '
                  f'waterline median {reachNow / depth:.3f}', flush = True)
        # The particles' reach ends the run: it peaks after the water has run back
        if solver.time > arrival and np.isfinite(reach) and reach > 0.01 * depth and reachNow < 0.8 * reach:
            break
        if solver.time >= stopTime - 1e-12:
            ending = 'end bound'
            break
    # A run that ends early hands its unspent stretches to the batch's count
    progress['done'] = progress['before'] + weight * math.ceil(stopTime / stretch)
    progress['before'] = progress['done']

    tracker = wave.tracker
    median.update()
    times = np.array(median.times)
    elevations = np.array(median.elevations)
    medians = np.array(median.medians)
    trackerRunup, _ = median.peak()
    edgeElevations = np.array([edgeElevation(position) for position in edgeX])
    peak = int(np.argmax(edgeElevations))
    runup, runupTime = float(edgeElevations[peak]), float(edgeTimes[peak])
    summary = wave.summary()
    point = wave.breakingPoint
    keep = slice(None, None, 10)
    record = {
        'heightOverDepth': height, 'particlesPerDepth': ppd, 'backend': backend,
        'fluidParticles': wave.particles.nFluid,
        'gaugeHeightOverDepth': gaugeHeight(wave, wave.toeX - gaugeDistance(height) * depth),
        'runupOverDepth': runup / depth,
        'edgeBin': edgeBin, 'edgeFill': edgeFill, 'beachTopOverDepth': runupAllowance,
        'stillEdgeOverDepth': round(float(edgeElevations[0]) / depth, 5),
        'trackerRunupOverDepth': trackerRunup / depth if np.isfinite(trackerRunup) else None,
        'rawRunupOverDepth': tracker.maxRunup / depth if np.isfinite(tracker.maxRunup) else None,
        'medianWindow': medianWindow,
        'runupTime': runupTime / timeScale, 'arrivalTime': arrival / timeScale, 'endTime': solver.time / timeScale,
        # Any particle at the top counts: the beach was not long enough for the reach
        'ending': ending, 'reachedBeachTop': bool(np.isfinite(tracker.maxRunup)
                                                   and tracker.maxRunup >= 0.98 * runupAllowance * depth),
        'broke': point is not None,
        'breakingHeightOverDepth': summary.get('breakingHeightOverDepth'),
        'breakingDepthOverDepth': summary.get('breakingDepthOverDepth'),
        'breakingTime': point.time / timeScale if point is not None else None,
        'edgeHistory': {'time': (np.array(edgeTimes) / timeScale).round(4).tolist(),
                        'edgeOverDepth': (edgeElevations / depth).round(5).tolist()},
        'waterlineHistory': {'time': (times[keep] / timeScale).round(4).tolist(),
                             'elevationOverDepth': [round(float(value), 5) if np.isfinite(value) else None
                                                    for value in elevations[keep] / depth],
                             'medianOverDepth': [round(float(value), 5) if np.isfinite(value) else None
                                                 for value in medians[keep] / depth]},
        'wallClockSeconds': time.perf_counter() - began,
        'units': 'lengths over d, times over sqrt(d/g)',
    }
    snapshots.mkdir(parents = True, exist_ok = True)
    shots = {}
    for label, moment in (('breaking', point.time if point is not None else float('nan')), ('runup', runupTime)):
        frame = nearestFrame(wave, moment) if np.isfinite(moment) else None
        if frame is not None:
            shots[f'{label}Positions'] = frame.positions.astype(np.float32)
            shots[f'{label}Speeds'] = frame.speeds.astype(np.float32)
            shots[f'{label}Time'] = np.float64(frame.time / timeScale)
    bed = np.linspace(bathymetry.startX, bathymetry.endX, 600)
    common = {'bedX': bed, 'bedZ': bathymetry.elevation(bed), 'toeX': wave.toeX, 'stillWaterLevel': level,
              'spacing': spacing, 'endX': bathymetry.endX}
    np.savez_compressed(snapshots / f'{recordName(ppd, height)}.npz', runupEdgeX = edgeX[peak], **common, **shots)
    # The swash record: every frame's swash fluid end to end, with each frame's count
    np.savez_compressed(snapshots / f'{recordName(ppd, height)}_swash.npz', **common, swashStartX = swashStartX,
                        times = np.array(edgeTimes), counts = np.array([len(item[0]) for item in swash]),
                        positions = np.concatenate([item[0] for item in swash]),
                        speeds = np.concatenate([item[1] for item in swash]))
    trackerText = f'{record["trackerRunupOverDepth"]:.3f}' if record['trackerRunupOverDepth'] is not None else 'none'
    print(f'H/d {height:.3f}  {ppd} ppd  R/d {record["runupOverDepth"]:.3f} at t\' {record["runupTime"]:.2f}  '
          f'tracker median {trackerText}  gauge H/d {record["gaugeHeightOverDepth"]:.4f}  {ending}  '
          f'{"broke" if record["broke"] else "did not break"}  {record["wallClockSeconds"]:.0f} s', flush = True)
    return record

def run(heights: list[float], resolutions: list[int], backend: str, out: Path, maxTime: float | None) -> None:

    '''Every height at every resolution, the coarser first.'''

    # The batch's work, for the PROGRESS lines: each run's bound in stretches, weighted by its cost
    total = 0.0
    for ppd in resolutions:
        for height in heights:
            probe = BreakingWave(depth = depth, waveHeight = height * depth, beachSlope = slope, particlesPerDepth = ppd,
                                 scheme = 'deltaSph', backend = backend, runupAllowance = runupAllowance)
            stopTime = endFactor * probe.estimatedArrivalTime() if maxTime is None else maxTime * timeScale
            total += (ppd / 32.0)**3 * math.ceil(stopTime / frameInterval)
    progress = {'done': 0.0, 'before': 0.0, 'total': total}
    out.mkdir(parents = True, exist_ok = True)
    for ppd in resolutions:
        for height in heights:
            record = runOnce(height, ppd, backend, maxTime, progress)
            path = out / f'{recordName(ppd, height)}.json'
            path.write_text(json.dumps(record, indent = 1), encoding = 'utf-8', newline = '\n')
            print(f'PROGRESS {int(progress["done"])}/{int(total)}  wrote {path.name}', flush = True)

def runupGrid(name: str) -> dict | None:

    '''

    R/d read again from a run's swash record with every bin of `gridBins` and fill of `gridFills`,
    keyed '<bin>x<fill>'; None without the record.

    '''

    path = snapshots / f'{name}_swash.npz'
    if not path.exists():
        return None
    with np.load(path) as swash:
        offsets = np.concatenate([[0], np.cumsum(swash['counts'])])
        toeX, startX, endX, spacing = (float(swash[key]) for key in ('toeX', 'swashStartX', 'endX', 'spacing'))
        level, bedX, bedZ = float(swash['stillWaterLevel']), swash['bedX'], swash['bedZ']
        frames = [swash['positions'][offsets[index]:offsets[index + 1], 0] for index in range(swash['counts'].size)]
    readings = {}
    for binSpacings in gridBins:
        for fill in gridFills:
            highest = max(continuousEdgeX(x, toeX, startX, endX, spacing, fill, binSpacings) for x in frames)
            readings[f'{binSpacings}x{fill:g}'] = (float(np.interp(highest, bedX, bedZ)) - level) / depth
    return readings

def read() -> dict:

    '''The particle runs beside the table and the SGN model's runs of the same rows.'''

    table = json.loads((here / 'reference' / 'synolakis1987Table1.json').read_text(encoding = 'utf-8'))['runs']
    sgn = {law: json.loads((results / name).read_text(encoding = 'utf-8'))['runs']
           for law, name in (('none', 'runup_none_50.json'), ('smooth', 'runup_smooth_50.json'))}
    rows = []
    for height in defaultHeights:
        measured = [row[2] for row in table if abs(row[1] - height) < 5e-4]
        entry = {'heightOverDepth': height, 'table': float(np.mean(measured)), 'tableRows': measured}
        for law, runs in sgn.items():
            matches = [run['runupOverDepth'] for run in runs if abs(run['heightOverDepth'] - height) < 5e-4]
            entry[f'sgn_{law}'] = float(np.mean(matches))
        for ppd in defaultResolutions:
            path = results / f'{recordName(ppd, height)}.json'
            if path.exists():
                record = json.loads(path.read_text(encoding = 'utf-8'))
                entry[f'sph_{ppd}'] = record['runupOverDepth']
                entry[f'sph_{ppd}_gauge'] = record['gaugeHeightOverDepth']
                entry[f'sph_{ppd}_ending'] = record['ending']
                entry[f'sph_{ppd}_stillEdge'] = record['stillEdgeOverDepth']
                entry[f'sph_{ppd}_reachedTop'] = record['reachedBeachTop']
                entry[f'sph_{ppd}_tracker'] = record['trackerRunupOverDepth']
                entry[f'sph_{ppd}_raw'] = record['rawRunupOverDepth']
                entry[f'sph_{ppd}_grid'] = runupGrid(recordName(ppd, height))
        rows.append(entry)
        parts = [f'H/d {height:.3f}  table {entry["table"]:.3f}  SGN smooth {entry["sgn_smooth"]:.3f}  '
                 f'SGN none {entry["sgn_none"]:.3f}']
        for ppd in defaultResolutions:
            if entry.get(f'sph_{ppd}') is not None:
                value = entry[f'sph_{ppd}']
                top = ', topped the beach' if entry[f'sph_{ppd}_reachedTop'] else ''
                grid = entry[f'sph_{ppd}_grid']
                gridText = (f' grid {min(grid.values()):.3f} to {max(grid.values()):.3f}' if grid else '')
                parts.append(f'SPH {ppd} {value:.3f} ({100.0 * (value / entry["table"] - 1.0):+.1f} % on the table,'
                             f'{gridText}, reach {entry[f"sph_{ppd}_tracker"]:.3f}, {entry[f"sph_{ppd}_ending"]}{top})')
        print('  '.join(parts))
    record = {'run': 'validation/runup/particleBound.py read', 'judged': False, 'rows': rows,
              'edgeBin': edgeBin, 'edgeFill': edgeFill, 'gridBins': list(gridBins), 'gridFills': list(gridFills),
              'medianWindow': medianWindow, 'beachTopOverDepth': runupAllowance,
              'units': 'R/d: the highest point of the landward end of continuous water, bins of edgeBin spacings at '
                       'edgeFill particles per spacing (sph_<ppd>) and over the grid (sph_<ppd>_grid, keyed '
                       '<bins>x<fill>); the particles\' reach, the peak of the tracker waterline\'s running median '
                       '(sph_<ppd>_tracker); SPH free-slip, deltaSph scheme'}
    (results / 'particleBound.json').write_text(json.dumps(record, indent = 1), encoding = 'utf-8', newline = '\n')
    print(f'wrote {results / "particleBound.json"}')
    return record

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = "The particle model's free-slip runup on Synolakis's beach.")
    parser.add_argument('mode', choices = ('run', 'read'))
    parser.add_argument('--ppd', type = int, nargs = '+', default = list(defaultResolutions))
    parser.add_argument('--heights', type = float, nargs = '+', default = list(defaultHeights))
    parser.add_argument('--backend', default = 'gpu', choices = ('gpu', 'numpy'))
    parser.add_argument('--out', type = Path, default = results)
    parser.add_argument('--maxTime', type = float, default = None, help = 'stop each run at this time, in sqrt(d/g)')
    arguments = parser.parse_args()
    if arguments.mode == 'run':
        run(arguments.heights, arguments.ppd, arguments.backend, arguments.out, arguments.maxTime)
    else:
        read()
