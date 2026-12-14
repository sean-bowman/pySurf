# -- Item 23: the Surf Ranch overturn in interFoam, against the DNS -- #

'''

The no-wind run of Feddersen et al. (2024), a two-phase DNS in Basilisk of the Surf Ranch soliton
(a0 = 0.6 h0 started at x = 15 h0 as the Green-Naghdi wave, Re_w = 4e4, Bo = 4000) shoaling over a
0.0693 face to a shelf 0.371 h0 deep and overturning, run in OpenFOAM's interFoam on three grids
(`examples/openFoam/tools/makeSurfRanch2D.py`, band cells h0/40, h0/80 and h0/160). This script reads
a finished case and judges it.

The surface is the alpha = 0.5 contour of the cell values in the band of square cells
(`waveBreaking.gridSurface`), from offshore to the shore. Impact is the DNS's definition: the first
frame, at the DNS's output interval of 0.01 sqrt(h0/g), in which the vertical gap between the jet's
underside and the water below it is 0.015 h0 or less; when the gap closes between two frames (a
pocket of air of at least four cells closes under the jet, where the frame before held air), the
frame before. The overturn is measured on that frame's surface by `BreakingWave.touchdownJet`
(`bemSolver.jetGeometry`), the code that reads pySurf's boundary element and particle models against
this DNS.

Criteria, set before the runs (2026-12-11), on the h0/160 grid against the DNS's impact x = 42.05 h0,
H_I / h0 = 0.64, A_O / H_I^2 = 0.352, A_J / H_I^2 = 0.22 and theta_O = 33 degrees: impact x within
0.5 h0, H_I within 5 percent, A_O / H_I^2 within 15, A_J / H_I^2 within 20, theta_O within 5 degrees,
pySurf's own at impact. Convergence: from h0/80 to h0/160 each measure moves by under half its band
(0.25 h0, 2.5 percent, 7.5, 10, 2.5 degrees); the observed order and Roache's GCI over the three
grids are reported, at p = 2 where the sequence oscillates or diverges.

Validation status: interFoam fails as set on h0/160. H_I (+2.4 percent) and theta_O (+4.9 degrees)
pass; A_O / H_I^2 (-21.8 percent), A_J / H_I^2 (-26.4) and impact x (-0.509 h0) fail. Convergence fails
on A_O (+16.3 percent of the DNS from h0/80 to h0/160) and theta_O (-2.57 degrees); the overturn's size
is not in the asymptotic range on these grids (observed order 0.1). The README carries the readings.

Readings without criteria: the impact time against the DNS's t~ = 19.96; the water volume through the
run; the soliton's crest over the flat from the fields written each sqrt(h0/g). Cross-checks, two
models agreeing and not a validation: the five measures against pySurf's boundary element model and
the particle model at 128 particles per depth, and the surface 0.1 sqrt(h0/g) before the boundary
element model's impact against its surface there, as the particle model's gate reads it.

    python surfRanchOverturn.py read <case> <cellsPerDepth>     # writes results/surfRanchFoam_<N>.json
    python surfRanchOverturn.py converge                        # writes results/surfRanchFoam_convergence.json

<case> is the case folder as Windows sees it, for a case in WSL
\\\\wsl.localhost\\Ubuntu-24.04\\home\\<user>\\foam\\surfRanch\\surfRanch2D-<N>.

Sean Bowman [12/11/2026]

'''

# Standard library imports
import argparse
import gzip
import json
import math
import pickle
import re
from pathlib import Path

# Third-party imports
import numpy as np
from scipy.spatial import cKDTree

# Local imports
from pysurf.BreakingWave import touchdownJet
from pysurf.bemSolver import _overhang
from pysurf.waveBreaking import ParticleSurface, airShare, gridSurface

here = Path(__file__).resolve().parent
resultsDir = here / 'results'
bemCache = here.parent / 'gpuSph' / 'results' / 'surfRanchBem.pkl'
particleRecord = here.parent / 'gpuSph' / 'results' / 'surfRanchOverturn_128_antuono.json'

depth, gravity = 1.0, 9.81
timeScale = math.sqrt(depth / gravity)          # [s]
band = {'x': (4.0, 48.0), 'z': (-0.3, 1.0)}     # [m] the band of square cells
frameStart = 18.8                               # [sqrt(h0/g)] the first alpha-only frame
impactGap = 0.015                               # [h0] the DNS's impact gap
pocketCells = 4.0                               # least pocket, in cells squared

dns = {'impactX': 42.05, 'impactHeightOverDepth': 0.64, 'overturnAreaOverImpactHeightSquared': 0.352,
       'jetAreaOverImpactHeightSquared': 0.22, 'overturnAngle': 33.0, 'impactTime': 19.96}
# Each measure's band: (limit, 'absolute' in its own units or 'percent' of the DNS)
bands = {'impactX': (0.5, 'absolute'), 'impactHeightOverDepth': (5.0, 'percent'),
         'overturnAreaOverImpactHeightSquared': (15.0, 'percent'), 'jetAreaOverImpactHeightSquared': (20.0, 'percent'),
         'overturnAngle': (5.0, 'absolute')}
judgedGrid = 160

#----------------------------------------------------------------------#
# -- Reading OpenFOAM fields -- #
#----------------------------------------------------------------------#

def readText(path: Path) -> str:

    '''A field file's text, from the file or its gzipped copy.'''

    if path.exists():
        return path.read_text()
    with gzip.open(str(path) + '.gz', 'rt') as handle:
        return handle.read()

def hasField(folder: Path, name: str) -> bool:

    '''Whether a time folder holds a field, plain or gzipped.'''

    return (folder / name).exists() or (folder / (name + '.gz')).exists()

def readInternalField(path: Path, cells: int | None = None) -> np.ndarray:

    '''

    A volume field's internal values from an ASCII field file, plain or gzipped: shape (N,) for a
    scalar field, (N, 3) for a vector field. A uniform value is spread over `cells` cells.

    '''

    text = readText(path)
    uniform = re.search(r'internalField\s+uniform\s+(\([^)]*\)|[-+\d.eE]+)\s*;', text)
    if uniform:
        if cells is None:
            raise ValueError(f'{path} is uniform; give the number of cells.')
        value = np.array(uniform.group(1).strip('()').split(), dtype = float)
        return np.tile(value, (cells, 1)).squeeze() if value.size > 1 else np.full(cells, float(value[0]))
    match = re.search(r'internalField\s+nonuniform\s+List<(scalar|vector)>\s*(\d+)\s*\(', text)
    if match is None:
        raise ValueError(f'{path} holds no internal field this reader knows.')
    kind, count = match.group(1), int(match.group(2))
    width = 3 if kind == 'vector' else 1
    closing = text.index('\n)', match.end())
    values = np.array(text[match.end():closing].replace('(', ' ').replace(')', ' ').split(), dtype = float)
    if values.size != width * count:
        raise ValueError(f'Read {values.size} numbers for {count} {kind} values in {path}.')
    return values.reshape(count, 3) if width == 3 else values

def timeFolders(case: Path) -> list[tuple[float, Path]]:

    '''The case's time folders, in order, as (time [s], folder).'''

    folders = []
    for folder in case.iterdir():
        try:
            folders.append((float(folder.name), folder))
        except ValueError:
            continue
    return sorted(folders, key = lambda item: item[0])

#----------------------------------------------------------------------#
# -- The surface -- #
#----------------------------------------------------------------------#

class BandGrid:

    '''

    The band of square cells as a grid of their centers: unique x and z of the centers inside the
    band, and each such cell's column and row, so a field's band values fill an (Nz, Nx) array.

    Parameters:
    -----------
    centers : np.ndarray
        Every cell's center, shape (N, 3) [m]

    '''

    def __init__(self, centers: np.ndarray) -> None:

        x, z = centers[:, 0], centers[:, 2]
        self.cells = (x > band['x'][0]) & (x < band['x'][1]) & (z > band['z'][0]) & (z < band['z'][1])
        (self.x, self.columns), (self.z, self.rows) = self._lines(x[self.cells]), self._lines(z[self.cells])
        if self.x.size * self.z.size != int(self.cells.sum()):
            raise ValueError(f'The band holds {int(self.cells.sum())} cells, not a {self.z.size} x {self.x.size} grid.')
        self.size = float(np.median(np.diff(self.z)))

    @staticmethod
    def _lines(values: np.ndarray, tolerance: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:

        '''

        The grid lines a coordinate falls on, and each value's line. Centers on one line differ in the
        last digits between blocks (blockMesh writes its points at eight digits), so values within
        `tolerance` [m] of the one before share a line, placed at their mean.

        '''

        order = np.argsort(values)
        ordered = values[order]
        line = np.concatenate([[0], np.cumsum(np.diff(ordered) > tolerance)])
        index = np.empty(values.size, dtype = int)
        index[order] = line
        return np.bincount(line, weights = ordered) / np.bincount(line), index

    def grid(self, values: np.ndarray) -> np.ndarray:

        '''A field's band values as an (Nz, Nx) array.'''

        result = np.empty((self.z.size, self.x.size))
        result[self.rows, self.columns] = values[self.cells]
        return result

    def surface(self, alpha: np.ndarray) -> ParticleSurface:

        '''The alpha = 0.5 contour sorted into the surface, pockets and drops.'''

        return gridSurface(self.x, self.z, self.grid(alpha))

def crossings(line: np.ndarray, x: float) -> np.ndarray:

    '''Heights where a polyline crosses the vertical line at x [m].'''

    a, b = line[:-1], line[1:]
    hit = (a[:, 0] - x) * (b[:, 0] - x) < 0.0
    share = (x - a[hit, 0]) / (b[hit, 0] - a[hit, 0])
    return a[hit, 1] + share * (b[hit, 1] - a[hit, 1])

def verticalJetGap(surface: np.ndarray, samples: int = 400) -> tuple[float, float] | None:

    '''

    The DNS's gap at impact: the least vertical distance between the overturning jet's underside and
    the water below it, and where it lies, as (gap [m], x [m]); None when the surface does not
    overhang.

    Along the surface from offshore, the jet runs out along its top to the tip and back along its
    underside to the back of the tube (`bemSolver._overhang`, as `jetGeometry` finds them); the water
    below is the surface from there on. The underside rises from the tip to the tube's roof, its
    highest point, then falls down the tube's back into the face; only the stretch from the tip to the
    roof is the jet, since toward the back the underside meets the face by construction. At each x
    over that stretch the gap runs from the underside down to the highest crossing of the water
    below that lies under it.

    '''

    overhang = _overhang(surface)
    if overhang is None:
        return None
    tip, back = overhang
    roof = tip + int(np.argmax(surface[tip:back + 1, 1]))
    underside, below = surface[tip:roof + 1], surface[back:]
    if len(underside) < 2:
        return None
    best = None
    for x in np.linspace(surface[roof, 0], surface[tip, 0], samples):
        top = crossings(underside, x) if surface[roof, 0] < x < surface[tip, 0] else (
            np.array([surface[tip, 1]]) if x >= surface[tip, 0] else np.array([surface[roof, 1]]))
        bottom = crossings(below, x)
        if top.size == 0 or bottom.size == 0:
            continue
        lowest = top.min()
        under = bottom[bottom < lowest]
        if under.size == 0:
            continue
        gap = lowest - under.max()
        if best is None or gap < best[0]:
            best = (float(gap), float(x))
    return best

def overturnMeasures(surface: np.ndarray, spacing: float) -> dict | None:

    '''

    The five measures of the DNS, and the overturn's aspect ratio and jet tip, on a surface at impact
    (`BreakingWave.touchdownJet`, as the boundary element and particle models are read); None when
    the surface does not overturn.

    '''

    jet = touchdownJet(surface, spacing, depth)
    if jet is None:
        return None
    impactHeight = float(np.max(surface[:, 1]))
    return {'impactX': float(jet.impactPoint[0]), 'impactHeightOverDepth': impactHeight / depth,
            'overturnAreaOverImpactHeightSquared': jet.cavityArea / impactHeight**2,
            'jetAreaOverImpactHeightSquared': jet.jetArea / impactHeight**2, 'overturnAngle': float(jet.overturnAngle),
            'overturnAspectRatio': float(jet.aspectRatio), 'jetTipX': float(jet.tip[0])}

def closedUnderJet(window: ParticleSurface, previous: np.ndarray, spacing: float) -> bool:

    '''Whether a pocket of air of at least `pocketCells` cells has closed where the surface before held air.'''

    return any(ParticleSurface.area(pocket) >= pocketCells * spacing**2 and airShare(pocket, previous, spacing) > 0.5
               for pocket in window.pockets)

def findImpact(frames: list, spacing: float) -> dict:

    '''

    The impact frame among (time [sqrt(h0/g)], surface) frames in time order: the first with the
    vertical gap at or under `impactGap`, or the frame before a pocket closes under the jet.

    Parameters:
    -----------
    frames : list
        (time, ParticleSurface) in time order
    spacing : float
        Cell size [m]

    Returns:
    --------
    dict : 'index' of the impact frame, 'reason', and the gap and its x at that frame

    '''

    for index, (time, window) in enumerate(frames):
        gap = verticalJetGap(window.surface)
        if gap is not None and gap[0] <= impactGap * depth:
            return {'index': index, 'reason': f'vertical gap {gap[0]:.4f} h0 at or under {impactGap}', 'gap': gap[0],
                    'gapX': gap[1]}
        if index > 0 and closedUnderJet(window, frames[index - 1][1].surface, spacing):
            before = verticalJetGap(frames[index - 1][1].surface)
            if before is not None:
                return {'index': index - 1, 'reason': f'a pocket closed by t~ {time:.3f}; the frame before',
                        'gap': before[0], 'gapX': before[1]}
    raise ValueError('No frame reaches impact.')

#----------------------------------------------------------------------#
# -- Readings -- #
#----------------------------------------------------------------------#

def resample(line: np.ndarray, step: float) -> np.ndarray:

    '''A polyline at points `step` apart along its arc.'''

    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(line, axis = 0).T))])
    samples = np.arange(0.0, arc[-1], step)
    return np.column_stack([np.interp(samples, arc, line[:, 0]), np.interp(samples, arc, line[:, 1])])

def surfaceGap(first: np.ndarray, second: np.ndarray, crestX: float, spacing: float) -> tuple[float, float]:

    '''

    Largest and rms distance from each surface to the other over the overturn (crest x +- 2 h0, above
    0.95 h0 over the bed at -h0), in cells, as the particle model's gate reads its surface.

    '''

    box = lambda line, margin: line[(line[:, 0] > crestX - 2.0 - margin) & (line[:, 0] < crestX + 2.0 + margin)
                                    & (line[:, 1] > -0.05 - margin)]
    a, b = resample(first, 0.1 * spacing), resample(second, 0.1 * spacing)
    toB = cKDTree(box(b, 0.5)).query(box(a, 0.0))[0]
    toA = cKDTree(box(a, 0.5)).query(box(b, 0.0))[0]
    both = np.concatenate([toB, toA]) / spacing
    return float(both.max()), float(np.sqrt(np.mean(both**2)))

def waterVolume(case: Path) -> dict:

    '''The water's volume through the run from the waterVolume function object, as its drift from the start.'''

    rows = []
    for path in sorted((case / 'postProcessing' / 'waterVolume').glob('*/volFieldValue.dat')):
        for line in path.read_text().splitlines():
            if line.strip() and not line.startswith('#'):
                rows.append([float(value) for value in line.split()[:2]])
    if not rows:
        return {}
    table = np.array(sorted(rows))
    drift = table[:, 1] / table[0, 1] - 1.0
    return {'startVolume': float(table[0, 1]), 'endVolume': float(table[-1, 1]), 'largestDrift': float(np.abs(drift).max()),
            'endDrift': float(drift[-1])}

def crestTrack(case: Path, grid: BandGrid, cells: int) -> list:

    '''The crest's position and height over still water at each full write up to t~ = 15.'''

    track = []
    for time, folder in timeFolders(case):
        scaled = time / timeScale
        if scaled > 15.0 + 1e-6 or not hasField(folder, 'U'):
            continue
        surface = grid.surface(readInternalField(folder / 'alpha.water', cells)).surface
        crest = int(np.argmax(surface[:, 1]))
        track.append({'time': scaled, 'crestX': float(surface[crest, 0]), 'crestHeight': float(surface[crest, 1])})
    return track

def crossChecks(measures: dict, surfaces: list, spacing: float) -> dict:

    '''The five measures against pySurf's boundary element and particle models, and the surface before the boundary element impact.'''

    checks = {}
    if bemCache.exists():
        with open(bemCache, 'rb') as handle:
            reference = pickle.load(handle)
        summary = reference['summary']
        checks['boundaryElement'] = {key: summary[key] for key in bands}
        checks['boundaryElement']['impactTime'] = summary['endTime'] / timeScale
        compareTime, bemSurface = min(reference['frames'], key = lambda frame: abs(frame[0] - (summary['endTime'] - 0.1 * timeScale)))
        # The boundary element model puts the deep bed at z = 0 and still water at h0
        bemSurface = bemSurface - np.array([0.0, depth])
        scaled = compareTime / timeScale
        nearest = min(surfaces, key = lambda frame: abs(frame[0] - scaled))
        if abs(nearest[0] - scaled) <= 0.006:
            crestX = float(bemSurface[np.argmax(bemSurface[:, 1]), 0])
            largest, rms = surfaceGap(nearest[1].surface, bemSurface, crestX, spacing)
            checks['surfaceBeforeBemImpact'] = {'time': scaled, 'frameTime': nearest[0], 'largestGapCells': largest,
                                                'rmsGapCells': rms}
    if particleRecord.exists():
        summary = json.loads(particleRecord.read_text())['summary']
        checks['particles128'] = {key: summary[key] for key in bands}
        checks['particles128']['impactTime'] = summary['touchdownTime'] / timeScale
    for model in ('boundaryElement', 'particles128'):
        if model in checks:
            checks[model + 'Difference'] = {key: measures[key] - checks[model][key] for key in bands}
    return checks

def overturnWindow(surface: np.ndarray) -> np.ndarray:

    '''The surface within 3 h0 of its crest, rounded to 1e-5 m, for the record.'''

    crestX = float(surface[np.argmax(surface[:, 1]), 0])
    return np.round(surface[np.abs(surface[:, 0] - crestX) <= 3.0], 5)

def judge(measures: dict) -> dict:

    '''Each measure's error against the DNS, its limit and whether it passes.'''

    judged = {}
    for key, (limit, kind) in bands.items():
        error = (measures[key] - dns[key]) if kind == 'absolute' else 100.0 * (measures[key] / dns[key] - 1.0)
        judged[key] = {'value': measures[key], 'dns': dns[key], 'error': error, 'limit': limit, 'unit': kind,
                       'passes': abs(error) <= limit}
    return judged

def solverClock(log: Path) -> tuple[float | None, int]:

    '''

    The solver's wall-clock time [s] over every run in its log, and the number of runs. A resumed run
    appends to the log (`runParallel -a`) and its ClockTime counts from its own start, so the last
    ClockTime of each run is summed.

    '''

    runs = log.read_text().split('Starting time loop')[1:]
    clocks = [re.findall(r'ClockTime = ([\d.]+) s', run) for run in runs]
    total = sum(float(found[-1]) for found in clocks if found)
    return (total if total > 0.0 else None), len(runs)

def readCase(case: Path, cellsPerDepth: int) -> dict:

    '''Read a finished case: its impact, the overturn there, the readings and the cross-checks.'''

    centers = readInternalField(case / '0' / 'C')
    cells = len(centers)
    grid = BandGrid(centers)
    spacing = grid.size
    print(f'h0/{cellsPerDepth}: {cells} cells, band {grid.z.size} x {grid.x.size}, cell {spacing:.6f} m', flush = True)

    surfaces = []
    for time, folder in timeFolders(case):
        scaled = time / timeScale
        if scaled < frameStart - 1e-6 or not hasField(folder, 'alpha.water'):
            continue
        surfaces.append((scaled, grid.surface(readInternalField(folder / 'alpha.water', cells))))
    print(f'  {len(surfaces)} frames from t~ {surfaces[0][0]:.3f} to {surfaces[-1][0]:.3f}', flush = True)

    impact = findImpact(surfaces, spacing)
    impactTime, window = surfaces[impact['index']]
    measures = overturnMeasures(window.surface, spacing)
    if measures is None:
        raise ValueError(f'The impact frame at t~ {impactTime:.3f} does not overturn.')
    measures['impactTime'] = impactTime
    judged = judge(measures)
    print(f'  impact at t~ {impactTime:.3f} ({impact["reason"]}; DNS 19.96), gap at x {impact["gapX"]:.3f} h0', flush = True)
    for key, item in judged.items():
        unit = '' if item['unit'] == 'absolute' else ' %'
        print(f'  {key}: {item["value"]:.4f} (DNS {item["dns"]}), {item["error"]:+.3f}{unit}, limit {item["limit"]}: '
              f'{"pass" if item["passes"] else "FAIL"}', flush = True)

    record = {'case': 'surfRanchFoam', 'cellsPerDepth': cellsPerDepth, 'cells': cells, 'cellSize': spacing,
              'frames': [surfaces[0][0], surfaces[-1][0], len(surfaces)], 'impact': dict(impact, time = impactTime),
              'measures': measures, 'overturn': judged, 'judged': cellsPerDepth == judgedGrid,
              'waterVolume': waterVolume(case), 'crestTrack': crestTrack(case, grid, cells),
              'crossChecks': crossChecks(measures, surfaces, spacing), 'impactSurface': overturnWindow(window.surface).tolist()}
    log = case / 'log.interFoam'
    if log.exists():
        record['solverClockSeconds'], record['solverRuns'] = solverClock(log)
    resultsDir.mkdir(parents = True, exist_ok = True)
    path = resultsDir / f'surfRanchFoam_{cellsPerDepth}.json'
    path.write_text(json.dumps(record, indent = 2))
    print(f'  written {path.name}', flush = True)
    return record

#----------------------------------------------------------------------#
# -- Grid convergence -- #
#----------------------------------------------------------------------#

def convergence(values: list[float]) -> dict:

    '''

    Roache's grid convergence index over three grids at ratio 2, coarse to fine: the observed order,
    the extrapolated value and the fine grid's uncertainty band in the measure's units. Where the
    sequence oscillates or diverges, no extrapolation, and the band at p = 2.

    '''

    coarse, medium, fine = values
    differences = (medium - coarse, fine - medium)
    monotone = differences[0] * differences[1] > 0.0 and abs(differences[1]) < abs(differences[0])
    order = math.log(abs(differences[0] / differences[1])) / math.log(2.0) if monotone else float('nan')
    used = order if monotone else 2.0
    return {'values': values, 'monotone': monotone, 'observedOrder': order,
            'extrapolated': fine + differences[1] / (2.0**used - 1.0) if monotone else float('nan'),
            'uncertainty': 1.25 * abs(differences[1]) / (2.0**used - 1.0)}

def converge() -> dict:

    '''Read the three grids' records and judge the change from h0/80 to h0/160 against half of each band.'''

    records = [json.loads((resultsDir / f'surfRanchFoam_{n}.json').read_text()) for n in (40, 80, 160)]
    summary = {}
    for key, (limit, kind) in bands.items():
        values = [record['measures'][key] for record in records]
        study = convergence(values)
        change = values[2] - values[1]
        if kind == 'percent':
            change = 100.0 * change / dns[key]
        study.update({'mediumToFine': change, 'halfBand': 0.5 * limit, 'unit': kind, 'passes': abs(change) < 0.5 * limit})
        summary[key] = study
        unit = '' if kind == 'absolute' else ' % of the DNS'
        print(f'{key}: {values[0]:.4f}, {values[1]:.4f}, {values[2]:.4f}; h0/80 to h0/160 {change:+.3f}{unit} '
              f'(half band {0.5 * limit}): {"pass" if study["passes"] else "FAIL"}; order {study["observedOrder"]:.2f}, '
              f'band +-{study["uncertainty"]:.4f}', flush = True)
    summary['impactTime'] = convergence([record['measures']['impactTime'] for record in records])
    path = resultsDir / 'surfRanchFoam_convergence.json'
    path.write_text(json.dumps(summary, indent = 2))
    return summary

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'The Surf Ranch overturn in interFoam against the DNS.')
    commands = parser.add_subparsers(dest = 'command', required = True)
    reading = commands.add_parser('read', help = 'read a finished case')
    reading.add_argument('case', type = Path)
    reading.add_argument('cellsPerDepth', type = int)
    commands.add_parser('converge', help = 'the three grids together')
    arguments = parser.parse_args()
    if arguments.command == 'read':
        readCase(arguments.case, arguments.cellsPerDepth)
    else:
        converge()
