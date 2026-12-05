# -- Item 16b: wave quality read from runs already made -- #

'''

`pysurf.waveQuality` read from three runs, set before reading (2026-12-05). Each reading carries
its run's own validation status; this script adds none.

    oblique     The Surf Ranch profile with straight contours at 30 degrees to the crest, 16
                particles per depth, a tank 16 h0 across (validation/gpuSph/obliqueReef.py, the
                record temp/phase3/obliqueReef_wide16.json). The peel from the sections' break
                points, the crest taken as straight along y, against the closed form for an endless
                oblique reef: the break point stays at one place in a pattern that travels along the
                contours, so V_b = c0 / sin 30 = 2 c0 and alpha = 30 degrees. The section at y = -3
                is left out, as obliqueReef.py leaves it out: its face turned short of vertical. The
                run's break is known to cross the span 9 to 11 percent slow, a limit of a walled
                tank, so V_b should read about that much low.
    shoal       The Surf Ranch profile with its toe along x = 30 + y tan 25, 32 particles per depth
                with the crest's water split, a span of 4 h0 between free-slip walls, the whole
                fluid saved every 0.025 t' from t' = 19.5 (temp/surfRanchFull/surfRanchFull.py, the
                frames on D:\\pySurfRuns\\surfRanch32). The seven inner sections, y = 0.5 to 3.5 h0
                (the wall sections' early triggers are not breaks). At each break the crest line is
                read from the frame nearest its time, across y in strips two particle rows wide
                within 1.5 h0 of the break point along x: its height, and its direction from where
                its front face crosses half that height (near breaking the crest is flat on top, and
                its highest particle wanders along x by 0.1 h0 from strip to strip). The crest's own
                speed normal to itself, from that face two frames either side of each break, checks
                the V_b sin(alpha) the break point implies. H_b is the section's crest less the
                trough within 1.5 h0 ahead, from the same frame. Every height includes half
                a spacing, the top of the cell a particle stands for. The overturn at each section's
                jet impact comes from the run's own section trackers. W/L and A_O / H_I^2 are set
                beside Feddersen et al.'s (2023) field values at zero wind, 0.38 and 0.31; the 3D
                overturn's shape lies outside the model's claim, so they are reported.
    overturn2d  The validated 2D boundary element overturn of the Surf Ranch soliton, a0/h0 = 0.6 on
                the 0.0693 face (validation/gpuSph/results/surfRanchBem.pkl): the vortex ratio at
                jet impact beside Mead and Black's regression at that orthogonal gradient, 1.759.
                The regression comes from natural breaks under irregular waves (R^2 = 0.71), so the
                comparison is context, not a check.

    python peelReadings.py oblique [--record <path>]
    python peelReadings.py shoal [--frames <folder>]
    python peelReadings.py overturn2d

Writes results/peel_oblique16.json, results/peel_shoal32.json and results/overturn_surfRanch2d.json.

Sean Bowman [12/05/2026]

'''

import argparse
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
root = here.parents[1]
sys.path.insert(0, str(root / 'src'))

from pysurf import waveQuality  # noqa: E402
from pysurf.bemSolver import jetGeometry  # noqa: E402
from pysurf.waveTheory import exactSolitaryWaveSpeed  # noqa: E402

resultsDir = here / 'results'
height, faceSlope = 0.6, 0.0693
fieldAspectRatio, fieldArea = 0.38, 0.31                    # Feddersen et al. (2023), zero wind

def writeRecord(name: str, record: dict) -> Path:

    '''Write a reading to results/<name>.json.'''

    resultsDir.mkdir(parents = True, exist_ok = True)
    path = resultsDir / f'{name}.json'
    path.write_text(json.dumps(record, indent = 1, default = float), encoding = 'utf-8', newline = '\n')
    print(f'wrote {path}', flush = True)
    return path

#----------------------------------------------------------------------#
# -- The oblique reef -- #
#----------------------------------------------------------------------#

def readOblique(recordPath: Path, skip: tuple = (-3.0,)) -> dict:

    '''The peel of the oblique reef run against the endless reef's closed form.'''

    record = json.loads(recordPath.read_text(encoding = 'utf-8'))
    sections = record['summary']['sections']
    stations = sorted(float(key) for key in sections if float(key) not in skip)
    times = np.array([sections[f'{y}']['breakingTime'] if sections[f'{y}']['broke'] else np.nan for y in stations])
    x = np.array([sections[f'{y}']['breakingCrestX'] if sections[f'{y}']['broke'] else np.nan for y in stations])
    angle = float(record['angle'])

    c0 = exactSolitaryWaveSpeed(height, 1.0)
    closedSpeed = c0 / math.sin(math.radians(angle))
    local = waveQuality.peel(stations, times, x, window = 3)
    whole = waveQuality.peel(stations, times, x, window = len(stations))

    reading = {'run': str(recordPath.relative_to(root)).replace('\\', '/'), 'angle': angle, 'skipped': list(skip),
               'stations': stations, 'breakingTimes': times.tolist(), 'breakingCrestX': x.tolist(),
               'offshoreCrestSpeed': c0, 'closedFormDownlineVelocity': closedSpeed,
               'closedFormPeelRate': c0 / math.tan(math.radians(angle)),
               'wholeTrack': {'angle': whole.points[0].angle, 'angleError': whole.points[0].angleError,
                              'downlineVelocity': whole.points[0].downlineVelocity,
                              'downlineError': whole.points[0].downlineError,
                              'downlineOverClosedForm': whole.points[0].downlineVelocity / closedSpeed - 1.0,
                              'peelRate': whole.points[0].peelRate},
               'local': local.summary()}
    print(f'oblique: whole track alpha {whole.points[0].angle:.2f} +- {whole.points[0].angleError:.2f} deg '
          f'(closed form {angle:.0f}), V_b {whole.points[0].downlineVelocity:.3f} m/s '
          f'({100.0 * reading["wholeTrack"]["downlineOverClosedForm"]:+.1f} % of {closedSpeed:.3f}); '
          f'ride {local.rideLength:.2f} m over {local.rideDuration:.3f} s', flush = True)
    writeRecord('peel_oblique16', reading)
    return reading

#----------------------------------------------------------------------#
# -- The shoal reef's whole-fluid frames -- #
#----------------------------------------------------------------------#

class Frames:

    '''The saved frames of the full-field run, opened by time.'''

    def __init__(self, folder: Path, spacing: float) -> None:
        self.paths = sorted(folder.glob('frame_*.npz'))
        self.times = np.array([float(np.load(path)['time']) for path in self.paths])
        self.spacing = spacing
        self._cache: dict = {}

    def index(self, time: float) -> int:

        '''The index of the frame nearest `time`.'''

        return int(np.argmin(np.abs(self.times - time)))

    def load(self, index: int) -> tuple[float, np.ndarray]:

        '''The time and fluid positions of frame `index`, the last three kept.'''

        if index not in self._cache:
            if len(self._cache) >= 3:
                self._cache.pop(next(iter(self._cache)))
            self._cache[index] = np.load(self.paths[index])['positions']
        return float(self.times[index]), self._cache[index]

    def nearest(self, time: float) -> tuple[float, np.ndarray]:

        '''The time and fluid positions of the frame nearest `time`.'''

        return self.load(self.index(time))

def columnSurface(members: np.ndarray, x0: float, spacing: float, reach: float) -> tuple[np.ndarray, np.ndarray]:

    '''The top of the water in columns one spacing wide within `reach` of x0, above still water, half a spacing added.'''

    edges = np.arange(x0 - reach, x0 + reach + spacing, spacing)
    centers = 0.5 * (edges[:-1] + edges[1:])
    top = np.full(len(centers), np.nan)
    column = np.digitize(members[:, 0], edges) - 1
    inside = (column >= 0) & (column < len(centers))
    np.fmax.at(top, column[inside], members[inside, 2])
    return centers, top - 1.0 + 0.5 * spacing

def frontFace(centers: np.ndarray, surface: np.ndarray, share: float = 0.5) -> tuple[float, float]:

    '''The crest's height and where its front face crosses `share` of that height, interpolated between columns.'''

    if not np.isfinite(surface).any():
        return float('nan'), float('nan')
    crest = int(np.nanargmax(surface))
    level = share * surface[crest]
    below = np.flatnonzero(~(surface[crest:] >= level))
    if len(below) == 0:
        return float(surface[crest]), float('nan')
    first = crest + int(below[0])
    if not np.isfinite(surface[first]):
        return float(surface[crest]), float(centers[first])
    weight = (surface[first - 1] - level) / (surface[first - 1] - surface[first])
    return float(surface[crest]), float(centers[first - 1] + weight * (centers[first] - centers[first - 1]))

def crestLine(positions: np.ndarray, x0: float, spacing: float, span: float = 4.0, reach: float = 1.5) -> tuple:

    '''

    Across y in strips two rows wide, within `reach` of x0 along x: where the front face crosses half
    the crest's height, and the crest's height above still water. Near breaking the crest is flat on
    top and its highest particle wanders along x from strip to strip, so the crest's direction is read
    from its front face: (y, x of the face, height).

    '''

    width = 2.0 * spacing
    near = positions[np.abs(positions[:, 0] - x0) < reach]
    centers = np.arange(0.5 * width, span, width)
    faceX, crestHeight = np.full(len(centers), np.nan), np.full(len(centers), np.nan)
    strip = np.floor(near[:, 1] / width).astype(int)
    for index in range(len(centers)):
        members = near[strip == index]
        if len(members):
            columns, surface = columnSurface(members, x0, spacing, reach)
            crestHeight[index], faceX[index] = frontFace(columns, surface)
    return centers, faceX, crestHeight

def faceSpeed(frames: 'Frames', y0: float, x0: float, time: float, spacing: float, crestSlopeHere: float,
              offset: int = 2) -> float:

    '''The crest's speed normal to itself at y0, from its front face `offset` frames either side of `time`.'''

    index = frames.index(time)
    readings = []
    for step in (-offset, offset):
        frameTime, positions = frames.load(index + step)
        members = positions[(np.abs(positions[:, 1] - y0) < spacing) & (np.abs(positions[:, 0] - x0) < 1.5)]
        readings.append((frameTime, frontFace(*columnSurface(members, x0, spacing, 1.5))[1]))
    (t1, x1), (t2, x2) = readings
    return (x2 - x1) / (t2 - t1) * math.cos(math.atan(crestSlopeHere))

def breakingHeight(positions: np.ndarray, y0: float, x0: float, spacing: float, reach: float = 1.5) -> tuple:

    '''The section's crest near x0 and the trough within `reach` ahead, from the top of each column one spacing wide.'''

    strip = positions[(np.abs(positions[:, 1] - y0) < spacing) & (positions[:, 0] > x0 - 0.5)
                      & (positions[:, 0] < x0 + 0.5 + reach)]
    edges = np.arange(x0 - 0.5, x0 + 0.5 + reach + spacing, spacing)
    column = np.digitize(strip[:, 0], edges) - 1
    top = np.full(len(edges) - 1, np.nan)
    np.fmax.at(top, column, strip[:, 2])
    centers = 0.5 * (edges[:-1] + edges[1:])
    surface = top - 1.0 + 0.5 * spacing
    nearCrest = np.abs(centers - x0) <= 0.3
    crestIndex = int(np.flatnonzero(nearCrest)[np.nanargmax(surface[nearCrest])])
    ahead = (centers > centers[crestIndex]) & (centers <= centers[crestIndex] + reach)
    return float(surface[crestIndex]), float(np.nanmin(surface[ahead])), float(centers[crestIndex])

def readShoal(folder: Path) -> dict:

    '''Every measure of the full-field run's peel, read from its frames and section trackers.'''

    summary = json.loads((folder / 'summary.json').read_text(encoding = 'utf-8'))
    spacing = 1.0 / summary['particlesPerDepth']
    frames = Frames(folder, spacing)
    inner = [0.5 * k for k in range(1, 8)]
    sections = summary['sections']
    times = np.array([sections[f'{y}']['breakingTime'] for y in inner])
    x = np.array([sections[f'{y}']['breakingCrestX'] for y in inner])

    heights, details = [], []
    for y0, t0, x0 in zip(inner, times, x):
        frameTime, positions = frames.nearest(t0)
        crest, trough, crestAt = breakingHeight(positions, y0, x0, spacing)
        heights.append(crest - trough)
        details.append({'y': y0, 'frameTime': frameTime, 'crest': crest, 'troughAhead': trough, 'crestX': crestAt})

    def crestAt(time: float) -> tuple:
        frameTime, positions = frames.nearest(time)
        x0 = float(np.interp(time, times, x))
        return crestLine(positions, x0, spacing)

    result = waveQuality.peel(inner, times, x, breakingHeights = heights, crestLine = crestAt, window = 3,
                              crestReach = 1.0)
    straight = waveQuality.peel(inner, times, x, breakingHeights = heights, window = 3)

    # The crest's own speed normal to itself, against the V_b sin(alpha) the break point implies
    for detail, point in zip(details, result.points):
        line = crestAt(point.time)
        slope = waveQuality.crestSlope(line[0], line[1], point.y, result.direction, 1.0)
        detail['crestSlope'] = slope
        detail['measuredCrestSpeed'] = faceSpeed(frames, point.y, point.x, point.time, spacing, slope)
        detail['impliedCrestSpeed'] = point.crestSpeed

    overturns = []
    for y0 in inner:
        section = sections[f'{y0}']
        aspect = section.get('overturnAspectRatio', float('nan'))
        overturns.append({'y': y0, 'vortexRatio': 1.0 / aspect if aspect else float('nan'), 'aspectRatio': aspect,
                          'overturnAreaOverImpactHeightSquared': section.get('overturnAreaOverImpactHeightSquared'),
                          'overturnAngle': section.get('overturnAngle'),
                          'impactHeightOverDepth': section.get('impactHeightOverDepth')})
    meanOf = lambda key: float(np.nanmean([float(entry[key]) for entry in overturns]))

    reading = {'run': 'temp/surfRanchFull/surfRanchFull.py, frames on D:/pySurfRuns/surfRanch32',
               'particlesPerDepth': summary['particlesPerDepth'], 'contourAngle': 25.0, 'stations': inner,
               'breakingTimes': times.tolist(), 'breakingCrestX': x.tolist(), 'sections': details,
               'peel': result.summary(), 'peelOnStraightCrest': straight.summary(),
               'overturns': overturns,
               'overturnMeans': {'vortexRatio': meanOf('vortexRatio'), 'aspectRatio': meanOf('aspectRatio'),
                                 'overturnAreaOverImpactHeightSquared': meanOf('overturnAreaOverImpactHeightSquared'),
                                 'overturnAngle': meanOf('overturnAngle')},
               'field': {'aspectRatio': fieldAspectRatio, 'overturnAreaOverImpactHeightSquared': fieldArea,
                         'source': 'Feddersen et al. (2023), zero wind'},
               'meadBlackVortexRatio': waveQuality.meadBlackVortexRatio(faceSlope)}
    peel = reading['peel']
    print(f'shoal: alpha {peel["angle"]:.1f} deg (on a straight crest {reading["peelOnStraightCrest"]["angle"]:.1f}), '
          f'V_b {peel["downlineVelocity"]:.2f} m/s, V_p {peel["peelRate"]:.2f}, c_n {peel["crestSpeed"]:.2f}, '
          f'measured c_n {np.mean([d["measuredCrestSpeed"] for d in details]):.2f}, H_b {peel["breakingHeight"]:.3f} m, shoulder {peel["shoulderWidth"]:.2f} m, ride {peel["rideLength"]:.2f} m '
          f'over {peel["rideDuration"]:.3f} s; L/W {reading["overturnMeans"]["vortexRatio"]:.2f}, '
          f'W/L {reading["overturnMeans"]["aspectRatio"]:.3f} (field {fieldAspectRatio}), '
          f'theta {reading["overturnMeans"]["overturnAngle"]:.1f}', flush = True)
    writeRecord('peel_shoal32', reading)
    return reading

#----------------------------------------------------------------------#
# -- The 2D overturn -- #
#----------------------------------------------------------------------#

def readOverturn2d() -> dict:

    '''The vortex ratio of the validated 2D overturn beside Mead and Black's regression.'''

    with open(root / 'validation' / 'gpuSph' / 'results' / 'surfRanchBem.pkl', 'rb') as handle:
        reference = pickle.load(handle)
    summary = reference['summary']
    jet = jetGeometry(reference['frames'][-1][1])
    measures = waveQuality.barrel(jet, impactHeight = summary['impactHeightOverDepth'])
    predicted = waveQuality.meadBlackVortexRatio(faceSlope)
    reading = {'run': 'validation/gpuSph/results/surfRanchBem.pkl', 'faceSlope': faceSlope, **measures,
               'summaryAspectRatio': summary['overturnAspectRatio'], 'summaryOverturnAngle': summary['overturnAngle'],
               'meadBlackVortexRatio': predicted, 'vortexRatioOverMeadBlack': measures['vortexRatio'] / predicted - 1.0,
               'field': {'aspectRatio': fieldAspectRatio, 'overturnAreaOverImpactHeightSquared': fieldArea,
                         'source': 'Feddersen et al. (2023), zero wind'}}
    print(f'overturn2d: L/W {measures["vortexRatio"]:.3f} against Mead and Black {predicted:.3f} '
          f'({100.0 * reading["vortexRatioOverMeadBlack"]:+.0f} %), W/L {measures["aspectRatio"]:.3f} '
          f'(field {fieldAspectRatio}), A_O/H_I^2 {measures["overturnAreaOverImpactHeightSquared"]:.3f} '
          f'(field {fieldArea}), theta {measures["overturnAngle"]:.1f}', flush = True)
    writeRecord('overturn_surfRanch2d', reading)
    return reading

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'Wave quality read from runs already made.')
    parser.add_argument('reading', choices = ('oblique', 'shoal', 'overturn2d'))
    parser.add_argument('--record', default = str(root / 'temp' / 'phase3' / 'obliqueReef_wide16.json'))
    parser.add_argument('--frames', default = 'D:/pySurfRuns/surfRanch32')
    arguments = parser.parse_args()
    if arguments.reading == 'oblique':
        readOblique(Path(arguments.record))
    elif arguments.reading == 'shoal':
        readShoal(Path(arguments.frames))
    else:
        readOverturn2d()
