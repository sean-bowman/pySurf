# -- Item 21c: a foil towed along a basin wall, calibrated to the Surf Ranch soliton -- #

'''

A body towed along the wall of a flat 3D basin makes an oblique solitary wave, as the Surf Ranch's
submerged foil does (Feddersen et al. 2023). The foil's shape, size and depth are unpublished, so the
body is generic, 21a's circular arc (`waveMakers.arcBodyPoints`) extruded across the track from the
wall, and its height is the one parameter calibrated: set so the steady crest stands H / h = 0.60,
the soliton Feddersen et al. (2024) model the basin with. That match is a calibration, not a
validation.

The case, Froude-scaled to h = 1 m: the foil at U = 1.494 sqrt(gh) (7.4 m/s over the generation
region's 2.5 m); flat bed; a wall along the track (y = 0, the tram's side) and one across the basin
at W = 10 h, before which a damping zone takes the last 2 h across (`DampingZone` along y); a tank
60 h long, a zone over its first 3 h to take what the start sends back; the body chord 2 h along the
track and span 2 h from the wall, its rear edge 5 h from the start wall, ramping to speed over 1
sqrt(h/g) (`TowMotion`) and towed 45 h. The δ-SPH scheme of the breaking runs on the GPU
(`validation/waveMaker/common.waveScheme`), carried to 3D.

The surface over an (x, y) grid comes from the water column's mass (cubic B-splines a spacing wide),
read every sqrt(h/g), and every quarter of it over the last 10 h of travel. In each frame, along each
grid row 3 h < y < 7 h, the crest is the highest surface between 25 h behind the body's rear edge
(`bodyX` in the records) and 2 h ahead of it, its front edge, refined by a parabola; the crest line x_c(y) is fitted by least squares, and its
slope gives the direction the crest travels, alpha = atan(-dx_c/dy) from the track.

Criteria, set before the runs (2026-12-14; particle methods roadmap, item 21c), over the frames of
the last 10 h of travel: (1) the crest is a free solitary wave travelling with the body, U cos(alpha)
within 2 percent of the exact solitary wave's speed at the band's mean crest height
(`waveTheory.exactSolitaryWaveSpeed`); (2) steady, the band's mean crest height varying by under 5
percent and alpha by under 1 degree. The calibration: H / h within 0.60 +- 0.03 at 16 particles per
depth. Readings: alpha against the field's 25.5 degrees (exact theory puts any free solitary wave at
this depth and speed at 30.0 degrees or more); the calibrated height; the trailing waves; H and alpha
at 24 particles per depth.

Status: the calibration lands at b / h = 0.804 (H / h 0.575 at 16 particles per depth, 0.583 at 24);
both criteria fail as set. U cos(alpha) stands 8.4 percent under the exact solitary speed at both
resolutions, and over the last 10 h the height varies by 12 percent and alpha by 2 to 3 degrees. Water
worth about a fifth of the foil's volume sits inside it when the tow ends, so the calibrated height is
this model's. README.md has the readings.

    python surfRanchFoil.py <height b/h> [--perDepth 16] [--checkpoint file [--pauseFile file]] [--travel 45]
    python surfRanchFoil.py calibrate [--perDepth 16]     the next height the records ask for, printed

Writes results/surfRanchFoil_<b>_<perDepth>.json.

Sean Bowman [12/17/2026]

'''

import argparse
import json
import math
import os
import pickle
import sys
import time as timeModule
from dataclasses import fields, replace
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / 'waveMaker'))

from common import depth, layers, waveScheme  # noqa: E402
from pysurf import constants  # noqa: E402
from pysurf.bathymetry import Bathymetry  # noqa: E402
from pysurf.sphBoundaries import BedBoundary  # noqa: E402
from pysurf.sphParticles import ParticleSystem, latticePoints  # noqa: E402
from pysurf.sphSolver import WcsphSolver  # noqa: E402
from pysurf.waveMakers import DampingZone, TowedBody, TowMotion, arcBodyPoints, arcSurface  # noqa: E402
from pysurf.waveTheory import exactSolitaryWaveSpeed  # noqa: E402

resultsDir = here / 'results'
froude = 7.4 / math.sqrt(constants.gravity * 2.5)                 # U / sqrt(gh), the field's
width, dampedWidth, length, startDamped = 10.0, 2.0, 60.0, 3.0      # [h]
rearX, chord, span, travel = 5.0, 2.0, 2.0, 45.0                 # [h]
rampTime, readEvery, fineEvery, steadyTravel = 1.0, 1.0, 0.25, 10.0  # [sqrt(h/g)], [sqrt(h/g)], [sqrt(h/g)], [h]
band, behind, ahead = (3.0, 7.0), 25.0, 2.0                         # [h]
targetHeight, heightBand, speedBand, steadyBand, angleBand = 0.60, 0.03, 0.02, 0.05, 1.0
timeScale = math.sqrt(depth / constants.gravity)                    # [s]

def surfaceGrid(positions: np.ndarray, masses: np.ndarray, xNodes: np.ndarray, yNodes: np.ndarray, spacing: float) -> np.ndarray:

    '''The fluid's mass over each (x, y) node through cubic B-splines a spacing wide in x and y [kg], shape (Ny, Nx).'''

    def spline(place: np.ndarray):
        first = np.floor(place).astype(int) - 1
        for offset in range(4):
            node = first + offset
            away = np.abs(place - node)
            yield node, np.where(away < 1.0, 2.0 / 3.0 - away**2 + 0.5 * away**3, np.maximum(2.0 - away, 0.0)**3 / 6.0)

    total = np.zeros((yNodes.size, xNodes.size))
    xPlace = (positions[:, 0] - xNodes[0]) / spacing
    yPlace = (positions[:, 1] - yNodes[0]) / spacing
    for xNode, xWeight in spline(xPlace):
        for yNode, yWeight in spline(yPlace):
            inside = (xNode >= 0) & (xNode < xNodes.size) & (yNode >= 0) & (yNode < yNodes.size)
            np.add.at(total, (yNode[inside], xNode[inside]), (xWeight * yWeight * masses)[inside])
    return total

def readCrest(surface: np.ndarray, xNodes: np.ndarray, yNodes: np.ndarray, bodyX: float) -> dict:

    '''The crest line in the band from one frame: its height along y, its x, the fitted slope and alpha.'''

    rows = np.flatnonzero((yNodes > band[0]) & (yNodes < band[1]))
    window = np.flatnonzero((xNodes >= bodyX - behind) & (xNodes <= bodyX + ahead))
    crestX, crestHeight = [], []
    for row in rows:
        values = surface[row, window]
        k = int(np.argmax(values))
        x0, height = float(xNodes[window[k]]), float(values[k])
        if 0 < k < len(values) - 1:
            low, high = values[k - 1], values[k + 1]
            curvature = low - 2.0 * values[k] + high
            if curvature < 0.0:
                shift = 0.5 * (low - high) / curvature
                x0 += shift * (xNodes[1] - xNodes[0])
                height = float(values[k] - 0.25 * (low - high) * shift)
        crestX.append(x0)
        crestHeight.append(height)
    y = yNodes[rows]
    slope, offset = np.polyfit(y, crestX, 1)
    return {'y': y.tolist(), 'crestX': crestX, 'crestHeight': crestHeight, 'meanHeight': float(np.mean(crestHeight)),
            'slope': float(slope), 'alpha': float(math.degrees(math.atan(-slope))),
            'lineResidual': float(np.sqrt(np.mean((np.array(crestX) - (slope * y + offset))**2)))}

def runSettings(height: float, perDepth: int, travelled: float) -> dict:
    '''The settings a checkpoint must have been written under to be taken up.'''
    return {'height': height, 'perDepth': perDepth, 'travel': travelled, 'froude': froude, 'width': width, 'length': length}

def run(height: float, perDepth: int = 16, checkpoint: str | Path | None = None, pauseFile: str | Path | None = None,
        travelled: float = travel) -> dict | None:

    '''

    Tow the body of height b / h = `height` and read the crest; with `checkpoint`, written every frame
    and taken up when present (bit for bit, as `paddleModules.run`), removed with the record. Returns
    None for a run paused by `pauseFile`.

    '''

    spacing = depth / perDepth
    speed = froude * math.sqrt(constants.gravity * depth)
    bed = Bathymetry([0.0, length], [0.0, 0.0], stillWaterLevel = depth)
    boundary = BedBoundary(bed, spacing, nLayers = layers, wallTop = 2.0 * depth, endWallTop = 2.0 * depth, width = width)
    fluid = latticePoints([0.0, 0.0, 0.0], [length, width, depth], spacing)
    underBody = (fluid[:, 1] < span) & (fluid[:, 2] < arcSurface(fluid[:, 0], chord, height, rearX, 0.0))
    fluid = fluid[~underBody]
    section = arcBodyPoints(chord, height, rearX, 0.0, spacing)
    rowsY = (np.arange(int(round(span / spacing))) + 0.5) * spacing
    body = np.column_stack([np.repeat(section[:, 0], rowsY.size), np.tile(rowsY, len(section)), np.repeat(section[:, 1], rowsY.size)])
    walls = boundary.positions()
    particles = ParticleSystem.assemble(fluid, np.vstack([walls, body]), spacing, constants.freshwaterDensity)
    indices = len(fluid) + len(walls) + np.arange(len(body))
    flat = waveScheme(length, spacing)
    margin = (layers + 1.0) * spacing
    config = replace(flat, dimensions = 3, gravity = np.array([0.0, 0.0, -constants.gravity]),
                     domainMin = np.array([flat.domainMin[0], -margin, flat.domainMin[1]]),
                     domainMax = np.array([flat.domainMax[0], width + margin, flat.domainMax[1]]))
    solver = WcsphSolver(config, boundary = boundary)
    solver.initialize(particles)
    motion = TowMotion(speed, rampTime = rampTime * timeScale)

    mask = particles.isFluid
    masses = particles.masses[mask]
    xNodes = np.arange(int(round(length / spacing)) + 1) * spacing
    yNodes = (np.arange(int(round(width / spacing))) + 0.5) * spacing
    still = surfaceGrid(particles.positions[mask], masses, xNodes, yNodes, spacing)
    still[still <= 0.0] = np.nan

    endTime = travelled / froude + 0.5 * rampTime                    # [sqrt(h/g)]
    fineFrom = max((travelled - steadyTravel) / froude + 0.5 * rampTime, 0.0)
    stamps = list(np.arange(0.0, fineFrom, readEvery)) + list(np.arange(fineFrom, endTime + 1e-9, fineEvery))
    first, frames, wallBefore = 0, [], 0.0
    checkpoint = Path(checkpoint) if checkpoint is not None else None
    if checkpoint is not None and checkpoint.exists():
        with open(checkpoint, 'rb') as handle:
            saved = pickle.load(handle)
        if saved['settings'] != runSettings(height, perDepth, travelled):
            raise ValueError(f'{checkpoint} was written for other settings: {saved["settings"]}')
        particles = ParticleSystem(**saved['particles'])
        solver.restore(particles, **saved['clock'])
        first, frames, wallBefore = saved['index'] + 1, saved['frames'], saved['wallTime']
        print(f"foil b {height} {perDepth} ppd: taken up at t {solver.time / timeScale:.2f} from {checkpoint}", flush = True)
    # The body's rest places from where it stands at the start or the checkpoint; placed by the time alone
    solver.attachBody(TowedBody(particles, indices, motion, time = solver.time))
    solver.attachDamping(DampingZone.forWave(width - dampedWidth, width, 1.72 * timeScale, depth, axis = 1),
                         DampingZone.forWave(startDamped, 0.0, 1.72 * timeScale, depth))

    started = timeModule.perf_counter()
    for index in range(first, len(stamps)):
        solver.advance(stamps[index] * timeScale)
        bodyX = rearX + float(motion.displacement(solver.time))
        column = surfaceGrid(particles.positions[mask], masses, xNodes, yNodes, spacing)
        surface = depth * (column / still - 1.0)
        crest = readCrest(surface, xNodes, yNodes, bodyX)
        frames.append({'t': solver.time / timeScale, 'bodyX': bodyX, 'fine': bool(stamps[index] >= fineFrom - 1e-9), **crest})
        wall = wallBefore + timeModule.perf_counter() - started
        print(f"foil b {height} {perDepth} ppd: t {solver.time / timeScale:6.2f} of {endTime:.2f}, body at {bodyX:5.1f} h, "
              f"crest {crest['meanHeight']:.3f} h at {crest['alpha']:4.1f} deg, {wall:.0f} s", flush = True)
        if checkpoint is not None and index < len(stamps) - 1:
            state = {'settings': runSettings(height, perDepth, travelled), 'index': index, 'clock': solver.clock,
                     'particles': {field.name: getattr(particles, field.name) for field in fields(particles)},
                     'frames': frames, 'wallTime': wall}
            partial = checkpoint.with_name(checkpoint.name + '.partial')
            with open(partial, 'wb') as handle:
                pickle.dump(state, handle, protocol = 5)
            os.replace(partial, checkpoint)
            if pauseFile is not None and Path(pauseFile).exists():
                print(f'foil b {height} {perDepth} ppd: paused at t {solver.time / timeScale:.2f}', flush = True)
                return None

    steady = [frame for frame in frames if frame['fine']]
    heights = np.array([frame['meanHeight'] for frame in steady])
    angles = np.array([frame['alpha'] for frame in steady])
    meanHeight, meanAngle = float(heights.mean()), float(angles.mean())
    crestSpeed = speed * math.cos(math.radians(meanAngle))
    try:
        exactSpeed = float(exactSolitaryWaveSpeed(meanHeight * depth, depth))
    except Exception:
        # The exact wave's solver stalls near its limiting height (H / h above about 0.7)
        exactSpeed = float('nan')
    speedError = crestSpeed / exactSpeed - 1.0
    heightSpread = float((heights.max() - heights.min()) / meanHeight)
    angleSpread = float(angles.max() - angles.min())
    shift = float(motion.displacement(solver.time))
    position = particles.positions[mask]
    inside = int(np.count_nonzero((position[:, 1] < span)
                                  & (position[:, 2] < arcSurface(position[:, 0] - shift, chord, height, rearX, 0.0) - 0.25 * spacing)))
    record = {'height': height, 'perDepth': perDepth, 'froude': froude, 'speed': speed, 'width': width, 'length': length,
              'chord': chord, 'span': span, 'travel': travelled, 'band': list(band), 'meanHeight': meanHeight,
              'alpha': meanAngle, 'crestSpeed': crestSpeed, 'exactSpeed': exactSpeed, 'speedError': speedError,
              'heightSpread': heightSpread, 'angleSpread': angleSpread, 'calibrated': bool(abs(meanHeight - targetHeight) <= heightBand),
              'freeSolitary': bool(abs(speedError) <= speedBand), 'steady': bool(heightSpread < steadyBand and angleSpread < angleBand),
              'fieldAlpha': 25.5, 'fluidInsideBody': inside, 'fluidParticles': int(mask.sum()), 'bodyParticles': len(body),
              'steps': solver.clock['step'], 'wallTime': wallBefore + timeModule.perf_counter() - started, 'frames': frames}
    print(f"foil b {height} {perDepth} ppd: crest {meanHeight:.4f} h (target {targetHeight} +- {heightBand}), alpha {meanAngle:.2f} deg; "
          f"U cos(alpha) {crestSpeed:.4f} against the exact {exactSpeed:.4f} m/s ({100 * speedError:+.2f} percent, band 2); "
          f"spread {100 * heightSpread:.1f} percent and {angleSpread:.2f} deg (bands 5, 1); fluid inside the body {inside}", flush = True)
    resultsDir.mkdir(parents = True, exist_ok = True)
    (resultsDir / f'surfRanchFoil_{height:g}_{perDepth}.json').write_text(json.dumps(record, indent = 1), encoding = 'utf-8',
                                                                          newline = '\n')
    if checkpoint is not None:
        checkpoint.unlink(missing_ok = True)
    return record

def nextHeight(perDepth: int = 16, start: float = 0.5, largest: float = 0.9) -> float | None:

    '''

    The next body height the calibration asks for, from the records at `perDepth`: `start` with none;
    None once one lands within the band, or once the bracket closes below the records' spacing. Between
    a run below the target and one above it, the secant; on one side only, a step of half the start
    away, no further than `largest`.

    '''

    records = [json.loads(path.read_text(encoding = 'utf-8')) for path in resultsDir.glob(f'surfRanchFoil_*_{perDepth}.json')]
    tried = sorted((record['height'], record['meanHeight']) for record in records if record['travel'] == travel)
    if not tried:
        return start
    if any(abs(value - targetHeight) <= heightBand for _, value in tried):
        return None
    below = [pair for pair in tried if pair[1] < targetHeight]
    above = [pair for pair in tried if pair[1] > targetHeight]
    if below and above:
        (b0, h0), (b1, h1) = max(below, key = lambda pair: pair[1]), min(above, key = lambda pair: pair[1])
        guess = b0 + (targetHeight - h0) * (b1 - b0) / (h1 - h0)
        return None if abs(b1 - b0) < 0.02 else round(min(max(guess, min(b0, b1) + 0.005), max(b0, b1) - 0.005), 3)
    if below:
        highest = max(below, key = lambda pair: pair[0])[0]
        return None if highest >= largest else round(min(highest + 0.5 * start, largest), 3)
    return round(min(above, key = lambda pair: pair[0])[0] - 0.25 * start, 3)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'A foil towed along a basin wall, calibrated to the Surf Ranch soliton.')
    parser.add_argument('height', help = 'the body height b/h, or "calibrate"')
    parser.add_argument('--perDepth', type = int, default = 16)
    parser.add_argument('--checkpoint', default = None)
    parser.add_argument('--pauseFile', default = None)
    parser.add_argument('--travel', type = float, default = travel, help = 'tow distance [h]; shorter for a trial')
    arguments = parser.parse_args()
    if arguments.height == 'calibrate':
        print(nextHeight(arguments.perDepth))
    else:
        run(float(arguments.height), arguments.perDepth, arguments.checkpoint, arguments.pauseFile, arguments.travel)
