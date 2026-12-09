# -- Item 16c: the Surf Ranch pool's own peel -- #

'''

The Surf Ranch pool's peel, read against the pool's field geometry and the closed form for an
endless oblique reef.

Feddersen et al. (2023) report the foil, towed at C_y = 7.4 m/s, making a soliton that travels at
25.5 degrees to the foil's path, over a bathymetry uniform along the basin in the study region: the
crest meets the bar's contours at 64.5 degrees and stays straight to the overturn. The break point
follows the foil along the bar, so the peel angle is 64.5 degrees and the downline velocity C_y.

The tank is the shoal reef's (validation/gpuSph/shoalReef.py) with the contours turned to the pool's
angle: the 2D Surf Ranch profile along the wave's direction (the 0.0693 face, the cross-basin slope
projected on the soliton's direction, up to a shelf 0.371 h0 deep), its toe along x = 30 + y tan
64.5, across a span of 4 h0 between free-slip walls, the shelf running to an end wall at x = 58 h0.
The exact solitary wave of H/h0 = 0.6 (Feddersen et al.'s 2024 DNS of the pool's soliton) starts
with its crest at x = 15 h0. The crest's water splits once with h kept, from where still water first
falls to 0.55 h0, as in the shoal reef run. Nine sections, y = 0 to 4 h0 every 0.5, carry the
breaking trackers. h0 = 1 m. The run writes the whole fluid every `every` t' from `from`, and stops
0.3 t' after the seven inner sections have each touched down, or at `end`.

Criteria, set before any run (2026-12-05), read at 32 particles per depth with the crest zone on the
mean of the five sections y = 0.5 to 2.5 h0 (on the shoal reef the two sections next to the far wall
read the wall, not the peel), with `waveQuality.peel` as validation/waveQuality/peelReadings.py
reads the shoal reef (the crest's direction from its front face at half height):

    peel angle alpha         within 5 degrees of 64.5, the pool's (Feddersen et al. 2023) and the
                             endless reef's closed form
    downline velocity V_b    within 10 percent of c0 / sin 64.5, the closed form for this wave, c0
                             the exact solitary wave's speed

Reported, not judged: the same at 16 particles per depth; all seven inner sections; V_b at the
pool's scale (h0 = 2.5 m) against C_y = 7.4 m/s, which also carries the difference between H/h0 =
0.6 and the pool's wave; the crest's measured speed against V_b sin(alpha); H_b, the shoulder and
the ride (lower bounds in a tank 4 h0 across); W/L, A_O/H_I^2 and theta_O at jet impact against the
field's 0.38 and 0.31 (the 3D overturn lies outside the model's claim).

Sections whose breaking tracker misfired, found in the frames after the run (`misfires`), are left out
of the judged read; the read as set, with every section, is kept beside it in the record. One
misfire, found 2026-12-09 and dropped by Sean's decision: at 32 per depth the section at y = 1.0 broke
on time in the frames (face vertical about t' 22.2, jet landed about t' 24.1), but its tracker missed
that touchdown, took an air pocket in the splash-up as the touchdown at t' 24.73, and so dated the
break to t' 24.66 at x = 46.4, 2.9 h0 along x from its neighbors' line and after them in time. The peel's
three-section fits carry that point into the readings at y = 0.5 and 1.5 as well (angle errors of 41
to 53 degrees), and its overturn measures are the splash's. Read as set, the mean angle is 61.0
degrees; without y = 1.0 it is 59.4, 5.1 under the reference, and fails.

    python poolPeel.py run <ppd> <folder> [--from 19.5] [--every 0.025] [--sparse 1.0] [--end 33]
                       [--checkpointEvery 3600] [--resume]
    python poolPeel.py read <ppd> <folder>

`run` writes frame_<k>.npz and summary.json to the folder, with STOP and --resume as in
temp/surfRanchFull/surfRanchFull.py; `read` writes results/poolPeel_<ppd>.json.

Sean Bowman [12/05/2026]

'''

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
root = here.parents[1]
sys.path.insert(0, str(root / 'src'))
sys.path.insert(0, str(here))

from pysurf import constants, waveQuality, waveTheory  # noqa: E402
from pysurf.bathymetry import HeightField  # noqa: E402
from pysurf.BreakingWave3D import BreakingWave3D  # noqa: E402
from peelReadings import Frames, breakingHeight, crestLine, faceSpeed, writeRecord  # noqa: E402

timeScale = math.sqrt(1.0 / constants.gravity)                 # [s], sqrt(h0 / g) with h0 = 1 m
height, slope, shelfDepth, toeX, endX, span, angle = 0.6, 0.0693, 0.371, 30.0, 58.0, 4.0, 64.5
crestX = 15.0
sections = tuple(0.5 * k for k in range(9))
inner = tuple(0.5 * k for k in range(1, 8))
judged = tuple(0.5 * k for k in range(1, 6))
angleBound, speedBound = 5.0, 0.10                               # [deg], [-]
fieldSpeed, fieldDepth = 7.4, 2.5                                # [m/s], [m], Feddersen et al. (2023)
fieldAspectRatio, fieldArea = 0.38, 0.31

# Sections whose tracker misfired, by particles per depth (see the module notes): left out of the judged read
misfires = {32: {1.0: "the tracker missed the touchdown at about t' 24.1 and dated the break from the splash-up "
                      "(t' 24.66, x 46.4), out of order with y = 0.5 and 1.5"}}

def reefBed(x: np.ndarray, y: np.ndarray) -> np.ndarray:

    '''The toe runs along x = 30 + y tan 64.5: the wave reaches it first at y = 0 and the break runs toward y = 4.'''

    return np.clip((x - toeX - y * math.tan(math.radians(angle))) * slope, 0.0, 1.0 - shelfDepth)

def makeWave(ppd: int, endTime: float) -> BreakingWave3D:

    '''The tank, the start and the crest zone, as the shoal reef run builds them.'''

    wallX = crestX - waveTheory.solitaryWaveHalfLength(height, 1.0, 0.01)
    field = HeightField.fromFunction(reefBed, (wallX, endX, 0.0, span), 1.0 / 64.0, stillWaterLevel = 1.0)
    fromX = field.shoalingStart(depth = 1.0, share = 0.45)
    refinement = {'levels': 1, 'behind': 1.0, 'ahead': 1.5, 'above': -0.4, 'fromX': fromX, 'mergeBehind': 1.5}
    return BreakingWave3D(field, height, crestX, depth = 1.0, particlesPerDepth = ppd, sections = sections,
                          searchFromX = toeX, frameInterval = 0.1 * timeScale, endTime = endTime, refinement = refinement)

def writeFrame(wave: BreakingWave3D, folder: Path, index: int) -> int:

    '''Write the whole fluid as frame_<index>.npz; returns its size [bytes].'''

    p = wave.particles
    fluid = p.isFluid
    final = folder / f'frame_{index:05d}.npz'
    partial = folder / f'frame_{index:05d}.partial.npz'
    np.savez(partial, time = np.float64(wave.solver.time), positions = p.positions[fluid].astype(np.float32),
             velocities = p.velocities[fluid].astype(np.float16),
             split = (p.masses[fluid] < 0.75 * wave._fluidMass).astype(np.uint8))
    os.replace(partial, final)
    return final.stat().st_size

def jsonReady(value):

    '''Numpy scalars, arrays and tuples as JSON takes them.'''

    if isinstance(value, dict):
        return {str(key): jsonReady(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonReady(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value

def innerLanded(wave: BreakingWave3D) -> float | None:

    '''The last inner section's touchdown time [s] once all seven have touched down, else None.'''

    times = []
    for y in inner:
        tracker = wave.trackers[y]
        if tracker.touchdownSurface is None:
            return None
        times.append(tracker.touchdownTime)
    return max(times)

def run(args) -> None:

    '''Build or restore the tank and run it, writing frames, checkpoints and the summary.'''

    folder = Path(args.folder)
    folder.mkdir(parents = True, exist_ok = True)
    checkpoint, stopFile = folder / 'checkpoint.pkl', folder / 'STOP'
    endTime = args.end * timeScale
    sparseEvery = max(1, round(args.sparse / args.every))
    wave = makeWave(args.ppd, endTime)
    started = time.perf_counter()
    if args.resume:
        wave.restore(checkpoint)
        print(f'resumed from {checkpoint} at t\' {wave.solver.time / timeScale:.3f}, {wave.particles.nFluid} fluid, '
              f'{wave.wallClockSeconds:.0f} s run so far; restored in {time.perf_counter() - started:.0f} s', flush = True)
    else:
        wave.build()
        print(f'Surf Ranch pool peel, contours at {angle} deg to the crest, {args.ppd} ppd with the crest zone from x '
              f'{wave.refinement["fromX"]:.2f}: {wave.particles.nFluid} fluid and {wave.particles.nBoundary} boundary '
              f'particles, built in {time.perf_counter() - started:.0f} s; frames every {args.every} t\' from t\' '
              f'{args.frameFrom}, every {args.sparse} before; end bound t\' {args.end}', flush = True)
        writeFrame(wave, folder, 0)
    lastCheckpoint = time.perf_counter()

    # Pieces end on a fixed grid of t', so a resumed run ends its pieces where the unbroken run would
    piece = args.every * timeScale
    index = int(math.floor(wave.solver.time / piece + 1e-6)) + 1
    while index * piece <= endTime + 1e-9:
        wave.run(endTime = index * piece, progress = False)
        # The trackers read the water on their own clock; the section frames would grow to gigabytes
        for y in wave.sectionFrames:
            wave.sectionFrames[y] = []
        tNow = wave.solver.time / timeScale
        dense = tNow >= args.frameFrom - 1e-6
        written = None
        if dense or index % sparseEvery == 0:
            written = writeFrame(wave, folder, index)
        if dense and index % 4 == 0 or index % 40 == 0:
            final = sum(wave.trackers[y].breakingFinal for y in inner)
            note = f'  frame {written / 1e6:.0f} MB' if written else ''
            print(f'  t\' {tNow:7.3f}  wall {wave.wallClockSeconds:9.0f} s  fluid {wave.particles.nFluid}  '
                  f'inner final {final} of {len(inner)}{note}', flush = True)
        landed = innerLanded(wave)
        done = landed is not None and wave.solver.time >= landed + 0.3 * timeScale
        stopping = stopFile.exists()
        if stopping or done or time.perf_counter() - lastCheckpoint >= args.checkpointEvery:
            began = time.perf_counter()
            wave.saveCheckpoint(checkpoint)
            lastCheckpoint = time.perf_counter()
            print(f'  checkpoint at t\' {tNow:.3f} in {lastCheckpoint - began:.0f} s, '
                  f'{checkpoint.stat().st_size / 1e9:.2f} GB', flush = True)
            if stopping and not done:
                stopFile.unlink()
                print(f'RUN-PAUSED at t\' {tNow:.3f}; continue with --resume', flush = True)
                return
        if done:
            print(f'the inner sections have landed, the last at t\' {landed / timeScale:.3f}', flush = True)
            break
        index += 1

    summary = wave.summary()
    (folder / 'summary.json').write_text(json.dumps(jsonReady(summary), indent = 1), encoding = 'utf-8')
    for y, section in summary['sections'].items():
        print(f'y {float(y):+.1f}: broke {section["broke"]}, final {section["breakingFinal"]}, t\' '
              f'{(section["breakingTime"] or float("nan")) / timeScale:.3f}, x {section["breakingCrestX"]}, touchdown t\' '
              f'{(section["touchdownTime"] or float("nan")) / timeScale:.3f}', flush = True)
    print(f'{wave.particles.nFluid} fluid at the end, {wave.wallClockSeconds:.0f} s run', flush = True)

def peelFromBreaks(frames: Frames, spacing: float, stations: list, times: np.ndarray, x: np.ndarray,
                   dropped: tuple = ()) -> dict:

    '''

    The peel from the sections' break points as `waveQuality.peel` reads it, with the sections in
    `dropped` left out of every fit, and the criteria on the judged sections that remain.

    '''

    times = np.array(times, dtype = float)
    for y in dropped:
        times[stations.index(y)] = np.nan
    kept = np.isfinite(times)

    def crestAtTime(moment: float) -> tuple:
        frameTime, positions = frames.nearest(moment)
        return crestLine(positions, float(np.interp(moment, times[kept], x[kept])), spacing, span = span)

    heights, details = np.full(len(stations), np.nan), []
    for index, (y0, t0, x0) in enumerate(zip(stations, times, x)):
        if not kept[index]:
            continue
        frameTime, positions = frames.nearest(t0)
        crest, trough, crestAt = breakingHeight(positions, y0, x0, spacing)
        heights[index] = crest - trough
        details.append({'y': y0, 'frameTime': frameTime, 'crest': crest, 'troughAhead': trough, 'crestX': crestAt})

    result = waveQuality.peel(stations, times, x, breakingHeights = heights, crestLine = crestAtTime, window = 3,
                              crestReach = 1.0)
    for detail, point in zip(details, result.points):
        line = crestAtTime(point.time)
        slopeHere = waveQuality.crestSlope(line[0], line[1], point.y, result.direction, 1.0)
        detail['crestSlope'] = slopeHere
        detail['measuredCrestSpeed'] = faceSpeed(frames, point.y, point.x, point.time, spacing, slopeHere)
        detail['impliedCrestSpeed'] = point.crestSpeed

    c0 = waveTheory.exactSolitaryWaveSpeed(height, 1.0)
    closedSpeed = c0 / math.sin(math.radians(angle))
    chosen = [point for point in result.points if any(abs(point.y - y) < 1e-9 for y in judged)]
    meanAngle = float(np.mean([point.angle for point in chosen]))
    meanSpeed = float(np.mean([point.downlineVelocity for point in chosen]))
    criteria = {'angle': {'model': meanAngle, 'reference': angle, 'error': meanAngle - angle, 'bound': angleBound,
                          'passes': abs(meanAngle - angle) <= angleBound},
                'downlineVelocity': {'model': meanSpeed, 'reference': closedSpeed, 'error': meanSpeed / closedSpeed - 1.0,
                                     'bound': speedBound, 'passes': abs(meanSpeed / closedSpeed - 1.0) <= speedBound}}

    return {'judgedSections': [point.y for point in chosen], 'criteria': criteria,
            'passes': all(entry['passes'] for entry in criteria.values()), 'meanSpeed': meanSpeed,
            'offshoreCrestSpeed': c0, 'closedSpeed': closedSpeed, 'details': details, 'result': result}

def printPeel(name: str, reading: dict) -> None:

    '''One read's verdict and its sections.'''

    criteria = reading['criteria']
    fieldScale = math.sqrt(fieldDepth)
    print(f'{name}: alpha {criteria["angle"]["model"]:.1f} deg against {angle} '
          f'({"passes" if criteria["angle"]["passes"] else "FAILS"}), V_b {reading["meanSpeed"]:.3f} m/s against '
          f'{reading["closedSpeed"]:.3f} ({100.0 * criteria["downlineVelocity"]["error"]:+.1f} %, '
          f'{"passes" if criteria["downlineVelocity"]["passes"] else "FAILS"}); at the pool\'s scale '
          f'{reading["meanSpeed"] * fieldScale:.2f} m/s against C_y {fieldSpeed}; judged {reading["judgedSections"]}',
          flush = True)
    for detail, point in zip(reading['details'], reading['result'].points):
        print(f'    y {point.y:.1f}: alpha {point.angle:5.1f} +- {point.angleError:4.1f} deg, V_b {point.downlineVelocity:6.2f}, '
              f'V_p {point.peelRate:6.2f}, c_n implied {point.crestSpeed:5.2f} measured {detail["measuredCrestSpeed"]:5.2f}, '
              f'H_b {point.breakingHeight:.3f}, shoulder {point.shoulderWidth:.2f}{"" if point.shoulderBounded else "+"}',
              flush = True)

def read(ppd: int, folder: Path) -> dict:

    '''

    The peel against the criteria, every measure reported: judged without the sections in
    `misfires`, with the read as set (every section) kept beside it when any are dropped.

    '''

    summary = json.loads((folder / 'summary.json').read_text(encoding = 'utf-8'))
    spacing = 1.0 / summary['particlesPerDepth']
    frames = Frames(folder, spacing)
    sectionRecords = summary['sections']
    key = lambda y: next(k for k in sectionRecords if abs(float(k) - y) < 1e-9)
    stations = [y for y in inner if sectionRecords[key(y)]['broke']]
    times = np.array([sectionRecords[key(y)]['breakingTime'] for y in stations])
    x = np.array([sectionRecords[key(y)]['breakingCrestX'] for y in stations])
    dropped = misfires.get(ppd, {})

    asSet = peelFromBreaks(frames, spacing, stations, times, x)
    judgedRead = peelFromBreaks(frames, spacing, stations, times, x, tuple(dropped)) if dropped else asSet
    fieldScale = math.sqrt(fieldDepth)                         # model speeds are for h0 = 1 m

    overturns = []
    for y0 in inner:
        section = sectionRecords[key(y0)]
        aspect = section.get('overturnAspectRatio')
        overturns.append({'y': y0, 'vortexRatio': 1.0 / aspect if aspect else None, 'aspectRatio': aspect,
                          'overturnAreaOverImpactHeightSquared': section.get('overturnAreaOverImpactHeightSquared'),
                          'overturnAngle': section.get('overturnAngle'),
                          'impactHeightOverDepth': section.get('impactHeightOverDepth'),
                          'misfire': any(abs(y0 - y) < 1e-9 for y in dropped)})

    record = {'run': f'validation/waveQuality/poolPeel.py run {ppd}', 'particlesPerDepth': summary['particlesPerDepth'],
              'contourAngle': angle, 'judgedSections': judgedRead['judgedSections'], 'criteria': judgedRead['criteria'],
              'passes': judgedRead['passes'],
              'droppedSections': [{'y': y, 'reason': reason} for y, reason in dropped.items()],
              'offshoreCrestSpeed': judgedRead['offshoreCrestSpeed'], 'closedFormDownlineVelocity': judgedRead['closedSpeed'],
              'downlineVelocityAtPoolScale': judgedRead['meanSpeed'] * fieldScale, 'poolFoilSpeed': fieldSpeed,
              'stations': stations, 'breakingTimes': times.tolist(), 'breakingCrestX': x.tolist(),
              'sections': judgedRead['details'], 'peel': judgedRead['result'].summary(), 'overturns': overturns,
              'field': {'aspectRatio': fieldAspectRatio, 'overturnAreaOverImpactHeightSquared': fieldArea,
                        'source': 'Feddersen et al. (2023), zero wind'},
              'wallClockSeconds': summary.get('wallClockSeconds'), 'fluidParticles': summary.get('fluidParticles')}
    if dropped:
        record['asSet'] = {'judgedSections': asSet['judgedSections'], 'criteria': asSet['criteria'],
                           'passes': asSet['passes'], 'downlineVelocityAtPoolScale': asSet['meanSpeed'] * fieldScale,
                           'sections': asSet['details'], 'peel': asSet['result'].summary()}
        printPeel(f'poolPeel_{ppd} as set, every section', asSet)
        printPeel(f'poolPeel_{ppd} judged, without the misfired {list(dropped)}', judgedRead)
    else:
        printPeel(f'poolPeel_{ppd}', judgedRead)
    writeRecord(f'poolPeel_{ppd}', record)
    return record

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'The Surf Ranch pool\'s own peel.')
    parser.add_argument('mode', choices = ('run', 'read'))
    parser.add_argument('ppd', type = int)
    parser.add_argument('folder')
    parser.add_argument('--from', dest = 'frameFrom', type = float, default = 19.5)
    parser.add_argument('--every', type = float, default = 0.025)
    parser.add_argument('--sparse', type = float, default = 1.0)
    parser.add_argument('--end', type = float, default = 33.0)
    parser.add_argument('--checkpointEvery', type = float, default = 3600.0)
    parser.add_argument('--resume', action = 'store_true')
    arguments = parser.parse_args()
    if arguments.mode == 'run':
        run(arguments)
    else:
        read(arguments.ppd, Path(arguments.folder))
