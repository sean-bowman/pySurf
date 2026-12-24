# -- The Water's Surface in SPHERIC Test 10, From the Laboratory's Videos -- #

'''

The benchmark's package holds a 300 frames a second video of the full tank for each case. This reads the
liquid's surface from them, in the tank's axes, and compares runs of `test10.py` with it.

    python surfaceVideo.py track <case>                              reference/surface_<case>.json
    python surfaceVideo.py compare <case> <frames.npz> --cells n [--tag t]
                                                                     results/surface_<case>_<cells>[_<tag>].json
    python surfaceVideo.py read                                      the readings over the records there are

**Tracking.** The tank's upright edges give each frame's roll angle, and their midline's swing gives the
pivot. The liquid's color (oil: red less blue; water: green less blue) at half its contrast gives its edge.
The surface is the top of the liquid continuous from the floor, every 10 mm along the tank and 20 ms in
time. The liquid's width in the still frame sets the scale, and the still level sets the height's zero, a
calibration of one offset. The roll alone sets the clock: the shift that puts the tracked angle on the
record's, so no comparison of surfaces enters it.

**Checks on the tracking**, printed by `track` and kept in the reference: the tracked roll's difference
from the record's, the offset the still level needed, and the drift of the mean level, which a closed tank
holds. The last centimeters beside each end wall are left out: the tank's frame hides them. Spray and
foam read as liquid where they are thick, which is why the lateral water case's mean level drifts most.

**Comparing.** At each particle frame the surface is the top of the fluid continuous from the floor in the
same columns. `rms` is its difference from the video's at the same time. `lead` is how far ahead of the
laboratory the run is: the shift within 0.35 of a period either way that brings the video's surface
nearest the frame's, positive when the run is early, and the smallest of the shifts within a tenth of the
best fit; `shiftedRms` is what is left there. Where shifting gains little the lead means little. `size` is
the surface's standard deviation over a window, the run's over the video's. These are readings: no
criterion was set for them before the runs.

Sean Bowman [12/24/2026]

'''

import argparse
import json
import subprocess

import imageio_ffmpeg
import numpy as np
from scipy.ndimage import map_coordinates

import common
import test10
from common import readRecord, tankHeight, tankLength, writeRecord
from sphericTest10 import cacheDir, loadRecord, videos

width, height, frameRate, every = 640, 360, 300.0, 6                            # [px], [px], [1/s], frames between readings
columnWidth = 0.01                                                              # [m]
columns = np.arange(-0.42, 0.4201, columnWidth)                                 # [m]
heights = np.arange(0.0, tankHeight, 0.001)                                     # [m]
gap = 0.008                                                                     # [m] of air a column may hold below its top
reach = 0.35                                                                    # of a period, the lead's search either way
ambiguity = 1.1                                                                 # over the least rms, the shifts that fit as well
window = 0.105                                                                  # [s] about each impact
referenceDir = common.here / 'reference'

def liquid(image: np.ndarray, oil: bool) -> np.ndarray:
    '''How much each pixel is liquid, 0.5 at its edge: orange oil before a white back, or green water before a black one.'''
    red, green, blue = image[..., 0], image[..., 1], image[..., 2]
    return (red - blue) / 130.0 if oil else (green - blue) / 90.0

def videoFrames(case: str):
    '''Every `every`-th frame of a case's video, as float RGB.'''
    command = [imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error', '-threads', '2', '-i', str(cacheDir / videos[case]),
               '-vf', f"select='not(mod(n,{every}))'", '-vsync', '0', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-']
    process = subprocess.Popen(command, stdout = subprocess.PIPE, stdin = subprocess.DEVNULL)
    size = width * height * 3
    while len(raw := process.stdout.read(size)) == size:
        yield np.frombuffer(raw, np.uint8).reshape(height, width, 3).astype(np.float32)

def uprights(image: np.ndarray, rows: np.ndarray, oil: bool) -> tuple[float, float]:

    '''The tank's lean dx/dy [px/px] and its midline's place at row 150, from its two outer upright edges.'''

    bright = image.max(axis = 2) > (70.0 if oil else 45.0)
    leans, places = [], []
    for side in (0, 1):
        found = np.full(len(rows), np.nan)
        for index, row in enumerate(rows):
            line = bright[row, 60:320] if side == 0 else bright[row, 320:580][::-1]
            hits = np.flatnonzero(line[:-2] & line[1:-1] & line[2:])
            if len(hits):
                found[index] = 60 + hits[0] if side == 0 else 579 - hits[0]
        keep = np.isfinite(found)
        # The bolts and the sensor's cable stand off the edge: refit without them
        for _ in range(6):
            lean, place = np.polyfit(rows[keep] - 150.0, found[keep], 1)
            keep = np.isfinite(found) & (np.abs(found - place - lean * (rows - 150.0)) < 1.5)
        leans.append(lean)
        places.append(place)

    return 0.5 * sum(leans), 0.5 * sum(places)

def continuousTop(levels: np.ndarray, allowed: float) -> float:
    '''The highest of the sorted `levels` before the first gap wider than `allowed`.'''
    if not len(levels):
        return 0.0
    breaks = np.flatnonzero(np.diff(levels) > allowed)
    return float(levels[breaks[0]] if len(breaks) else levels[-1])

def track(case: str) -> dict:

    '''Read a case's surface from its video.'''

    spec, record = test10.reference['cases'][case], loadRecord(case)
    oil = spec['fluid'] == 'oil'
    images = [image.astype(np.uint8) for image in videoFrames(case)]
    # The rows where nothing but the tank's edge stands out: above the low fill's cable, or beside the high fill
    rows = np.arange(100, 235) if spec['fill'] < 0.2 else np.arange(75, 280)
    leans, places = np.array([uprights(image.astype(np.float32), rows, oil) for image in images]).T
    slope, place = np.polyfit(leans, places, 1)
    pivot = np.array([place, 150.0 - slope])                                    # [px]
    # The still frame: the liquid's width is the tank's, and its foot the floor
    still = liquid(np.mean([image.astype(np.float32) for image in images[:5]], axis = 0), oil) > 0.5
    across = np.flatnonzero(still[int(pivot[1]) - (20 if spec['fill'] < 0.2 else 70)])
    scale = tankLength / (across.max() + 1 - across.min())                      # [m/px]
    floor = float(np.flatnonzero(still[:, 240:400].mean(axis = 1) > 0.5).max() + 1)
    foot = np.array([0.5 * (across.min() + across.max() + 1), floor])
    angles = np.arctan(leans)
    rest = float(np.median(angles[:5]))
    x, y = np.meshgrid(columns, heights)
    surface = np.zeros((len(images), len(columns)))
    for index, (image, angle) in enumerate(zip(images, angles)):
        # Rows run down the image, so a counterclockwise roll carries +x toward smaller rows
        sine, cosine = np.sin(angle - rest), np.cos(angle - rest)
        arm = foot - pivot
        origin = pivot + np.array([cosine * arm[0] + sine * arm[1], -sine * arm[0] + cosine * arm[1]])
        sine, cosine = np.sin(angle), np.cos(angle)
        amount = map_coordinates(liquid(image.astype(np.float32), oil),
                                 [origin[1] - (sine * x + cosine * y) / scale, origin[0] + (cosine * x - sine * y) / scale],
                                 order = 1, mode = 'nearest')
        for column in range(len(columns)):
            surface[index, column] = continuousTop(heights[amount[:, column] > 0.5], gap)
    offset = spec['fill'] - float(np.median(surface[:3]))
    times = np.arange(len(images)) * every / frameRate
    rolls = angles - rest

    def misfit(shift: float) -> float:
        inside = times + shift < record['times'][-1]
        return float(np.std(rolls[inside] - np.interp(times[inside] + shift, record['times'][::20], record['angles'][::20])))

    shift = min(np.arange(-0.2, 0.3, 0.002), key = misfit)
    surface += offset
    checks = {'rollResidual': float(np.degrees(misfit(shift))), 'stillOffset': offset, 'metersPerPixel': scale,
              'meanLevelDrift': float(surface.mean() / spec['fill'] - 1.0), 'clockShift': float(shift)}

    return {'case': case, 'source': videos[case], 'units': 's, m', 'checks': checks, 'columns': [round(float(c), 3) for c in columns],
            'times': [round(float(t + shift), 3) for t in times], 'surface': [[round(float(h), 4) for h in row] for row in surface]}

def readSurface(case: str) -> tuple[np.ndarray, np.ndarray]:
    '''The laboratory's times and surface, from the reference.'''
    data = json.loads((referenceDir / f'surface_{case}.json').read_text(encoding = 'utf-8'))
    return np.array(data['times']), np.array(data['surface'])

def particleSurface(points: np.ndarray, spacing: float) -> np.ndarray:

    '''The surface of one frame's fluid in the columns: its top continuous from the floor, half a spacing over the last particle.'''

    order = np.argsort(points[:, 1])
    x, y = points[order, 0], points[order, 1]
    # Columns are half as wide where the spacing allows, as the video's are lines
    near = np.maximum(0.25 * columnWidth, spacing)

    return np.array([continuousTop(y[np.abs(x - column) < near], max(gap, 3.0 * spacing)) + 0.5 * spacing for column in columns])

def compare(case: str, times: np.ndarray, surfaces: np.ndarray) -> dict:

    '''A run's surface frames against the video's: rms, lead and what is left at that lead, frame by frame.'''

    period = test10.reference['cases'][case]['period']
    seenTimes, seen = readSurface(case)
    fine = np.arange(seenTimes[0], seenTimes[-1], 0.005)
    fineSeen = np.array([np.interp(fine, seenTimes, seen[:, column]) for column in range(seen.shape[1])]).T
    kept, rms, lead, left = [], [], [], []
    for index, time in enumerate(times):
        if not fine[0] <= time <= fine[-1]:
            continue
        near = np.abs(fine - time) <= reach * period
        errors = np.sqrt(np.mean((fineSeen[near] - surfaces[index])**2, axis = 1))
        # The nearest of the shifts that fit about as well as the best, so a flat fit does not read as a lead
        shifts = np.abs(fine[near] - time)
        best = int(np.argmin(np.where(errors <= ambiguity * errors.min(), shifts, np.inf)))
        kept.append(index)
        rms.append(float(errors[np.argmin(np.abs(fine[near] - time))]))
        lead.append(float(fine[near][best] - time) / period)
        left.append(float(errors[best]))

    return {'times': [float(times[index]) for index in kept], 'rms': rms, 'lead': lead, 'shiftedRms': left,
            'surface': [[round(float(h), 4) for h in surfaces[index]] for index in kept]}

def read(record: dict) -> dict:

    '''The readings about each impact, and over each period where the run kept every frame.'''

    spec = test10.reference['cases'][record['case']]
    times = np.array(record['times'])
    values = {name: np.array(record[name]) for name in ('rms', 'lead', 'shiftedRms')}
    impacts = []
    for center in spec['impactTimes'][:4]:
        inside = np.abs(times - center) < window
        impacts.append({name: float(np.median(series[inside])) for name, series in values.items()} if inside.any() else None)
    result = {'impacts': impacts}
    if np.max(np.diff(times)) < 0.05:
        seenTimes, seen = readSurface(record['case'])
        surface = np.array(record['surface'])
        sameTimes = np.array([np.interp(times, seenTimes, seen[:, column]) for column in range(seen.shape[1])]).T
        result['periods'] = []
        for start in np.arange(0.0, times[-1], spec['period']):
            inside = (times >= start) & (times < start + spec['period'])
            if inside.sum() * 0.02 > 0.5 * spec['period']:
                result['periods'].append({'from': float(start), 'rms': float(np.sqrt(np.mean(values['rms'][inside]**2))),
                                          'lead': float(np.median(values['lead'][inside])),
                                          'size': float(surface[inside].std() / sameTimes[inside].std())})

    return result

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'Test 10\'s surface from the laboratory\'s videos, against the runs')
    parser.add_argument('mode', choices = ['track', 'compare', 'read'])
    parser.add_argument('case', nargs = '?', choices = list(videos))
    parser.add_argument('frames', nargs = '?', help = 'a frames file of test10.py --frames')
    parser.add_argument('--cells', type = int, help = 'the run\'s cells along the tank')
    parser.add_argument('--tag', default = '', help = 'a suffix for the record\'s name')
    arguments = parser.parse_args()
    if arguments.mode == 'track':
        result = track(arguments.case)
        (referenceDir / f'surface_{arguments.case}.json').write_text(json.dumps(result), encoding = 'utf-8')
        print(arguments.case, result['checks'])
    elif arguments.mode == 'compare':
        data = np.load(arguments.frames)
        spacing = float(data['spacing'])
        frameTimes = np.array(data['times'])
        frameSurfaces = np.array([particleSurface(data[f'f{index}'], spacing) for index in range(len(frameTimes))])
        result = {'case': arguments.case, 'cells': arguments.cells, 'spacing': spacing, **compare(arguments.case, frameTimes, frameSurfaces)}
        writeRecord(f'surface_{arguments.case}_{arguments.cells}' + (f'_{arguments.tag}' if arguments.tag else ''), result)
    else:
        for path in sorted(common.resultsDir.glob('surface_*.json')):
            print(path.stem, json.dumps(read(readRecord(path.stem))))
