# -- The Water's Surface in SPHERIC Test 10, From the Laboratory's Videos -- #

'''

The benchmark's package holds a 300 frames a second video of the full tank for each case. This reads the
liquid's surface from them, in the tank's axes, and compares runs of `test10.py` with it.

    python surfaceVideo.py track <case>                              reference/surface_<case>.json
    python surfaceVideo.py compare <case> <frames.npz> --cells n [--tag t]
                                                                     results/surface_<case>_<cells>[_<tag>].json
    python surfaceVideo.py read                                      the readings over the records there are
    python surfaceVideo.py wave <case>                               the first mode's size, lag and frequency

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

**The first mode.** `wave` fits the surface with the tank's first five modes and follows the first,
b1. Its `lag` is how far it trails the roll in periods, from the first harmonic of each over one
period; linear theory puts it at a quarter at resonance. `frequency` and `damping` are those of the
oscillator that b1 behaves as under the linear theory's forcing,

    b1'' + 2 g b1' + w^2 b1 = f(roll),    b1 = Re(z e^(i W t)),    W the roll's frequency
    w^2 + 2 i g W = W^2 + (F - 2 i W z') / z    for z that varies slowly

over 0.75 of a period, as shares of the linear natural frequency and of critical. They take the
forcing as linear and the wave as one mode, so for a steep wave they are readings of how it behaves,
not of its cause. tests/testSurfaceVideo.py checks that an oscillator of known frequency and damping
reads them back.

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
from pysurf.sloshingTheory import LinearRollTank
from sphericTest10 import cacheDir, loadRecord, videos

width, height, frameRate, every = 640, 360, 300.0, 6                            # [px], [px], [1/s], frames between readings
columnWidth = 0.01                                                              # [m]
columns = np.arange(-0.42, 0.4201, columnWidth)                                 # [m]
heights = np.arange(0.0, tankHeight, 0.001)                                     # [m]
gap = 0.008                                                                     # [m] of air a column may hold below its top
reach = 0.35                                                                    # of a period, the lead's search either way
ambiguity = 1.1                                                                 # over the least rms, the shifts that fit as well
window = 0.105                                                                  # [s] about each impact
everyFrame = 0.05                                                               # [s], the widest step of a run that kept all its frames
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
    if np.max(np.diff(times)) < everyFrame:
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

def firstMode(surfaces: np.ndarray, fill: float) -> np.ndarray:
    '''b1 of each frame [m], positive at the left wall: the least squares fit of modes 0 to 4 over the columns.'''
    shapes = np.array([np.cos(mode * np.pi * (columns / tankLength + 0.5)) for mode in range(5)]).T
    return np.linalg.lstsq(shapes, (np.asarray(surfaces) - fill).T, rcond = None)[0][1]

def modeForcing(angles: np.ndarray, accelerations: np.ndarray, fill: float) -> tuple[np.ndarray, float]:
    '''The linear theory's forcing of b1 by the roll [m/s^2] (`LinearRollTank.solve`), and its natural frequency [rad/s].'''
    tank = LinearRollTank(tankLength, fill, modes = 1)
    frequency, wavenumber = float(tank.frequencies[0]), float(tank.wavenumbers[0])
    scale = frequency**2 / (tank.gravity * tank.halfLength)
    return -scale * (accelerations * tank.projections[0] - 2.0 * tank.gravity * angles / wavenumber**2), frequency

def harmonic(times: np.ndarray, values: np.ndarray, period: float, centers: np.ndarray) -> np.ndarray:

    '''z of values = Re(z e^(i W t)) plus a constant, W = 2 pi / period, over one period about each center.'''

    result = np.zeros(len(centers), dtype = complex)
    for index, center in enumerate(centers):
        near = np.abs(times - center) <= 0.5 * period + 1e-9
        phase = 2.0 * np.pi * times[near] / period
        terms = np.column_stack([np.cos(phase), -np.sin(phase), np.ones(near.sum())])
        real, imaginary, _ = np.linalg.lstsq(terms, values[near], rcond = None)[0]
        result[index] = real + 1j * imaginary

    return result

def wave(times: np.ndarray, mode: np.ndarray, roll: dict, period: float, fill: float) -> dict:

    '''

    How the first mode follows the roll.

    Parameters:
    -----------
    times, mode : np.ndarray
        b1 in time [s], [m]
    roll : dict
        'times' [s], 'angles' [rad] and 'accelerations' [rad/s^2]
    period, fill : float
        The roll's period [s] and the still depth [m]

    Returns:
    --------
    dict : 'times' [T], 'size' [m] and 'lag' [T] every eighth of a period; 'windows' [T], 'frequency' over
        the linear natural one and 'damping' as a share of critical, over 0.75 of a period about each

    '''

    centers = np.arange(0.5, times[-1] / period - 0.5 + 1e-9, 0.125)
    fine = np.arange(0.0, min(times[-1], roll['times'][-1]), 0.005)
    angles, accelerations = (np.interp(fine, roll['times'], roll[name]) for name in ('angles', 'accelerations'))
    forcing, natural = modeForcing(angles, accelerations, fill)
    z, turning, force = (harmonic(at, values, period, centers * period)
                         for at, values in ((times, mode), (fine, angles), (fine, forcing)))
    # From a quarter ahead to three quarters behind, about the quarter of resonance
    lag = (np.angle(turning / z) / (2.0 * np.pi) + 0.25) % 1.0 - 0.25
    rolling, windows, frequency, damping = 2.0 * np.pi / period, [], [], []
    for middle in np.arange(1.375, centers[-1] - 0.375 + 1e-9, 0.25):
        near = np.abs(centers - middle) <= 0.375 + 1e-9
        slope, mean = np.polyfit((centers[near] - middle) * period, z[near], 1)
        stiffness = rolling**2 + (force[near].mean() - 2j * rolling * slope) / mean
        windows.append(float(middle))
        frequency.append(float(np.sqrt(max(stiffness.real, 0.0)) / natural))
        damping.append(float(stiffness.imag / (2.0 * rolling * natural)))

    return {'times': centers, 'size': np.abs(z), 'lag': lag, 'windows': np.array(windows),
            'frequency': np.array(frequency), 'damping': np.array(damping)}

def caseWaves(case: str) -> dict:

    '''`wave` of a case's laboratory surface, and of each record that kept every frame, by the record's suffix.'''

    spec, roll = test10.reference['cases'][case], loadRecord(case)
    seenTimes, seen = readSurface(case)
    surfaces = {'laboratory': (seenTimes, seen)}
    for path in sorted(common.resultsDir.glob(f'surface_{case}_*.json')):
        record = readRecord(path.stem)
        if np.max(np.diff(record['times'])) < everyFrame:
            surfaces[path.stem.removeprefix(f'surface_{case}_')] = (np.array(record['times']), np.array(record['surface']))

    return {name: wave(times, firstMode(surface, spec['fill']), roll, spec['period'], spec['fill'])
            for name, (times, surface) in surfaces.items()}

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'Test 10\'s surface from the laboratory\'s videos, against the runs')
    parser.add_argument('mode', choices = ['track', 'compare', 'read', 'wave'])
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
    elif arguments.mode == 'wave':
        for name, reading in caseWaves(arguments.case).items():
            print(name)
            for label, series, scale, form in (('period [T]', 'windows', 1, '6.2f'), ('frequency', 'frequency', 1, '6.3f'),
                                               ('damping [%]', 'damping', 100, '6.1f')):
                print(f'  {label:12s}', ' '.join(format(scale * value, form) for value in reading[series]))
            for label, series, scale, form in (('size [mm]', 'size', 1000, '6.0f'), ('lag [T]', 'lag', 1, '6.3f')):
                print(f'  {label:12s}', ' '.join(format(scale * np.interp(at, reading['times'], reading[series]), form)
                                                 for at in reading['windows']))
    else:
        for path in sorted(common.resultsDir.glob('surface_*.json')):
            print(path.stem, json.dumps(read(readRecord(path.stem))))
