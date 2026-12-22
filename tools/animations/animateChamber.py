# -- Pneumatic chamber animation -- #

'''

One pool chamber fired once at 6 kPa in the particle model (validation/particleGenerators/chamberRuns.py,
singleFine, 120 particles per depth), as one mp4: the water from the chamber's back wall to 4 h past the
lip at true scale, colored by speed, with the boundary element model's surfaces drawn over it, the
chamber's air shaded by its pressure, and the chamber pressure, the chamber's level and the sea 3 h out
filling in against the boundary element record below. The run is a cross-check that fails as set; the
footer states the reading.

    python animateChamber.py <particles.npz> <bem surfaces.npz> <output.mp4> [--record chamber.json]
                             [--fps 25] [--crf 26] [--every 1] [--frame k]

The particle frames come from chamberRuns.py --particles, the surfaces from bemSurfaces.py. --record
names the particle run's record (the committed chamber_singleFine.json by default), --every draws every
k-th frame, and --frame writes that one frame as a .png beside the output instead.
examples/waveMaker/pneumaticChamber.mp4 comes from

    python validation/particleGenerators/chamberRuns.py singleFine --particles singleFine.npz --frameEvery 0.02
    python tools/animations/bemSurfaces.py bemSingle.npz
    python tools/animations/animateChamber.py singleFine.npz bemSingle.npz pneumaticChamber.mp4

Sean Bowman [12/21/2026]

'''

import argparse
import json
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

here = Path(__file__).resolve().parent
repo = here.parents[1]
sys.path.insert(0, str(repo / 'src'))
from pysurf import palette  # noqa: E402

plt.rcParams.update(palette.matplotlibStyle('light'))
named = palette.colors('light')
left, right, bottom, top = -3.08, 8.0, -2.06, 1.06      # [m] the view, from the lip's center and the still level
fastest = 2.5                                           # [m/s] top of the speed scale

def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding = 'utf-8'))

def surfaceAt(time: float, times: np.ndarray, surfaces: list, places: np.ndarray) -> np.ndarray:

    '''A boundary element surface at `time`, interpolated between its steps on the view's x [m]. The surfaces stay
    single valued in x through this firing (the record's steepest dx/ds stays positive).'''

    k = int(np.clip(np.searchsorted(times, time) - 1, 0, times.size - 2))
    share = float(np.clip((time - times[k]) / (times[k + 1] - times[k]), 0.0, 1.0))
    heights = []
    for surface in (surfaces[k], surfaces[k + 1]):
        order = np.argsort(surface[:, 0])
        heights.append(np.interp(places, surface[order, 0], surface[order, 1], left = np.nan, right = np.nan))

    return (1.0 - share) * heights[0] + share * heights[1]

def build(frames: np.lib.npyio.NpzFile, bem: np.lib.npyio.NpzFile, record: dict, reference: dict, readings: dict) -> tuple:

    '''The figure, its artists, and a function that sets them to frame k.'''

    values = {**record['pool'], **record['settings']}
    depth, half, draft = values['depth'], 0.5 * values['lipThickness'], values['lipDraft']
    back = -values['chamberLength']
    times = frames['times']
    bemTimes = bem['times']
    # The boundary element model puts the sea at negative x and the chamber at positive, the still level at z = 0
    flip = lambda surface: np.column_stack([-surface[:, 0], surface[:, 1]])
    seas = [flip(bem[f'sea{k}']) for k in range(bemTimes.size)]
    chambers = [flip(bem[f'chamber{k}']) for k in range(bemTimes.size)]
    seaPlaces, chamberPlaces = np.linspace(half, right, 500), np.linspace(back, -half, 160)

    figure = plt.figure(figsize = (19.2, 10.0), dpi = 100)
    grid = figure.add_gridspec(2, 3, height_ratios = [2.25, 1.0], left = 0.045, right = 0.985, top = 0.92, bottom = 0.135,
                               hspace = 0.2, wspace = 0.17)
    title = figure.suptitle('', fontsize = 15)
    water = figure.add_subplot(grid[0, :])
    water.set_xlim(left, right)
    water.set_ylim(bottom, top)
    water.set_aspect('equal')
    water.set_xlabel("x from the lip's center [m]")
    water.set_ylabel('z from the still level [m]')
    # The chamber's air, from the particles' highest point in each strip of the chamber to the top of the view
    airEdges = np.linspace(back, -half, 91)
    airPlaces = 0.5 * (airEdges[1:] + airEdges[:-1])
    air = [None]
    airLabel = water.text(0.5 * (back - half), 0.72, '', ha = 'center', va = 'center', fontsize = 12, color = named['text'])
    points = water.scatter([], [], c = [], s = 5.0, cmap = 'viridis', vmin = 0.0, vmax = fastest, lw = 0, zorder = 2)
    water.add_patch(plt.Rectangle((-half, -draft), 2.0 * half, top + draft, color = named['textMuted'], lw = 0, zorder = 3))
    water.plot([back, back, right], [top, -depth, -depth], color = named['textMuted'], lw = 2.5, zorder = 3)
    water.axhline(0.0, color = named['border'], lw = 0.8, ls = ':', zorder = 1)
    seaLine, = water.plot([], [], color = named['red'], lw = 1.8, zorder = 4, label = 'boundary element model, same firing')
    chamberLine, = water.plot([], [], color = named['red'], lw = 1.8, zorder = 4)
    gauge = 3.0 * depth
    water.plot([gauge], [0.93], marker = 'v', ms = 9, color = named['textMuted'], zorder = 4)
    water.text(gauge, 0.98, 'gauge, 3 h', ha = 'center', va = 'bottom', fontsize = 10, color = named['textMuted'])
    water.text(0.0, top - 0.04, 'lip', ha = 'center', va = 'top', fontsize = 10, color = named['surface'], zorder = 5)
    water.legend(loc = 'upper center', bbox_to_anchor = (0.52, 1.0), fontsize = 10, frameon = False)
    bar = figure.colorbar(points, cax = water.inset_axes([0.83, 0.91, 0.15, 0.025]), orientation = 'horizontal')
    bar.set_label('particle speed [m/s]', fontsize = 10)
    bar.ax.tick_params(labelsize = 9)

    # The gauges: the boundary element record in full, the particle record up to the frame's time
    series = (('chamber pressure [kPa]', lambda r: np.array(r['series']['chamberPressures'])[:, 0] / 1000.0),
              ("chamber's mean level [m]", lambda r: np.array(r['series']['levels'])[:, 0]),
              ('sea 3 h past the lip [m]', lambda r: np.array(r['series']['gauges'])[:, 0, 0]))
    ownTimes = np.array(record['series']['times'])
    traces = []
    for column, (label, pick) in enumerate(series):
        axis = figure.add_subplot(grid[1, column])
        axis.plot(reference['series']['times'], pick(reference), color = named['blue'], lw = 2.0, label = 'boundary element model')
        own = pick(record)
        line, = axis.plot([], [], color = named['accentText'], lw = 1.6, label = 'particles, 120 per depth')
        dot, = axis.plot([], [], 'o', color = named['accentText'], ms = 5)
        cursor = axis.axvline(0.0, color = named['border'], lw = 1.0)
        axis.set_xlim(0.0, values['endTime'])
        span = np.concatenate([own, pick(reference)])
        pad = 0.08 * (span.max() - span.min())
        axis.set_ylim(span.min() - pad, span.max() + pad)
        axis.set_xlabel('time [s]')
        axis.set_title(label, fontsize = 11)
        traces.append((own, line, dot, cursor))
        if column == 0:
            axis.legend(fontsize = 9, loc = 'upper right')

    percent = lambda value: f'{100.0 * value:+.1f} %'
    figure.text(0.5, 0.025,
                'Cross-check, not a validation: no measured record of a chamber fired like this was found. Against the boundary element '
                f'model (items 22e and 22g) the wave 3 h out reads {percent(readings["waveErrors"][0][0])} (band 5 %),\nthe chamber\'s '
                f'fall {percent(readings["fallError"][0])}, the work on the water {percent(readings["workError"][0])} and the peak '
                f'pressure {percent(readings["pressureError"][0])}: fails as set. At 240 particles per depth the wave moves '
                f'{percent(readings["finerHeight"])}, so the gap lies between the models, not in the particle spacing.',
                ha = 'center', va = 'bottom', fontsize = 11.5, color = named['textMuted'])
    pressures = np.array(record['series']['chamberPressures'])[:, 0]
    peak = float(values['plenumPressure'])

    def show(k: int, speed: str) -> None:
        time = float(times[k])
        frame = frames[f'f{k}']
        inside = (frame[:, 0] >= left) & (frame[:, 0] <= right)
        visible = frame[inside]
        order = np.argsort(visible[:, 2])
        points.set_offsets(np.column_stack([visible[order, 0], visible[order, 1] - depth]))
        points.set_array(visible[order, 2])
        seaLine.set_data(seaPlaces, surfaceAt(time, bemTimes, seas, seaPlaces))
        chamberLine.set_data(chamberPlaces, surfaceAt(time, bemTimes, chambers, chamberPlaces))
        pressure = np.interp(time, ownTimes, pressures)
        chamber = visible[visible[:, 0] < -half]
        strip = np.clip(np.digitize(chamber[:, 0], airEdges) - 1, 0, airPlaces.size - 1)
        surface = np.full(airPlaces.size, -depth)
        np.maximum.at(surface, strip, chamber[:, 1] - depth)
        if air[0] is not None:
            air[0].remove()
        air[0] = water.fill_between(airPlaces, surface, top, color = named['orange'], lw = 0, zorder = 1,
                                    alpha = 0.06 + 0.5 * max(pressure, 0.0) / peak)
        airLabel.set_text(f'chamber air\n{pressure / 1000.0:+.2f} kPa')
        for own, line, dot, cursor in traces:
            shown = ownTimes <= time
            line.set_data(ownTimes[shown], own[shown])
            dot.set_data([time], [np.interp(time, ownTimes, own)])
            cursor.set_xdata([time, time])
        title.set_text(f'One pool chamber fired at 6 kPa: particles against the boundary element model      t = {time:5.2f} s{speed}')

    return figure, show, times.size

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'The single chamber firing as an mp4')
    parser.add_argument('particles')
    parser.add_argument('surfaces')
    parser.add_argument('output')
    parser.add_argument('--record', default = str(repo / 'validation' / 'particleGenerators' / 'results' / 'chamber_singleFine.json'))
    parser.add_argument('--fps', type = int, default = 25)
    parser.add_argument('--crf', type = int, default = 26)
    parser.add_argument('--every', type = int, default = 1)
    parser.add_argument('--frame', type = int, default = None)
    arguments = parser.parse_args()

    sys.path[:0] = [str(repo / 'validation' / 'particleGenerators')]
    import chamberRuns  # noqa: E402  puts the boundary element scripts on the path too
    readings = chamberRuns.compare()
    readings = dict(readings['singleFine'], finerHeight = readings['singleFine to singleFinest']['height'])
    record = load(Path(arguments.record))
    reference = load(repo / 'validation' / 'bemGenerators' / 'results' / 'coupledGenerator_single.json')
    frames, bem = np.load(arguments.particles), np.load(arguments.surfaces)
    figure, show, count = build(frames, bem, record, reference, readings)
    step = float(np.median(np.diff(frames['times']))) * arguments.every
    ratio = step * arguments.fps
    speed = '' if abs(ratio - 1.0) < 0.05 else f'  ({ratio:.2g} x speed)'
    output = Path(arguments.output)
    if arguments.frame is not None:
        show(arguments.frame, speed)
        figure.savefig(output.with_name(f'{output.stem}_{arguments.frame}.png'), dpi = 100)
        sys.exit(0)
    width, height = figure.canvas.get_width_height()
    command = [imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgba',
               '-s', f'{width}x{height}', '-r', str(arguments.fps), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
               '-crf', str(arguments.crf), '-preset', 'slow', '-movflags', '+faststart', str(output)]
    encoder = subprocess.Popen(command, stdin = subprocess.PIPE)
    for k in range(0, count, arguments.every):
        show(k, speed)
        figure.canvas.draw()
        encoder.stdin.write(figure.canvas.buffer_rgba().tobytes())
        if k % 50 == 0:
            print(f'frame {k} of {count}', flush = True)
    encoder.stdin.close()
    encoder.wait()
    print(f'wrote {output}, {output.stat().st_size / 1e6:.1f} MB')
