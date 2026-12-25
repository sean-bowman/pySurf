# -- Rolled tank animation -- #

'''

Runs of one SPHERIC test 10 case side by side (validation/wallPressure/test10.py), as one mp4: each
tank turned to its roll angle as the laboratory sees it, the fluid colored by speed, and below them the
judged sensor's pressure, low-passed at 20 Hz, filling in against the representative measured run. The
footer reads each run's impacts and low-passed record against the benchmark's bands (criteria B and C).

    python animateTank.py <output.mp4> --run "<label>" <frames.npz> <record.json> [--run ...]
                          [--fps 25] [--crf 24] [--every 1] [--fastest 1.5] [--highest 20] [--frame k]

The frames come from test10.py --frames, every frame at the same times in every run, and the record is the
run's results/test10_<case>_<cells>_<tag>.json. --fastest tops the speed scale [m/s] and --highest the
pressure axis [mbar]; --frame writes one frame as a .png beside the output instead.

Sean Bowman [12/24/2026]

'''

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.transforms import Affine2D  # noqa: E402

here = Path(__file__).resolve().parent
repo = here.parents[1]
sys.path[:0] = [str(repo / 'src'), str(repo / 'validation' / 'wallPressure')]
import common  # noqa: E402
import test10  # noqa: E402
from pysurf import palette  # noqa: E402
from pysurf.rollingTank import RollMotion  # noqa: E402

plt.rcParams.update(palette.matplotlibStyle('light'))
named = palette.colors('light')
runColors = [named['accentText'], named['red'], named['purple']]
halfLength, height = common.halfLength, common.tankHeight

def readRun(label: str, frames: str, record: str) -> dict:

    '''One run: its frames, its record, the judged sensor's low-passed pressure [mbar] and its reading (`test10.judge`).'''

    data = json.loads(Path(record).read_text(encoding = 'utf-8'))
    pressures = np.array(data['pressures'])[:, data['sensors'].index(data['sensor'])]

    return {'label': label, 'frames': np.load(frames), 'record': data, 'times': np.array(data['recordTimes']),
            'pressure': test10.lowPass(pressures, test10.recordInterval, test10.cutoff) / 100.0,
            'reading': test10.judge(data['case'], data)}

def footer(runs: list[dict]) -> str:

    '''Each run's first two peaks and low-passed record against the benchmark's bands.'''

    bands = runs[0]['reading']['bands'][:2]
    cells = runs[0]['record']['cells']
    resolution = f'2D particle model at L / {cells}'
    if cells != test10.judgedCells:
        resolution += f', coarser than the L / {test10.judgedCells} the criteria are set for'
    if all(run['record'].get('wallFriction') for run in runs):
        resolution += '. Every run has friction on the floor, roof and end walls'
    lines = [resolution + '.\nBands: first two peaks, unfiltered, ' + ' and '.join(f'{low / 100:.1f} to {high / 100:.1f}' for low, high in bands)
             + f' mbar, low-passed record within {100 * test10.recordBand:.0f} % RMS.']
    for run in runs:
        reading = run['reading']
        peaks = ' and '.join('none' if peak is None else f'{peak / 100:.1f}' for peak in reading['peaks'][:2])
        lines.append(f'{run["label"]}: peaks {peaks} mbar, {"inside" if reading["B"] else "outside"}; record '
                     f'{100 * reading["recordError"]:.1f} %, {"inside" if reading["C"] else "outside"}.')

    return '\n'.join(lines)

def build(runs: list[dict], fastest: float, highest: float) -> tuple:

    '''The figure and a function that sets it to frame k.'''

    case = runs[0]['record']['case']
    spec, measured = test10.reference['cases'][case], test10.representative(case)
    roll = test10.loadRecord(case)
    motion = RollMotion.fromRecord(roll['times'], roll['angles'], roll['rates'], roll['accelerations'])
    end = runs[0]['record']['end']
    figure = plt.figure(figsize = (19.2, 10.8), dpi = 100)
    grid = figure.add_gridspec(2, len(runs), height_ratios = [2.0, 1.0], left = 0.045, right = 0.985, top = 0.93, bottom = 0.155,
                               hspace = 0.16, wspace = 0.04)
    title = figure.suptitle('', fontsize = 16)

    # The tank and its fluid sit in the tank's own axes, and one transform turns both about the floor's center
    reach = halfLength + 0.045
    center, _ = common.sensors[spec['sensor']]
    panels = []
    for column, run in enumerate(runs):
        axis = figure.add_subplot(grid[0, column])
        axis.set_xlim(-reach, reach)
        axis.set_ylim(-0.045, height + 0.045)
        axis.set_aspect('equal')
        axis.axis('off')
        axis.set_title(run['label'], fontsize = 13, color = runColors[column])
        points = axis.scatter([], [], c = [], s = 4.0, cmap = 'viridis', vmin = 0.0, vmax = fastest, lw = 0, zorder = 2)
        wall, = axis.plot([-halfLength, halfLength, halfLength, -halfLength, -halfLength], [0.0, 0.0, height, height, 0.0],
                          color = named['textMuted'], lw = 2.5, zorder = 3)
        sensor, = axis.plot([center[0]], [center[1]], 'o', ms = 10, color = named['text'], mec = named['surface'], mew = 1.5, zorder = 4, clip_on = False)
        panels.append((axis, points, wall, sensor))
    bar = figure.colorbar(panels[-1][1], cax = figure.add_axes([0.42, 0.442, 0.16, 0.012]), orientation = 'horizontal', extend = 'max')
    bar.ax.tick_params(labelsize = 9)
    figure.text(0.412, 0.448, 'fluid speed [m/s]', ha = 'right', va = 'center', fontsize = 11)
    figure.text(0.07, 0.448, f'\u25cf  pressure sensor {spec["sensor"]}', ha = 'left', va = 'center', fontsize = 11)

    trace = figure.add_subplot(grid[1, :])
    trace.plot(measured['times'], measured['filtered'] / 100.0, color = named['text'], lw = 2.0, label = 'measured, representative run')
    lines = []
    for run, color in zip(runs, runColors):
        line, = trace.plot([], [], color = color, lw = 1.8, label = run['label'])
        lines.append(line)
    cursor = trace.axvline(0.0, color = named['border'], lw = 1.2)
    lowest = min(float(measured['filtered'].min()) / 100.0, 0.0)
    trace.set_xlim(0.0, end)
    trace.set_ylim(1.4 * lowest - 0.02 * highest, highest)
    trace.set_xlabel('time [s]')
    trace.set_ylabel('pressure [mbar]')
    trace.set_title(f'Pressure at sensor {spec["sensor"]}, low-passed at {test10.cutoff:.0f} Hz', fontsize = 12)
    trace.legend(loc = 'upper left', fontsize = 10)
    figure.text(0.5, 0.018, footer(runs), ha = 'center', va = 'bottom', fontsize = 11.5, color = named['textMuted'])
    times = runs[0]['frames']['times']
    fluid = {'water': 'Water', 'oil': 'Oil'}[spec['fluid']]

    def show(k: int, speed: str) -> None:
        time = float(times[k])
        angle, _, _ = motion.state(time)
        for run, (axis, points, wall, sensor), line in zip(runs, panels, lines):
            frame = run['frames'][f'f{k}']
            # The fastest fluid drawn last, on top
            order = np.argsort(frame[:, 2])
            turn = Affine2D().rotate(angle)
            points.set_offsets(turn.transform(frame[order, :2]))
            points.set_array(frame[order, 2])
            wall.set_transform(turn + axis.transData)
            sensor.set_transform(turn + axis.transData)
            shown = run['times'] <= time
            line.set_data(run['times'][shown], run['pressure'][shown])
        cursor.set_xdata([time, time])
        title.set_text(f'{fluid} in a rolled tank, SPHERIC test 10      t = {time:4.2f} s, roll {math.degrees(angle):+.1f}\N{DEGREE SIGN}{speed}')

    return figure, show, times.size

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'Runs of a test 10 case side by side as an mp4')
    parser.add_argument('output')
    parser.add_argument('--run', nargs = 3, action = 'append', required = True, metavar = ('LABEL', 'FRAMES', 'RECORD'))
    parser.add_argument('--fps', type = int, default = 25)
    parser.add_argument('--crf', type = int, default = 24)
    parser.add_argument('--every', type = int, default = 1)
    parser.add_argument('--fastest', type = float, default = 1.5)
    parser.add_argument('--highest', type = float, default = 20.0)
    parser.add_argument('--frame', type = int, default = None)
    arguments = parser.parse_args()

    runs = [readRun(*run) for run in arguments.run]
    first = runs[0]['frames']['times']
    for run in runs[1:]:
        if len(run['frames']['times']) != len(first) or np.max(np.abs(run['frames']['times'] - first)) > 1e-3:
            raise SystemExit(f'{run["label"]}: its frames are not at the same times as {runs[0]["label"]}\'s.')
    figure, show, count = build(runs, arguments.fastest, arguments.highest)
    ratio = float(np.median(np.diff(first))) * arguments.every * arguments.fps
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
    if encoder.wait():
        raise SystemExit('ffmpeg failed.')
    print(f'wrote {output}, {output.stat().st_size / 1e6:.1f} MB')
