# -- Rising bed animation -- #

'''

The block rising in the bed in the particle model (validation/particleGenerators/risingBed.py), both of
Hammack's (1973) motions at 64 particles per depth, as one mp4: the water within 4 h of the block's edge
at true scale, colored by speed, above the two gauges filling in against the boundary element model and
Hammack's measured peak. Reads the frames the runs saved with --particles and their records.

    python animateRisingBed.py <impulsive.npz> <transitional.npz> <output.mp4> [--fps 25] [--crf 26] [--frame k]

With --frame the script writes that one frame as a .png beside the output instead.
examples/waveMaker/risingBed.mp4 comes from

    python validation/particleGenerators/risingBed.py impulsive --particles impulsive.npz
    python validation/particleGenerators/risingBed.py transitional --particles transitional.npz
    python tools/animations/animateRisingBed.py impulsive.npz transitional.npz risingBed.mp4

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
motions = ('impulsive', 'transitional')
labels = {'impulsive': 'Impulsive: the block rises 0.2 h in 0.069 b / (g h)^(1/2)',
          'transitional': 'Transitional: 0.1 h in 0.39 b / (g h)^(1/2)'}

def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding = 'utf-8'))

def build(frameFiles: dict) -> tuple:

    '''The figure, its artists, and a function that sets them to frame k.'''

    measured = load(repo / 'validation' / 'bemGenerators' / 'reference' / 'hammack1973.json')['figure7a']
    figure = plt.figure(figsize = (19.2, 10.0), dpi = 100)
    grid = figure.add_gridspec(3, 4, height_ratios = [1.0, 1.0, 0.66], left = 0.04, right = 0.99, top = 0.935, bottom = 0.07,
                               hspace = 0.3, wspace = 0.2)
    title = figure.suptitle('', fontsize = 15)
    updaters, times = [], None
    for row, motion in enumerate(motions):
        saved = frameFiles[motion]
        times = saved['times']
        edge = float(saved['edge'])
        record = load(repo / 'validation' / 'particleGenerators' / 'results' / f'risingBed_{motion}.json')
        model = load(repo / 'validation' / 'bemGenerators' / 'results' / f'hammackBlock_{motion}_0.05.json')
        frames = [saved[f'f{k}'] for k in range(times.size)]
        top = float(np.percentile(np.concatenate([frame[:, 2] for frame in frames[::10]]), 99.5)) / 9.80665**0.5

        axis = figure.add_subplot(grid[row, :])
        axis.set_facecolor(named['surface'])
        block = plt.Rectangle((edge - 4.2, -0.2), 4.2, 0.2, color = named['border'], zorder = 1)
        axis.add_patch(block)
        axis.add_patch(plt.Rectangle((edge, -0.2), 4.2, 0.2, color = named['surface2'], zorder = 1))
        dots = axis.scatter(frames[0][:, 0], frames[0][:, 1], c = frames[0][:, 2] / 9.80665**0.5, s = 1.1, lw = 0,
                            cmap = 'viridis', vmin = 0.0, vmax = top, zorder = 2, rasterized = True)
        axis.axvline(edge, color = named['textMuted'], lw = 0.8, ls = ':', zorder = 3)
        axis.text(edge + 0.04, -0.1, 'x = b', fontsize = 10, color = named['textMuted'], zorder = 4)
        axis.set_xlim(edge - 4.0, edge + 4.0)
        axis.set_ylim(-0.12, 1.3)
        axis.set_aspect('equal')
        axis.set_title(labels[motion], fontsize = 12, loc = 'left')
        axis.set_ylabel('z / h')
        if row == 1:
            axis.set_xlabel('x / h, from the end wall behind the block')
        bar = axis.inset_axes([0.80, 0.90, 0.18, 0.04])
        figure.colorbar(dots, cax = bar, orientation = 'horizontal')
        bar.tick_params(labelsize = 8)
        bar.set_title('speed / (g h)^(1/2)', fontsize = 9)

        # The gauges: the particles' surface fills in; the boundary element model and Hammack's peak stand behind it
        traces = []
        for column, (gauge, place) in enumerate((('x0', 'x = 0, the wall'), ('xb', 'x = b, the edge'))):
            gaugeAxis = figure.add_subplot(grid[2, 2 * row + column])
            peak = measured[motion]['measured'][gauge]
            gaugeAxis.axhspan(0.9 * peak, 1.1 * peak, color = named['accentMuted'])
            gaugeAxis.axhline(peak, color = named['red'], lw = 0.9)
            gaugeAxis.plot(model['times'], np.array(model['eta'])[:, column] / model['rise'], color = named['textMuted'],
                           lw = 1.0, ls = '--')
            line, = gaugeAxis.plot([], [], color = named['accentText'], lw = 1.8)
            cursor = gaugeAxis.axvline(0.0, color = named['text'], lw = 0.6)
            gaugeAxis.set_xlim(0.0, 50.0)
            gaugeAxis.set_ylim(-0.25 if row == 0 else -0.1, 1.15 if column == 0 else 0.62)
            gaugeAxis.set_title(f'{motion}, {place}', fontsize = 10.5)
            gaugeAxis.set_xlabel('t (g / h)^(1/2)', fontsize = 10)
            if row == 0 and column == 0:
                gaugeAxis.set_ylabel('surface / rise', fontsize = 10)
                gaugeAxis.plot([], [], color = named['accentText'], lw = 1.8, label = 'particles')
                gaugeAxis.plot([], [], color = named['textMuted'], lw = 1.0, ls = '--', label = 'boundary elements')
                gaugeAxis.fill_between([], [], color = named['accentMuted'], label = "Hammack's peak, 10 %")
                gaugeAxis.legend(fontsize = 8, loc = 'lower right')
            gaugeTimes, gaugeEta = np.array(record['times']), np.array(record['eta'])[:, column] / record['rise']
            traces.append((line, cursor, gaugeTimes, gaugeEta))

        def update(k: int, frames = frames, dots = dots, block = block, lifted = saved['lifted'], traces = traces, times = times):
            dots.set_offsets(frames[k][:, :2])
            dots.set_array(frames[k][:, 2] / 9.80665**0.5)
            block.set_height(0.2 + float(lifted[k]))
            for line, cursor, gaugeTimes, gaugeEta in traces:
                shown = gaugeTimes <= times[k] + 1e-9
                line.set_data(gaugeTimes[shown], gaugeEta[shown])
                cursor.set_xdata([times[k], times[k]])
        updaters.append(update)

    def setFrame(k: int) -> None:
        for update in updaters:
            update(k)
        title.set_text(f'A block rising in the bed, 64 particles per depth: t (g / h)^(1/2) = {times[k]:5.1f}')

    figure.text(0.985, 0.012, "Hammack (1973): the leading wave's peak at the wall within 4.6 and 2.4 percent of his measured "
                '(band 10); at the edge within 0.2 and 1.1 percent of the boundary element model (band 5)',
                ha = 'right', fontsize = 9, color = named['textMuted'])
    return figure, setFrame, times.size

def main() -> None:
    parser = argparse.ArgumentParser(description = 'Animate the rising bed in the particle model.')
    parser.add_argument('impulsive')
    parser.add_argument('transitional')
    parser.add_argument('output')
    parser.add_argument('--fps', type = int, default = 25)
    parser.add_argument('--crf', type = int, default = 26, help = "x264's quality; the particle lattice is fine detail")
    parser.add_argument('--frame', type = int, default = None)
    options = parser.parse_args()
    frameFiles = {motion: np.load(path) for motion, path in zip(motions, (options.impulsive, options.transitional))}
    figure, setFrame, count = build(frameFiles)
    output = Path(options.output)
    if options.frame is not None:
        setFrame(options.frame)
        figure.savefig(output.with_name(f'{output.stem}_{options.frame}.png'), dpi = 100)
        return
    width, height = figure.canvas.get_width_height()
    encoder = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgba',
                                '-s', f'{width}x{height}', '-r', str(options.fps), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                                '-crf', str(options.crf), '-preset', 'slow', str(output)], stdin = subprocess.PIPE)
    for k in range(count):
        setFrame(k)
        figure.canvas.draw()
        encoder.stdin.write(np.asarray(figure.canvas.buffer_rgba()).tobytes())
        if k % 50 == 0:
            print(f'frame {k} of {count}', flush = True)
    encoder.stdin.close()
    encoder.wait()
    print(f'{output}: {output.stat().st_size / 1e6:.1f} MB')

if __name__ == '__main__':
    main()
