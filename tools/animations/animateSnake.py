# -- Snake wave maker animation -- #

'''

Sixteen paddle modules phased as a snake at 30 degrees (validation/movingGenerators/paddleModules.py,
item 21b), from the surface the run saves with --frames: an oblique view of the surface, a plan view
with the modules' faces, and a section along the tank against linear snake theory's amplitude.

The channel is periodic across its width, so the oblique and plan views draw it twice. The surface is
drawn from 0.25 d past the modules' rest face: closer in, the moving faces sweep through the window the
surface is read through, and the column there is not the water's surface.

    python animateSnake.py <frames.npz> <output.mp4> [--record file.json] [--fps 20] [--crf 23] [--frame k]

--record names the run's record, for the amplitude the fit read. With --frame the script writes that
one frame as a .png beside the output instead. examples/waveMaker/snakeModules.mp4 comes from

    python validation/movingGenerators/paddleModules.py snake30 --perDepth 24 --frames snake30_24.npz
    python tools/animations/animateSnake.py snake30_24.npz snakeModules.mp4
           --record validation/movingGenerators/results/paddleModules_snake30_24.json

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
from matplotlib.colors import LightSource, LinearSegmentedColormap  # noqa: E402

here = Path(__file__).resolve().parent
repo = here.parents[1]
sys.path.insert(0, str(repo / 'src'))
from pysurf import palette  # noqa: E402

plt.rcParams.update(palette.matplotlibStyle('light'))
named = palette.colors('light')
sea = LinearSegmentedColormap.from_list('sea', [named['accentText'], named['accent'], named['accentMuted'], '#FFFFFF'])
stroke = LinearSegmentedColormap.from_list('stroke', [named['blue'], named['surface'], named['orange']])
clearOfFaces = 0.25    # [d] the surface is drawn from this far past the rest face
strokeScale = 40.0     # the module faces in plan view, drawn at this many times their displacement
lift = 16.0            # vertical exaggeration in the oblique view

def build(saved, record: dict | None) -> tuple:

    '''The figure and a function that sets it to frame k.'''

    times, surfaces = saved['times'], saved['surfaces']
    x, y = saved['x'], saved['y']
    restX, width, length = float(saved['restX']), float(saved['width']), float(saved['length'])
    zoneStart, period, depth = float(saved['zoneStart']), float(saved['period']), float(saved['depth'])
    kx, amplitude, modules = float(saved['kx']), float(saved['targetAmplitude']), int(saved['modules'])
    shown = x >= restX + clearOfFaces
    x = x[shown]
    surfaces = surfaces[:, :, shown] / amplitude
    xWavelength = 2.0 * np.pi / kx
    yTwice = np.concatenate([y, y + width])
    limit = 1.6

    figure = plt.figure(figsize = (19.2, 10.0), dpi = 100)
    grid = figure.add_gridspec(2, 2, width_ratios = [1.35, 1.0], height_ratios = [1.25, 1.0], left = 0.0, right = 0.955,
                               top = 0.92, bottom = 0.07, wspace = 0.08, hspace = 0.3)
    title = figure.suptitle('', fontsize = 15)

    # Oblique view: every third node, the channel twice
    stride = max(1, int(round(x.size / 150)))
    xGrid, yGrid = np.meshgrid(x[::stride], yTwice[::stride])
    oblique = figure.add_subplot(grid[:, 0], projection = '3d')
    # The box's height is the drawn z range at `lift` times the horizontal scale
    oblique.set_box_aspect((x.max() - x.min(), 2.0 * width, lift * 2.0 * limit * amplitude / depth), zoom = 1.12)
    light = LightSource(azdeg = 300, altdeg = 35)
    state = {'surface': None}

    def drawOblique(k: int) -> None:
        if state['surface'] is not None:
            state['surface'].remove()
        eta = np.concatenate([surfaces[k], surfaces[k]], axis = 0)[::stride, ::stride]
        colors = light.shade(np.clip(eta, -limit, limit), cmap = sea, vert_exag = 0.4, blend_mode = 'soft',
                             vmin = -limit, vmax = limit)
        state['surface'] = oblique.plot_surface(xGrid, yGrid, eta * amplitude / depth, facecolors = colors,
                                                rstride = 1, cstride = 1, linewidth = 0, antialiased = False, shade = False)
    oblique.set_xlim(x.min(), x.max())
    oblique.set_ylim(0.0, 2.0 * width)
    oblique.set_zlim(-limit * amplitude / depth, limit * amplitude / depth)
    oblique.view_init(elev = 44, azim = -68)
    oblique.set_facecolor(named['bg'])
    oblique.set_xlabel('x / d, from the modules', labelpad = 10)
    oblique.set_ylabel('y / d, along the wall', labelpad = 10)
    oblique.set_zticks([])
    oblique.xaxis.pane.set_alpha(0.0)
    oblique.yaxis.pane.set_alpha(0.0)
    oblique.zaxis.pane.set_alpha(0.0)
    oblique.text2D(0.5, 0.93, f'The channel twice across its width; vertical scale x{lift:.0f}', ha = 'center', fontsize = 11,
                   transform = oblique.transAxes)

    # Plan view with the module faces
    plan = figure.add_subplot(grid[0, 1])
    image = plan.imshow(np.concatenate([surfaces[0], surfaces[0]], axis = 0), origin = 'lower', cmap = sea, vmin = -limit, vmax = limit,
                        extent = (x[0], x[-1], 0.0, 2.0 * width), aspect = 'equal', interpolation = 'bilinear')
    plan.axvspan(zoneStart, length, color = named['surface2'], alpha = 0.55, lw = 0)
    plan.text(0.5 * (zoneStart + length), 0.3, 'damping', ha = 'center', fontsize = 9, color = named['textMuted'])
    plan.axhline(width, color = named['textMuted'], lw = 0.7, ls = ':')
    moduleY = np.repeat(np.arange(2 * modules + 1) * width / modules, 2)[1:-1]
    faces, = plan.plot([], [], color = named['text'], lw = 1.6, solid_joinstyle = 'miter')
    plan.axvline(restX, color = named['textMuted'], lw = 0.6)
    plan.set_xlim(restX - 1.6, length)
    plan.set_ylim(0.0, 2.0 * width)
    plan.set_xlabel('x / d')
    plan.set_ylabel('y / d')
    plan.set_title(f'From above; the module faces at x{strokeScale:.0f} their stroke', fontsize = 11)
    bar = figure.colorbar(image, ax = plan, fraction = 0.035, pad = 0.01)
    bar.set_label('surface / theory amplitude')

    # Section along the tank at the channel's middle
    section = figure.add_subplot(grid[1, 1])
    middle = y.size // 2
    windowStart = restX + 1.0
    section.axvspan(windowStart, windowStart + 2.0 * xWavelength, color = named['accentMuted'], lw = 0)
    section.axvspan(zoneStart, length, color = named['surface2'], alpha = 0.55, lw = 0)
    for level in (-1.0, 1.0):
        section.axhline(level, color = named['red'], lw = 0.9, ls = '--')
    line, = section.plot([], [], color = named['accentText'], lw = 1.8)
    section.set_xlim(restX - 1.6, length)
    section.set_ylim(-limit, limit)
    section.set_xlabel('x / d')
    section.set_ylabel('surface / theory amplitude')
    section.set_title(f'Along the tank at y = {y[middle]:.2f} d: the fit window shaded, linear theory dashed', fontsize = 11)

    def setFrame(k: int) -> None:
        drawOblique(k)
        image.set_data(np.concatenate([surfaces[k], surfaces[k]], axis = 0))
        steps = np.repeat(np.concatenate([saved['displacements'][k], saved['displacements'][k]]), 2)
        faces.set_data(restX - 0.8 + strokeScale * steps, moduleY)
        line.set_data(x, surfaces[k][middle])
        title.set_text(f'Sixteen paddle modules as a snake at 30 degrees, kd = 1.5, H = 0.05 d, '
                       f'{int(saved["perDepth"])} particles per depth: t = {times[k] / period:5.2f} T')

    note = (f'Linear snake theory: amplitude {amplitude:.4f} d. Judged at 32 particles per depth: +0.70 percent '
            f'(band 10), mirror wave 0.02 percent.')
    if record is not None:
        note += (f' This run, {record["perDepth"]} per depth: {100.0 * record["error"]:+.2f} percent, '
                 f'mirror {100.0 * record["mirrorShare"]:.2f} percent.')
    figure.text(0.985, 0.012, note, ha = 'right', fontsize = 9.5, color = named['textMuted'])
    return figure, setFrame, times.size

def main() -> None:
    parser = argparse.ArgumentParser(description = 'Animate the snake wave maker from its saved surface.')
    parser.add_argument('frames')
    parser.add_argument('output')
    parser.add_argument('--record', default = None)
    parser.add_argument('--fps', type = int, default = 20)
    parser.add_argument('--crf', type = int, default = 23)
    parser.add_argument('--frame', type = int, default = None)
    options = parser.parse_args()
    saved = np.load(options.frames)
    record = json.loads(Path(options.record).read_text(encoding = 'utf-8')) if options.record else None
    figure, setFrame, count = build(saved, record)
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
        if k % 40 == 0:
            print(f'frame {k} of {count}', flush = True)
    encoder.stdin.close()
    encoder.wait()
    print(f'{output}: {output.stat().st_size / 1e6:.1f} MB')

if __name__ == '__main__':
    main()
