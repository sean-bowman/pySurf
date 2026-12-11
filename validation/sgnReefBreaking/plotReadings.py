# -- Figures: SGN Breaking Closures on Steep Reefs -- #

'''

Figures of the readings in results/:

- reefTrain.png: Kr, Kt and the linear balance 1 - Kr^2 - Kt^2 against the crest's depth on
  Blenkinsopp and Chaplin's reef, for the flume, the switch, the two published closures and
  pySurf's combination, with the exact linear reflection;
- oregonState.png: the bore's surface at WG12 to WG14 for H0/h0 0.4, and every judged gauge's
  error, on the Oregon State reef;
- waveHeight77.png: the wave height along the reef at hc 77 mm for each closure, from new runs of
  the train (about two minutes, four at once).

    python plotReadings.py [--out <folder>] [--skipHeights]

Sean Bowman [12/11/2026]

'''

import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1] / 'src'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from pysurf import palette

from oregonState import judged, load as loadOregonState
from reefTrain import ClosureReef, flume, load as loadReefTrain, variants

named = palette.colors()
series = {
    'switch': ('Switch (Tissier et al.)', named['blue'], 'o'),
    'eddy': ('Eddy viscosity (Kennedy et al.)', named['yellow'], 'v'),
    'tke': ('Turbulent kinetic energy (Kazolea and Ricchiuto)', named['orange'], 's'),
    'tkeShallowWater': ('The same, dispersion off where breaking', named['purple'], 'D'),
}

def reefTrainFigure(out: Path) -> None:

    '''Kr, Kt and the linear balance against hc, with the flume's points and their 20 percent bands.'''

    crests = sorted(flume)
    linear = json.loads((here / 'results' / 'linearReflection.json').read_text(encoding = 'utf-8'))
    exact = {back: [(r['crestDepth_mm'], r['Kr']) for r in linear['reef'] if r['back'] == back
                    and (back == 'vertical' or r['faceSteps'] == 160)] for back in ('2:1', 'vertical')}
    figure, axes = plt.subplots(1, 3, figsize = (14, 5.2))
    flumeValues = {'Kr': [flume[c][0] for c in crests], 'Kt': [flume[c][1] for c in crests]}
    flumeValues['dissipated'] = [1.0 - kr**2 - kt**2 for kr, kt in zip(flumeValues['Kr'], flumeValues['Kt'])]
    titles = {'Kr': 'Reflection $K_r$', 'Kt': 'Transmission $K_t$', 'dissipated': 'Taken by the reef, $1 - K_r^2 - K_t^2$'}
    for axis, key in zip(axes, ('Kr', 'Kt', 'dissipated')):
        values = np.array(flumeValues[key])
        if key != 'dissipated':
            axis.fill_between(crests, 0.8 * values, 1.2 * values, color = named['accentMuted'], label = 'Flume ±20 %')
        axis.plot(crests, values, 'o', color = named['text'], label = 'Flume (Blenkinsopp and Chaplin)')
        for variant, (label, color, marker) in series.items():
            points = [(c, loadReefTrain(variant, c)) for c in crests]
            points = [(c, r[key]) for c, r in points if r]
            if points:
                x, y = zip(*points)
                axis.plot(x, y, marker = marker, color = color, label = label, lw = 1.4, ms = 6)
        if key == 'Kr':
            for back, style in (('2:1', '--'), ('vertical', ':')):
                x, y = zip(*exact[back])
                axis.plot(x, y, style, color = named['textMuted'], lw = 1.2,
                          label = f'Exact linear, {back} back' if back == '2:1' else 'Exact linear, vertical back')
        axis.set_title(titles[key])
        axis.set_xlabel('Crest depth $h_c$ [mm]')
        axis.grid(True, lw = 0.5)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc = 'lower center', ncol = 4, fontsize = 8.5, frameon = False)
    figure.suptitle("SGN breaking closures on Blenkinsopp and Chaplin's reef: 0.6 Hz, $H_0$ = 75.5 mm, 1:10 face, 40 cells per depth")
    figure.tight_layout(rect = (0.0, 0.11, 1.0, 1.0))
    figure.savefig(out / 'reefTrain.png', dpi = 110)
    plt.close(figure)

def oregonStateFigure(out: Path) -> None:

    '''The bore at WG12 to WG14 for H0/h0 0.4, and the error at every judged gauge.'''

    figure = plt.figure(figsize = (14, 7.5))
    grid = figure.add_gridspec(2, 3, height_ratios = (1.0, 0.9))
    gauges = judged[0.4]
    shown = ('switch', 'tke', 'tkeShallowWater')
    for column, gauge in enumerate(gauges):
        axis = figure.add_subplot(grid[0, column])
        reference = None
        for variant in shown:
            record = loadOregonState(variant, 0.4)
            label, color, _ = series[variant]
            reading = record['results'][gauge]
            t = np.array(record['series']['t'])
            eta = np.array(record['series'][gauge]) / 0.4
            window = (t >= reading['arrival'] - 1.0) & (t <= reading['windowEnd'] + 1.0)
            axis.plot(t[window], eta[window], color = color, lw = 1.3, label = label)
            reference = record['reference'][gauge]
        axis.axhline(reference, color = named['text'], ls = ':', lw = 1.2, label = 'Flume $\\eta_{max}/H_0$')
        axis.set_title(f'{gauge}, $H_0/h_0$ = 0.4')
        axis.set_xlabel('$t\\,\\sqrt{g/h_0}$')
        axis.set_ylabel('$\\eta / H_0$')
        axis.grid(True, lw = 0.5)
    axis = figure.add_subplot(grid[1, :])
    labels = [f'{gauge}\n{ratio:g}' for ratio, names in judged.items() for gauge in names]
    positions = np.arange(len(labels))
    axis.axhspan(-10.0, 10.0, color = named['accentMuted'], label = '±10 %')
    width = 0.8 / len(shown)
    for k, variant in enumerate(shown):
        errors = [100.0 * loadOregonState(variant, ratio)['errors'][gauge] for ratio, names in judged.items() for gauge in names]
        label, color, _ = series[variant]
        axis.bar(positions + (k - 1) * width, errors, width = width, color = color, label = label)
    axis.axhline(0.0, color = named['border'], lw = 0.8)
    # The flume's peak, drawn dotted in the panels above
    axis.plot([], [], ':', color = named['text'], lw = 1.2, label = 'Flume $\\eta_{max}/H_0$ (above)')
    axis.set_xticks(positions, labels)
    axis.set_ylabel('$\\eta_{max}$ error [%]')
    axis.set_title('Bore over the reef flat at the judged gauges, gauge and $H_0/h_0$; 100 cells per $h_0$, Manning n = 0.013')
    axis.set_ylim(-12.0, 56.0)
    axis.legend(fontsize = 8, ncol = 5, loc = 'upper left')
    axis.grid(True, axis = 'y', lw = 0.5)
    figure.suptitle("SGN breaking closures on Quiroga and Cheung's (2013) Oregon State reef, held out")
    figure.tight_layout()
    figure.savefig(out / 'oregonState.png', dpi = 110)
    plt.close(figure)

def waveHeight(variant: str) -> dict:

    '''Run the train at hc 77 mm and return the height (crest to trough) along the reef over its last two periods.'''

    overrides = dict(variants[variant])
    reef = ClosureReef(overrides, crestDepth = 0.077, deepWaterHeight = 0.0755, frequency = 0.6)
    reef.runWaveTrain()
    surfaces = np.array([state.surface for state in reef.states])

    return {'variant': variant, 'x': (reef.sgn.x - reef.crestX).tolist(), 'height': np.ptp(surfaces, axis = 0).tolist(),
            'bed': (reef.sgn.bed - reef.depth).tolist(), 'starts': [event[2] for event in reef.events if event[0] == 'start']}

def waveHeightFigure(out: Path) -> None:

    '''The wave height along Blenkinsopp and Chaplin's reef at hc 77 mm for each closure.'''

    shown = ('noBreaking', 'switch', 'tke', 'tkeShallowWater')
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    with Pool(len(shown)) as pool:
        runs = pool.map(waveHeight, shown)
    figure, (top, bottom) = plt.subplots(2, 1, figsize = (12, 6.5), sharex = True,
                                         gridspec_kw = {'height_ratios': (2.2, 1.0)})
    styles = dict(series, noBreaking = ('Breaking off', named['textMuted'], None))
    for run in runs:
        label, color, _ = styles[run['variant']]
        top.plot(run['x'], np.array(run['height']) * 1000.0, color = color, lw = 1.4, label = label,
                 ls = '--' if run['variant'] == 'noBreaking' else '-')
    top.set_ylabel('Crest to trough over two periods [mm]')
    top.set_title("Wave height along Blenkinsopp and Chaplin's reef, $h_c$ = 77 mm")
    top.legend(fontsize = 8, loc = 'upper left')
    top.grid(True, lw = 0.5)
    bed = runs[0]
    bottom.fill_between(bed['x'], np.array(bed['bed']), -0.75, color = named['surface2'], lw = 0)
    bottom.plot(bed['x'], bed['bed'], color = named['textMuted'], lw = 1.0)
    bottom.axhline(0.0, color = named['accentText'], lw = 0.8)
    for row, run in enumerate(runs):
        label, color, _ = styles[run['variant']]
        for start in run['starts']:
            # One row of markers per closure so coincident starts stay visible
            bottom.plot(start, 0.045 - 0.022 * row, 'v', color = color, ms = 6)
    bottom.set_ylim(-0.72, 0.07)
    bottom.set_xlabel('Distance from the reef crest [m]')
    bottom.set_ylabel('Bed [m]; ▼ breaking starts')
    bottom.grid(True, lw = 0.5)
    top.set_xlim(-8.0, 6.0)
    figure.tight_layout()
    figure.savefig(out / 'waveHeight77.png', dpi = 110)
    plt.close(figure)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = __doc__.split('\n\n')[0])
    parser.add_argument('--out', type = Path, default = here.parents[1] / 'temp' / 'sgnReefBreaking')
    parser.add_argument('--skipHeights', action = 'store_true')
    args = parser.parse_args()
    args.out.mkdir(parents = True, exist_ok = True)
    plt.rcParams.update(palette.matplotlibStyle())
    reefTrainFigure(args.out)
    oregonStateFigure(args.out)
    if not args.skipHeights:
        waveHeightFigure(args.out)
    print(f'Figures in {args.out}')
