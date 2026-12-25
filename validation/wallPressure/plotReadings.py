# -- Figures: Wall Pressure Under Wave Impact -- #

'''

Figures of the wall pressure records in results/ (or the folder PYSURF_VALIDATION_RESULTS names):

- pm30d_setup.png: the tank with its six sensors, the two fills and the pivot (a); each case's
  smoothed roll with its measured impacts (b, c);
- pm30c_linearRoll.png: the rolled tank's dynamic pressure at sensors 2 and 6 against linear theory
  at L / 484 and L / 242 (criterion 30c), and the last period before and after the 20 Hz low-pass;
- pm30_plates.png: the front and back walls' drag (plateFlow.py): a flow from rest between plates
  against its closed form, and the gently rolled tank between plates 62 and 20 mm apart against
  linear theory with and without them;
- pm30d_records.png: each case's sensor record against the representative run, at 1 ms with the
  impacts marked (criterion A) and low-passed at 20 Hz over the judged window (criterion C), with the
  score a sensor that never read anything would get;
- pm30d_peaks.png: each case's first four peaks against the 102 runs (criterion B) at every
  spacing on record, with the face's middle point alone;
- pm30d_walls.png: the cases run with friction on the floor, roof and ends and with the front and
  back walls' drag as well: the low-passed record and the first four peaks of each beside the free
  slip run's;
- pm30d_energy.png: the roll's input, the energy the wave holds and the losses by term
  (rollEnergy.py), and the loss with the scheme's dissipation changed;
- pm30d_surface.png: the runs' surfaces against the laboratory video's (surfaceVideo.py) at the
  measured impacts of the lateral oil and roof water cases, and their lead and difference in time;
- pm30d_wave.png: how the roof cases' first sloshing mode follows the roll, the laboratory's from its
  video and the runs' that kept every frame: its lag, and the natural frequency it behaves with;
- pm30d_impacts.png: every impact at 50 microseconds, the particles' impact nearest each measured
  one in time against the representative run, each drawn about its own peak;
- pm30d_frames_<case>.png: the fluid near the sensor around each impact, colored by speed, from a
  frames file of test10.py --frames.

The test 10 figures take each case's finest spacing on record as the judged one, or with --tag the
records of that tag alone (the speed runs at c0 = 40 m/s, as a preview). The roll and the
representative run come from the package in cache/ (sphericTest10.py fetch); the 102 runs' single
peaks are drawn when cache/ holds them and their percentiles otherwise.

    python plotReadings.py [figure ...] [--out <folder>] [--tag <tag>] [--frames <folder>] [--framesCells 968]

Sean Bowman [12/22/2026]

'''

import argparse
import math
from pathlib import Path

import numpy as np

import common
from common import halfLength, lowPass, readRecord, rootMeanSquare, sensors, tankHeight

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from pysurf import palette

import linearRoll
import plateFlow
import rollEnergy
import sphericTest10
import surfaceVideo
import test10

named = palette.colors()
caseLabels = {'lateralWater': 'Lateral water', 'lateralOil': 'Lateral oil', 'roofWater': 'Roof water',
              'roofOil': 'Roof oil'}
spacingColors = {1936: named['accentText'], 968: named['green'], 484: named['textMuted']}
measuredColor, doubledColor, markerColor = named['blue'], named['orange'], named['red']
# The walls figure's records: suffix, label, color and line
wallRecords = (('484', 'free slip, L / 484', named['textMuted'], '-'), ('484_friction', 'floor, roof and ends, L / 484', named['orange'], '-'),
               ('484_plates', 'and front and back, L / 484', named['green'], '-'), ('968_plates', 'and front and back, L / 968', named['accentText'], '--'))
figureWidth, dpi = 14.0, 150                                                    # [in], [dots per inch]
mbar = 100.0                                                                    # [Pa]
# The panel each frame series shows, (x0, x1, y0, y1) in the tank's axes [m]: the left wall's foot or the left roof corner
frameBoxes = {'lateral': (-halfLength, -0.05, 0.0, 0.30), 'roof': (-halfLength, -0.05, tankHeight - 0.30, tankHeight)}
frameOffsets = (-0.06, -0.03, 0.0, 0.03)                                        # [s] about each impact

def verdict(passes: bool, record: dict) -> str:
    '''The word a figure gives a criterion's outcome: a verdict at the judged spacing, a reading at a coarser one.'''
    if record['cells'] == test10.judgedCells:
        return 'pass' if passes else 'fails'
    return f'{"inside" if passes else "outside"} at L / {record["cells"]}'

def save(figure, out: Path, name: str) -> None:
    '''Write one figure as PNG and close it.'''
    figure.savefig(out / name, dpi = dpi)
    plt.close(figure)
    print(f'wrote {out / name}')

def caseRecords(case: str, tag: str) -> list[tuple[str, dict]]:

    '''

    A case's test 10 records, finest spacing first, each with its label. With `tag`, only the records
    of that tag; otherwise every untagged spacing and the run at twice c0.

    '''

    found = []
    for cells in (test10.judgedCells, test10.middleCells, test10.coarseCells):
        name = f'test10_{case}_{cells}' + (f'_{tag}' if tag else '')
        record = readRecord(name)
        if record is not None:
            found.append((f'L / {cells}, c0 {record["soundSpeed"]:g} m/s' + (f' ({tag})' if tag else ''), record))
    if not tag:
        doubled = readRecord(f'test10_{case}_{test10.middleCells}_doubleSound')
        if doubled is not None:
            found.append((f'L / {test10.middleCells}, c0 {doubled["soundSpeed"]:g} m/s (twice)', doubled))

    return found

def recordColor(label: str, record: dict) -> str:
    '''The color a record is drawn in: by its spacing, the run at twice c0 in its own.'''
    return doubledColor if 'twice' in label else spacingColors.get(record['cells'], named['purple'])

def sensorPressures(record: dict) -> np.ndarray:
    '''The case's own sensor in a test 10 record, at 1 ms [Pa].'''
    return np.array(record['pressures'])[:, record['sensors'].index(record['sensor'])]

#----------------------------------------------------------------------#
# -- Setup and the rolling frame -- #
#----------------------------------------------------------------------#

def setupFigure(options: argparse.Namespace) -> None:

    '''The tank, its sensors, fills and pivot; each case's roll with its measured impacts.'''

    figure = plt.figure(figsize = (figureWidth, 6.4))
    grid = figure.add_gridspec(2, 2, width_ratios = [1.2, 1.0], hspace = 0.42, wspace = 0.16)
    tank = figure.add_subplot(grid[:, 0])
    tank.plot([-halfLength, halfLength, halfLength, -halfLength, -halfLength], [0.0, 0.0, tankHeight, tankHeight, 0.0],
              color = named['text'], linewidth = 1.8)
    for fill, label in ((0.093, 'low fill, 93 mm: lateral impacts at sensor 1'),
                        (0.3556, 'high fill, 355.6 mm: roof impacts at sensor 3')):
        tank.fill_between([-halfLength, halfLength], 0.0, fill, color = named['accent'], alpha = 0.16, linewidth = 0)
        tank.plot([-halfLength, halfLength], [fill, fill], color = named['accentText'], linewidth = 1.0, linestyle = '--')
        tank.text(0.0, fill + 0.008, label, ha = 'center', va = 'bottom', color = named['accentText'], fontsize = 9)
    for number, (center, along) in sensors.items():
        tank.plot(*center, 'o', color = markerColor, markersize = 7, zorder = 5)
        if along[1]:
            # Wall sensors labeled just above their center, clear of the fill lines, or below it near the roof
            side = 1.0 if center[0] < 0.0 else -1.0
            nearRoof = center[1] > tankHeight - 0.05
            tank.text(center[0] + 0.018 * side, center[1] + (-0.005 if nearRoof else 0.005),
                      f'{number}: {1000 * center[1]:.0f} mm', va = 'top' if nearRoof else 'bottom',
                      ha = 'left' if side > 0 else 'right', fontsize = 9)
        else:
            tank.text(center[0], center[1] + 0.014, f'{number}', ha = 'center', va = 'bottom', fontsize = 9)
    # The pivot and the positive roll, counterclockwise: it raises the +x end
    tank.plot(0.0, 0.0, 'o', color = named['text'], markersize = 6, zorder = 5)
    tank.text(0.0, -0.022, 'pivot', ha = 'center', va = 'top', fontsize = 9)
    arc, radius = np.radians(np.linspace(10.0, 70.0, 40)), 0.07
    tank.plot(radius * np.cos(arc), radius * np.sin(arc), color = named['text'], linewidth = 1.0)
    tank.annotate('', xy = (radius * np.cos(arc[-1]), radius * np.sin(arc[-1])),
                  xytext = (radius * np.cos(arc[-3]), radius * np.sin(arc[-3])),
                  arrowprops = dict(arrowstyle = '-|>', color = named['text'], linewidth = 1.0))
    tank.text(0.075, 0.035, r'$\phi > 0$', fontsize = 10)
    tank.set_aspect('equal')
    tank.set_xlim(-halfLength - 0.04, halfLength + 0.04)
    tank.set_ylim(-0.06, tankHeight + 0.05)
    tank.set_xlabel('x [m]')
    tank.set_ylabel('y [m]')
    tank.set_title('(a) The closed tank, 900 by 508 mm and 62 mm across, rolled about the center of its floor')

    if not (sphericTest10.cacheDir / sphericTest10.cases['lateralWater']['record']).exists():
        print('setup: cache/ holds no records, so the rolls are left out (sphericTest10.py fetch)')
    for row, group in enumerate((('lateralWater', 'lateralOil'), ('roofWater', 'roofOil'))):
        axes = figure.add_subplot(grid[row, 1])
        for case, color in zip(group, (named['accentText'], named['orange'])):
            spec = test10.reference['cases'][case]
            if not (sphericTest10.cacheDir / sphericTest10.cases[case]['record']).exists():
                continue
            record = sphericTest10.loadRecord(case)
            angles = np.degrees(record['angles'])
            axes.plot(record['times'], angles, color = color, linewidth = 1.2,
                      label = f'{caseLabels[case].split()[1]}, {spec["periodRatio"]:g} T1 ({spec["period"]:.3f} s)')
            hits = np.interp(spec['impactTimes'], record['times'], angles)
            axes.plot(spec['impactTimes'], hits, 'v', color = color, markersize = 7)
        axes.axhline(0.0, color = named['border'], linewidth = 0.8)
        axes.set_ylabel('roll angle [deg]')
        axes.legend(loc = 'upper left', fontsize = 9)
        letter, fill = ('b', '93 mm') if row == 0 else ('c', '355.6 mm')
        axes.set_title(f'({letter}) The rolls at {fill}, the measured impacts marked')
        if row == 1:
            axes.set_xlabel('time [s]')
    figure.subplots_adjust(left = 0.05, right = 0.985, top = 0.94, bottom = 0.09)
    save(figure, options.out, 'pm30d_setup.png')

def linearRollFigure(options: argparse.Namespace) -> None:

    '''The rolled tank's dynamic pressure against linear theory at both spacings, and its last period before the low-pass.'''

    series = {cells: linearRoll.dynamicSeries(cells) for cells in (linearRoll.judgedCells, linearRoll.readingCells)}
    judged, coarse = series[linearRoll.judgedCells], series[linearRoll.readingCells]
    if judged is None:
        print('linearRoll: no L / 484 records, figure skipped')
        return
    times = judged['times']
    period = judged['rolled']['period']
    figure = plt.figure(figsize = (figureWidth, 9.6))
    grid = figure.add_gridspec(3, 2, height_ratios = [0.55, 1.0, 1.0], hspace = 0.5, wspace = 0.14)
    angle = figure.add_subplot(grid[0, :])
    angle.plot(times, np.degrees(judged['angles']), color = named['textMuted'], linewidth = 1.2)
    angle.set_ylabel('roll [deg]')
    angle.set_title(f'(a) The roll: 0.5 deg at T = 1.5 T1 = {period:.3f} s, ramped over one period, '
                    f'high fill ({1000 * judged["rolled"]["depth"]:.1f} mm on the lattice)')
    walls = {2: 'left wall, 299 mm', 6: 'right wall, 222 mm'}
    for column, number in enumerate(linearRoll.probed):
        theory, filtered = judged['theory'][:, column], judged['filtered'][:, column]
        largest = float(np.max(np.abs(theory)))
        error = rootMeanSquare(filtered - theory) / largest
        full = figure.add_subplot(grid[1, column])
        full.plot(times, theory, color = measuredColor, linewidth = 2.4, label = 'linear theory')
        full.plot(times, filtered, color = named['accentText'], linewidth = 1.1, label = 'particles, L / 484 (1.86 mm)')
        title = f'({"bc"[column]}) Sensor {number} ({walls[number]}): {100 * error:.2f} % RMS at L / 484 (band 5 %)'
        if coarse is not None:
            coarseError = rootMeanSquare(coarse['filtered'][:, column] - coarse['theory'][:, column]) / \
                float(np.max(np.abs(coarse['theory'][:, column])))
            full.plot(coarse['times'], coarse['filtered'][:, column], color = named['green'], linewidth = 0.9,
                      label = 'particles, L / 242 (3.72 mm)')
            title += f', {100 * coarseError:.2f} % at L / 242'
        full.set_title(title, fontsize = 10)
        full.set_ylabel('dynamic pressure [Pa]')
        full.set_xlabel('time [s]')
        if column == 0:
            full.legend(loc = 'lower left', fontsize = 9)
        # The particles less the theory, with the criterion's scale: 5 percent of the theory's largest
        difference = figure.add_subplot(grid[2, column])
        difference.plot(times, judged['dynamic'][:, column] - theory, color = named['textDim'], linewidth = 0.6,
                        label = 'L / 484, 2 ms samples')
        difference.plot(times, filtered - theory, color = named['accentText'], linewidth = 1.2,
                        label = 'L / 484, low-passed at 20 Hz')
        if coarse is not None:
            difference.plot(coarse['times'], coarse['filtered'][:, column] - coarse['theory'][:, column],
                            color = named['green'], linewidth = 0.9, label = 'L / 242, low-passed')
        for sign in (1.0, -1.0):
            difference.axhline(sign * 0.05 * largest, color = named['red'], linewidth = 0.9, linestyle = ':')
        difference.set_title(f'({"de"[column]}) Sensor {number}, particles less theory; dotted: '
                             f'5 % of the theory\'s largest ({largest:.1f} Pa)', fontsize = 10)
        difference.set_ylim(-0.08 * largest, 0.08 * largest)
        difference.set_ylabel('difference [Pa]')
        difference.set_xlabel('time [s]')
        if column == 0:
            difference.legend(loc = 'upper left', fontsize = 8, ncol = 3)
    figure.subplots_adjust(left = 0.06, right = 0.985, top = 0.95, bottom = 0.06)
    save(figure, options.out, 'pm30c_linearRoll.png')

#----------------------------------------------------------------------#
# -- Test 10 -- #
#----------------------------------------------------------------------#

def platesFigure(options: argparse.Namespace) -> None:

    '''The start-up between plates, then sensor 2 in the rolled tank at each gap, against the closed forms.'''

    start = readRecord('plateFlow_start')
    rolls = [(gap, series) for gap in plateFlow.gaps if (series := plateFlow.rollSeries(gap)) is not None]
    if not start or not rolls:
        print('pm30_plates.png: no plateFlow records')
        return
    readings = plateFlow.compare()
    figure, panels = plt.subplots(1, 1 + len(rolls), figsize = (figureWidth, 4.2), constrained_layout = True)
    axes, steady = panels[0], start['steadyMean']
    scaled = np.array(start['times']) * start['viscosity'] / start['gap']**2
    axes.plot(scaled, np.array(start['exact']) / steady, color = measuredColor, label = 'plane Poiseuille start-up')
    axes.plot(scaled, np.array(start['velocities']) / steady, 'o', color = markerColor, markersize = 4, label = 'particles')
    axes.set(xlabel = 'nu t / b^2', ylabel = 'mean velocity over the steady one',
             title = f'From rest: {100 * start["rmsError"]:.2f} percent RMS')
    axes.legend(fontsize = 8)
    for axes, (gap, series) in zip(panels[1:], rolls):
        axes.plot(series['times'], series['inviscid'][:, 0], color = named['textMuted'], linestyle = ':', label = 'linear theory, no plates')
        axes.plot(series['times'], series['plates'][:, 0], color = measuredColor, label = 'linear theory, plates')
        axes.plot(series['times'], series['particles'][:, 0], color = markerColor, linestyle = '--', label = 'particles, plates')
        axes.set(xlabel = 't [s]', ylabel = 'dynamic pressure at sensor 2 [Pa]',
                 ylim = (-110.0, 175.0),
                 title = f'Roll, plates {1000 * gap:.0f} mm apart: {100 * readings[f"roll {1000 * gap:.0f} mm"]["rmsError"][0]:.2f} percent RMS')
        axes.legend(fontsize = 8, loc = 'upper left')
    save(figure, options.out, 'pm30_plates.png')

def recordsFigure(options: argparse.Namespace) -> None:

    '''Each case's sensor record against the representative run: at 1 ms with the impacts, and low-passed (criterion C).'''

    cases = [case for case in caseLabels if caseRecords(case, options.tag)]
    if not cases:
        print('records: no test 10 records, figure skipped')
        return
    figure, axes = plt.subplots(len(cases), 2, figsize = (figureWidth, 2.9 * len(cases) + 0.6), squeeze = False,
                                gridspec_kw = {'width_ratios': [1.35, 1.0]})
    for row, case in enumerate(cases):
        spec = test10.reference['cases'][case]
        records = caseRecords(case, options.tag)
        label, record = records[0]
        reading = test10.judge(case, record)
        measured = test10.representative(case)
        simTimes, simPressures = np.array(record['recordTimes']), sensorPressures(record)
        raw = axes[row, 0]
        shown = measured['times'] <= simTimes[-1]
        raw.plot(measured['times'][shown], measured['pressures'][shown] / mbar, color = measuredColor, linewidth = 0.9,
                 label = 'representative run, 1 ms')
        raw.plot(simTimes, simPressures / mbar, color = recordColor(label, record), linewidth = 0.8,
                 label = f'particles, {label}')
        raw.plot(spec['impactTimes'], np.array(spec['impactPeaks']) / mbar, 'v', color = measuredColor, markersize = 7)
        raw.plot(record['impactTimes'][:4], np.array(record['impactPeaks'][:4]) / mbar, 'v',
                 color = recordColor(label, record), markersize = 6)
        timing = ', '.join('none' if t is None else f'{t:+.3f}' for t in reading['timingErrorsOverPeriod'])
        raw.set_title(f'{caseLabels[case]}, sensor {spec["sensor"]}: impacts {timing} T off '
                      f'(A, 0.02 T): {verdict(reading["A"], record)}', fontsize = 10)
        raw.set_ylabel('pressure [mbar]')
        raw.legend(loc = 'upper left', fontsize = 8)
        smooth = axes[row, 1]
        window = measured['times'] <= spec['impactTimes'][3] + 0.2
        smooth.plot(measured['times'][window], measured['filtered'][window] / mbar, color = measuredColor, linewidth = 2.0,
                    label = 'representative run')
        for otherLabel, other in records:
            otherTimes = np.array(other['recordTimes'])
            inWindow = otherTimes <= spec['impactTimes'][3] + 0.2
            filtered = lowPass(sensorPressures(other), test10.recordInterval, test10.cutoff)
            smooth.plot(otherTimes[inWindow], filtered[inWindow] / mbar, color = recordColor(otherLabel, other),
                        linewidth = 1.2 if other is record else 0.8, label = otherLabel)
        smooth.set_title(f'Low-passed at 20 Hz: {100 * reading["recordError"]:.1f} % RMS, silence {100 * reading["silentRecordError"]:.1f} '
                         f'(C, 15 %): {verdict(reading["C"], record)}', fontsize = 10)
        smooth.legend(loc = 'upper left', fontsize = 8)
        if row == len(cases) - 1:
            raw.set_xlabel('time [s]')
            smooth.set_xlabel('time [s]')
    figure.tight_layout()
    save(figure, options.out, 'pm30d_records.png')

def repeatPeaks(case: str) -> np.ndarray | None:
    '''The 102 runs' first four peaks from cache/ [Pa], none without the package.'''
    path = sphericTest10.cacheDir / sphericTest10.cases[case]['peaks']
    return np.loadtxt(path, skiprows = 2) * mbar if path.exists() else None

def peaksFigure(options: argparse.Namespace) -> None:

    '''Each case's first four peaks against the 102 runs, at every spacing on record (criterion B).'''

    cases = [case for case in caseLabels if caseRecords(case, options.tag)]
    if not cases:
        print('peaks: no test 10 records, figure skipped')
        return
    figure, grid = plt.subplots(2, 2, figsize = (figureWidth, 8.6))
    generator = np.random.default_rng(30)
    for axes, case in zip(grid.flat, cases):
        spec = test10.reference['cases'][case]
        records = caseRecords(case, options.tag)
        runs = repeatPeaks(case)
        for k, stats in enumerate(spec['peakStatistics']):
            x = k + 1.0
            axes.add_patch(Rectangle((x - 0.16, stats['p5'] / mbar), 0.32, (stats['p95'] - stats['p5']) / mbar,
                                     facecolor = named['surface2'], edgecolor = named['border'], zorder = 1))
            axes.add_patch(Rectangle((x - 0.16, stats['p25'] / mbar), 0.32, (stats['p75'] - stats['p25']) / mbar,
                                     facecolor = named['accentMuted'], edgecolor = named['border'], zorder = 2))
            axes.plot([x - 0.16, x + 0.16], [stats['p50'] / mbar] * 2, color = named['textMuted'], linewidth = 1.2, zorder = 3)
            if runs is not None:
                axes.plot(x + generator.uniform(-0.13, 0.13, len(runs)), runs[:, k] / mbar, '.', color = named['textDim'],
                          markersize = 3, zorder = 4)
        axes.plot(np.arange(1, 5) - 0.3, np.array(spec['impactPeaks']) / mbar, 'D', color = measuredColor, markersize = 7,
                  label = 'representative run', zorder = 5)
        for index, (label, record) in enumerate(records):
            peaks = record['impactPeaks'][:4]
            x = np.arange(1, len(peaks) + 1) + 0.24 + 0.07 * index
            color = recordColor(label, record)
            axes.plot(x, np.array(peaks) / mbar, 'o', color = color, markersize = 6, label = f'particles, {label.split(",")[0]}' + (', c0 doubled' if 'twice' in label else ''), zorder = 6)
            if index == 0:
                middles = record['middleImpactPeaks'][:4]
                axes.plot(np.arange(1, len(middles) + 1) + 0.24, np.array(middles) / mbar, 'o', markerfacecolor = 'none',
                          markeredgecolor = color, markersize = 10, label = 'the same, the face\'s middle point', zorder = 6)
        reading = test10.judge(case, records[0][1])
        axes.set_xticks([1, 2, 3, 4], ['impact 1', 'impact 2', 'impact 3', 'impact 4'])
        axes.set_xlim(0.5, 4.75)
        axes.set_ylabel('peak [mbar]')
        axes.set_title(f'{caseLabels[case]}: first two peaks, 5th to 95th percentile '
                       f'(B): {verdict(reading["B"], records[0][1])}', fontsize = 10)
    for axes in list(grid.flat)[len(cases):]:
        axes.set_visible(False)
    # One legend for the four panels: the labels of the panel with the most records
    fullest = max(grid.flat[:len(cases)], key = lambda axes: len(axes.get_legend_handles_labels()[1]))
    handles, labels = fullest.get_legend_handles_labels()
    figure.legend(handles, labels, loc = 'lower center', ncol = min(len(labels), 4), fontsize = 9, bbox_to_anchor = (0.5, 0.03))
    figure.text(0.5, 0.005, 'Boxes: the 102 runs from the 5th to the 95th percentile, the inner box the quartiles, '
                'the line the median; dots: the single runs.', ha = 'center', va = 'bottom', fontsize = 9,
                color = named['textMuted'])
    figure.tight_layout(rect = (0, 0.08, 1, 1))
    save(figure, options.out, 'pm30d_peaks.png')

def wallsFigure(options: argparse.Namespace) -> None:

    '''Each case run with the walls' drag: its low-passed records and first four peaks beside the free slip run's.'''

    cases = [case for case in caseLabels if any(readRecord(f'test10_{case}_{suffix}') is not None for suffix, *_ in wallRecords[1:])]
    if not cases:
        print('walls: no records with the walls\' drag, figure skipped')
        return
    figure, axes = plt.subplots(len(cases), 2, figsize = (figureWidth, 4.2 * len(cases) + 0.3), squeeze = False,
                                gridspec_kw = {'width_ratios': [1.9, 1.0]})
    for (smooth, peaks), case in zip(axes, cases):
        spec, measured = test10.reference['cases'][case], test10.representative(case)
        window = measured['times'] <= spec['impactTimes'][3] + 0.2
        smooth.plot(measured['times'][window], measured['filtered'][window] / mbar, color = measuredColor, linewidth = 2.0,
                    label = 'representative run')
        for k, stats in enumerate(spec['peakStatistics']):
            peaks.fill_between([k + 0.6, k + 1.4], stats['p5'] / mbar, stats['p95'] / mbar, color = measuredColor, alpha = 0.3,
                               linewidth = 0, label = '102 runs, 5th to 95th percentile' if k == 0 else None)
        shown = [(place, *wall) for place, wall in enumerate(wallRecords) if readRecord(f'test10_{case}_{wall[0]}') is not None]
        for place, suffix, label, color, line in shown:
            record = readRecord(f'test10_{case}_{suffix}')
            reading = test10.judge(case, record)
            times = np.array(record['recordTimes'])
            inWindow = times <= spec['impactTimes'][3] + 0.2
            filtered = lowPass(sensorPressures(record), test10.recordInterval, test10.cutoff)
            smooth.plot(times[inWindow], filtered[inWindow] / mbar, line, color = color, linewidth = 1.2,
                        label = f'{label}: {100 * reading["recordError"]:.1f} % RMS')
            # Each measured impact with the record's own nearest it in time
            found = [(k + 1, peak) for k, peak in enumerate(reading['pairedByTime']['peaks']) if peak is not None]
            peaks.plot([k + 0.13 * (place - 1.5) for k, _ in found], [peak / mbar for _, peak in found],
                       'D' if line == '--' else 'o', color = color, markersize = 6, linestyle = 'none')
        smooth.set_title(f'{caseLabels[case]}, sensor {spec["sensor"]}, low-passed at 20 Hz (C, band 15 %; silence scores {100 * reading["silentRecordError"]:.1f} %)', fontsize = 10)
        smooth.set_xlabel('time [s]')
        smooth.set_ylabel('pressure [mbar]')
        smooth.legend(loc = 'best', fontsize = 8)
        peaks.set_yscale('log')
        peaks.set_xticks([1, 2, 3, 4])
        peaks.set_xlabel('measured impact')
        peaks.set_ylabel('peak [mbar]')
        peaks.set_title('Unfiltered peaks (B: the first two inside)', fontsize = 10)
        # Room above the bands for the legend, on the log axis
        low, high = peaks.get_ylim()
        peaks.set_ylim(low, high * (high / low) ** 0.15)
        peaks.legend(loc = 'upper right', fontsize = 8)
    figure.tight_layout()
    save(figure, options.out, 'pm30d_walls.png')

def energyFigure(options: argparse.Namespace) -> None:

    '''The budget of the roof water run: input, wave and losses, the losses by group, and the loss at each setting.'''

    plain = readRecord('rollEnergy_roofWater_242')
    if plain is None:
        print('energy: no roof water budget, figure skipped')
        return
    impactTimes = test10.reference['cases']['roofWater']['impactTimes'][:4]
    parts = rollEnergy.split(plain)
    others = [(tag, label, color, readRecord(f'rollEnergy_roofWater_242_{tag}')) for tag, label, color in (
        ('halfDiffusion', 'half the density diffusion', named['orange']), ('noDiffusion', 'no density diffusion', named['red']),
        ('noAlpha', 'no artificial viscosity', named['purple']))]
    others = [other for other in others if other[3] is not None]
    figure, axes = plt.subplots(1, 3 if others else 2, figsize = (figureWidth, 4.6), squeeze = False)
    balance, terms = axes[0, :2]
    for series, label, color in ((parts['input'], 'put in by the roll', named['text']), (parts['loss'], 'lost', named['red']),
                                 (parts['wave'], 'held by the wave', named['blue'])):
        balance.plot(parts['times'], series, color = color, linewidth = 1.5, label = label)
    balance.set_title(f'Roof water at L / {plain["cells"]}: the roll\'s work', fontsize = 10)
    shares = {name: -values / parts['loss'][-1] for name, values in parts['groups'].items()}
    for (name, values), color in zip(parts['groups'].items(), (named['accentText'], named['orange'], named['blue'], named['purple'])):
        terms.plot(parts['times'], -values, color = color, linewidth = 1.5, label = f'{name}, {100 * shares[name][-1]:.0f} %')
    rest = [name for name in parts['groups'] if name not in list(parts['groups'])[:4]]
    terms.plot(parts['times'], -sum(parts['groups'][name] for name in rest), color = named['textMuted'], linewidth = 1.0,
               label = f'the rest, {100 * sum(shares[name][-1] for name in rest):.0f} %')
    terms.set_title('The losses by part of the scheme', fontsize = 10)
    if others:
        settings = axes[0, 2]
        settings.plot(parts['times'], parts['loss'], color = named['text'], linewidth = 1.8, label = 'the scheme')
        for _, label, color, record in others:
            other = rollEnergy.split(record)
            settings.plot(other['times'], other['loss'], color = color, linewidth = 1.3, label = label)
        settings.set_title('The loss with the dissipation changed', fontsize = 10)
    for panel in axes[0]:
        for k, time in enumerate(impactTimes):
            panel.axvline(time, color = named['textMuted'], linewidth = 0.8, linestyle = ':', label = 'measured impacts' if k == 0 else None)
        panel.set_xlabel('time [s]')
        panel.legend(loc = 'upper left', fontsize = 8)
    balance.set_ylabel('energy per unit width [J/m]')
    figure.tight_layout()
    save(figure, options.out, 'pm30d_energy.png')

def surfaceFigure(options: argparse.Namespace) -> None:

    '''The surface against the video's: profiles at each measured impact, and the lead and difference in time.'''

    shown = {'lateralOil': (('484_friction', 'friction, L / 484', named['orange']), ('484_plates', 'friction and drag, L / 484', named['green'])),
             'roofWater': (('968', 'free slip, L / 968', named['green']), ('242', 'free slip, L / 242', named['purple']))}
    records = {(case, suffix): readRecord(f'surface_{case}_{suffix}') for case, runs in shown.items() for suffix, *_ in runs}
    if not any(record is not None for record in records.values()):
        print('surface: no surface records, figure skipped')
        return
    figure = plt.figure(figsize = (figureWidth, 10.4), constrained_layout = True)
    rows = figure.subfigures(3, 1, height_ratios = [1.0, 1.0, 1.15])
    x = 1000.0 * surfaceVideo.columns
    for band, (case, runs) in zip(rows, shown.items()):
        spec = test10.reference['cases'][case]
        seenTimes, seen = surfaceVideo.readSurface(case)
        axes = band.subplots(1, 4, sharey = True)
        for k, (panel, time) in enumerate(zip(axes, spec['impactTimes'])):
            panel.plot(x, 1000.0 * seen[np.argmin(np.abs(seenTimes - time))], color = measuredColor, linewidth = 2.4, label = 'laboratory video')
            for suffix, label, color in runs:
                record = records[case, suffix]
                if record is not None:
                    index = int(np.argmin(np.abs(np.array(record['times']) - time)))
                    panel.plot(x, 1000.0 * np.array(record['surface'][index]), color = color, linewidth = 1.2, label = label)
            panel.set_title(f'{caseLabels[case]}, impact {k + 1}, t = {time:.2f} s', fontsize = 10)
            panel.set_ylim(0.0, 1000.0 * tankHeight if case.startswith('roof') else 300.0)
            panel.set_xlabel('along the tank [mm]', fontsize = 9)
        axes[0].set_ylabel('surface [mm]')
        axes[0].legend(loc = 'lower right' if case.startswith('roof') else 'upper right', fontsize = 8)
    lead, difference = rows[2].subplots(1, 2)
    for case, runs in shown.items():
        period = test10.reference['cases'][case]['period']
        for suffix, label, color in runs:
            record = records[case, suffix]
            if record is None or suffix == '968':
                continue
            times = np.array(record['times']) / period
            # A running median over a quarter period: single frames of flat water have no clear lead
            half = max(int(0.125 / np.median(np.diff(times))), 1)
            smooth = [float(np.median(record['lead'][max(i - half, 0):i + half + 1])) for i in range(len(times))]
            # Before half a period the surface is nearly level and has no lead to read
            moving = times > 0.5
            lead.plot(times[moving], np.array(smooth)[moving], color = color, linewidth = 1.5, label = f'{caseLabels[case].lower()}, {label}')
            difference.plot(times, 1000.0 * np.array(record['rms']), color = color, linewidth = 1.2, label = f'{caseLabels[case].lower()}, {label}')
    lead.axhline(0.0, color = named['border'], linewidth = 1.0)
    lead.set(title = 'How far the run is ahead of the laboratory', xlabel = 'time [periods]', ylabel = 'lead [T]')
    difference.set(title = 'The surfaces\' difference at the same time', xlabel = 'time [periods]', ylabel = 'RMS along the tank [mm]')
    for panel in (lead, difference):
        panel.legend(loc = 'upper left', fontsize = 8)
    save(figure, options.out, 'pm30d_surface.png')

def waveFigure(options: argparse.Namespace) -> None:

    '''The roof cases' first mode, the laboratory's and the runs': its lag behind the roll and its natural frequency.'''

    shown = {'roofWater': (('242', 'free slip, L / 242', named['green']),),
             'roofOil': (('242', 'free slip, L / 242', named['green']), ('484_plates', 'friction and drag, L / 484', named['orange']))}
    figure, axes = plt.subplots(2, 2, figsize = (figureWidth, 8.0), sharex = True, sharey = 'col', constrained_layout = True)
    for (lags, frequencies), (case, runs) in zip(axes, shown.items()):
        spec, readings = test10.reference['cases'][case], surfaceVideo.caseWaves(case)
        for suffix, label, color in (('laboratory', 'laboratory video', measuredColor),) + runs:
            if suffix not in readings:
                print(f'wave: no record of {case} {suffix} with every frame, left out')
                continue
            reading, line = readings[suffix], 2.4 if suffix == 'laboratory' else 1.5
            lags.plot(reading['times'], reading['lag'], color = color, linewidth = line, label = label)
            frequencies.plot(reading['windows'], reading['frequency'], color = color, linewidth = line, marker = 'o', markersize = 4, label = label)
        for panel, level in ((lags, 0.25), (frequencies, 1.0)):
            panel.axhline(level, color = named['border'], linewidth = 1.0)
            for time in spec['impactTimes'][:4]:
                panel.axvline(time / spec['period'], color = named['textMuted'], linewidth = 0.8, linestyle = ':')
        lags.set(title = f'{caseLabels[case]}: the wave\'s lag behind the roll', ylabel = 'lag [T]')
        frequencies.set(title = f'{caseLabels[case]}: the natural frequency it behaves with', ylabel = 'over the linear one')
        lags.legend(loc = 'upper left', fontsize = 9)
    for panel in axes[1]:
        panel.set_xlabel('time [periods]; dotted, the measured impacts')
    save(figure, options.out, 'pm30d_wave.png')

def impactsFigure(options: argparse.Namespace) -> None:

    '''

    Every impact at 50 microseconds, the particles against the representative run, each about its
    own peak. Each measured impact is drawn with the particles' impact nearest it in time, within a
    quarter period; with none there, the particles' 1 ms record about the measured peak.

    '''

    cases = [case for case in caseLabels if caseRecords(case, options.tag)]
    if not cases:
        print('impacts: no test 10 records, figure skipped')
        return
    figure, grid = plt.subplots(len(cases), 4, figsize = (figureWidth, 2.6 * len(cases) + 0.5), squeeze = False)
    for row, case in enumerate(cases):
        spec = test10.reference['cases'][case]
        measured = sphericTest10.loadRecord(case)
        records = caseRecords(case, options.tag)[:2]
        for k in range(4):
            axes = grid[row, k]
            center = spec['impactTimes'][k]
            inside = (measured['times'] > center - 0.02) & (measured['times'] < center + 0.03)
            axes.plot(1000 * (measured['times'][inside] - center), measured['pressures'][inside] / mbar,
                      color = measuredColor, linewidth = 1.4, label = 'representative run, 20 kHz')
            shifts = []
            for label, record in records:
                color, width = recordColor(label, record), 1.1 if record is records[0][1] else 0.8
                index = test10.nearestImpact(record, center, spec['period'])
                # The windows hold the first four impacts at 50 microseconds; a later one falls back to 1 ms
                if index is not None and index < len(record['impactWindows']):
                    window = record['impactWindows'][index]
                    pressures = np.array(window['pressures'])
                    times = window['start'] + np.arange(len(pressures)) * test10.sampleInterval
                    own = record['impactTimes'][index]
                    axes.plot(1000 * (times - own), pressures / mbar, color = color, linewidth = width,
                              label = f'particles, {label}')
                    shifts.append(f'{1000 * (own - center):+.0f} ms')
                else:
                    recordTimes = np.array(record['recordTimes'])
                    near = (recordTimes > center - 0.02) & (recordTimes < center + 0.03)
                    axes.plot(1000 * (recordTimes[near] - center), sensorPressures(record)[near] / mbar, color = color,
                              linewidth = width, linestyle = '--', label = f'particles, {label}, 1 ms')
                    shifts.append('none found')
            axes.set_title(f'{caseLabels[case]}, impact {k + 1}' + (f': {", ".join(shifts)}' if shifts else ''),
                           fontsize = 9)
            if k == 0:
                axes.set_ylabel('pressure [mbar]')
            if row == len(cases) - 1:
                axes.set_xlabel('time from the peak [ms]')
            if row == 0 and k == 0:
                axes.legend(loc = 'upper left', fontsize = 7)
    figure.tight_layout()
    save(figure, options.out, 'pm30d_impacts.png')

def framesFigure(options: argparse.Namespace) -> None:

    '''The fluid near the sensor around each impact, colored by speed, one figure per case with a frames file.'''

    if options.frames is None:
        print('frames: no --frames folder, figures skipped')
        return
    colormap = palette.colormap('ocean')
    for case in caseLabels:
        path = options.frames / f'{case}_{options.framesCells}.npz'
        if not path.exists():
            continue
        spec = test10.reference['cases'][case]
        data = np.load(path)
        frameTimes = np.array(data['times'])
        spacing = float(data['spacing'])
        record = readRecord(f'test10_{case}_{options.framesCells}' + (f'_{options.tag}' if options.tag else ''))
        roll = sphericTest10.loadRecord(case)
        x0, x1, y0, y1 = frameBoxes['lateral' if case.startswith('lateral') else 'roof']
        sensor = sensors[spec['sensor']][0]
        # Each row's center: the particles' impact nearest the measured one in time where the frames reach it
        # (they are kept within 0.1 s of the measured impacts), else the measured time
        centers, ownCenter = [], []
        for measuredTime in spec['impactTimes']:
            index = test10.nearestImpact(record, measuredTime, spec['period']) if record is not None else None
            own = record['impactTimes'][index] if index is not None else None
            ownCenter.append(own is not None and abs(own - measuredTime) <= 0.1)
            centers.append(own if ownCenter[-1] else measuredTime)
        # The frame nearest each wanted time, none where the file holds no frame within 6 ms of it
        chosen = []
        for center in centers:
            row = []
            for offset in frameOffsets:
                index = int(np.argmin(np.abs(frameTimes - (center + offset))))
                row.append(index if abs(frameTimes[index] - center - offset) < 0.006 else None)
            chosen.append(row)
        shownSpeeds = [data[f'f{index}'][:, 2] for row in chosen for index in row if index is not None]
        if not shownSpeeds:
            print(f'frames: {path.name} holds no frame near {case}\'s impacts, figure skipped')
            continue
        top = float(np.percentile(np.concatenate(shownSpeeds), 99.5))
        figure, grid = plt.subplots(4, 4, figsize = (figureWidth, 10.6))
        figure.subplots_adjust(left = 0.035, right = 0.9, top = 0.92, bottom = 0.02, wspace = 0.06, hspace = 0.2)
        for row, (center, indices) in enumerate(zip(centers, chosen)):
            for column, index in enumerate(indices):
                axes = grid[row, column]
                axes.set_xlim(x0, x1)
                axes.set_ylim(y0, y1)
                axes.set_aspect('equal')
                axes.set_xticks([])
                axes.set_yticks([])
                if column == 0:
                    axes.set_ylabel(f'impact {row + 1}, ' + ('particles' if ownCenter[row] else 'measured'))
                if index is None:
                    axes.text(0.5 * (x0 + x1), 0.5 * (y0 + y1), 'no frame', ha = 'center', va = 'center',
                              color = named['textMuted'])
                    continue
                frame = data[f'f{index}']
                inBox = (frame[:, 0] > x0 - spacing) & (frame[:, 0] < x1 + spacing) & \
                        (frame[:, 1] > y0 - spacing) & (frame[:, 1] < y1 + spacing)
                # Each particle drawn about one spacing across: the panel's width in points over its width in meters
                widthPoints = axes.get_position().width * figure.get_size_inches()[0] * 72.0
                size = max((spacing / (x1 - x0) * widthPoints) ** 2, 0.05)
                points = axes.scatter(frame[inBox, 0], frame[inBox, 1], c = frame[inBox, 2], s = size, cmap = colormap,
                                      vmin = 0.0, vmax = top, linewidths = 0, rasterized = True)
                axes.plot([x0, x0], [y0, y1], color = named['text'], linewidth = 1.6)
                axes.plot([x0, x1], [0.0, 0.0] if y0 == 0.0 else [tankHeight, tankHeight], color = named['text'],
                          linewidth = 1.6)
                axes.plot(*sensor, 'o', color = markerColor, markersize = 5, zorder = 5)
                angle = math.degrees(float(np.interp(frameTimes[index], roll['times'], roll['angles'])))
                axes.set_title(f't = {frameTimes[index]:.2f} s ({1000 * (frameTimes[index] - center):+.0f} ms), '
                               f'roll {angle:+.1f} deg', fontsize = 9)
        figure.colorbar(points, cax = figure.add_axes((0.915, 0.25, 0.013, 0.5)), label = 'speed [m/s]')
        figure.suptitle(f'{caseLabels[case]} at L / {options.framesCells}, in the tank\'s axes, sensor {spec["sensor"]} '
                        'marked; rows about the particles\' impact nearest the measured one, or the measured time '
                        'beyond the frames', fontsize = 11)
        save(figure, options.out, f'pm30d_frames_{case}.png')

figureMakers = {'setup': setupFigure, 'linearRoll': linearRollFigure, 'plates': platesFigure, 'records': recordsFigure,
                'peaks': peaksFigure, 'walls': wallsFigure, 'energy': energyFigure, 'surface': surfaceFigure, 'wave': waveFigure,
                'impacts': impactsFigure, 'frames': framesFigure}

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'Figures of the wall pressure records')
    parser.add_argument('figures', nargs = '*', default = [],
                        help = f'the figures to draw, of {", ".join(figureMakers)}; all by default')
    parser.add_argument('--out', type = Path, default = common.repoRoot / 'temp' / 'wallPressure')
    parser.add_argument('--tag', default = '', help = 'draw only the test 10 records of this tag, such as speed')
    parser.add_argument('--frames', type = Path, default = None, help = 'the folder holding <case>_<cells>.npz')
    parser.add_argument('--framesCells', type = int, default = test10.middleCells, help = 'the frames files\' spacing')
    arguments = parser.parse_args()
    unknown = [name for name in arguments.figures if name not in figureMakers]
    if unknown:
        parser.error(f'unknown figures {", ".join(unknown)}; choose from {", ".join(figureMakers)}')
    arguments.out.mkdir(parents = True, exist_ok = True)
    plt.rcParams.update(palette.matplotlibStyle())
    for name in arguments.figures or figureMakers:
        figureMakers[name](arguments)
