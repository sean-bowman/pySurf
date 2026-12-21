# -- Item 22b: a block rising in the bed against Hammack (1973) -- #

'''

The boundary element model's moving bed (`BemSolver.moveBed` with `waveMakers.BlockBedMotion`) run
as Hammack's (1973) tsunami generator: a block of the bed b wide beside the tank's end wall (the
plane of symmetry of his block) rising as zeta_0 (1 - exp(-alpha t)), alpha = 1.11 / t_c (his eq.
18), in water of uniform depth h = 1 m, b / h = 12.2. The surface is read at gauges every step; t'
is t (g/h)^(1/2). The far wall stands far enough that nothing it sends back reaches a gauge within
the record, at the long-wave speed.

Linear theory, Hammack's eq. 22 integrated numerically (`linearSurface`):

    eta(x, t) = (2 zeta_0 / pi) int_0^inf cos(kx) sin(kb) / (k cosh kh) alpha^2 / (alpha^2 + omega^2)
                (cos(omega t) + (omega / alpha) sin(omega t) - exp(-alpha t)) dk,    omega^2 = g k tanh kh

checked first against the linear curves of his figures 5a and 6a and of figure 7a (`checkLinearTheory`).
Figure 7a's linear curves read 2 to 8 percent under the integral, under figures 5a and 6a, and under
Hammack's text (the impulsive surface at zeta_0 at x = 0 and zeta_0 / 2 at x = b); its measured curves
share those axes, so each experiment record also gives the measured peak scaled by the integral over
figure 7a's own linear curve, a reading beside the criterion.

Cases (b / h = 12.2; the time-size ratio t_c (gh)^(1/2) / b):

    impulsive       zeta_0 / h 0.2, ratio 0.069, gauges x = 0 and b, record t' 50 (figure 7a)
    transitional    zeta_0 / h 0.1, ratio 0.39, the same gauges and record
    creeping        zeta_0 / h 0.3, ratio 8.70, the same gauges, record t' 200
    downstream      zeta_0 / h 0.1, ratio 0.148, gauges at (x - b) / h = 0 and 20 (figure 10a), record
                    t' 80
    farField        the downstream case with gauges at (x - b) / h = 0, 20, 180 and 400, record t' 540,
                    at h/4: a reading
    linear*         the impulsive, transitional and creeping motions at zeta_0 / h = 0.01

Criteria, set before the runs (2026-12-14; particle methods roadmap, item 22b): (i) linear limit,
the linear cases at x = 0 and b within 0.02 zeta_0 of eq. 22 at the peak and 0.03 zeta_0 rms over
the record; (ii) experiment, the leading wave's peak within 10 percent of the measured at x = 0 and b
(figure 7a's three motions) and at (x - b) / h = 0 and 20 (figure 10a), digitized in
reference/hammack1973.json before the runs; (iii) resolution, halving the surface spacing moves those
peaks by under 2 percent. Readings without criteria: the soliton train at (x - b) / h = 180 and 400,
where viscosity took about 57 percent of the leading soliton's height in the 5 cm tank by Hammack's
estimate; record shapes and arrival times.

    python hammackBlock.py check                      the linear integration against figure 7a
    python hammackBlock.py <case> [--spacing 0.1]     one run; writes results/hammackBlock_<case>_<spacing>.json

Sean Bowman [12/14/2026]

'''

import argparse
import json
import math
import sys
import time as timeModule
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1] / 'src'))

from pysurf import constants  # noqa: E402
from pysurf.bathymetry import Bathymetry  # noqa: E402
from pysurf.bemSolver import BemConfig, BemSolver  # noqa: E402
from pysurf.waveMakers import BlockBedMotion  # noqa: E402

resultsDir = here / 'results'
reference = json.loads((here / 'reference' / 'hammack1973.json').read_text(encoding = 'utf-8'))
depth, gravity, blockWidth = 1.0, constants.gravity, 12.2           # [m], [m/s^2], b [m] at h = 1 m

cases = {
    'impulsive':    {'rise': 0.2, 'ratio': 0.069, 'offsets': [None, 0.0], 'record': 50.0, 'spacing': 0.1},
    'transitional': {'rise': 0.1, 'ratio': 0.39, 'offsets': [None, 0.0], 'record': 50.0, 'spacing': 0.1},
    'creeping':     {'rise': 0.3, 'ratio': 8.70, 'offsets': [None, 0.0], 'record': 200.0, 'spacing': 0.2},
    'downstream':   {'rise': 0.1, 'ratio': 0.148, 'offsets': [0.0, 20.0], 'record': 80.0, 'spacing': 0.1},
    'farField':     {'rise': 0.1, 'ratio': 0.148, 'offsets': [0.0, 20.0, 180.0, 400.0], 'record': 540.0, 'spacing': 0.25},
}
for name in ('impulsive', 'transitional', 'creeping'):
    cases[f'linear{name.capitalize()}'] = dict(cases[name], rise = 0.01)

def gaugePositions(offsets: list) -> np.ndarray:
    '''Gauge x [m]: None is the wall at x = 0, a number is (x - b) / h.'''
    return np.array([0.0 if offset is None else blockWidth + offset * depth for offset in offsets])

def linearSurface(x: np.ndarray, t: np.ndarray, rise: float, characteristicTime: float, halfWidth: float = blockWidth,
                  waveDepth: float = depth, g: float = gravity, kMax: float = 60.0, steps: int = 120001) -> np.ndarray:

    '''

    Hammack's (1973) eq. 22, the linear surface over an exponential block uplift, by Simpson's rule in
    k on a uniform grid to kMax / h, where 1 / cosh(kh) has fallen below 1e-25. Returns eta [m] shaped
    (len(t), len(x)).

    '''

    alpha = 1.11 / characteristicTime
    k = np.linspace(0.0, kMax / waveDepth, steps)
    k[0] = 1e-12
    omega = np.sqrt(g * k * np.tanh(k * waveDepth))
    weights = np.full(steps, 2.0)
    weights[1::2] = 4.0
    weights[[0, -1]] = 1.0
    weights *= (k[1] - 0.0) / 3.0
    spectral = (np.sin(k * halfWidth) / (k * np.cosh(k * waveDepth)) * alpha**2 / (alpha**2 + omega**2)) * weights
    result = np.empty((len(t), len(x)))
    for row, time in enumerate(np.atleast_1d(t)):
        timePart = np.cos(omega * time) + omega / alpha * np.sin(omega * time) - math.exp(-alpha * time)
        result[row] = (np.cos(np.outer(x, k)) @ (spectral * timePart))
    return 2.0 * rise / math.pi * result

def caseTimes(case: str) -> tuple[float, np.ndarray]:
    '''The characteristic time t_c [s] and the record's times [s], every 0.1 t'.'''
    settings = cases[case]
    characteristicTime = settings['ratio'] * blockWidth / math.sqrt(gravity * depth)
    scale = math.sqrt(depth / gravity)
    return characteristicTime, np.arange(0.0, settings['record'] + 1e-9, 0.1) * scale

def linearPeaks(ratio: float, record: float = 400.0) -> tuple[float, float]:
    '''The linear peak eta / zeta_0 at x = 0 and x = b for a time-size ratio, over t' to `record`.'''
    characteristicTime = ratio * blockWidth / math.sqrt(gravity * depth)
    times = np.arange(0.0, record, 0.1) * math.sqrt(depth / gravity)
    eta = linearSurface(gaugePositions([None, 0.0]), times, 1.0, characteristicTime)
    return float(eta[:, 0].max()), float(eta[:, 1].max())

def checkLinearTheory() -> dict:

    '''

    The integration against Hammack's linear curves for b / h = 12.2: figures 5a (x = 0) and 6a (x = b),
    and figure 7a's three motions. Writes results/hammackBlock_linearCheck.json.

    '''

    record = {'figures5a6a': [], 'figure7a': {}}
    for gauge, column in (('x0', 0), ('xb', 1)):
        for ratio, digitized in reference['figures5a6a'][gauge].items():
            value = linearPeaks(float(ratio))[column]
            record['figures5a6a'].append({'gauge': gauge, 'ratio': float(ratio), 'integrated': value, 'digitized': digitized,
                                          'difference': value / digitized - 1.0})
            print(f'figure {5 if gauge == "x0" else 6}a, ratio {ratio}: {value:.4f} against {digitized} '
                  f'({100 * (value / digitized - 1):+.1f} percent)', flush = True)
    for case in ('impulsive', 'transitional', 'creeping'):
        x0, xb = linearPeaks(cases[case]['ratio'], cases[case]['record'])
        digitized = reference['figure7a'][case]['linear']
        record['figure7a'][case] = {'x0': x0, 'xb': xb, 'digitized': digitized}
        print(f"figure 7a {case}: x = 0 {x0:.3f} against {digitized['x0']}, x = b {xb:.3f} against {digitized['xb']}", flush = True)
    resultsDir.mkdir(parents = True, exist_ok = True)
    (resultsDir / 'hammackBlock_linearCheck.json').write_text(json.dumps(record, indent = 1), encoding = 'utf-8', newline = '\n')
    return record

def run(case: str, spacing: float | None = None) -> dict:

    '''One run of a case at a surface spacing [m] (the case's own by default); the bed at twice it.'''

    settings = cases[case]
    spacing = settings['spacing'] if spacing is None else spacing
    characteristicTime, times = caseTimes(case)
    gauges = gaugePositions(settings['offsets'])
    scale = math.sqrt(depth / gravity)
    # The far wall: anything it sends back at the long-wave speed reaches the farthest gauge after the record
    length = 0.5 * (settings['record'] + blockWidth + gauges.max()) + 5.0 * depth
    length = math.ceil(length / (2.0 * spacing)) * 2.0 * spacing
    config = BemConfig(surfaceSpacing = spacing, crestSpacing = spacing, crestBehind = 0.0, crestAhead = 0.0,
                       transition = 1.0, bedSpacing = 2.0 * spacing)
    solver = BemSolver(Bathymetry([0.0, length], [0.0, 0.0], stillWaterLevel = depth), config)
    x = np.linspace(0.0, length, int(round(length / spacing)) + 1)
    solver.setSurface(np.column_stack([x, np.full_like(x, depth)]), np.zeros_like(x), regrid = False)
    block = BlockBedMotion(blockWidth, settings['rise'] * depth, characteristicTime)
    solver.moveBed(block)

    stamps, readings, worstVolume = [0.0], [np.zeros(len(gauges))], 0.0
    started = timeModule.perf_counter()
    nextReport = 0.0
    while solver.time < times[-1]:
        solver.step(maxTimeStep = times[-1] - solver.time)
        stamps.append(solver.time)
        readings.append(np.interp(gauges, solver.surface[:, 0], solver.surface[:, 1]) - depth)
        worstVolume = max(worstVolume, abs(solver.volume() - block.displacedArea(solver.time)))
        if solver.time / scale >= nextReport:
            print(f"{case} at {spacing} h: t' {solver.time / scale:6.1f} of {settings['record']:.0f}, "
                  f'{len(solver.surface)} surface nodes, {timeModule.perf_counter() - started:.0f} s', flush = True)
            nextReport += settings['record'] / 10.0
    stamps, readings = np.array(stamps), np.array(readings)
    # Every 0.1 t' by linear interpolation between steps, a few hundredths of t' apart
    series = np.column_stack([np.interp(times, stamps, readings[:, j]) for j in range(len(gauges))])
    # A peak counts only before anything the far wall sends back could reach its gauge: the tank's length allows
    # for the long-wave speed, a soliton of 0.1 h travels about 5 percent faster, so 1.1 (gh)^(1/2) bounds it
    reflected = (2.0 * length - blockWidth - gauges) / (1.1 * math.sqrt(gravity * depth))       # [s]
    clear = times[:, None] < reflected[None, :]
    peaks = np.where(clear, series, -np.inf).max(axis = 0)

    result = {'case': case, 'spacing': spacing, 'bedSpacing': 2.0 * spacing, 'length': length, 'rise': settings['rise'],
              'timeSizeRatio': settings['ratio'], 'characteristicTime': characteristicTime, 'gauges': gauges.tolist(),
              'offsets': settings['offsets'], 'times': (times / scale).tolist(), 'eta': (series / depth).tolist(),
              'peaks': (peaks / depth).tolist(), 'peakTimes': (times[np.argmax(np.where(clear, series, -np.inf), axis = 0)] / scale).tolist(),
              'reflectionFrom': (reflected / scale).tolist(),
              'volumeError': worstVolume / (blockWidth * settings['rise'] * depth), 'steps': solver.steps,
              'wallTime': timeModule.perf_counter() - started}

    if case.startswith('linear'):
        linear = linearSurface(gauges, times, settings['rise'] * depth, characteristicTime)
        difference = (series - linear) / (settings['rise'] * depth)
        result['linearPeaks'] = (linear.max(axis = 0) / depth).tolist()
        result['peakError'] = ((peaks - linear.max(axis = 0)) / (settings['rise'] * depth)).tolist()
        result['rmsError'] = np.sqrt(np.mean(difference**2, axis = 0)).tolist()
        result['passes'] = bool(np.all(np.abs(result['peakError']) <= 0.02) and np.all(np.array(result['rmsError']) <= 0.03))
        print(f"{case} at {spacing} h: peak error {np.round(result['peakError'], 4).tolist()} zeta_0 (band 0.02), rms "
              f"{np.round(result['rmsError'], 4).tolist()} (band 0.03); {'pass' if result['passes'] else 'FAIL'}", flush = True)
    elif case in ('impulsive', 'transitional', 'creeping'):
        measured = reference['figure7a'][case]['measured']
        relative = peaks / (settings['rise'] * depth)
        result['measured'] = [measured['x0'], measured['xb']]
        result['peakRatio'] = relative.tolist()
        result['error'] = (relative / np.array(result['measured']) - 1.0).tolist()
        result['passes'] = bool(np.all(np.abs(result['error']) <= 0.10))
        # A reading: the measured scaled by eq. 22 over figure 7a's own linear curve, for its axes reading low
        figureLinear = reference['figure7a'][case]['linear']
        exact = linearPeaks(settings['ratio'], settings['record'])
        result['measuredScaled'] = [measured['x0'] * exact[0] / figureLinear['x0'], measured['xb'] * exact[1] / figureLinear['xb']]
        result['errorScaled'] = (relative / np.array(result['measuredScaled']) - 1.0).tolist()
        print(f"{case} at {spacing} h: peaks {np.round(relative, 4).tolist()} zeta_0 against {result['measured']} "
              f"({np.round(100 * np.array(result['error']), 1).tolist()} percent, band 10); "
              f"{'pass' if result['passes'] else 'FAIL'}", flush = True)
    else:
        peaksMeasured = reference['figure10a']['peaks']
        result['measured'] = [peaksMeasured[str(int(offset))] for offset in settings['offsets']]
        result['error'] = (peaks / depth / np.array(result['measured']) - 1.0).tolist()
        judged = [j for j, offset in enumerate(settings['offsets']) if offset in (0.0, 20.0)]
        result['passes'] = bool(np.all(np.abs(np.array(result['error'])[judged]) <= 0.10)) if case == 'downstream' else None
        print(f"{case} at {spacing} h: peaks {np.round(peaks / depth, 4).tolist()} h against {result['measured']} "
              f"({np.round(100 * np.array(result['error']), 1).tolist()} percent)", flush = True)

    resultsDir.mkdir(parents = True, exist_ok = True)
    (resultsDir / f'hammackBlock_{case}_{spacing:g}.json').write_text(json.dumps(result, indent = 1), encoding = 'utf-8',
                                                                     newline = '\n')
    return result

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = "A block rising in the bed against Hammack (1973).")
    parser.add_argument('case', choices = ['check'] + list(cases))
    parser.add_argument('--spacing', type = float, default = None)
    arguments = parser.parse_args()
    if arguments.case == 'check':
        checkLinearTheory()
    else:
        run(arguments.case, arguments.spacing)
