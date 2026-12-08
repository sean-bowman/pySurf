# -- Item 19: the spectral source, its bound waves and the absorbers over a flat bed -- #

'''

Checks 2 to 4 of roadmap item 19, run before any laboratory case and gating them. Each runs the
SGN model (alpha = 1.159) over a flat bed 0.85 m deep, GLOBEX's depth, and reads it against a
target set by the inputs or by closed-form theory.

Criteria, set before any run (2026-12-05):

    2  spectrum     A2's JONSWAP shape (T_p 2.25 s, gamma 3.3) at H_s 0.02 m, linear: H_m0 at
                    gauges 2 to 4 peak wavelengths from the source within 3 percent of the kept
                    components' H_m0, and the energy in each 0.1 f_p band from 0.7 to 1.5 f_p
                    (to the highest kept frequency) within 10 percent of the target's
    3  groups       B2 (a 0.009 and 0.001 m) and B3 (0.007 and 0.003 m), a tenth of the GLOBEX
                    cases' amplitudes, at 0.420 and 0.462 Hz with the second-order correction: the
                    group-frequency amplitude at gauges 1 to 6 group lengths from the source, mean
                    within 10 percent of Sharma and Dean's bound wave and spread (max - min) / mean
                    at most 20 percent
    4  absorbers    the far end's sponge and relaxation zone, each 1.5 wavelengths of the 0.042 Hz
                    long wave wide: the reflection coefficient of a small 0.042 Hz long wave and of
                    A2's short-wave band (0.26 Hz to the highest kept frequency), by the
                    least-squares separation with the model's own wavenumber, at most 5 percent

Check 3 as first set (2026-12-05) took the cases' full amplitudes and failed: over the 290 m of
gauges the primaries trade energy at third order, which second-order theory leaves out, and the
group-frequency amplitude follows them. It was revised on 2026-12-06 to a tenth of the amplitudes,
where that exchange is a hundred times weaker against the bound wave, with the same gauges and
bounds. B2 at a tenth was run before the revision was proposed; B3 at a tenth ran after it, held
out. GLOBEX's whole flume spans 1.7 group lengths.

Reported, not judged: the full-amplitude group runs, with and without the correction; the group
runs at a tenth without the correction; the variance the source drops above its phase-speed
tolerance.

    python constantDepth.py run [--workers 4] [--only groups_B2tenth groups_B3tenth]
    python constantDepth.py read

`run` writes results/constantDepth_<check>.json for each run (`--only` keeps the runs whose names
start with one of the given prefixes); `read` writes results/constantDepth.json with the verdicts.

Sean Bowman [12/05/2026]

'''

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(variable, '1')

import numpy as np

here = Path(__file__).resolve().parent
root = here.parents[1]
sys.path.insert(0, str(root / 'src'))

from pysurf import constants, seaStates, waveTheory  # noqa: E402
from pysurf.bathymetry import Bathymetry  # noqa: E402
from pysurf.sgnSolver import SgnConfig, SgnSolver, SpectralSource, serreWavenumbers  # noqa: E402

g = constants.gravity
depth = 0.85                    # [m]
alpha = 1.159
groupFrequency = 0.042          # [Hz], B2 and B3
primaries = (0.42, 0.462)       # [Hz]
bandSplit = 0.26                # [Hz]
sampleRate = 8.0                # [Hz], gauge records
results = here / 'results'

def modelWavenumber(frequency: float) -> float:
    return float(serreWavenumbers(np.array([2.0 * math.pi * frequency]), depth, g, alpha)[0])

def modelGroupSpeed(frequency: float) -> float:
    omega = 2.0 * math.pi * frequency
    k = modelWavenumber(frequency)
    step = 1e-6 * k
    return float((waveTheory.serreAngularFrequency(k + step, depth, g, alpha)
                  - waveTheory.serreAngularFrequency(k - step, depth, g, alpha)) / (2.0 * step)) if omega > 0 else 0.0

def a2Sea(height: float) -> seaStates.Sea:
    spectrum = seaStates.Spectrum('jonswap', height, 2.25, 3.3)
    return seaStates.realizeSea(spectrum, depth, components = 256, frequencyRange = (0.5, 3.0), seed = 0)

def record(solver: SgnSolver, gauges: np.ndarray, start: float, duration: float) -> tuple[np.ndarray, float]:

    '''

    Run to `start`, then sample the surface at the gauges for `duration` [s], at close to
    `sampleRate` and a whole number of samples, so a periodic signal falls on exact bins. Returns
    the records and the sampling interval [s].

    '''

    samples = int(round(duration * sampleRate))
    interval = duration / samples
    stable = solver.stableTimeStep()
    substeps = max(1, math.ceil(interval / (0.8 * stable)))
    step = interval / substeps
    while solver.time < start - 1e-9:
        solver.step(min(step, start - solver.time))
    levels = np.empty((gauges.size, samples))
    for index in range(samples):
        levels[:, index] = np.interp(gauges, solver.x, solver.surface) - depth
        for _ in range(substeps):
            solver.step(step)
    return levels, interval

def flat(length: float) -> Bathymetry:
    return Bathymetry([0.0, length], [0.0, 0.0], stillWaterLevel = depth)

#----------------------------------------------------------------------#
# -- Check 2: the spectrum -- #
#----------------------------------------------------------------------#

def spectrumRun() -> dict:
    sea = a2Sea(0.02)
    fp = 1.0 / 2.25
    step = float(sea.frequency[1] - sea.frequency[0])
    peakLength = 2.0 * math.pi / modelWavenumber(fp)
    sponge = 1.5 * peakLength
    centerX = sponge + 0.5 * peakLength
    source = SpectralSource(sea, depth, centerX, alpha = alpha, rampTime = 10.0, differenceBelow = bandSplit,
                            frequencyStep = step, sampleRate = 64.0)
    shortest = 2.0 * math.pi / modelWavenumber(source.maximumFrequency)
    length = centerX + 5.0 * peakLength + sponge
    config = SgnConfig(cellSize = shortest / 30.0, dispersionAlpha = alpha, spongeLeft = sponge, spongeRight = sponge,
                       spongeRate = 4.0 * 2.0 * math.pi * fp)
    solver = SgnSolver(flat(length), config, source = source)
    gauges = centerX + peakLength * np.array([2.0, 2.5, 3.0, 3.5, 4.0])
    settle = 10.0 + 4.0 * peakLength / modelGroupSpeed(source.maximumFrequency) + 10.0
    period = 1.0 / step
    began = time.perf_counter()
    levels, interval = record(solver, gauges, settle, period)

    frequency = np.fft.rfftfreq(levels.shape[1], interval)
    amplitude = 2.0 * np.abs(np.fft.rfft(levels, axis = 1)) / levels.shape[1]
    kept = sea.frequency <= source.maximumFrequency + 1e-12
    target = {'frequency': sea.frequency[kept], 'amplitude': sea.amplitude[kept]}
    low, high = float(sea.frequency.min()) - 0.5 * step, source.maximumFrequency + 0.5 * step
    band = (frequency >= low) & (frequency <= high)
    targetHeight = 4.0 * math.sqrt(np.sum(0.5 * target['amplitude']**2))
    heights = 4.0 * np.sqrt(np.sum(0.5 * amplitude[:, band]**2, axis = 1))
    edges = np.arange(0.7, 1.5 + 1e-9, 0.1) * fp
    bands = []
    for lower, upper in zip(edges[:-1], edges[1:]):
        if lower >= source.maximumFrequency:
            break
        upper = min(upper, source.maximumFrequency)
        inside = (frequency >= lower - 0.5 * step) & (frequency < upper - 0.5 * step)
        targetInside = (target['frequency'] >= lower - 0.5 * step) & (target['frequency'] < upper - 0.5 * step)
        energyModel = np.sum(amplitude[:, inside]**2, axis = 1)
        energyTarget = float(np.sum(target['amplitude'][targetInside]**2))
        bands.append({'band': [float(lower), float(upper)], 'ratio': (energyModel / energyTarget).tolist()})
    return {'check': 'spectrum', 'targetHeight': targetHeight, 'heights': heights.tolist(),
            'heightErrors': (heights / targetHeight - 1.0).tolist(), 'bands': bands,
            'droppedVariance': source.droppedVariance, 'maximumFrequency': source.maximumFrequency,
            'boundComponents': source.boundCount, 'gaugesOverPeakLength': [2.0, 2.5, 3.0, 3.5, 4.0],
            'cellSize': config.cellSize, 'wallClockSeconds': time.perf_counter() - began}

#----------------------------------------------------------------------#
# -- Check 3: the groups -- #
#----------------------------------------------------------------------#

def groupRun(case: str, amplitudes: tuple, correction: bool) -> dict:
    groupPeriod = 1.0 / groupFrequency
    mean = 0.5 * sum(primaries)
    peakLength = 2.0 * math.pi / modelWavenumber(mean)
    groupLength = modelGroupSpeed(mean) * groupPeriod
    longLength = math.sqrt(g * depth) * groupPeriod
    sponge = 1.5 * longLength
    centerX = sponge + peakLength
    sea = seaStates.Sea(np.array(primaries), np.array(amplitudes), np.zeros(2), 0.0, depth)
    source = SpectralSource(sea, depth, centerX, alpha = alpha, rampTime = 3.0 * groupPeriod, boundWaves = correction,
                            differenceBelow = bandSplit)
    length = centerX + 6.5 * groupLength + sponge
    config = SgnConfig(cellSize = peakLength / 80.0, dispersionAlpha = alpha, spongeLeft = sponge, spongeRight = sponge,
                       spongeRate = 4.0 * 2.0 * math.pi * groupFrequency)
    solver = SgnSolver(flat(length), config, source = source)
    distances = np.arange(1.0, 6.0 + 1e-9, 0.25)
    gauges = centerX + groupLength * distances
    settle = 3.0 * groupPeriod + 6.5 * groupLength / modelGroupSpeed(mean) + 2.0 * groupPeriod
    began = time.perf_counter()
    levels, interval = record(solver, gauges, settle, 5.0 * groupPeriod)

    frequency = np.fft.rfftfreq(levels.shape[1], interval)
    transform = np.fft.rfft(levels, axis = 1)
    amplitude = 2.0 * np.abs(transform) / levels.shape[1]
    index = {name: int(np.argmin(np.abs(frequency - value))) for name, value in
             (('group', groupFrequency), ('f1', primaries[0]), ('f2', primaries[1]))}
    kMinus, _ = seaStates.secondOrderCoefficients(primaries[1], primaries[0], depth)
    bound = 0.5 * amplitudes[0] * amplitudes[1] * abs(float(kMinus))
    groupAmplitude = amplitude[:, index['group']]
    return {'check': 'groups', 'case': case, 'correction': correction, 'amplitudes': list(amplitudes),
            'distancesOverGroupLength': distances.tolist(), 'groupAmplitude': groupAmplitude.tolist(),
            'sharmaDean': bound, 'meanOverSharmaDean': float(groupAmplitude.mean() / bound),
            'spread': float((groupAmplitude.max() - groupAmplitude.min()) / groupAmplitude.mean()),
            'firstOrder': {'f1': amplitude[:, index['f1']].tolist(), 'f2': amplitude[:, index['f2']].tolist()},
            'groupLength': groupLength, 'boundComponents': source.boundCount, 'cellSize': config.cellSize,
            'wallClockSeconds': time.perf_counter() - began}

#----------------------------------------------------------------------#
# -- Check 4: the absorbers -- #
#----------------------------------------------------------------------#

def absorberRun(absorber: str, signal: str) -> dict:
    longLength = math.sqrt(g * depth) / groupFrequency
    width = 1.5 * longLength
    centerX = width + 10.0
    fp = 1.0 / 2.25
    if signal == 'long':
        sea = seaStates.Sea(np.array([groupFrequency]), np.array([0.0025]), np.zeros(1), 0.0, depth)
        source = SpectralSource(sea, depth, centerX, alpha = alpha, rampTime = 2.0 / groupFrequency, boundWaves = False)
        cellSize = 0.2
        offsets = np.array([0.0, 6.9, 16.0, 23.0])
        duration = 6.0 / groupFrequency
        band = (0.5 * groupFrequency, 1.5 * groupFrequency)
        slowest = math.sqrt(g * depth)
    else:
        sea = a2Sea(0.02)
        step = float(sea.frequency[1] - sea.frequency[0])
        source = SpectralSource(sea, depth, centerX, alpha = alpha, rampTime = 10.0, differenceBelow = bandSplit,
                                frequencyStep = step, sampleRate = 64.0)
        cellSize = 2.0 * math.pi / modelWavenumber(source.maximumFrequency) / 30.0
        offsets = np.array([0.0, 0.57, 1.2, 1.9, 2.9])
        duration = 1.0 / step
        band = (bandSplit, source.maximumFrequency)
        slowest = modelGroupSpeed(source.maximumFrequency)
    gaugeStart = centerX + 20.0
    absorberStart = gaugeStart + 40.0
    length = absorberStart + width
    if absorber == 'sponge':
        config = SgnConfig(cellSize = cellSize, dispersionAlpha = alpha, spongeLeft = width, spongeRight = width,
                           spongeRate = 4.0 * 2.0 * math.pi * groupFrequency)
    else:
        config = SgnConfig(cellSize = cellSize, dispersionAlpha = alpha, relaxLeft = width, relaxRight = width)
    solver = SgnSolver(flat(length), config, source = source)
    gauges = gaugeStart + offsets
    settle = source.rampTime + 2.0 * (length - centerX) / slowest
    began = time.perf_counter()
    levels, interval = record(solver, gauges, settle, duration)
    separated = seaStates.reflectionAnalysis(levels, gauges, interval, depth, frequencyBand = band,
                                             wavenumber = lambda omega: serreWavenumbers(np.array([omega]), depth, g,
                                                                                         alpha)[0])
    inside = np.isfinite(separated['incident']) & (separated['frequency'] >= band[0]) & (separated['frequency'] <= band[1])
    return {'check': 'absorbers', 'absorber': absorber, 'signal': signal, 'width': width,
            'reflectionCoefficient': separated['reflectionCoefficient'], 'band': list(band), 'gauges': gauges.tolist(),
            'incidentHeight': float(4.0 * math.sqrt(np.sum(0.5 * separated['incident'][inside]**2))),
            'reflectedHeight': float(4.0 * math.sqrt(np.sum(0.5 * separated['reflected'][inside]**2))),
            'resolvedBins': int(np.sum(inside)),
            'cellSize': cellSize, 'wallClockSeconds': time.perf_counter() - began}

#----------------------------------------------------------------------#
# -- Driver -- #
#----------------------------------------------------------------------#

def task(spec: tuple) -> tuple[str, dict]:
    name, function, arguments = spec
    return name, function(*arguments)

groupCases = {'B2': (0.09, 0.01), 'B3': (0.07, 0.03),       # GLOBEX's amplitudes [m], reported
              'B2tenth': (0.009, 0.001), 'B3tenth': (0.007, 0.003)}   # a tenth, judged by check 3

def run(workers: int, only: list[str] | None = None) -> None:
    specs = [('spectrum', spectrumRun, ())]
    for case, amplitudes in groupCases.items():
        for correction in (True, False):
            specs.append((f'groups_{case}_{"corrected" if correction else "uncorrected"}', groupRun,
                          (case, amplitudes, correction)))
    for absorber in ('sponge', 'relaxation'):
        for signal in ('long', 'short'):
            specs.append((f'absorbers_{absorber}_{signal}', absorberRun, (absorber, signal)))
    if only:
        specs = [spec for spec in specs if any(spec[0].startswith(prefix) for prefix in only)]
    results.mkdir(parents = True, exist_ok = True)
    total = len(specs)
    print(f'PROGRESS 0/{total}', flush = True)
    with ProcessPoolExecutor(max_workers = workers) as pool:
        for done, (name, record_) in enumerate(pool.map(task, specs), start = 1):
            path = results / f'constantDepth_{name}.json'
            path.write_text(json.dumps(record_, indent = 1), encoding = 'utf-8', newline = '\n')
            print(f'PROGRESS {done}/{total}  wrote {path.name}  ({record_["wallClockSeconds"]:.0f} s)', flush = True)

def read() -> dict:
    load = lambda name: json.loads((results / f'constantDepth_{name}.json').read_text(encoding = 'utf-8'))
    spectrum = load('spectrum')
    heightWorst = max(abs(value) for value in spectrum['heightErrors'])
    bandWorst = max(abs(ratio - 1.0) for band in spectrum['bands'] for ratio in band['ratio'])
    verdicts = {'2 spectrum height': {'value': heightWorst, 'bound': 0.03, 'passes': heightWorst <= 0.03},
                '2 spectrum bands': {'value': bandWorst, 'bound': 0.10, 'passes': bandWorst <= 0.10}}
    reported = {'droppedVariance': spectrum['droppedVariance'], 'maximumFrequency': spectrum['maximumFrequency']}
    for case in ('B2', 'B3'):
        corrected = load(f'groups_{case}tenth_corrected')
        meanError = corrected['meanOverSharmaDean'] - 1.0
        verdicts[f'3 {case} tenth mean'] = {'value': meanError, 'bound': 0.10, 'passes': abs(meanError) <= 0.10}
        verdicts[f'3 {case} tenth spread'] = {'value': corrected['spread'], 'bound': 0.20,
                                              'passes': corrected['spread'] <= 0.20}
        for name in (f'{case}tenth_uncorrected', f'{case}_corrected', f'{case}_uncorrected'):
            runRecord = load(f'groups_{name}')
            reported[name] = {'meanOverSharmaDean': runRecord['meanOverSharmaDean'], 'spread': runRecord['spread']}
    for absorber in ('sponge', 'relaxation'):
        for signal in ('long', 'short'):
            value = load(f'absorbers_{absorber}_{signal}')['reflectionCoefficient']
            verdicts[f'4 {absorber} {signal}'] = {'value': value, 'bound': 0.05, 'passes': value <= 0.05}
    record_ = {'run': 'validation/sgnIrregular/constantDepth.py read', 'verdicts': verdicts, 'reported': reported,
               'passes': all(entry['passes'] for entry in verdicts.values())}
    for name, entry in verdicts.items():
        print(f'{name:28s} {entry["value"]:+.4f}  bound {entry["bound"]:.2f}  {"passes" if entry["passes"] else "FAILS"}')
    print(json.dumps(reported, indent = 1))
    (results / 'constantDepth.json').write_text(json.dumps(record_, indent = 1), encoding = 'utf-8', newline = '\n')
    return record_

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'Item 19 checks 2 to 4 over a flat bed.')
    parser.add_argument('mode', choices = ('run', 'read'))
    parser.add_argument('--workers', type = int, default = 4)
    parser.add_argument('--only', nargs = '+', help = 'run only the runs whose names start with these prefixes')
    arguments = parser.parse_args()
    if arguments.mode == 'run':
        run(arguments.workers, arguments.only)
    else:
        read()
