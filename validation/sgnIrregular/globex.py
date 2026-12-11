# -- Item 19: GLOBEX's irregular and bichromatic waves on the 1:80 beach -- #

'''

The SGN model (`sgnSolver`, alpha = 1.159, the breaking switch of Tissier et al. 2012) against the
GLOBEX flume (Ruessink et al. 2013): JONSWAP seas A1 to A3, bichromatic groups B1 to B3 and the
long wave C1 on a 1:80 concrete beach, toe at x = 16.57 m from the paddle, 0.85 m of water, gauges
at 181 positions from x = 6.96 m into the swash.

Forcing. The incident wave is separated from the measured gauges on the flat (x below 16.4 m) by
least squares on Airy's wavenumber (`seaStates.reflectionAnalysis`). Its first order drives the
spectral source (`SpectralSource`) at x = 3 m so that the model's incident wave matches it at
x_r = 6.96 m: for the A series every bin from the band split to the source's phase-speed limit,
less the bound harmonics the bins' own pairs carry (Sharma and Dean 1981, removed by fixed-point
iteration at x_r); for the B series the two primaries; for C1 its one component. The source adds
the second-order correction, so the model makes the bound long wave itself, except for C1: its
one component stands at kh 0.078 with a / (h (kh)^2) = 2.3, where the second-order harmonic
exceeds the primary and the expansion does not hold (the A and B cases stand at 0.06 or less), so
C1 runs at first order; `--secondOrder` runs it with the correction, reported. Components above
the source's phase-speed limit (1.097 Hz) are not made; each record keeps the share of the
measured incident short-wave variance above it (`droppedVariance`, A series). The analysis window
holds a whole number of group periods for B and C (4125 s for B1, 4000 s for B2 and B3, 1000 s for
C1) and 4096 s for A; the model runs 300 s before it. A sponge 200 m wide lies seaward of the
paddle; the beach runs to 0.13 m above still water.

Settled before any run (2026-12-05; roadmap item 19, which holds the reasoning):

    5  short-wave H_m0 (band split to 8 Hz) at every gauge that never goes dry, each of A1 to B3:
       mean of abs(model/measured - 1) at most 10 percent, every gauge within 20
    6  infragravity H_m0 (0.005 Hz to the split), same gauges: mean at most 20 percent, every
       gauge within 35
    7  set-up, the mean level less its value at x = 6.96 m, same gauges: mean absolute difference
       at most 2 mm
    8  C1, the source at first order: H_m0 (0.005 to 8 Hz), same gauges, mean at most 10 percent
    9  resolution: B2's means for 5 and 6 at 80 against 160 cells per peak wavelength, change at
       most 3 percent

Check 8 as first set ran C1 with the second-order correction and failed (mean 91.4 percent); it
was revised on 2026-12-06 to the source at first order, before that run's result, since the
correction lies outside second-order theory there.

The split is the paper's, 0.37 Hz for A1 and 0.26 Hz otherwise. A gauge never goes dry when its
record's minimum stands more than 3 mm above the bed (the processing sets a swash gauge's minimum
to the bed level). Judged with Manning's n = 0.013 (Chow 1959, trowel-finished concrete); the
smooth law, no friction and n = 0.017 are reported.

    python globex.py run --cases A1 A2 A3 B1 B2 B3 C1 --laws manning013 [--cells 80] [--workers 6]
    python globex.py run --cases C1 --laws manning013 --secondOrder
    python globex.py rebuild --cases ... --laws ... [--cells 80] [--secondOrder]
    python globex.py read
    python globex.py bands

`run` writes results/globex_<case>_<law>[_<cells>][_secondOrder].json and the model's gauge records to
--store (outside the repository), and prints 'PROGRESS k/1000' lines for tools/runStatus.py: the
batch's share of model time, each run's weighted by its cost. `rebuild` writes the same records
from the gauge records already in the store, without running the model; it keeps the step count
and run time of the record it replaces when its readings equal that record's, and leaves them
empty otherwise. `read` writes results/globex.json with the verdicts. `bands` writes
results/globexBands.json, reported: the B cases' infragravity waves below, at and above the group
frequency, incident and reflected on the flat and at every gauge, for the flume and for the judged
bed at each resolution whose gauges are in the store.

Sean Bowman [12/05/2026]

'''

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(variable, '1')

import numpy as np
from scipy.signal import hilbert, welch

here = Path(__file__).resolve().parent
root = here.parents[1]
sys.path.insert(0, str(root / 'src'))

from pysurf import constants, seaStates, waveTheory  # noqa: E402
from pysurf.bathymetry import Bathymetry  # noqa: E402
from pysurf.sgnSolver import SgnConfig, SgnSolver, SpectralSource, serreWavenumbers  # noqa: E402

g = constants.gravity
depth = 0.85                    # [m]
toeX = 16.57                    # [m]
beachSlope = 1.0 / 80.0
beachEndX = 95.0                # [m], 0.13 m above still water
sourceX = 3.0                   # [m]
referenceX = 6.96               # [m], the first gauge
flatGaugeLimit = 16.4           # [m]
spongeWidth = 200.0             # [m]
spinUp = 300.0                  # [s]
alpha = 1.159
modelRate = 16.0                # [Hz]
upperFrequency = 8.0            # [Hz], top of the short-wave band for both
lowerFrequency = 0.005          # [Hz]
dryMargin = 0.003               # [m]
results = here / 'results'

cases = {
    'A1': {'kind': 'irregular', 'split': 0.37, 'window': 4096.0, 'peak': 1.0 / 1.58},
    'A2': {'kind': 'irregular', 'split': 0.26, 'window': 4096.0, 'peak': 1.0 / 2.25},
    'A3': {'kind': 'irregular', 'split': 0.26, 'window': 4096.0, 'peak': 1.0 / 2.25},
    'B1': {'kind': 'bichromatic', 'split': 0.26, 'window': 4125.0, 'primaries': (6.0 / 15.0, 7.0 / 15.0)},
    'B2': {'kind': 'bichromatic', 'split': 0.26, 'window': 4000.0, 'primaries': (0.42, 0.462)},
    'B3': {'kind': 'bichromatic', 'split': 0.26, 'window': 4000.0, 'primaries': (0.42, 0.462)},
    'C1': {'kind': 'long', 'split': 0.26, 'window': 1000.0, 'frequency': 0.042, 'secondOrder': False},
}
laws = {'manning013': ('manning', 0.013), 'manning017': ('manning', 0.017), 'smooth': ('smooth', 0.0), 'none': ('none', 0.0)}
judgedLaw = 'manning013'

def usesSecondOrder(case: str, secondOrder: bool | None = None) -> bool:
    '''Whether the source carries the second-order correction: the case's own rule unless `secondOrder` overrides it.'''
    return cases[case].get('secondOrder', True) if secondOrder is None else bool(secondOrder)

def tagFor(case: str, law: str, cells: int, secondOrder: bool | None = None) -> str:
    '''A run's name: the cells per peak wavelength when not 80, and `_secondOrder` when the correction overrides the case's rule.'''
    override = usesSecondOrder(case, secondOrder) and not cases[case].get('secondOrder', True)
    return f'{case}_{law}' + ('' if cells == 80 else f'_{cells}') + ('_secondOrder' if override else '')

def bedElevation(x: np.ndarray) -> np.ndarray:
    '''The bed relative to still water [m].'''
    return -depth + np.maximum(np.asarray(x, dtype = float) - toeX, 0.0) * beachSlope

def modelWavenumber(omega: np.ndarray) -> np.ndarray:
    return serreWavenumbers(np.atleast_1d(np.asarray(omega, dtype = float)), depth, g, alpha)

def loadFlume(case: str, store: Path) -> dict:
    data = np.load(store / 'converted' / f'globex_{case}.npz')
    rate = float(data['sampleRate'])
    samples = int(round(cases[case]['window'] * rate))
    surface = data['surface'][:samples].astype(np.float64).T
    if surface.shape[1] < samples:
        raise SystemExit(f'{case}: the record holds {surface.shape[1] / rate:.0f} s, the window {cases[case]["window"]:.0f} s')
    return {'x': data['x'].astype(float), 'surface': surface, 'rate': rate}

#----------------------------------------------------------------------#
# -- Forcing -- #
#----------------------------------------------------------------------#

def incidentWave(flume: dict) -> dict:

    '''The incident wave on the flat, per frequency bin: amplitude and phase, a cos(k x - omega t + phase).'''

    flat = flume['x'] < flatGaugeLimit
    order = np.argsort(flume['x'][flat])
    positions = flume['x'][flat][order]
    records = flume['surface'][flat][order]
    separated = seaStates.reflectionAnalysis(records, positions, 1.0 / flume['rate'], depth)
    return {'frequency': separated['frequency'], 'amplitude': separated['incident'], 'phase': separated['incidentPhase'],
            'reflected': separated['reflected'], 'gauges': positions.tolist()}

def firstOrder(case: str, incident: dict, maximumFrequency: float) -> tuple[seaStates.Sea, dict]:

    '''
    The first-order components of the incident wave the source is asked to make, and what was
    removed: for the A series the share of the measured incident short-wave variance (band split to
    8 Hz) above the source's limit, which the source does not make, and the bound harmonics' share.
    The B series and C1 give the source their chosen components, all below the limit.
    '''

    spec = cases[case]
    frequency, amplitude, phase = incident['frequency'], incident['amplitude'], incident['phase']
    step = float(frequency[1])
    note = {'droppedVariance': 0.0}
    if spec['kind'] == 'irregular':
        band = (frequency >= spec['split']) & (frequency <= upperFrequency) & np.isfinite(amplitude)
        above = band & (frequency > maximumFrequency)
        note['droppedVariance'] = float(np.sum(amplitude[above]**2) / np.sum(amplitude[band]**2))
    if spec['kind'] == 'bichromatic':
        chosen = [int(round(value / step)) for value in spec['primaries']]
    elif spec['kind'] == 'long':
        chosen = [int(round(spec['frequency'] / step))]
    else:
        chosen = np.flatnonzero((frequency >= spec['split']) & (frequency <= maximumFrequency) & np.isfinite(amplitude)).tolist()
    chosen = np.array(chosen)
    f, a, e = frequency[chosen], amplitude[chosen], phase[chosen]
    if spec['kind'] == 'irregular':
        # At x_r a bound harmonic's phase is the sum of its parents' there, theta = k x_r + e: remove
        # the bound harmonics the first order carries by fixed-point iteration on the band's bins
        k = np.asarray(waveTheory.dispersionWavenumber(2.0 * math.pi * f, depth, g), dtype = float)
        measured = a * np.exp(1j * (k * referenceX + e))
        current = measured.copy()
        bins = np.rint(f / step).astype(np.int64)
        lookup = {int(value): index for index, value in enumerate(bins)}
        for _ in range(3):
            sea = seaStates.Sea(f, np.abs(current), np.angle(current), 0.0, depth, g)
            bound = seaStates.boundWaves(sea, differenceBelow = 0.0, sumBelow = maximumFrequency + 0.5 * step)
            n, m = bound.parents[:, 0], bound.parents[:, 1]
            # The pair's complex amplitude at x_r: theta_n + theta_m (phases of `current` are theta)
            contribution = bound.amplitude * np.exp(1j * (np.angle(current)[n] + np.angle(current)[m]))
            target = np.rint(bound.frequency / step).astype(np.int64)
            harmonic = np.zeros_like(current)
            inBand = np.array([value in lookup for value in target.tolist()])
            np.add.at(harmonic, np.array([lookup[value] for value in target[inBand].tolist()], dtype = np.int64),
                      contribution[inBand])
            current = measured - harmonic
        note['boundHarmonicVariance'] = float(np.sum(np.abs(harmonic)**2) / np.sum(np.abs(measured)**2))
        a, e = np.abs(current), np.angle(current) - k * referenceX
    return seaStates.Sea(f, a, e, 0.0, depth, g), note

#----------------------------------------------------------------------#
# -- Model -- #
#----------------------------------------------------------------------#

def peakFrequency(case: str) -> float:
    spec = cases[case]
    if spec['kind'] == 'bichromatic':
        return 0.5 * sum(spec['primaries'])
    if spec['kind'] == 'long':
        return 0.441
    return spec['peak']

def prepareCase(case: str, law: str, cells: int, store: Path, secondOrder: bool | None = None) -> dict:

    '''
    Everything one condition with one bed law needs before the model steps: the flume's records,
    the incident wave, the source and the model's settings. `secondOrder` overrides the case's rule
    for the source's second-order correction.
    '''

    spec = cases[case]
    correction = usesSecondOrder(case, secondOrder)
    flume = loadFlume(case, store)
    incident = incidentWave(flume)
    step = float(incident['frequency'][1])
    fp = peakFrequency(case)
    peakLength = 2.0 * math.pi / float(modelWavenumber(2.0 * math.pi * fp)[0])

    # The source's phase-speed limit, found once on a probe source
    probeFrequency = np.arange(1, int(3.0 / step)) * step
    probe = SpectralSource(seaStates.Sea(probeFrequency, np.full(probeFrequency.size, 1e-4), np.zeros(probeFrequency.size), 0.0,
                                         depth, g), depth, sourceX, alpha = alpha, peakFrequency = fp, boundWaves = False)
    sea, note = firstOrder(case, incident, probe.maximumFrequency)
    # Solver time runs spinUp ahead of the record's
    sea.phase = sea.phase + sea.omega * spinUp
    frequencyStep = step if spec['kind'] == 'irregular' else None
    # Harmonics above the phase-speed limit would be dropped by the source; leaving them out of the
    # pairs keeps a broad spectrum's pair count down
    source = SpectralSource(sea, depth, sourceX, referenceX = referenceX, alpha = alpha, peakFrequency = fp,
                            boundWaves = correction, rampTime = min(60.0, 0.5 * spinUp), differenceBelow = spec['split'],
                            sumBelow = probe.maximumFrequency + 0.5 * step, frequencyStep = frequencyStep, sampleRate = 64.0)

    friction, manning = laws[law]
    bathymetry = Bathymetry([-spongeWidth, toeX, beachEndX], [0.0, 0.0, (beachEndX - toeX) * beachSlope], stillWaterLevel = depth)
    config = SgnConfig(cellSize = peakLength / cells, dryDepth = 1e-5 * depth, dispersiveDepth = 0.05 * depth,
                       dispersionAlpha = alpha, spongeLeft = spongeWidth, spongeRate = 4.0 * 2.0 * math.pi * 0.042,
                       bedFriction = friction, manningCoefficient = manning)
    return {'flume': flume, 'incident': incident, 'sea': sea, 'note': note, 'source': source, 'bathymetry': bathymetry,
            'config': config, 'secondOrder': correction}

def caseRecord(case: str, law: str, cells: int, prepared: dict, model: np.ndarray, rate: float) -> dict:

    '''The readings of one run from its model gauges [m] sampled at `rate` [Hz].'''

    flume, sea, source = prepared['flume'], prepared['sea'], prepared['source']
    record = readCase(case, flume, model, rate)
    record.update({'case': case, 'law': law, 'cellsPerPeakWavelength': cells, 'cellSize': prepared['config'].cellSize,
                   'sourceSecondOrder': prepared['secondOrder'],
                   'source': {'components': int(sea.frequency.size), 'maximumFrequency': source.maximumFrequency,
                              'boundComponents': source.boundCount, **prepared['note']},
                   'incidentOnTheFlat': incidentReading(case, prepared['incident'], sea),
                   'modelIncidentOnTheFlat': modelIncidentReading(case, flume['x'], model, rate)})
    return record

def runCase(case: str, law: str, cells: int, store: str, progressFile: str | None = None,
            secondOrder: bool | None = None) -> dict:

    '''One condition with one bed law: build, run the window, keep the model's gauges in the store, read them.'''

    began = time.perf_counter()
    store = Path(store)
    prepared = prepareCase(case, law, cells, store, secondOrder)
    solver = SgnSolver(prepared['bathymetry'], prepared['config'], source = prepared['source'])

    gauges = prepared['flume']['x']
    window = cases[case]['window']
    samples = int(round(window * modelRate))
    interval = window / samples
    model = np.empty((gauges.size, samples), dtype = np.float32)
    nextSample, index, lastNote = spinUp, 0, time.perf_counter()
    while index < samples:
        if solver.time >= nextSample - 1e-9:
            model[:, index] = np.interp(gauges, solver.x, solver.surface) - depth
            index += 1
            nextSample = spinUp + index * interval
            continue
        solver.step(min(solver.stableTimeStep(), nextSample - solver.time))
        if progressFile and time.perf_counter() - lastNote > 20.0:
            lastNote = time.perf_counter()
            Path(progressFile).write_text(f'{solver.time:.1f}', encoding = 'utf-8')
    if progressFile:
        Path(progressFile).write_text(f'{solver.time:.1f}', encoding = 'utf-8')

    tag = tagFor(case, law, cells, secondOrder)
    (store / 'model').mkdir(parents = True, exist_ok = True)
    np.savez_compressed(store / 'model' / f'globex_{tag}.npz', surface = model, x = gauges, sampleRate = 1.0 / interval,
                        spinUp = spinUp)
    record = caseRecord(case, law, cells, prepared, model, 1.0 / interval)
    record.update({'steps': solver.steps, 'wallClockSeconds': time.perf_counter() - began})
    return record

def rebuild(caseNames: list[str], lawNames: list[str], cells: int, store: Path, secondOrder: bool | None = None) -> None:

    '''
    Write the record of each run whose model gauges are in the store, read from those gauges
    without running the model again. The step count, run time and session count of the record it
    replaces are kept when that record's readings (statistics and gauge table) equal the new ones,
    so they belong to the same gauges; otherwise they are left empty.
    '''

    results.mkdir(parents = True, exist_ok = True)
    for case in caseNames:
        for law in lawNames:
            tag = tagFor(case, law, cells, secondOrder)
            path = store / 'model' / f'globex_{tag}.npz'
            if not path.exists():
                print(f'{tag}: no model record in {path.parent}', flush = True)
                continue
            began = time.perf_counter()
            data = np.load(path)
            prepared = prepareCase(case, law, cells, store, secondOrder)
            if not np.array_equal(data['x'], prepared['flume']['x']):
                raise SystemExit(f'{tag}: the model record\'s gauges are not the flume\'s')
            record = caseRecord(case, law, cells, prepared, data['surface'], float(data['sampleRate']))
            # JSON round trip, so the comparison with the stored record sees the same floats
            record = json.loads(json.dumps(record))
            target = results / f'globex_{tag}.json'
            previous = json.loads(target.read_text(encoding = 'utf-8')) if target.exists() else {}
            same = all(previous.get(key) == record[key] for key in ('statistics', 'gauges'))
            kept = {key: previous.get(key) if same else None for key in ('steps', 'wallClockSeconds')}
            if same and 'sessions' in previous:
                kept['sessions'] = previous['sessions']
            record.update({**kept, 'rebuiltFromModelRecord': True})
            target.write_text(json.dumps(record, indent = 1), encoding = 'utf-8', newline = '\n')
            stats = record['statistics']
            print(f'{tag}: short {100 * stats["short"]["meanAbsoluteError"]:.1f} % (worst {100 * stats["short"]["worst"]:.1f}), '
                  f'IG {100 * stats["infragravity"]["meanAbsoluteError"]:.1f} % (worst {100 * stats["infragravity"]["worst"]:.1f}), '
                  f'set-up {1000 * stats["setUp"]["meanAbsoluteDifference"]:.2f} mm, rebuilt in {time.perf_counter() - began:.0f} s'
                  f'{", readings equal the record it replaces" if same else ", new readings"}', flush = True)

#----------------------------------------------------------------------#
# -- Reading -- #
#----------------------------------------------------------------------#

def bandHeights(records: np.ndarray, rate: float, split: float) -> dict:

    '''Short-wave, infragravity and total H_m0 and the mean of each record, with skewness and asymmetry of the short waves.'''

    mean = records.mean(axis = 1)
    samples = records.shape[1]
    transform = np.fft.rfft(records - mean[:, None], axis = 1)
    frequency = np.fft.rfftfreq(samples, 1.0 / rate)
    variance = 2.0 * np.abs(transform)**2 / samples**2
    short = (frequency >= split) & (frequency <= upperFrequency)
    low = (frequency >= lowerFrequency) & (frequency < split)
    total = (frequency >= lowerFrequency) & (frequency <= upperFrequency)
    filtered = transform.copy()
    filtered[:, ~short] = 0.0
    wave = np.fft.irfft(filtered, n = samples, axis = 1)
    spread = np.sqrt(np.mean(wave**2, axis = 1))
    with np.errstate(invalid = 'ignore', divide = 'ignore'):
        skewness = np.mean(wave**3, axis = 1) / spread**3
        asymmetry = np.mean(np.imag(hilbert(wave, axis = 1))**3, axis = 1) / spread**3
    return {'mean': mean, 'short': 4.0 * np.sqrt(variance[:, short].sum(axis = 1)),
            'infragravity': 4.0 * np.sqrt(variance[:, low].sum(axis = 1)), 'total': 4.0 * np.sqrt(variance[:, total].sum(axis = 1)),
            'skewness': skewness, 'asymmetry': asymmetry}

def readCase(case: str, flume: dict, model: np.ndarray, modelRate_: float) -> dict:
    split = cases[case]['split']
    x = flume['x']
    measured = bandHeights(flume['surface'], flume['rate'], split)
    computed = bandHeights(model.astype(np.float64), modelRate_, split)
    wet = flume['surface'].min(axis = 1) - bedElevation(x) > dryMargin
    first = int(np.argmin(np.abs(x - referenceX)))
    setUpMeasured = measured['mean'] - measured['mean'][first]
    setUpModel = computed['mean'] - computed['mean'][first]
    def ratioStats(model_, flume_):
        error = np.abs(model_[wet] / flume_[wet] - 1.0)
        return {'meanAbsoluteError': float(error.mean()), 'worst': float(error.max()),
                'worstX': float(x[wet][int(np.argmax(error))])}
    stats = {'short': ratioStats(computed['short'], measured['short']),
             'infragravity': ratioStats(computed['infragravity'], measured['infragravity']),
             'total': ratioStats(computed['total'], measured['total']),
             'setUp': {'meanAbsoluteDifference': float(np.mean(np.abs(setUpModel[wet] - setUpMeasured[wet])))}}
    order = np.argsort(x)
    gaugeTable = {'x': x[order].tolist(), 'wet': wet[order].tolist()}
    for name, source_ in (('measured', measured), ('model', computed)):
        for key in ('short', 'infragravity', 'total', 'skewness', 'asymmetry'):
            gaugeTable[f'{name}_{key}'] = np.round(source_[key][order], 6).tolist()
    gaugeTable['measured_setUp'] = np.round(setUpMeasured[order], 6).tolist()
    gaugeTable['model_setUp'] = np.round(setUpModel[order], 6).tolist()
    return {'split': split, 'wetGauges': int(wet.sum()), 'statistics': stats, 'gauges': gaugeTable,
            'units': 'm; split [Hz]; errors as fractions'}

def incidentReading(case: str, incident: dict, sea: seaStates.Sea) -> dict:

    '''The incident group-frequency wave measured on the flat against Sharma and Dean's bound wave of the first order.'''

    spec = cases[case]
    if spec['kind'] != 'bichromatic':
        low = (incident['frequency'] >= lowerFrequency) & (incident['frequency'] < spec['split'])
        amplitude = incident['amplitude'][low]
        return {'incidentInfragravityHeight': float(4.0 * np.sqrt(np.nansum(0.5 * amplitude**2)))}
    step = float(incident['frequency'][1])
    group = spec['primaries'][1] - spec['primaries'][0]
    index = int(round(group / step))
    kMinus, _ = seaStates.secondOrderCoefficients(spec['primaries'][1], spec['primaries'][0], depth)
    bound = 0.5 * float(sea.amplitude[0]) * float(sea.amplitude[1]) * abs(float(kMinus))
    return {'groupFrequency': group, 'incident': float(incident['amplitude'][index]),
            'reflected': float(incident['reflected'][index]), 'sharmaDean': bound}

def modelIncidentReading(case: str, x: np.ndarray, model: np.ndarray, rate: float) -> dict:
    flat = x < flatGaugeLimit
    order = np.argsort(x[flat])
    separated = seaStates.reflectionAnalysis(model[flat][order].astype(np.float64), x[flat][order], 1.0 / rate, depth)
    spec = cases[case]
    if spec['kind'] != 'bichromatic':
        low = (separated['frequency'] >= lowerFrequency) & (separated['frequency'] < spec['split'])
        return {'incidentInfragravityHeight': float(4.0 * np.sqrt(np.nansum(0.5 * separated['incident'][low]**2))),
                'reflectedInfragravityHeight': float(4.0 * np.sqrt(np.nansum(0.5 * separated['reflected'][low]**2)))}
    step = float(separated['frequency'][1])
    index = int(round((spec['primaries'][1] - spec['primaries'][0]) / step))
    return {'incident': float(separated['incident'][index]), 'reflected': float(separated['reflected'][index])}

#----------------------------------------------------------------------#
# -- Infragravity Bands -- #
#----------------------------------------------------------------------#

def groupBands(case: str) -> dict:

    '''
    A bichromatic case's infragravity band in three parts around its group frequency df = f2 - f1
    [Hz]: below it (0.005 Hz to 0.7 df), at it (0.7 to 1.3 df) and above it (1.3 df to the split),
    where the harmonics of df lie.
    '''

    group = cases[case]['primaries'][1] - cases[case]['primaries'][0]
    return {'belowGroup': (lowerFrequency, 0.7 * group), 'group': (0.7 * group, 1.3 * group),
            'aboveGroup': (1.3 * group, cases[case]['split'])}

def bandReading(case: str, x: np.ndarray, records: np.ndarray, rate: float, wet: np.ndarray) -> dict:

    '''
    One set of gauge records' infragravity waves, band by band: H_m0 at every gauge; incident and
    reflected H_m0 on the flat, separated on Airy's wavenumber as the flume's forcing is; the largest
    H_m0 over the gauges that never go dry. Above the group band, also the median variance density
    at the first gauge from 400 s Hamming blocks with half overlap: where the band's energy stands
    in lines at the harmonics of df, the median reads the floor between them.
    '''

    samples = records.shape[1]
    transform = np.fft.rfft(records - records.mean(axis = 1, keepdims = True), axis = 1)
    frequency = np.fft.rfftfreq(samples, 1.0 / rate)
    variance = 2.0 * np.abs(transform)**2 / samples**2
    flat = x < flatGaugeLimit
    order = np.argsort(x[flat])
    separated = seaStates.reflectionAnalysis(records[flat][order], x[flat][order], 1.0 / rate, depth)
    reading = {}
    for name, (low, high) in groupBands(case).items():
        heights = 4.0 * np.sqrt(variance[:, (frequency >= low) & (frequency < high)].sum(axis = 1))
        inBand = (separated['frequency'] >= low) & (separated['frequency'] < high)
        largest = int(np.argmax(np.where(wet, heights, -np.inf)))
        reading[name] = {'band': [low, high],
                         'incidentOnTheFlat': float(4.0 * np.sqrt(np.nansum(0.5 * separated['incident'][inBand]**2))),
                         'reflectedOnTheFlat': float(4.0 * np.sqrt(np.nansum(0.5 * separated['reflected'][inBand]**2))),
                         'meanOnTheFlat': float(heights[flat & wet].mean()),
                         'largest': float(heights[largest]), 'largestX': float(x[largest]),
                         'heights': np.round(heights, 6).tolist()}
    first = int(np.argmin(np.abs(x - referenceX)))
    perBlock = int(round(400.0 * rate))
    blockFrequency, density = welch(records[first], fs = rate, window = 'hamming', nperseg = perBlock,
                                    noverlap = perBlock // 2)
    low, high = reading['aboveGroup']['band']
    reading['aboveGroup']['medianDensityAtFirstGauge'] = float(np.median(density[(blockFrequency >= low) & (blockFrequency < high)]))
    return reading

def bands(caseNames: list[str], store: Path) -> dict:

    '''
    The bichromatic cases' infragravity waves split by band (`bandReading`): the flume's, and the
    judged bed's at each resolution whose gauges are in the store. Reported; writes
    results/globexBands.json.
    '''

    record = {'run': 'validation/sgnIrregular/globex.py bands', 'law': judgedLaw,
              'units': 'H_m0 [m]; band edges [Hz]; density [m^2/Hz]', 'cases': {}}
    for case in caseNames:
        if cases[case]['kind'] != 'bichromatic':
            continue
        flume = loadFlume(case, store)
        x = flume['x']
        wet = flume['surface'].min(axis = 1) - bedElevation(x) > dryMargin
        entry = {'flume': bandReading(case, x, flume['surface'], flume['rate'], wet)}
        for cells in (80, 160, 320):
            path = store / 'model' / f'globex_{tagFor(case, judgedLaw, cells)}.npz'
            if path.exists():
                data = np.load(path)
                entry[f'{cells} cells'] = bandReading(case, x, data['surface'].astype(np.float64), float(data['sampleRate']), wet)
        for name in groupBands(case):
            row = '  '.join(f'{key} {1000 * value[name]["incidentOnTheFlat"]:.2f} / {1000 * value[name]["reflectedOnTheFlat"]:.2f}'
                            for key, value in entry.items())
            print(f'{case} {name:10s} incident / reflected on the flat [mm]: {row}', flush = True)
        record['cases'][case] = {'x': x.tolist(), 'wet': wet.tolist(), **entry}
    (results / 'globexBands.json').write_text(json.dumps(record, indent = 1), encoding = 'utf-8', newline = '\n')
    return record

#----------------------------------------------------------------------#
# -- Driver -- #
#----------------------------------------------------------------------#

def task(arguments: tuple) -> tuple[str, dict]:
    case, law, cells, store, progressFile, secondOrder = arguments
    return tagFor(case, law, cells, secondOrder), runCase(case, law, cells, store, progressFile, secondOrder)

def run(caseNames: list[str], lawNames: list[str], cells: int, workers: int, store: Path,
        secondOrder: bool | None = None) -> None:
    results.mkdir(parents = True, exist_ok = True)
    progressFolder = store / 'progress'
    progressFolder.mkdir(parents = True, exist_ok = True)
    jobs = []
    for case in caseNames:
        for law in lawNames:
            tag = tagFor(case, law, cells, secondOrder)
            jobs.append((case, law, cells, str(store), str(progressFolder / f'{tag}.txt'), secondOrder))
    # Work in model seconds, weighted by the cells and steps each run takes (both go as 1 / cell size)
    weights = {job: (peakLengthFor(job[0]) / job[2])**-2 for job in jobs}
    totals = {job: spinUp + cases[job[0]]['window'] for job in jobs}
    scale = sum(weights[job] * totals[job] for job in jobs)
    done = {job: 0.0 for job in jobs}
    print(f'PROGRESS 0/1000  {len(jobs)} runs on {workers} workers', flush = True)
    with ProcessPoolExecutor(max_workers = workers) as pool:
        futures = {pool.submit(task, job): job for job in jobs}
        pending = set(futures)
        while pending:
            finished = {future for future in pending if future.done()}
            for future in finished:
                job = futures[future]
                name, record = future.result()
                path = results / f'globex_{name}.json'
                path.write_text(json.dumps(record, indent = 1), encoding = 'utf-8', newline = '\n')
                done[job] = totals[job]
                stats = record['statistics']
                print(f'{name}: short {100 * stats["short"]["meanAbsoluteError"]:.1f} % (worst {100 * stats["short"]["worst"]:.1f}), '
                      f'IG {100 * stats["infragravity"]["meanAbsoluteError"]:.1f} % (worst {100 * stats["infragravity"]["worst"]:.1f}), '
                      f'set-up {1000 * stats["setUp"]["meanAbsoluteDifference"]:.2f} mm, {record["wallClockSeconds"] / 60:.0f} min',
                      flush = True)
            pending -= finished
            for future in pending:
                job = futures[future]
                progress = Path(job[4])
                if progress.exists():
                    try:
                        done[job] = float(progress.read_text(encoding = 'utf-8'))
                    except ValueError:
                        pass
            share = sum(weights[job] * done[job] for job in jobs) / scale
            print(f'PROGRESS {int(1000 * share)}/1000', flush = True)
            if pending:
                time.sleep(30.0)

def peakLengthFor(case: str) -> float:
    return 2.0 * math.pi / float(modelWavenumber(2.0 * math.pi * peakFrequency(case))[0])

def read() -> dict:
    verdicts, reported = {}, {}
    load = lambda tag: json.loads((results / f'globex_{tag}.json').read_text(encoding = 'utf-8'))
    for case in ('A1', 'A2', 'A3', 'B1', 'B2', 'B3'):
        path = results / f'globex_{case}_{judgedLaw}.json'
        if not path.exists():
            continue
        stats = load(f'{case}_{judgedLaw}')['statistics']
        verdicts[f'5 {case} short mean'] = (stats['short']['meanAbsoluteError'], 0.10)
        verdicts[f'5 {case} short worst'] = (stats['short']['worst'], 0.20)
        verdicts[f'6 {case} IG mean'] = (stats['infragravity']['meanAbsoluteError'], 0.20)
        verdicts[f'6 {case} IG worst'] = (stats['infragravity']['worst'], 0.35)
        verdicts[f'7 {case} set-up'] = (stats['setUp']['meanAbsoluteDifference'], 0.002)
    if (results / f'globex_C1_{judgedLaw}.json').exists():
        c1 = load(f'C1_{judgedLaw}')
        if c1.get('sourceSecondOrder') is False:
            verdicts['8 C1 total mean'] = (c1['statistics']['total']['meanAbsoluteError'], 0.10)
        else:
            print(f'C1_{judgedLaw}: the record was run with the second-order correction; check 8 judges the first-order run')
    if (results / f'globex_B2_{judgedLaw}_160.json').exists() and (results / f'globex_B2_{judgedLaw}.json').exists():
        coarse, fine = load(f'B2_{judgedLaw}')['statistics'], load(f'B2_{judgedLaw}_160')['statistics']
        for band in ('short', 'infragravity'):
            change = abs(coarse[band]['meanAbsoluteError'] - fine[band]['meanAbsoluteError'])
            verdicts[f'9 B2 {band} resolution'] = (change, 0.03)
    for path in sorted(results.glob('globex_*_*.json')):
        tag = path.stem.removeprefix('globex_')
        record = load(tag)
        reported[tag] = {band: record['statistics'][band] for band in ('short', 'infragravity', 'setUp')}
        reported[tag]['incidentOnTheFlat'] = record['incidentOnTheFlat']
        reported[tag]['modelIncidentOnTheFlat'] = record['modelIncidentOnTheFlat']
        reported[tag]['sourceSecondOrder'] = record.get('sourceSecondOrder')
        reported[tag]['droppedVariance'] = record['source'].get('droppedVariance')
    # The judged bed's means at every resolution run, by case (B1 and B3 at 160 and B2 at 320 are reported)
    resolution = {}
    for case in cases:
        for cells in (80, 160, 320):
            tag = tagFor(case, judgedLaw, cells)
            if tag in reported:
                resolution.setdefault(case, {})[str(cells)] = {band: reported[tag][band]['meanAbsoluteError']
                                                               for band in ('short', 'infragravity')}
    reported['resolution'] = {case: entry for case, entry in resolution.items() if len(entry) > 1}
    table = {name: {'value': value, 'bound': bound, 'passes': value <= bound} for name, (value, bound) in verdicts.items()}
    for name, entry in table.items():
        print(f'{name:26s} {entry["value"]:.4f}  bound {entry["bound"]:.3f}  {"passes" if entry["passes"] else "FAILS"}')
    record = {'run': 'validation/sgnIrregular/globex.py read', 'judgedLaw': judgedLaw, 'verdicts': table,
              'passes': all(entry['passes'] for entry in table.values()) if table else None, 'reported': reported}
    (results / 'globex.json').write_text(json.dumps(record, indent = 1), encoding = 'utf-8', newline = '\n')
    return record

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'The SGN model against the GLOBEX flume.')
    parser.add_argument('mode', choices = ('run', 'rebuild', 'read', 'bands'))
    parser.add_argument('--cases', nargs = '+', default = list(cases))
    parser.add_argument('--laws', nargs = '+', default = [judgedLaw], choices = list(laws))
    parser.add_argument('--cells', type = int, default = 80)
    parser.add_argument('--workers', type = int, default = 6)
    parser.add_argument('--store', type = Path, default = Path('D:/globex'))
    parser.add_argument('--secondOrder', action = 'store_true',
                        help = 'give the source the second-order correction where the case runs without it (C1)')
    arguments = parser.parse_args()
    secondOrder = True if arguments.secondOrder else None
    if arguments.mode == 'run':
        run(arguments.cases, arguments.laws, arguments.cells, arguments.workers, arguments.store, secondOrder)
    elif arguments.mode == 'rebuild':
        rebuild(arguments.cases, arguments.laws, arguments.cells, arguments.store, secondOrder)
    elif arguments.mode == 'bands':
        bands(arguments.cases, arguments.store)
    else:
        read()
