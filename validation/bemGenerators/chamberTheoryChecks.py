# -- Item 22e-i: the chamber's linear theory against Porter (2025) -- #

'''

`chamberTheory`, Porter's gap formulation of a pneumatic chamber behind a thin lip, checked against
his paper (reference/porter2025.json: Table 1 as printed, figures 2 to 5 traced by color from a 400
dpi render before the theory was run).

    table1          q^S and q^R at a/h = 1, b/h = 0.5, kh = 1, P = 0, 1, 2, against his S column
    identities      |R^S| = 1, q^S = 2i kh N_0 A^R, B = kh N_0 |A^R|^2 over a sweep of geometries
    lowFrequency    |q^S/q^I| at Kh = 0.01 against his limit of 2, for figure 2's four chambers
    figure2         |q^S/q^I| against the traced curves, b/h = 0.5, a/h = 0.125, 0.25, 0.5, 1
    figures 3 to 5  E for lambda_1~ = 0.25 to 8 and E_max, at lambda_2~ = 0, 0.035 and 0.35; the captions
                    give two geometries, and the one whose E_max matches figure 5's traced E_max is used

Criteria, set before the theory was run (2026-12-18; particle methods roadmap, item 22e): (1) P = 2
within 1e-3 of the S column, and within 1e-5 of P = 6; (2) within 1e-12; (3) within 1 percent of 2; (4)
for every traced curve with at least 500 traced points, the median |theory - trace| within 0.005 in E
(0.05 in |q^S/q^I|), the peak within 0.02 in E (2 percent in |q^S/q^I|) at Kh within 0.1 (0.05 for
figure 2). Reading: figure 3 with lambda_1~ scaled by (g/h)^(1/2) in place of (g/a)^(1/2), and the single
factor on Lambda that fits it best.

    python chamberTheoryChecks.py      writes results/chamberTheory_checks.json

Sean Bowman [12/18/2026]

'''

import json
import math
import sys
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1] / 'src'))

from pysurf.chamberTheory import chamberCoefficients  # noqa: E402

resultsDir = here / 'results'
reference = json.loads((here / 'reference' / 'porter2025.json').read_text(encoding = 'utf-8'))
sweep = np.round(np.arange(0.01, 3.5001, 0.005), 4)                                  # Kh for peaks
minimumPoints = 500
geometries = {'figure3Caption': (0.696, 0.25), 'figure4Caption': (0.25, 0.696)}         # (a/h, b/h)
flowTerms = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)

def checkTable1() -> dict:
    '''Criterion 1: q^S and q^R against Table 1's S column, and P = 2 against P = 6.'''
    table = reference['table1']
    frequency = math.tanh(table['kh'])
    rows, worst = {}, 0.0
    for terms in (0, 1, 2):
        result = chamberCoefficients(frequency, table['chamberLength'], table['lipDraft'], terms = terms)
        printed = complex(*table['scatteredFluxS'][str(terms)]), complex(*table['radiatedFluxS'][str(terms)])
        errors = [max(abs((value - target).real), abs((value - target).imag))
                  for value, target in zip((result.scatteredFlux, result.radiatedFlux), printed)]
        rows[str(terms)] = {'scatteredFlux': [result.scatteredFlux.real, result.scatteredFlux.imag],
                            'radiatedFlux': [result.radiatedFlux.real, result.radiatedFlux.imag], 'errors': errors}
        if terms == 2:
            worst = max(errors)
    finer = chamberCoefficients(frequency, table['chamberLength'], table['lipDraft'], terms = 6)
    two = chamberCoefficients(frequency, table['chamberLength'], table['lipDraft'], terms = 2)
    convergence = max(abs(finer.scatteredFlux - two.scatteredFlux), abs(finer.radiatedFlux - two.radiatedFlux))
    return {'rows': rows, 'errorP2': worst, 'criterion': 1e-3, 'convergenceP2toP6': convergence,
            'convergenceCriterion': 1e-5, 'passes': worst <= 1e-3 and convergence <= 1e-5}

def checkIdentities() -> dict:
    '''Criterion 2: the formulation's identities over a sweep of geometries and frequencies.'''
    worst = 0.0
    for frequency in (0.2, 0.761594, 1.5, 3.0):
        for length, draft in ((0.125, 0.5), (1.0, 0.5), (0.696, 0.25), (0.25, 0.696)):
            result = chamberCoefficients(frequency, length, draft)
            khN0 = result.wavenumber * 0.5 * (1.0 + math.sinh(2.0 * result.wavenumber) / (2.0 * result.wavenumber)) \
                / math.cosh(result.wavenumber) ** 2
            worst = max(worst, abs(abs(result.scatterReflection) - 1.0),
                        abs(result.scatteredFlux - 2j * khN0 * result.radiatedAmplitude) / abs(result.scatteredFlux),
                        abs(result.damping - khN0 * abs(result.radiatedAmplitude) ** 2) / result.damping)
    return {'error': worst, 'criterion': 1e-12, 'passes': worst <= 1e-12}

def checkLowFrequency() -> dict:
    '''Criterion 3: |q^S/q^I| at Kh = 0.01 against 2, figure 2's chambers.'''
    values = {str(length): chamberCoefficients(0.01, length, 0.5).normalizedScatteredFlux for length in (0.125, 0.25, 0.5, 1.0)}
    worst = max(abs(value / 2.0 - 1.0) for value in values.values())
    return {'values': values, 'error': worst, 'criterion': 0.01, 'passes': worst <= 0.01}

def compareCurve(traced: list, theory: callable, scale: str) -> dict:
    '''Median difference at the traced points and the two peaks; scale 'absolute' (E) or 'relative' (figure 2).'''
    tracedKh, tracedValue = np.array(traced[0]), np.array(traced[1])
    atTraced = np.array([theory(value) for value in tracedKh])
    sweepValues = np.array([theory(value) for value in sweep])
    peak = int(np.argmax(sweepValues))
    tracedPeak = int(np.argmax(tracedValue))
    record = {'points': int(tracedKh.size), 'medianDifference': float(np.median(np.abs(atTraced - tracedValue))),
              'p90Difference': float(np.percentile(np.abs(atTraced - tracedValue), 90)),
              'theoryPeak': [float(sweep[peak]), float(sweepValues[peak])],
              'tracedPeak': [float(tracedKh[tracedPeak]), float(tracedValue[tracedPeak])]}
    if scale == 'relative':
        record['peakError'] = record['theoryPeak'][1] / record['tracedPeak'][1] - 1.0
    else:
        record['peakError'] = record['theoryPeak'][1] - record['tracedPeak'][1]
    record['peakShift'] = record['theoryPeak'][0] - record['tracedPeak'][0]
    return record

def coefficientsCache(length: float, draft: float) -> dict:
    '''Coefficients at every Kh the comparisons need, for one geometry.'''
    needed = set(np.round(sweep, 4).tolist())
    for name in ('figure3', 'figure4', 'figure5'):
        for curve in reference[name]['curves'].values():
            needed.update(np.round(curve[0], 4).tolist())
    return {value: chamberCoefficients(value, length, draft) for value in sorted(needed) if value > 0.0}

def checkFigure2() -> dict:
    '''Criterion 4 for figure 2.'''
    curves, passes = {}, True
    for length, traced in reference['figure2']['curves'].items():
        record = compareCurve(traced, lambda value: chamberCoefficients(value, float(length), 0.5).normalizedScatteredFlux,
                              'relative')
        record['passes'] = (record['medianDifference'] <= 0.05 and abs(record['peakError']) <= 0.02
                            and abs(record['peakShift']) <= 0.05)
        curves[length] = record
        passes = passes and record['passes']
    return {'curves': curves, 'passes': passes}

def checkEfficiencyFigures() -> dict:
    '''Criterion 4 for figures 3 to 5, at the geometry whose E_max matches figure 5's traced E_max.'''
    caches = {name: coefficientsCache(*geometry) for name, geometry in geometries.items()}
    emaxTrace = reference['figure5']['curves']['Emax']
    choice = {}
    for name, cache in caches.items():
        theory = np.array([cache[round(value, 4)].maximumEfficiency() for value in emaxTrace[0]])
        choice[name] = float(np.median(np.abs(theory - np.array(emaxTrace[1]))))
    geometryName = min(choice, key = choice.get)
    cache = caches[geometryName]
    figures, passes = {}, True
    for name in ('figure3', 'figure4', 'figure5'):
        compressibility = reference[name]['compressibility']
        curves = {}
        for label, traced in reference[name]['curves'].items():
            count = reference[name]['tracedPoints'][label]
            if label == 'Emax':
                theory = lambda value: cache[round(value, 4)].maximumEfficiency()
            else:
                flowTerm = float(label)
                theory = lambda value, flowTerm = flowTerm: cache[round(value, 4)].efficiency(
                    cache[round(value, 4)].turbineParameter(flowTerm, compressibility))
            record = compareCurve(traced, theory, 'absolute')
            record['tracedPixels'] = count
            record['judged'] = count >= minimumPoints
            record['passes'] = (record['medianDifference'] <= 0.005 and abs(record['peakError']) <= 0.02
                                and abs(record['peakShift']) <= 0.1)
            if record['judged']:
                passes = passes and record['passes']
            curves[label] = record
        figures[name] = curves
    return {'geometryMedians': choice, 'geometry': geometryName, 'chamberLength': geometries[geometryName][0],
            'lipDraft': geometries[geometryName][1], 'figures': figures, 'passes': passes}

def readFigure3Scaling(geometry: tuple[float, float]) -> dict:
    '''
    A reading: figure 3's curves with lambda_1~ scaled by (g/h)^(1/2) in place of (g/a)^(1/2), which
    multiplies Lambda by (h/a)^(1/2), and the single factor on Lambda that fits figure 3 best.
    '''
    length, draft = geometry
    cache = {}
    def efficiency(value: float, flowTerm: float) -> float:
        key = round(value, 4)
        if key not in cache:
            cache[key] = chamberCoefficients(key, length, draft)
        return cache[key].efficiency(cache[key].turbineParameter(flowTerm))
    def medians(factor: float) -> dict:
        out = {}
        for label, (tracedKh, tracedValue) in reference['figure3']['curves'].items():
            if label != 'Emax':
                theory = np.array([efficiency(value, factor * float(label)) for value in tracedKh])
                out[label] = float(np.median(np.abs(theory - np.array(tracedValue))))
        return out
    candidate = 1.0 / math.sqrt(length)
    factors = np.linspace(1.10, 1.30, 81)
    fitted = float(factors[int(np.argmin([np.median(list(medians(factor).values())) for factor in factors]))])
    return {'candidateFactor': candidate, 'mediansAtCandidate': medians(candidate), 'fittedFactor': fitted,
            'fittedGrid': '1.10 to 1.30 in steps of 0.0025', 'mediansAtStatedScaling': medians(1.0)}

def runAll() -> dict:
    '''Every check, as the record written to results/chamberTheory_checks.json.'''
    record = {'date': '2026-12-18', 'table1': checkTable1(), 'identities': checkIdentities(),
              'lowFrequency': checkLowFrequency(), 'figure2': checkFigure2(), 'efficiency': checkEfficiencyFigures()}
    efficiency = record['efficiency']
    record['figure3ScalingReading'] = readFigure3Scaling((efficiency['chamberLength'], efficiency['lipDraft']))
    record['allPass'] = bool(all(record[key]['passes'] for key in ('table1', 'identities', 'lowFrequency', 'figure2', 'efficiency')))
    return record

if __name__ == '__main__':
    result = runAll()
    resultsDir.mkdir(parents = True, exist_ok = True)
    (resultsDir / 'chamberTheory_checks.json').write_text(json.dumps(result, indent = 1), encoding = 'utf-8', newline = '\n')
    print(json.dumps(result, indent = 1))
