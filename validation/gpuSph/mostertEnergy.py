# -- Gate 1: the energy lost in active breaking on Mostert and Deike's beach -- #

'''

Mostert and Deike's (2020) plunging case: a solitary wave of H0/h0 = 0.3 on a 3 degree plane beach,
`BreakingWave` on the 'deltaSph' scheme from bed-fitted columns, from start to end. The same tank
from still water runs first, and its energy drift comes out of the wave's
(`BreakingWave.breakingDissipation(reference = still)`). Active breaking runs from the breaking point
to the kinetic energy falling to the potential, as Mostert and Deike define it.

Reference: their two-phase DNS loses 0.31 of the wave's energy at breaking over active breaking;
across slopes of 2 to 5 degrees their dissipation rate collapses onto the inertial fit
(epsilon / epsilon0)(db / d0) = 0.0281 (hb / d0)^3.152.

Criterion, set before the runs: the share lost within 30 percent of 0.31. The scaled rate against
the fit is reported without a rule.

With --dualSphysicsSettings the run takes the settings DualSPHysics runs this case with: c0 = 20
sqrt(g h0), negative pressure allowed, no viscosity limiter, the artificial viscosity applied
against the bed at rest, h = 1.5 spacings. A diagnostic of where the deficit lies; the same
criterion applies.

Recorded: with pySurf's settings (2026-11-12) the share lost is 0.20 and 0.17 at 32 and 64
particles per depth, 35 and 47 percent short: fails, further off at the finer spacing. With
DualSPHysics's settings (2026-11-19) it is 0.607 and 0.545 at 32 and 64, 96 and 76 percent over:
fails the other way, and the wave loses about 1 percent of its energy per h0 travelled before it
breaks. The model has no turbulence; its artificial viscosity and density diffusion stand in for
the loss.

With --energyBudget both runs keep the solver's energy budget (`pysurf.sphEnergy`), and the run
reports over active breaking what each part of the scheme took from the fluid's energy, the still
reference's taken out (`BreakingWave.breakingBudget`). Reading, set before the runs (2026-11-22): if
the walls or the time stepping take more than a tenth of the mechanical energy lost, they are part
of the deficit, and that is looked at before a turbulence closure or an air phase.

Recorded with the budget (2026-11-23), the share lost unchanged at 0.202 and 0.165: of the energy
lost in active breaking the density diffusion takes 0.60 and 0.74 at 32 and 64 particles per depth,
the limited viscosity 0.17 and 0.26, the walls 0.38 and 0.14 (the clamp at the bed 0.08 and 0.07 of
it), and the continuity correction gives back 0.17; time stepping 0.02 to 0.03, the closure under
1e-5 J/m. By the reading the walls are part of the deficit at both. A 64 run whose device kernels
differed only in rounding read a share of 0.156 and the walls at 0.085: at 64 the walls' share sits
near the line.

With --viscosity the run takes another viscosity (`common.viscosityForms`): none, the delta-LES-SPH
closure alone, or the closure with the scheme's limited viscosity; the still reference takes the same.
Recorded at 64 particles per depth with Antuono's term and the budget (2026-11-27): the closure alone
loses 0.156 (the scheme with the same term 0.155), the closure with the scheme's viscosity 0.182;
both fail. The closure moves the loss from the diffusion to the viscosity (0.66 and 0.37 of it,
against the scheme's 0.27 and 0.66) and leaves the energy lost nearly where it was, 427 against
429 J/m.

After breaking, a reading added after the runs (2026-11-28): the energy lost since t1, of the
energy at breaking, at t1 + 2, 4 and 6 and at t2, each model at its own t1 and t2, against the
DNS's fig. 8(b) (`afterBreaking`). The reference is Mostert and Deike's curves read from the
paper's vector paths (reference/mostert2020EnergyFigs.json); by their rule they give 0.305, and
0.304, 0.301 and 0.293 on their three grids of fig. 2, 164 to 655 cells per depth. Recorded:

    loss since t1      t1 + 2   t1 + 4   t1 + 6   t2      t1 + 4 to t2   t2 - t1
    DNS                0.023    0.100    0.210    0.305   0.205          8.38
    32 ppd             0.071    0.165    0.182    0.202   0.038          8.97
    64 ppd             0.042    0.142    0.161    0.165   0.023          9.28

Through the touchdown and splash-up the model loses more than the DNS. From t1 + 4 it nearly
stops, while the DNS loses another 0.205 as its turbulent, bubbly cloud fills the depth, and that
loss shrinks with the spacing. The whole deficit lies after the splash-up. Three quarters of the
DNS's loss is viscous dissipation resolved in layers about 0.005 h0 thick (their fig. 2). The
model has no air phase, the leading suspect, though unproven: Derakhti and Kirby (2014) find
bubble-induced dissipation over half the total in a breaking region. By estimate the DNS's no-slip
bed takes at most a tenth of the missing loss, and its Re little: the scheme's viscosity is about
27 times water's at Re 40000. The energy lost after the splash-up is a limit of the model, not a
failure of the comparison's definitions or window.

    python mostertEnergy.py <ppd> [--dualSphysicsSettings] [--energyBudget] [--densityDiffusion antuono]
                                  [--viscosity closure] [--reread]

Writes results/mostertEnergy_<ppd>[_dualSphysics][_budget].json, with endings for a diffusive term or
a viscosity other than the scheme's. The record keeps the wave's kinetic and potential energy over
still water at every frame, the still reference's drift taken out, against t (g/h0)^1/2 (`series`),
and the after-breaking reading (`afterBreaking`). With --reread the script takes the reading from
the saved record without running.

Sean Bowman [11/19/2026]

'''

import argparse
import json
import math
import time

import numpy as np

import common
from common import percent, verdict, writeResult

from pysurf import constants, waveTheory
from pysurf.BreakingWave import BreakingWave
from pysurf.errors import NumericalInstabilityError

mostertShareLost = 0.31
waveHeight = 0.3
budgetShareLimit = 0.1          # [-] of the mechanical energy lost, above which the walls or the time stepping read as part of the deficit
afterBreakingOffsets = (2.0, 4.0, 6.0)  # [-] t - t1 in (h0/g)^1/2 at which the loss since breaking is read
splashUpOffset = 4.0            # [-] t - t1 by which the splash-up is over in both the run and the DNS
dualSphysics = {'soundSpeed': 20.0, 'smoothingLengthRatio': 1.5,
                'solverOptions': {'negativePressure': True, 'viscosityLimiter': False, 'boundaryViscosityFactor': 1.0}}

def makeWave(ppd: int, startingWave: str, settings: dict | None, energyBudget: bool = False,
             densityDiffusion: str = 'hydrostatic', viscosity: str = 'scheme', noCorrection: bool = False) -> BreakingWave:

    '''The beach run or its still-water reference, with pySurf's settings or `settings`, keeping the energy budget if asked.'''

    options, alpha = common.viscositySettings(viscosity)
    wave = BreakingWave(depth = 1.0, waveHeight = waveHeight, beachSlope = math.tan(math.radians(3.0)),
                        particlesPerDepth = ppd, scheme = 'deltaSph', backend = 'gpu', startingWave = startingWave,
                        solverOptions = dict(settings['solverOptions'] if settings else {}, **options,
                                             densityDiffusion = densityDiffusion,
                                             **({'continuityCorrection': False} if noCorrection else {})),
                        alphaViscosity = alpha,
                        smoothingLengthRatio = settings['smoothingLengthRatio'] if settings else None,
                        frameInterval = 0.1 * common.timeScale, energyBudget = energyBudget)
    if settings:
        # The scheme sets c0 as a multiple of the wave's speed; this sets it in sqrt(g h0)
        wave.soundSpeedFactor = (settings['soundSpeed'] * math.sqrt(constants.gravity)
                                 / waveTheory.solitaryWaveSpeed(waveHeight, 1.0, constants.gravity))
    return wave

def reportBudget(wave: BreakingWave, still: BreakingWave) -> dict:

    '''The energy budget over active breaking, printed against the reading.'''

    budget = wave.breakingBudget(reference = still)
    shares = budget['shareOfLoss']
    partOfDeficit = [name for name in ('walls', 'timeStepping') if abs(shares[name]) > budgetShareLimit]
    budget['reading'] = {'limit': budgetShareLimit, 'partOfDeficit': partOfDeficit}
    lost = -budget['mechanicalChange']
    print(f'  energy budget over active breaking, {lost:.2f} J/m of mechanical energy lost '
          f'(closure {budget["closure"]:+.2e} J/m):', flush = True)
    for name, share in shares.items():
        print(f'    {name:13s} {share:+.4f} of the loss', flush = True)
    print('  reading: ' + (', '.join(partOfDeficit) + ' part of the deficit' if partOfDeficit
                           else 'neither the walls nor the time stepping take a tenth of the loss'), flush = True)

    return budget

def lossSinceBreaking(times: np.ndarray, mechanical: np.ndarray, breakingTime: float, endTimes: list) -> list[float]:

    '''(E_b - E(t)) / E_b at each of `endTimes`, E_b the mechanical energy at `breakingTime`, by linear interpolation.'''

    breakingEnergy = np.interp(breakingTime, times, mechanical)
    return [float((breakingEnergy - np.interp(t, times, mechanical)) / breakingEnergy) for t in endTimes]

def resampleCurve(curve: dict, grid: np.ndarray) -> np.ndarray:

    '''A curve read from a figure on `grid`: points sorted by time, those at the same time (to 1e-3) averaged.'''

    t, e = np.array(curve['t']), np.array(curve['E'])
    order = np.argsort(t, kind = 'stable')
    unique, inverse = np.unique(np.round(t[order], 3), return_inverse = True)
    means = np.bincount(inverse, weights = e[order]) / np.bincount(inverse)
    return np.interp(grid, unique, means)

def readAfterBreaking(record: dict) -> dict:

    '''
    The loss since breaking, of the energy at breaking, at t1 + `afterBreakingOffsets` and at t2, the run's
    against the DNS's (reference/mostert2020EnergyFigs.json, fig. 8(b)), each model at its own t1 and t2.
    `afterSplashUp` is the loss from t1 + `splashUpOffset` to t2.
    '''

    series, dissipation = record['series'], record['dissipation']
    times = np.array(series['t'])
    t1, t2 = dissipation['breakingTime'] / common.timeScale, dissipation['activeEndTime'] / common.timeScale
    run = lossSinceBreaking(times, np.array(series['kinetic']) + np.array(series['potential']), t1,
                            [t1 + offset for offset in afterBreakingOffsets] + [t2])
    reference = common.readReference('mostert2020EnergyFigs.json')['fig8b']
    grid = np.arange(0.2, 49.9, 0.01)
    dnsT1, dnsT2 = reference['breakingTime'], reference['activeEndTime']
    dns = lossSinceBreaking(grid, resampleCurve(reference['curves']['mechanical'], grid), dnsT1,
                            [dnsT1 + offset for offset in afterBreakingOffsets] + [dnsT2])
    splashUp = afterBreakingOffsets.index(splashUpOffset)
    return {'offsets': list(afterBreakingOffsets), 'run': run, 'dns': dns,
            'activeTime': {'run': t2 - t1, 'dns': dnsT2 - dnsT1},
            'afterSplashUp': {'run': run[-1] - run[splashUp], 'dns': dns[-1] - dns[splashUp]}}

def reportAfterBreaking(reading: dict, ppd: int) -> None:

    '''The after-breaking reading as printed lines.'''

    labels = '  '.join(f't1 + {offset:.0f}' for offset in reading['offsets']) + '      t2'
    print(f'  loss since breaking, of E_b:        {labels}', flush = True)
    for name, label in (('run', f'{ppd} ppd'), ('dns', 'DNS (fig. 8b)')):
        print(f'    {label:14s} (t2 - t1 {reading["activeTime"][name]:5.2f})  '
              + '  '.join(f'{value:6.3f}' for value in reading[name])
              + f'   after t1 + {splashUpOffset:.0f}: {reading["afterSplashUp"][name]:.3f}', flush = True)

def recordName(ppd: int, useDualSphysics: bool, energyBudget: bool, densityDiffusion: str, viscosity: str,
               noCorrection: bool) -> str:

    '''The run's record name under results/.'''

    return (f'mostertEnergy_{ppd}' + ('_dualSphysics' if useDualSphysics else '') + ('_budget' if energyBudget else '')
            + common.diffusionSuffix(densityDiffusion) + common.viscositySuffix(viscosity)
            + common.correctionSuffix(noCorrection))

def reread(name: str) -> dict:

    '''Take the after-breaking reading from a saved record and write the record back with it.'''

    record = json.loads((common.resultsDir / f'{name}.json').read_text(encoding = 'utf-8'))
    record['afterBreaking'] = readAfterBreaking(record)
    reportAfterBreaking(record['afterBreaking'], record['particlesPerDepth'])
    writeResult(name, record)
    return record

def main(ppd: int, useDualSphysics: bool, energyBudget: bool = False, densityDiffusion: str = 'hydrostatic',
         viscosity: str = 'scheme', noCorrection: bool = False) -> dict:

    '''Run the case at `ppd` particles per depth and report it against the criterion.'''

    settings = dualSphysics if useDualSphysics else None
    started = time.perf_counter()
    still = makeWave(ppd, 'still', settings, energyBudget, densityDiffusion, viscosity, noCorrection)
    still.run(progress = False)
    stillPotential = np.array([frame.potentialEnergy for frame in still.frames])
    print(f'{ppd} ppd still water: potential energy change {stillPotential[-1] - stillPotential[0]:+.1f} J/m over the run, '
          f'{time.perf_counter() - started:.0f} s', flush = True)
    wave = makeWave(ppd, 'exact', settings, energyBudget, densityDiffusion, viscosity, noCorrection)
    failure = None
    try:
        wave.run(progress = True)
    except NumericalInstabilityError as error:
        # Keep the frames up to the failure and measure what they hold
        failure = repr(error)
        print(f'{ppd} ppd stopped: {failure}', flush = True)
    summary = wave.summary()
    summary.update(failure = failure, wall = time.perf_counter() - started)
    record = {'case': 'mostertEnergy', 'particlesPerDepth': ppd, 'settings': 'dualSphysics' if settings else 'pySurf',
              'densityDiffusion': densityDiffusion, 'viscosity': viscosity, 'continuityCorrection': not noCorrection,
              'summary': summary, 'reference': {'shareLost': mostertShareLost}}
    try:
        dissipation = wave.breakingDissipation(reference = still)
    except ValueError as error:
        dissipation = {'error': repr(error)}
    record['dissipation'] = dissipation
    try:
        # The histories behind the share, for overlays on Mostert and Deike's fig. 8(b)
        times, kinetic, potential = wave.energyHistory(still)
        record['series'] = {'t': np.round(times / common.timeScale, 4).tolist(), 'kinetic': np.round(kinetic, 3).tolist(),
                            'potential': np.round(potential, 3).tolist()}
    except ValueError as error:
        record['series'] = {'error': repr(error)}
    if 'energyShareLost' in dissipation:
        shareError = percent(dissipation['energyShareLost'], mostertShareLost)
        rateError = percent(dissipation['scaledDissipation'], dissipation['scaledDissipationFit'])
        passes = abs(shareError) <= 30.0
        record['verdict'] = {'shareError': shareError, 'rateError': rateError, 'passes': passes}
        print(f'{ppd} ppd, {record["settings"]} settings: share lost {dissipation["energyShareLost"]:.4f} '
              f'({shareError:+.1f} percent against 0.31, limit 30): {verdict(passes)}; scaled rate {rateError:+.1f} percent '
              f'against the fit; Hb/h0 {dissipation["breakingHeightOverDepth"]:.3f}, energy at breaking '
              f'{dissipation["breakingEnergy"] / dissipation["startEnergy"]:.3f} of the start; {summary["wall"]:.0f} s',
              flush = True)
    else:
        record['verdict'] = {'passes': False}
        print(f'{ppd} ppd: active breaking not measured ({dissipation.get("error")}); fails', flush = True)
    if energyBudget and 'energyShareLost' in dissipation:
        record['budget'] = reportBudget(wave, still)
    if 'energyShareLost' in dissipation and 't' in record['series']:
        record['afterBreaking'] = readAfterBreaking(record)
        reportAfterBreaking(record['afterBreaking'], ppd)
    writeResult(recordName(ppd, useDualSphysics, energyBudget, densityDiffusion, viscosity, noCorrection), record)
    return record

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = "Gate 1: the energy lost in active breaking on Mostert and Deike's beach.")
    parser.add_argument('ppd', type = int, help = 'particles per depth')
    parser.add_argument('--dualSphysicsSettings', action = 'store_true', help = "run with DualSPHysics's settings")
    parser.add_argument('--energyBudget', action = 'store_true', help = 'keep and report the energy budget')
    common.addDiffusionArgument(parser)
    common.addViscosityArgument(parser)
    common.addCorrectionArgument(parser)
    parser.add_argument('--reread', action = 'store_true',
                        help = "take the after-breaking reading from the saved record instead of running")
    arguments = parser.parse_args()
    if arguments.reread:
        reread(recordName(arguments.ppd, arguments.dualSphysicsSettings, arguments.energyBudget,
                          arguments.densityDiffusion, arguments.viscosity, arguments.noContinuityCorrection))
    else:
        main(arguments.ppd, arguments.dualSphysicsSettings, arguments.energyBudget, arguments.densityDiffusion,
             arguments.viscosity, arguments.noContinuityCorrection)
