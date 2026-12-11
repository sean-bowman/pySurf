# -- Validation: SGN Breaking Closures on Blenkinsopp and Chaplin's Reef -- #

'''

Runs `ReefOverturn`'s SGN train over Blenkinsopp and Chaplin's (2008) reef flume (0.6 Hz,
H0 = 75.5 mm, a 1:10 face 0.618 m high, its 2:1 back standing in for the flume's vertical drop)
with each breaking closure of `sgnSolver`, and reads the train's incident height, reflection and
transmission as `ReefOverturn` reads them. Every start and stop of breaking over the last two
periods is kept, located against the reef crest.

    python reefTrain.py run [--crests 62 77 92] [--variants switch tke ...] [--workers 6]
    python reefTrain.py read

Variants: the switch as built and bounding settings of it, reported; Kennedy et al.'s (2000) eddy
viscosity alone and added to the switch; Kazolea and Ricchiuto's (2018) turbulent kinetic energy
closure with their reef values, judged at the flume's nine water levels and at 80 cells per depth;
that closure with dispersion off in its breaking regions, pySurf's combination, reported; and the
train at a twentieth of its height with breaking off, the linear reference for
`linearReflection.py`.

Writes results/reefTrain_<variant>_<hc>.json.

Sean Bowman [12/11/2026]

'''

import argparse
import json
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1] / 'src'))

import numpy as np

from pysurf import waveTheory
from pysurf.ReefOverturn import ReefOverturn, SgnState
from pysurf.sgnSolver import SgnConfig, SgnSolver, WaveSource

results = here / 'results'

# hc [mm] -> (Kr, Kt) at H0/L0 = 0.0174, Blenkinsopp and Chaplin's figures 11 and 10, as digitized for
# tests/testValidationReefOverturn.py (62, 77, 92 mm to three places, the rest to two)
flume = {62: (0.122, 0.537), 67: (0.14, 0.57), 72: (0.15, 0.60), 77: (0.161, 0.653), 82: (0.18, 0.72),
         87: (0.19, 0.75), 92: (0.192, 0.796), 97: (0.20, 0.82), 102: (0.19, 0.84)}
flumeIncidentHeight = 0.0690    # [m] about 68.4 to 69.6 mm at every level (figure 10)

# SgnConfig overrides; heightScale and cellsPerDepth go to ReefOverturn instead
variants = {
    'switch': {},
    'switchNoStop': {'terminationFroude': 0.0},
    'switchWideNoStop': {'breakingZone': 5.0, 'terminationFroude': 0.0},
    'switch20NoStop': {'breakingAngle': 20.0, 'terminationFroude': 0.0},
    'switch20': {'breakingAngle': 20.0},
    'switchSmoothBed': {'bedFriction': 'smooth'},
    'noBreaking': {'breakingAngle': 89.9},
    'linear': {'breakingAngle': 89.9, 'heightScale': 0.05},
    'eddy': {'breakingModel': 'eddyViscosity'},
    'switchEddy': {'breakingModel': 'both'},
    'tke': {'breakingModel': 'turbulentKineticEnergy'},
    'tke80': {'breakingModel': 'turbulentKineticEnergy', 'cellsPerDepth': 80},
    'tkeShallowWater': {'breakingModel': 'turbulentKineticEnergy', 'tkeShallowWater': True},
}

class ClosureReef(ReefOverturn):

    '''`ReefOverturn` whose SGN train takes breaking settings and records every start and stop.'''

    def __init__(self, overrides: dict, **kwargs) -> None:

        super().__init__(**kwargs)
        self.overrides = overrides
        self.events = []

    def runWaveTrain(self, progress: bool = False) -> None:

        '''`ReefOverturn.runWaveTrain` with the overrides applied, keeping the last two periods' events.'''

        d, T = self.depth, self.period
        self.bathymetry = self.reefBathymetry()
        settings = dict(cellSize = d / self.cellsPerDepth, dryDepth = 1e-5 * d, dispersiveDepth = 0.05 * d,
                        dispersionAlpha = self.alpha, spongeLeft = self.spongeWidth, spongeRight = self.spongeWidth,
                        spongeRate = 4.0 * 2.0 * math.pi / T)
        settings.update(self.overrides)
        source = WaveSource(self.incidentHeight, T, d, self.sourceX, alpha = self.alpha)
        self.sgn = sgn = SgnSolver(self.bathymetry, SgnConfig(**settings), source = source)
        x = np.linspace(self.sourceX, self.crestX, 400)
        groupSpeed = waveTheory.linearGroupSpeed(T, np.maximum(self.bathymetry.depth(x[1:]), 0.05 * d))
        arrival = float(np.sum(np.diff(x) / groupSpeed))
        endTime = source.rampPeriods * T + arrival + self.periods * T
        storeFrom = endTime - 2.0 * T
        nextStore = storeFrom
        self.states, self.breakingStarts, self.events = [], [], []
        while sgn.time < endTime:
            sgn.step()
            if sgn.time >= storeFrom:
                for frontX, stillDepth, height in sgn.startedFronts:
                    self.events.append(('start', sgn.time, frontX - self.crestX, stillDepth, height))
                for frontX, stillDepth, froude in sgn.stoppedFronts:
                    self.events.append(('stop', sgn.time, frontX - self.crestX, stillDepth, froude))
            if sgn.time >= nextStore:
                self.states.append(SgnState(sgn.time, sgn.surface.copy(), sgn.discharge.copy()))
                nextStore += T / 60.0

def runCase(job: tuple) -> dict:

    '''Run one variant at one water level and write its record.'''

    variant, crest = job
    started = time.perf_counter()
    overrides = dict(variants[variant])
    heightScale = overrides.pop('heightScale', 1.0)
    cells = overrides.pop('cellsPerDepth', 40)
    reef = ClosureReef(overrides, crestDepth = crest / 1000.0, deepWaterHeight = 0.0755 * heightScale,
                       frequency = 0.6, cellsPerDepth = cells)
    reef.runWaveTrain()
    coefficients = reef.trainCoefficients()
    kr, kt = coefficients['reflectionCoefficient'], coefficients['transmissionCoefficient']
    flumeKr, flumeKt = flume[crest]
    record = {'variant': variant, 'crestDepth_mm': crest, 'settings': variants[variant], 'cellsPerDepth': cells,
              'heightScale': heightScale, 'incidentHeight': coefficients['incidentHeight'], 'Kr': kr, 'Kt': kt,
              'dissipated': 1.0 - kr**2 - kt**2, 'flumeKr': flumeKr, 'flumeKt': flumeKt,
              'flumeDissipated': 1.0 - flumeKr**2 - flumeKt**2, 'events': reef.events,
              'wallClockSeconds': time.perf_counter() - started}
    results.mkdir(exist_ok = True)
    (results / f'reefTrain_{variant}_{crest}.json').write_text(json.dumps(record, indent = 1), encoding = 'utf-8')

    return record

def load(variant: str, crest: int) -> dict | None:

    '''A run's record, or None if it has not been run.'''

    path = results / f'reefTrain_{variant}_{crest}.json'

    return json.loads(path.read_text(encoding = 'utf-8')) if path.exists() else None

def read() -> None:

    '''Print criteria 1 and 3 and the reported variants from the records.'''

    print('Criterion 1: Kazolea and Ricchiuto, reef values, 40 cells per depth (Kr, Kt within 20 %, Hi within 5 %)')
    passes = {'Kr': 0, 'Kt': 0, 'Hi': 0}
    for crest, (flumeKr, flumeKt) in flume.items():
        record = load('tke', crest)
        if record is None:
            print(f'  hc {crest:3d}: not run')
            continue
        errors = {'Kr': record['Kr'] / flumeKr - 1.0, 'Kt': record['Kt'] / flumeKt - 1.0,
                  'Hi': record['incidentHeight'] / flumeIncidentHeight - 1.0}
        for key, bound in (('Kr', 0.2), ('Kt', 0.2), ('Hi', 0.05)):
            passes[key] += abs(errors[key]) <= bound
        print(f"  hc {crest:3d}: Hi {1000 * record['incidentHeight']:.1f} mm ({100 * errors['Hi']:+.1f} %)  "
              f"Kr {record['Kr']:.3f} ({flumeKr:.3f}, {100 * errors['Kr']:+.0f} %)  "
              f"Kt {record['Kt']:.3f} ({flumeKt:.3f}, {100 * errors['Kt']:+.0f} %)")
    print(f"  within bounds: Kr {passes['Kr']} of 9, Kt {passes['Kt']} of 9, Hi {passes['Hi']} of 9")

    print('Criterion 3: 80 against 40 cells per depth (within 5 %)')
    for crest in (62, 77, 92):
        coarse, fine = load('tke', crest), load('tke80', crest)
        if coarse and fine:
            print(f"  hc {crest}: Kr {fine['Kr']:.3f} against {coarse['Kr']:.3f} ({100 * (fine['Kr'] / coarse['Kr'] - 1):+.0f} %)  "
                  f"Kt {fine['Kt']:.3f} against {coarse['Kt']:.3f} ({100 * (fine['Kt'] / coarse['Kt'] - 1):+.0f} %)")

    print('Reported: every variant at 62 / 77 / 92 mm (Kr; Kt; 1 - Kr^2 - Kt^2)')
    crests = (62, 77, 92)
    rows = {'flume': [{'Kr': flume[c][0], 'Kt': flume[c][1], 'dissipated': 1.0 - flume[c][0]**2 - flume[c][1]**2}
                      for c in crests]}
    for variant in variants:
        records = [load(variant, crest) for crest in crests]
        if all(records):
            rows[variant] = records
    for name, records in rows.items():
        columns = ['Kr ' + ' / '.join(format(r['Kr'], '.3f') for r in records),
                   'Kt ' + ' / '.join(format(r['Kt'], '.3f') for r in records),
                   'D ' + ' / '.join(format(r['dissipated'], '.2f') for r in records)]
        print(f'  {name:>16}: ' + '; '.join(columns))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = __doc__.split('\n\n')[0])
    parser.add_argument('command', choices = ('run', 'read'))
    parser.add_argument('--crests', type = int, nargs = '+', default = [62, 77, 92])
    parser.add_argument('--variants', nargs = '+', default = list(variants))
    parser.add_argument('--workers', type = int, default = 6)
    args = parser.parse_args()
    if args.command == 'read':
        read()
        sys.exit()
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    jobs = [(variant, crest) for variant in args.variants for crest in args.crests]
    with Pool(args.workers) as pool:
        for record in pool.imap_unordered(runCase, jobs):
            print(f"{record['variant']:>16} hc {record['crestDepth_mm']:3d}  Hi {1000 * record['incidentHeight']:.1f} mm  "
                  f"Kr {record['Kr']:.3f} ({record['flumeKr']:.3f})  Kt {record['Kt']:.3f} ({record['flumeKt']:.3f})  "
                  f"{record['wallClockSeconds']:.0f} s", flush = True)
