# -- Item 22h: the coupled pneumatic generator in the particle model -- #

'''

Item 22g's pool chambers and air network (validation/bemGenerators/coupledGeneratorRuns.py) over water made
of particles (`particleGenerator.ParticleGenerator`), beside the boundary element model's records.

    gentle           one chamber on a quarter of the plenum and fan at a tenth of the pool's pressure, fired
                     once, 120 particles per depth; bemGentle is the same firing in the boundary element model
    single           one chamber at 6 kPa, fired once, 60 particles per depth; singleFine at 120 and
                     singleFinest at 240, a reading
    sequenceLower    four chambers on one plenum and fan at 5 kPa, two cycles, 60 particles per depth
    sequence         the same at 6 kPa, where the boundary element model stops on the second cycle;
                     sequenceFine at 120, a reading

The spacing divides the pool's lip and its place (60 particles per depth of 2.0 m, 33 mm), so every face
stands on the particles' lattice; the lip is then six particles thick, the least the scheme allows.

Each run first leaves one tank of the same water alone for as long. The water's energy drifts as it settles
on its lattice, so the energy the air has given it is read over the idle tank's.

Criteria, set before the build (2026-12-19; particle methods roadmap, item 22h), cross-checks against a
model itself checked in items 22e and 22g: (5) gentle: the chamber's level and the sea 3 h in front of the
lip within 5 percent of the boundary element run's largest, rms; (6) single: the wave's height at 3 h, the
work on the water, the chamber's largest fall and its peak pressure each within 5 percent of the boundary
element record, and half the spacing moves the height and the work by under 3 percent; (7) sequenceLower: all
eight waves within 5 percent of the boundary element record's; (8) every run: the water's energy never above
the work done on it by over 1 percent.

No laboratory record of a chamber fired like this was found, so the generator stays unvalidated as a whole.

    python chamberRuns.py <case> [--particles file.npz] [--frameEvery s]    one run; writes results/chamber_<case>.json
    python chamberRuns.py compare                                           the criteria over the records

With --particles the run also keeps the water within 4 h of each lip, every 0.1 s or every --frameEvery seconds (a
whole number of the 0.02 s gauge interval), for figures; the record is the same without it.

Sean Bowman [12/19/2026]

'''

import argparse
import json
import math
import time as timeModule

import numpy as np

from common import bemResultsDir, density, elevations, readRecord, rootMeanSquare, waterScheme, writeRecord
import coupledGeneratorRuns as bem  # common puts its folder on the path
from pysurf.bemChamber import ChamberGeometry
from pysurf.particleGenerator import ChamberTanks, ParticleGenerator
from pysurf.sphSolver import WcsphSolver

cases = {'gentle': dict(bem.cases['single'], pressureShare = 0.1, perDepth = 120),
         'single': dict(bem.cases['single'], perDepth = 60),
         'singleFine': dict(bem.cases['single'], perDepth = 120),
         'singleFinest': dict(bem.cases['single'], perDepth = 240),
         'sequenceLower': dict(bem.cases['sequenceLower'], perDepth = 60),
         'sequence': dict(bem.cases['sequence'], perDepth = 60),
         'sequenceFine': dict(bem.cases['sequence'], perDepth = 120)}
# Each case's boundary element record and where it is
references = {'gentle': ('chamber_bemGentle', None), 'single': ('coupledGenerator_single', bemResultsDir),
              'singleFine': ('coupledGenerator_single', bemResultsDir), 'singleFinest': ('coupledGenerator_single', bemResultsDir),
              'sequenceLower': ('coupledGenerator_sequenceLower', bemResultsDir),
              'sequence': ('coupledGenerator_sequence', bemResultsDir),
              'sequenceFine': ('coupledGenerator_sequence', bemResultsDir)}
gaugeEvery, energyEvery = 0.02, 0.1                                             # [s]

def water(settings: dict, count: int) -> tuple[ChamberTanks, WcsphSolver]:

    '''`count` of the case's tanks of still water and their solver.'''

    values = {**bem.pool, **settings}
    depth, spacing = values['depth'], values['depth'] / settings['perDepth']
    half = 0.5 * values['lipThickness']
    seaLength = half + math.ceil((bem.firingSeaLength(settings) - half) / spacing - 1e-9) * spacing
    geometry = ChamberGeometry(depth = depth, seaLength = seaLength, chamberLength = values['chamberLength'],
                               lipDraft = values['lipDraft'], lipThickness = values['lipThickness'])
    tanks = ChamberTanks(geometry, spacing, count = count, wallTop = depth + values['freeboard'])
    solver = WcsphSolver(waterScheme(tanks.length, tanks.wallTop, depth, spacing), boundary = tanks.boundary)
    solver.initialize(tanks.particles)

    return tanks, solver

def settlingEnergies(settings: dict, times: np.ndarray) -> np.ndarray:

    '''One idle tank's energy over its start at each time [J], over the chamber's width.'''

    tanks, solver = water(settings, 1)
    network, names, _ = bem.firingNetwork({**settings, 'chambers': 1})
    reader = ParticleGenerator(network, names, tanks)
    start, gained = reader.waterEnergies(solver).sum(), []
    for time in times:
        solver.advance(float(time))
        gained.append(reader.waterEnergies(solver).sum() - start)

    return np.array(gained)

def run(name: str, particlesFile: str = '', frameEvery: float = 0.1) -> dict:

    '''One case: the idle tank, then the firing and its series. With `particlesFile` the water within 4 h of each
    lip goes to that .npz file every `frameEvery` seconds [s], a whole number of gauge intervals.'''

    stopsPerFrame = round(frameEvery / gaugeEvery)
    if stopsPerFrame < 1 or abs(stopsPerFrame * gaugeEvery - frameEvery) > 1e-9:
        raise ValueError(f'frameEvery must be a whole number of {gaugeEvery} s gauge intervals, not {frameEvery} s')
    settings = cases[name]
    values = {**bem.pool, **settings}
    depth, count, end = values['depth'], values['chambers'], settings['endTime']
    started = timeModule.perf_counter()
    energyTimes = np.arange(1, round(end / energyEvery) + 1) * energyEvery
    settling = settlingEnergies(settings, energyTimes)
    print(f'{name}: idle tank done, gains {settling[-1]:.0f} J, {timeModule.perf_counter() - started:.0f} s', flush = True)

    tanks, solver = water(settings, count)
    network, names, startPressures = bem.firingNetwork(settings)
    generator = ParticleGenerator(network, names, tanks, startPressures = startPressures)
    generator.attach(solver)
    p, fluid = tanks.particles, tanks.particles.isFluid
    startMass, startEnergies = generator.totalMass(), generator.waterEnergies(solver)
    gauges = (tanks.lips[:, None] + np.array([3.0, 5.0]) * depth).ravel()
    # The slosh inside a chamber: the surface a fifth of the way from its back wall and from its lip
    inside = 0.2 * (values['chamberLength'] - 0.5 * values['lipThickness'])
    sides = np.column_stack([tanks.starts + inside, tanks.lips - 0.5 * values['lipThickness'] - inside]).ravel()
    seaTimes, seas, slopes, samples, frames, frameTimes = [], [], [], [], [], []
    stops = np.arange(1, round(end / gaugeEvery) + 1) * gaugeEvery
    ledger = generator.ledger
    for number, stop in enumerate(stops, start = 1):
        solver.advance(float(stop))
        seaTimes.append(solver.time)
        seas.append(elevations(p, gauges, depth, tanks.spacing).reshape(count, 2))
        slopes.append(elevations(p, sides, depth, tanks.spacing).reshape(count, 2))
        if abs(stop / energyEvery - round(stop / energyEvery)) < 1e-6:
            idle = settling[round(stop / energyEvery) - 1]
            gained = generator.waterEnergies(solver) - startEnergies
            samples.append({'time': solver.time, 'fanWork': ledger.fanWork, 'storedChange': ledger.stored - ledger.storedAtStart,
                            'valveLosses': ledger.valveLosses.tolist(), 'workOnWater': ledger.workOnWater.tolist(),
                            'imbalance': ledger.imbalance(), 'waterEnergies': (gained.sum(axis = 1) - idle).tolist(),
                            'kinetic': gained[:, 0].tolist(), 'settling': float(idle)})
        if particlesFile and number % stopsPerFrame == 0:
            tank = tanks.tankOf(p.positions[fluid, 0])
            place = p.positions[fluid, 0] - tanks.lips[tank]
            near = place < 4.0 * depth
            frames.append(np.column_stack([place[near], p.positions[fluid, 1][near],
                                           np.linalg.norm(p.velocities[fluid][near], axis = 1), tank[near]]).astype(np.float32))
            frameTimes.append(solver.time)
        if number % 25 == 0:
            gauge = generator.gaugePressures()
            print(f'{name}: t {solver.time:6.2f} of {end:.2f} s, step {solver.clock["step"]}, plenum {gauge[0] / 1000.0:.2f} kPa, '
                  'levels ' + ' '.join(f'{level:+.3f}' for level in generator.chamberLevels())
                  + f' m, {timeModule.perf_counter() - started:.0f} s', flush = True)
    if particlesFile:
        np.savez_compressed(particlesFile, times = np.array(frameTimes), **{f'f{k}': frame for k, frame in enumerate(frames)})
    # Water inside a lip or a wall would have leaked through it
    x, z = p.positions[fluid, 0], p.positions[fluid, 1]
    fromLip = np.abs(x - tanks.lips[tanks.tankOf(x)])
    leaked = int(np.sum((fromLip < 0.5 * values['lipThickness'] - tanks.spacing) & (z > depth - values['lipDraft'] + tanks.spacing)))

    # The air at every step, thinned to the gauges' times
    history = {key: np.array(series) for key, series in generator.history.items()}
    thin = lambda series: np.column_stack([np.interp(seaTimes, history['times'], column) for column in series.T])
    peaks = {'peakChamberPressure': history['pressures'][:, 1:].max(axis = 0).tolist(),
             'lowestChamberPressure': history['pressures'][:, 1:].min(axis = 0).tolist(),
             'lowestLevel': history['levels'].min(axis = 0).tolist()}

    return {'case': name, 'settings': settings, 'pool': bem.pool, 'stopped': None, 'spacing': tanks.spacing,
            'seaLength': tanks.geometry.seaLength, 'fluidParticles': int(fluid.sum()), 'steps': solver.clock['step'],
            'wallTime': timeModule.perf_counter() - started, 'massError': generator.totalMass() / startMass - 1.0,
            'leaked': leaked, 'linkNames': [link.name for link in network.links], **peaks, 'samples': samples,
            'series': {'times': np.round(seaTimes, 6).tolist(), 'gauges': np.round(seas, 6).tolist(),
                       'sides': np.round(slopes, 6).tolist(), 'levels': np.round(thin(history['levels']), 6).tolist(),
                       'plenumPressure': np.round(thin(history['pressures'][:, :1])[:, 0], 3).tolist(),
                       'chamberPressures': np.round(thin(history['pressures'][:, 1:]), 3).tolist()}}

#----------------------------------------------------------------------#
# -- Criteria -- #
#----------------------------------------------------------------------#

def balances(record: dict) -> dict:

    '''Criterion 8, the air's balance, and where the work went.'''

    values, samples = {**bem.pool, **record['settings']}, record['samples']
    fired = [sample for sample in samples if sample['time'] >= values['firstFiring'] + values['driveTime']]
    shares = [sum(sample['waterEnergies']) / sum(sample['workOnWater']) for sample in fired]
    last = samples[-1]

    return {'airError': max(abs(sample['imbalance']) for sample in samples) / last['fanWork'], 'fanWork': last['fanWork'],
            'workOnWater': last['workOnWater'], 'highestEnergyShare': max(shares), 'lastEnergyShare': shares[-1],
            'settlingOverWork': last['settling'] * values['chambers'] / sum(last['workOnWater']), 'massError': record['massError'],
            'leaked': record['leaked'], 'passesEnergy': bool(max(shares) < 1.01)}

def seriesDeparture(record: dict, reference: dict) -> dict:

    '''The chamber's level and the sea at 3 h against the reference's, rms over the reference's largest.'''

    times = np.array(record['series']['times'])
    result = {}
    for name, pick in (('level', lambda r: np.array(r['series']['levels'])[:, 0]),
                       ('sea', lambda r: np.array(r['series']['gauges'])[:, 0, 0])):
        expected = np.interp(times, reference['series']['times'], pick(reference))
        result[name] = rootMeanSquare(pick(record) - expected) / float(np.max(np.abs(expected)))

    return result

def compare() -> dict:

    '''Criteria (5) to (8) over the records there are.'''

    readings = {}
    for name in cases:
        record, reference = readRecord(f'chamber_{name}'), readRecord(*references[name])
        if not record:
            continue
        reading = balances(record)
        reading['waves'] = [[round(wave['height'], 4) for wave in chamber] for chamber in bem.waveHeights(record)]
        reading.update({key: record[key] for key in ('peakChamberPressure', 'lowestChamberPressure', 'lowestLevel')})
        if reference:
            expected = {'waves': bem.waveHeights(reference), 'pressure': np.max(reference['series']['chamberPressures'], axis = 0),
                        'fall': np.min(reference['series']['levels'], axis = 0), 'work': reference['samples'][-1]['workOnWater']}
            reading['waveErrors'] = [[own / other['height'] - 1.0 for own, other in zip(mine, theirs)]
                                     for mine, theirs in zip(reading['waves'], expected['waves'])]
            reading['departure'] = seriesDeparture(record, reference)
            if reference['stopped'] is None:
                reading['workError'] = [own / other - 1.0 for own, other in zip(reading['workOnWater'], expected['work'])]
                reading['fallError'] = [own / other - 1.0 for own, other in zip(record['lowestLevel'], expected['fall'])]
                reading['pressureError'] = [own / other - 1.0 for own, other in zip(record['peakChamberPressure'], expected['pressure'])]
            if name == 'gentle':
                reading['passes'] = bool(max(reading['departure'].values()) < 0.05)
            elif name in ('single', 'singleFine', 'singleFinest'):
                reading['passes'] = bool(max(abs(error) for error in (
                    reading['waveErrors'][0][0], reading['workError'][0], reading['fallError'][0], reading['pressureError'][0])) < 0.05)
            elif name == 'sequenceLower':
                reading['passes'] = bool(max(abs(error) for chamber in reading['waveErrors'] for error in chamber) < 0.05)
        readings[name] = reading
    for coarse, fine in (('single', 'singleFine'), ('singleFine', 'singleFinest')):
        if coarse in readings and fine in readings:
            height = readings[fine]['waves'][0][0] / readings[coarse]['waves'][0][0] - 1.0
            work = readings[fine]['workOnWater'][0] / readings[coarse]['workOnWater'][0] - 1.0
            readings[f'{coarse} to {fine}'] = {'height': height, 'workOnWater': work,
                                              'passes': bool(max(abs(height), abs(work)) < 0.03)}

    return readings

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'The coupled pneumatic generator in the particle model')
    parser.add_argument('case', choices = [*cases, 'bemGentle', 'compare'])
    parser.add_argument('--particles', default = '', help = 'an .npz file for the water near the chambers')
    parser.add_argument('--frameEvery', type = float, default = 0.1, help = 'seconds between those frames, a whole number of 0.02 s')
    arguments = parser.parse_args()
    if arguments.case == 'compare':
        print(json.dumps(compare(), indent = 1, default = float))
    else:
        result = bem.runFiring('gentle', dict(bem.cases['single'], pressureShare = 0.1), arguments.particles) \
            if arguments.case == 'bemGentle' else run(arguments.case, arguments.particles, arguments.frameEvery)
        writeRecord(f'chamber_{arguments.case}', result)
        print({key: value for key, value in result.items() if not isinstance(value, (list, dict))})
