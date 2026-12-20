# -- Item 22g: the coupled pneumatic generator, its linear limits and its energy balance -- #

'''

A fan, a plenum, valves and chambers of air stepped together with the water under them
(`coupledGenerator.CoupledGenerator`), run against linear theory where one applies and against its own
energy balance at a pool's scale.

    absorption1.5   item 22e's compressible1.5 case with its turbine replaced by an air network: a piston's
                    wave of H/h = 0.004 at Kh = 1.5 on a chamber of a/h = 0.696, b/h = 0.25, t/h = 0.01 with
                    V_0 = lambda_2 gamma p_a W (lambda_2~ = 0.35), vented by one valve inside its linear
                    stretch, C_d A set so the flow is lambda_1 P (lambda_1~ = 1)
    firingLinear    the pool chamber's proportions with a thin lip (t/h = 0.01), fired from a plenum at 1
                    percent of the pool's pressure
    single          one pool chamber on a quarter of the plenum and fan, fired once
    singleFine      single at half the spacing
    sequence        four pool chambers on one plenum and fan, fired 1 s apart, two cycles 10 s apart, each
                    chamber on its own slice of water
    sequenceLower   sequence at 5 kPa, added after sequence stopped in its second cycle; read against
                    criterion 4 and not one of the judged cases

The pool chamber: h = 2.0 m, W = 4.0 m, neighbors 1 s apart and cycles 10 s apart follow Surf Loch's
patent (US 9,777,494 B2), whose examples give those values. The chamber's length (3.0 m) and freeboard
(2.0 m), the lip (draft 1.2 m, 0.2 m thick), the valves, and one plenum and fan for four chambers are not
published and are illustrative inputs. The pressure, 6 kPa with the fan's shutoff the same, was set by
short runs of one chamber on a quarter of the plenum and fan: harder pushes end with the returning water
overturning inside the chamber, on the first firing or on a second one 10 s later, where the boundary
element model stops, so one push makes a wave of about 0.5 m and not the patent's example of 1.0 m. The
whole plenum sags less than a quarter of it and pushes a lone chamber harder, so the short runs did not
cover the sequence: there the limit for a second firing lies between 5.0 and 5.3 kPa.

Criteria, set before the build and any run (2026-12-19; particle methods roadmap, item 22g): (2)
absorption1.5: E within 0.03 of Porter's (2025) theory and |p_i| within 5 percent, and against item 22e's
run with the turbine in the boundary element model E within 0.005 and |p_i| within 0.5 percent; (3)
firingLinear: the sea 3 h in front of the lip against linear theory driven by the run's own chamber
pressure, rms within 3 percent of its peak and its highest crest within 3 percent, and the chamber's level
the same way, rms within 3 percent of its largest fall; (4) single and sequence: the air's energy balance
within 1e-6 of the fan's work, and the water's energy over still water within 1 percent of the work the
air has done on it at every sample after the first firing; (5) singleFine moves the first wave's height
at 3 h and the work on the water by under 2 percent. Criterion (1), the implementation's checks, is
tests/testCoupledGenerator.py.

    python coupledGeneratorRuns.py <case> [--surfaces file.npz]    one run; writes results/coupledGenerator_<case>.json
    python coupledGeneratorRuns.py compare                         the criteria over the records

Sean Bowman [12/19/2026]

'''

import argparse
import json
import math
import sys
import time as timeModule
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here.parents[1] / 'src'), str(here)]

from scipy.interpolate import PchipInterpolator  # noqa: E402

import chamberBem  # noqa: E402
from pysurf import constants  # noqa: E402
from pysurf.airNetwork import AirNetwork, AirVolume, Fan, Valve, atmosphereName, firingSequence, orificeMassFlux  # noqa: E402
from pysurf.bemChamber import ChamberConfig, ChamberGeometry, ChamberSolver  # noqa: E402
from pysurf.bemSolver import surfaceCrossesItself  # noqa: E402
from pysurf.chamberTheory import chamberCoefficients  # noqa: E402
from pysurf.coupledGenerator import CoupledGenerator  # noqa: E402
from pysurf.errors import GeometryError  # noqa: E402
from pysurf.waveMakers import transferFunction  # noqa: E402

resultsDir = here / 'results'
gravity, density, pAtm = constants.gravity, constants.freshwaterDensity, constants.atmosphericPressure
densityAtm = pAtm / (constants.airGasConstant * constants.atmosphericTemperature)
criteria = {'theoryEfficiency': 0.03, 'theoryPressure': 0.05, 'turbineEfficiency': 0.005, 'turbinePressure': 0.005,
            'linearFiring': 0.03, 'airBalance': 1e-6, 'waterBalance': 0.01, 'resolution': 0.02}

# The pool chamber [SI]; the plenum, the fan and its start serve four chambers
pool = {'depth': 2.0, 'chamberLength': 3.0, 'lipDraft': 1.2, 'lipThickness': 0.2, 'width': 4.0, 'freeboard': 2.0,
        'plenumVolume': 200.0, 'plenumPressure': 6000.0, 'fanShutoff': 6000.0, 'fanFreeFlow': 60.0,
        'inletArea': 0.6, 'exhaustArea': 0.12, 'rampTime': 0.4, 'driveTime': 1.2, 'firstFiring': 0.5, 'interval': 1.0,
        'period': 10.0}
cases = {'absorption1.5': {'kind': 'absorption', 'reference': 'compressible1.5'},
         'firingLinear': {'kind': 'firing', 'chambers': 1, 'share': 0.25, 'pressureShare': 0.01, 'lipThickness': 0.02,
                          'endTime': 10.0},
         'single': {'kind': 'firing', 'chambers': 1, 'share': 0.25, 'endTime': 12.0},
         'singleFine': {'kind': 'firing', 'chambers': 1, 'share': 0.25, 'endTime': 12.0, 'spacingShare': 0.02},
         'sequence': {'kind': 'firing', 'chambers': 4, 'share': 1.0, 'cycles': 2, 'endTime': 21.0},
         'sequenceLower': {'kind': 'firing', 'chambers': 4, 'share': 1.0, 'cycles': 2, 'endTime': 21.0,
                           'plenumPressure': 5000.0, 'fanShutoff': 5000.0}}

#----------------------------------------------------------------------#
# -- Firing -- #
#----------------------------------------------------------------------#

def firingNetwork(settings: dict) -> tuple[AirNetwork, list, dict]:

    '''

    The pool's chambers on their share of the plenum and fan: the network, the chambers' names and the
    plenum's start. That start, the fan's shutoff and its free flow scale with `pressureShare`: the flow
    with its square root, as the valves' do.

    '''

    values = {**pool, **settings}
    share, pressureShare = values['share'], values.get('pressureShare', 1.0)
    planeArea = values['width'] * (values['chamberLength'] - 0.5 * values['lipThickness'])
    programs = firingSequence(values['chambers'], values['firstFiring'], values['interval'], values['driveTime'],
                              values['rampTime'], values.get('cycles', 1), values['period'])
    volumes = [AirVolume('plenum', values['plenumVolume'] * share)]
    links = [Fan.linear(atmosphereName, 'plenum', values['fanShutoff'] * pressureShare,
                        values['fanFreeFlow'] * share * math.sqrt(pressureShare))]
    names = []
    for j, (inlet, exhaust) in enumerate(programs):
        names.append(f'chamber{j}')
        volumes.append(AirVolume(f'chamber{j}', planeArea * values['freeboard'], waterPlaneArea = planeArea))
        links.append(Valve('plenum', f'chamber{j}', values['inletArea'], inlet, name = f'inlet{j}'))
        links.append(Valve(f'chamber{j}', atmosphereName, values['exhaustArea'], exhaust, name = f'exhaust{j}'))
    # A linear firing's chamber vents through pressures of a few Pa; keep the valves' linear stretch under them
    for link in links[1:]:
        link.linearBelow = min(1.0, pressureShare)
    return AirNetwork(volumes, links), names, {'plenum': pAtm + values['plenumPressure'] * pressureShare}

def firingSeaLength(settings: dict) -> float:
    '''A sea whose far wall sends nothing back to the gauge at 3 h before the end, at 1.1 times the long waves' speed [m].'''
    values = {**pool, **settings}
    depth = values['depth']
    return values.get('seaLength', 0.5 * (1.1 * math.sqrt(gravity * depth) * values['endTime'] + 3.0 * depth) + depth)

def firingGenerator(settings: dict) -> CoupledGenerator:
    '''The pool's chambers over boundary element slices.'''
    values = {**pool, **settings}
    spacing = values.get('spacingShare', 0.04) * values['depth']
    network, names, startPressures = firingNetwork(settings)
    slices = {}
    for name in names:
        geometry = ChamberGeometry(depth = values['depth'], seaLength = firingSeaLength(settings),
                                   chamberLength = values['chamberLength'], lipDraft = values['lipDraft'],
                                   lipThickness = values['lipThickness'])
        slices[name] = ChamberSolver(geometry, ChamberConfig(surfaceSpacing = spacing, bedSpacing = 2.5 * spacing))
    return CoupledGenerator(network, slices, startPressures = startPressures, workers = values['chambers'])

def runFiring(case: str, settings: dict, surfacesFile: str = '') -> dict:
    '''A firing case: the run and its series.'''
    generator = firingGenerator(settings)
    values = {**pool, **settings}
    depth, count = values['depth'], len(generator.slices)
    gauges = np.array([-3.0, -5.0]) * depth
    started, startMass = timeModule.time(), generator.totalMass()
    startEnergy = generator.waterEnergies()
    series = {name: [] for name in ('times', 'plenumPressure', 'chamberPressures', 'chamberImpulses', 'levels', 'gauges',
                                    'linkFlows', 'steepest')}
    samples, frames = [], []
    impulses = np.zeros(count)
    nextFrame = 0.0
    def record() -> None:
        gauge = generator.gaugePressures()
        series['times'].append(generator.time)
        series['plenumPressure'].append(float(gauge[0]))
        series['chamberPressures'].append(gauge[1:].tolist())
        series['chamberImpulses'].append(impulses.tolist())
        series['levels'].append(generator.chamberLevels().tolist())
        series['gauges'].append([solver.seaElevation(gauges).tolist() for solver in generator.slices])
        series['linkFlows'].append(generator.linkFlows().tolist())
        # The least dx / ds along the sea and the chamber: at zero a surface stands upright, under it overhangs
        series['steepest'].append([[float(np.min(np.diff(surface[:, 0]) / np.hypot(*np.diff(surface, axis = 0).T)))
                                    for surface in (solver.sea, solver.chamber)] for solver in generator.slices])
        if min(map(min, series['steepest'][-1])) < 0.0 and any(surfaceCrossesItself(surface, 0, len(surface)) for solver
                                                               in generator.slices for surface in (solver.sea, solver.chamber)):
            raise GeometryError('A surface has overturned and met itself.', context = {'time': generator.time})
    def sample() -> None:
        ledger = generator.ledger
        samples.append({'time': generator.time, 'fanWork': ledger.fanWork, 'fanAirEnergy': ledger.fanAirEnergy,
                        'storedChange': ledger.stored - ledger.storedAtStart, 'valveLosses': ledger.valveLosses.tolist(),
                        'workOnWater': ledger.workOnWater.tolist(), 'volumeMismatch': ledger.volumeMismatch.tolist(),
                        'imbalance': ledger.imbalance(), 'waterEnergies': (generator.waterEnergies() - startEnergy).tolist()})
    record()
    sample()
    stopped = None
    try:
        while generator.time < settings['endTime'] - 1e-9:
            if surfacesFile and generator.time >= nextFrame - 1e-9:
                frames.append((generator.time, [(solver.sea.copy(), solver.chamber.copy()) for solver in generator.slices]))
                nextFrame += 0.1
            generator.step(min(generator.stableTimeStep(), settings['endTime'] - generator.time))
            impulses = impulses + generator.lastImpulses
            record()
            if generator.steps % 10 == 0 or generator.time >= settings['endTime'] - 1e-9:
                sample()
            if generator.steps % 25 == 0:
                print(f'{case}: t {generator.time:6.2f} of {settings["endTime"]:.2f} s, step {generator.steps}, plenum '
                      f'{series["plenumPressure"][-1] / 1000.0:.2f} kPa, levels '
                      + ' '.join(f'{level:+.3f}' for level in series['levels'][-1])
                      + f' m, {timeModule.time() - started:.0f} s', flush = True)
    except (GeometryError, ValueError, MemoryError) as error:
        # The record up to here is kept; a case that stops short of its end does not pass. An overturned surface
        # can also end a step in the air's volume (ValueError) or in the regridding (MemoryError)
        stopped = {'time': generator.time, 'reason': f'{type(error).__name__}: ' + ' '.join(str(error).split())}
        print(f'{case}: stopped at t {generator.time:.2f} s, {stopped["reason"]}', flush = True)
    if surfacesFile:
        np.savez_compressed(surfacesFile, times = np.array([time for time, _ in frames]),
                            **{f'f{i}_{j}_{name}': surface for i, (_, slices) in enumerate(frames)
                               for j, pair in enumerate(slices) for name, surface in zip(('sea', 'chamber'), pair)})
    return {'case': case, 'settings': settings, 'pool': pool, 'stopped': stopped, 'gaugePlaces': gauges.tolist(),
            'seaLength': generator.slices[0].geometry.seaLength, 'spacing': generator.slices[0].config.surfaceSpacing,
            'steps': generator.steps, 'wallTime': timeModule.time() - started,
            'massError': generator.totalMass() / startMass - 1.0, 'linkNames': [link.name for link in generator.network.links],
            'series': {name: np.round(np.array(values), 8).tolist() for name, values in series.items()}, 'samples': samples}

#----------------------------------------------------------------------#
# -- Linear Theory -- #
#----------------------------------------------------------------------#

def linearResponse(times: np.ndarray, impulses: np.ndarray, place: float, depth: float, chamberRatio: float,
                   draftRatio: float, padding: int = 128, highest: float = 20.0) -> dict:

    '''

    Linear theory's sea elevation at `place` and chamber level under a chamber pressure given by its
    impulse: the Fourier synthesis of A^R P / (rho g) and q^R P / (i rho omega), with the coefficients of
    `chamberTheory` at each frequency up to Kh = `highest`.

    The transform repeats after `padding` spans. Linear theory lets the chamber's slosh ring for a long
    time, so a short repeat carries its tail back onto the start: 1.6 percent of the peak before the
    firing at 8 spans, 0.02 percent at 128.

    Returns the two series at `times` and the pressure the transform took.

    '''

    span = float(times[-1])
    count = 2 ** int(math.ceil(math.log2(len(times) * 4)))
    uniform = np.linspace(0.0, span, count, endpoint = False)
    pressure = PchipInterpolator(times, impulses).derivative()(uniform)
    total, step = count * padding, span / count
    transform = np.fft.rfft(pressure, total)
    omegas = 2.0 * math.pi * np.fft.rfftfreq(total, step)
    surface, level = np.zeros(omegas.size, dtype = complex), np.zeros(omegas.size, dtype = complex)
    # A steady pressure holds the level down by its head and sends nothing out
    level[0] = -transform[0] / (density * gravity)
    chamberLength = chamberRatio * depth
    for number, omega in enumerate(omegas[1:], start = 1):
        frequency = omega**2 * depth / gravity
        if frequency > highest:
            break
        theory = chamberCoefficients(frequency, chamberRatio, draftRatio, modes = 2000)
        # The theory's e^(-i omega t) against the transform's e^(+i omega t): conjugate each response
        outgoing = theory.radiatedAmplitude * np.exp(-1j * theory.wavenumber / depth * place)
        surface[number] = np.conj(outgoing) * transform[number] / (density * gravity)
        flux = np.conj(theory.radiatedFlux / (1j * density * omega)) * transform[number]
        level[number] = flux / (1j * omega * chamberLength)
    synthesized = {'surface': np.fft.irfft(surface, total)[:count], 'level': np.fft.irfft(level, total)[:count],
                   'pressure': pressure}
    return {name: np.interp(times, uniform, values) for name, values in synthesized.items()}

def judgeFiringLinear(record: dict) -> dict:
    '''Criterion 3: the linear firing against theory under its own pressure.'''
    values = {**pool, **record['settings']}
    series = {name: np.array(array) for name, array in record['series'].items()}
    depth, place = values['depth'], record['gaugePlaces'][0]
    response = linearResponse(series['times'], series['chamberImpulses'][:, 0], place, depth, values['chamberLength'] / depth,
                              values['lipDraft'] / depth)
    surface, level = series['gauges'][:, 0, 0], series['levels'][:, 0]
    weights = np.gradient(series['times'])
    rms = lambda difference: float(math.sqrt(np.sum(weights * difference**2) / np.sum(weights)))
    peak, fall = float(np.max(np.abs(response['surface']))), float(-np.min(response['level']))
    reading = {'surfaceRms': rms(surface - response['surface']) / peak,
               'crest': float(np.max(surface) / np.max(response['surface']) - 1.0),
               'trough': float(np.min(surface) / np.min(response['surface']) - 1.0),
               'levelRms': rms(level - response['level']) / fall, 'fall': float(np.min(level) / np.min(response['level']) - 1.0),
               'crestHeight': float(np.max(surface)), 'peakPressure': float(np.max(series['chamberPressures']))}
    reading['passes'] = bool(max(reading['surfaceRms'], abs(reading['crest']), reading['levelRms']) <= criteria['linearFiring'])
    return reading

#----------------------------------------------------------------------#
# -- Absorption -- #
#----------------------------------------------------------------------#

def runAbsorption(case: str, settings: dict) -> dict:
    '''Item 22e's scattering run, its turbine an air network of one chamber and one valve.'''
    reference = chamberBem.cases[settings['reference']]
    plan = chamberBem.layout(settings['reference'])
    depth, omega, period = chamberBem.depth, plan['omega'], plan['period']
    chamberLength, thickness = chamberBem.chamberRatio * depth, 0.01 * depth
    flowCoefficient = reference['flowTerm'] / (density * math.sqrt(gravity / chamberLength))          # lambda_1
    compressibility = chamberLength * reference['compressibility'] / (density * gravity)             # lambda_2
    # One meter of chamber: V_0 = lambda_2 gamma p_a, and a valve linear under 1 kPa passing rho_a lambda_1 P
    linearBelow = 1000.0
    area = flowCoefficient * densityAtm * linearBelow / orificeMassFlux(pAtm, densityAtm, linearBelow)
    network = AirNetwork([AirVolume('chamber', compressibility * constants.airHeatRatio * pAtm,
                                    waterPlaneArea = chamberLength - 0.5 * thickness)],
                         [Valve('chamber', atmosphereName, area, linearBelow = linearBelow)])
    geometry = ChamberGeometry(depth = depth, seaLength = plan['seaLength'], chamberLength = chamberLength,
                               lipDraft = chamberBem.draftRatio * depth, lipThickness = thickness)
    solver = ChamberSolver(geometry, ChamberConfig(surfaceSpacing = 0.04 * depth, bedSpacing = 0.1 * depth))
    stroke = chamberBem.heightShare * depth / float(transferFunction(np.array([plan['k'] * depth]), 'piston')[0])
    solver.attachPiston(chamberBem.PistonMotion(stroke, omega, 2.0 * period))
    generator = CoupledGenerator(network, {'chamber': solver})
    started = timeModule.time()
    times, elevations, pressures, fluxes = [], [], [], []
    while generator.time < plan['end'] - 1e-9:
        times.append(generator.time)
        elevations.append(solver.seaElevation(plan['gauges']))
        generator.step(min(generator.stableTimeStep(), plan['end'] - generator.time))
        pressures.append(solver.chamberPressure)
        fluxes.append(solver.chamberFlux)
        if generator.steps % 100 == 0:
            print(f'{case}: t {generator.time:7.2f} of {plan["end"]:.2f} s, step {generator.steps}, chamber '
                  f'{pressures[-1]:+.3f} Pa, {timeModule.time() - started:.0f} s', flush = True)
    times, elevations, pressures, fluxes = (np.array(values) for values in (times, elevations, pressures, fluxes))
    window = (times >= plan['start']) & (times <= plan['end'])
    fits = np.array([chamberBem.fitHarmonic(times[window], elevations[window, g], omega) for g in range(len(plan['gauges']))])
    outgoing = np.exp(-1j * plan['k'] * plan['gauges'])
    (incident, reflected), *_ = np.linalg.lstsq(np.column_stack([1.0 / outgoing, outgoing]), fits, rcond = None)
    efficiency = float(np.mean(pressures[window] * fluxes[window])
                       / (0.5 * density * gravity * abs(incident) ** 2 * plan['groupSpeed']))
    pressure = chamberBem.fitHarmonic(times[window], pressures[window], omega) / (density * gravity * incident)
    theory = chamberCoefficients(reference['frequency'], chamberBem.chamberRatio, chamberBem.draftRatio)
    turbine = theory.turbineParameter(reference['flowTerm'], reference['compressibility'])
    theoryE, theoryP = theory.efficiency(turbine), theory.chamberPressure(turbine)
    return {'case': case, 'settings': settings, 'valveArea': area, 'airVolume': network.volumes[0].volume,
            'steps': generator.steps, 'wallTime': timeModule.time() - started, 'incidentAmplitude': abs(incident),
            'efficiency': efficiency, 'theoryEfficiency': theoryE, 'chamberPressure': [pressure.real, pressure.imag],
            'theoryChamberPressure': [theoryP.real, theoryP.imag], 'reflection': abs(reflected / incident)}

def judgeAbsorption(record: dict) -> dict:
    '''Criterion 2: against Porter's theory and against item 22e's run.'''
    direct = json.loads((resultsDir / f'chamberBem_{record["settings"]["reference"]}.json').read_text(encoding = 'utf-8'))
    pressure, theory, turbine = (abs(complex(*values)) for values in (record['chamberPressure'], record['theoryChamberPressure'],
                                                                      direct['chamberPressure']))
    reading = {'efficiency': record['efficiency'], 'againstTheory': record['efficiency'] - record['theoryEfficiency'],
               'pressureAgainstTheory': pressure / theory - 1.0, 'againstTurbine': record['efficiency'] - direct['efficiency'],
               'pressureAgainstTurbine': pressure / turbine - 1.0}
    reading['passes'] = bool(abs(reading['againstTheory']) <= criteria['theoryEfficiency']
                             and abs(reading['pressureAgainstTheory']) <= criteria['theoryPressure']
                             and abs(reading['againstTurbine']) <= criteria['turbineEfficiency']
                             and abs(reading['pressureAgainstTurbine']) <= criteria['turbinePressure'])
    return reading

#----------------------------------------------------------------------#
# -- Pool Scale -- #
#----------------------------------------------------------------------#

def waveHeights(record: dict) -> list:
    '''Each chamber's waves at 3 h, one per firing the record follows through: the crest over the trough after it [m].'''
    values = {**pool, **record['settings']}
    times, gauges = np.array(record['series']['times']), np.array(record['series']['gauges'])[:, :, 0]
    travel = 3.0 * values['depth'] / math.sqrt(gravity * values['depth'])
    heights = []
    for chamber in range(gauges.shape[1]):
        own = []
        for cycle in range(values.get('cycles', 1)):
            firing = values['firstFiring'] + chamber * values['interval'] + cycle * values['period']
            if times[-1] < firing + travel + 5.0:           # a run that stopped leaves its last waves unfinished
                continue
            window = np.flatnonzero((times >= firing) & (times <= firing + travel + 5.0))
            crest = window[int(np.argmax(gauges[window, chamber]))]
            after = window[window >= crest]
            own.append({'crest': float(gauges[crest, chamber]), 'trough': float(np.min(gauges[after, chamber])),
                        'height': float(gauges[crest, chamber] - np.min(gauges[after, chamber])), 'time': float(times[crest])})
        heights.append(own)
    return heights

def judgePool(record: dict) -> dict:
    '''Criterion 4 and the pool's readings.'''
    values, samples = {**pool, **record['settings']}, record['samples']
    fanWork = np.array([sample['fanWork'] for sample in samples])
    # The fan's work grows from zero; the balance is judged against the run's whole
    airError = float(max(abs(sample['imbalance']) for sample in samples) / fanWork[-1])
    fired = [sample for sample in samples if sample['time'] >= values['firstFiring'] + values['driveTime']]
    waterErrors = [sum(sample['waterEnergies']) / sum(sample['workOnWater']) - 1.0 for sample in fired]
    last, series = samples[-1], record['series']
    names = record['linkNames']
    inletLoss = sum(loss for name, loss in zip(names, last['valveLosses']) if name.startswith('inlet'))
    exhaustLoss = sum(loss for name, loss in zip(names, last['valveLosses']) if name.startswith('exhaust'))
    work = np.array(last['workOnWater'])
    spent = last['fanWork'] - last['storedChange']
    return {'airError': airError, 'largestWaterError': max(waterErrors, key = abs), 'endWaterError': waterErrors[-1],
            'passes': bool(record['stopped'] is None and airError <= criteria['airBalance']
                           and max(map(abs, waterErrors)) <= criteria['waterBalance']),
            'stopped': record['stopped'],
            'fanWork': last['fanWork'], 'fanAirEnergy': last['fanAirEnergy'], 'storedChange': last['storedChange'],
            'inletLoss': inletLoss, 'exhaustLoss': exhaustLoss, 'workOnWater': work.tolist(),
            'shares': {'inlets': inletLoss / spent, 'exhausts': exhaustLoss / spent, 'water': float(work.sum()) / spent},
            'volumeMismatch': float(np.sum(last['volumeMismatch'])), 'massError': record['massError'],
            'waves': waveHeights(record), 'peakChamberPressure': np.max(np.array(series['chamberPressures']), axis = 0).tolist(),
            'lowestChamberPressure': np.min(np.array(series['chamberPressures']), axis = 0).tolist(),
            'lowestLevel': np.min(np.array(series['levels']), axis = 0).tolist(),
            'plenumRange': [float(np.min(series['plenumPressure'])), float(np.max(series['plenumPressure']))],
            'steepest': np.min(np.array(series['steepest']), axis = 0).tolist()}

def compare() -> dict:
    '''Every criterion over the records there are.'''
    def load(case: str):
        path = resultsDir / f'coupledGenerator_{case}.json'
        return json.loads(path.read_text(encoding = 'utf-8')) if path.exists() else None
    readings = {}
    records = {case: load(case) for case in cases}
    if records['absorption1.5']:
        readings['absorption1.5'] = judgeAbsorption(records['absorption1.5'])
    if records['firingLinear']:
        readings['firingLinear'] = judgeFiringLinear(records['firingLinear'])
    for case in ('single', 'singleFine', 'sequence', 'sequenceLower'):
        if records[case]:
            readings[case] = judgePool(records[case])
    if records['single'] and records['singleFine']:
        coarse, fine = readings['single'], readings['singleFine']
        height = fine['waves'][0][0]['height'] / coarse['waves'][0][0]['height'] - 1.0
        work = fine['workOnWater'][0] / coarse['workOnWater'][0] - 1.0
        readings['resolution'] = {'height': height, 'workOnWater': work,
                                  'passes': bool(max(abs(height), abs(work)) <= criteria['resolution'])}
    return readings

def writeRecord(name: str, record: dict) -> None:
    '''results/coupledGenerator_<name>.json, NumPy scalars as Python numbers.'''
    resultsDir.mkdir(parents = True, exist_ok = True)
    text = json.dumps(record, default = lambda value: value.item() if hasattr(value, 'item') else str(value))
    (resultsDir / f'coupledGenerator_{name}.json').write_text(text + '\n', encoding = 'utf-8', newline = '\n')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'The coupled pneumatic generator: linear limits and energy balance.')
    parser.add_argument('case', choices = sorted(cases) + ['compare'])
    parser.add_argument('--surfaces', default = '', help = 'an .npz file for the surfaces every 0.1 s')
    arguments = parser.parse_args()
    if arguments.case == 'compare':
        print(json.dumps(compare(), indent = 1))
    else:
        chosen = cases[arguments.case]
        result = runAbsorption(arguments.case, chosen) if chosen['kind'] == 'absorption' \
            else runFiring(arguments.case, chosen, arguments.surfaces)
        writeRecord(arguments.case, result)
        print(json.dumps({key: value for key, value in result.items() if key not in ('series', 'samples')}, indent = 1))
