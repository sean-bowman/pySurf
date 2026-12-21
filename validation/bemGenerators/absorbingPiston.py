
# -- Item 22f: the absorbing piston and the focused group in the boundary element model -- #

'''

The boundary element model's absorbing piston (`BemSolver.attachPiston(absorbing = True)`): its
speed is the signal's less sqrt(g / d) (eta - eta_target), eta read at the surface's end node on the
face (Schäffer and Klopman 2000, eq. 1). Flat tank, d = 1 m; surfaces at the shortest judged
wavelength over 30, and no coarser than d / 5.

    generation     22a's check 6 with the absorbing piston: a regular wave of H / d = 0.01 at kd 0.5,
                   1 and 2, read by least squares over a wavelength of gauges from 3 d out once the
                   ramped front has passed, before anything the far wall sends back arrives
    packet         a linear packet travelling toward the piston from rest in the tank, its wavenumber
                   spectrum a Gaussian about k_0 (width 0.4 k_0) made odd in k so it holds no mean
                   level, crest 0.005 d, at k_0 d = 0.5, 1 and 2; the waves toward and away from the
                   piston separated at four gauges from 3 d out by Mansard and Funke's least squares
                   (`seaStates.reflectionAnalysis`) over the whole record, which ends before the
                   reflected packet comes back from the far wall; |R(kd)| the ratio of their spectra
    wall           the same packet against the left wall held still; wall0.5half, a reading, at half
                   the crest, which halves any second-order share of the reading
    resonant       item 18c's resonant tank: 8 pi d long, a regular wave of H / d = 0.01 at kd 0.5 and 1
                   made by the absorbing piston for 18 periods; the wave leaving the piston over its
                   target over the last four periods, by Mansard and Funke at 3 d, 3 d + L/10 and
                   3 d + L/4
    focused        item 17's NewWave group (`seaStates.focusedGroup`, JONSWAP gamma 3.3, k_p d = 1,
                   256 components 0.6 to 2.5 f_p) made by the absorbing piston (`LinearPaddleMotion`),
                   linear crest 0.005 d, focused 15 d from the rest face; the surface at the focus
                   against the components' linear sum

The packet and focused tanks are long enough that the far wall's reflection stays under a hundredth
of the crest at the packet gauges, and under a thousandth at the focus, within the record. The
focused group's check needs the reflection's whole wave train, not only its stationary-phase group:
the early, unfocused part of the train comes back first (`pistonField` at the image point).

Criteria, set before the build and any run (2026-12-18; particle methods roadmap, item 22f):
(A) generation within 2 percent of Biesel's H / S at each kd; (B) |R(kd)| within 0.01 of
`waveMakers.absorptionReflection(kd, 'piston', 0)` (closed-form linear theory, Schäffer and
Skourup's balance with the near field) wherever the incident spectrum stands above a fifth of its
peak, the wall within 0.01 of 1, and at k_0 d = 2 halving the spacing moves |R| by under 0.005;
(C) the leaving wave within 0.02 of 1 / |1 - R e^(-2ikL)|; (D) the focus crest within 2 percent of
the linear crest, its time within 0.05 T_p, the record over 2 T_p either side within 3 percent of the
crest (rms). Readings: the piston's correction over its signal's stroke.

Cases: generation0.5, generation1, generation2; packet0.5, packet1, packet2, packet2fine (half
spacing); wall0.5, wall1, wall2; resonant0.5, resonant1; focused. Reading: wall0.5half.

    python absorbingPiston.py <case>     one run; writes results/absorbingPiston_<case>.json
    python absorbingPiston.py plan       each case's tank length, nodes and steps

Sean Bowman [12/18/2026]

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
from pysurf.seaStates import Spectrum, focusedGroup, reflectionAnalysis  # noqa: E402
from pysurf.waveMakers import LinearPaddleMotion, RegularPaddleMotion, absorptionReflection, transferFunction  # noqa: E402
from pysurf.waveTheory import dispersionWavenumber  # noqa: E402

resultsDir = here / 'results'
depth, gravity = 1.0, constants.gravity                     # [m], [m/s^2]
heightShare, packetCrest, focusCrest = 0.01, 0.005, 0.005   # over the depth
packetWidth = 0.4                                           # the packet's Gaussian width over k_0
cases = {f'generation{value:g}': {'kind': 'generation', 'kd': value} for value in (0.5, 1.0, 2.0)}
cases.update({f'packet{value:g}': {'kind': 'packet', 'kd': value, 'absorbing': True} for value in (0.5, 1.0, 2.0)})
cases['packet2fine'] = {'kind': 'packet', 'kd': 2.0, 'absorbing': True, 'fine': True}
cases.update({f'wall{value:g}': {'kind': 'packet', 'kd': value, 'absorbing': False} for value in (0.5, 1.0, 2.0)})
cases['wall0.5half'] = {'kind': 'packet', 'kd': 0.5, 'absorbing': False, 'crestShare': 0.5}
cases.update({f'resonant{value:g}': {'kind': 'resonant', 'kd': value} for value in (0.5, 1.0)})
cases['focused'] = {'kind': 'focused'}

def omegaOf(k):
    '''Linear dispersion at the tank's depth [rad/s].'''
    k = np.asarray(k, dtype = float)
    return np.sqrt(gravity * k * np.tanh(k * depth))

def groupSpeed(k):
    '''Linear group speed [m/s].'''
    k = np.asarray(k, dtype = float)
    kd = k * depth
    return 0.5 * omegaOf(k) / k * (1.0 + 2.0 * kd / np.sinh(2.0 * kd))

def spacingFor(wavelength: float, fine: bool = False) -> float:
    '''The shortest judged wavelength over 30, no coarser than d / 5 [m]; half that when `fine`.'''
    return min(wavelength / 30.0, 0.2 * depth) * (0.5 if fine else 1.0)

def basin(length: float, spacing: float) -> BemSolver:

    '''A flat closed tank of still water, its surface on nodes `spacing` apart.'''

    length = round(length / spacing) * spacing
    settings = dict(surfaceSpacing = spacing, crestSpacing = spacing, crestBehind = 0.0, crestAhead = 0.0,
                    transition = 1.0, bedSpacing = spacing)
    solver = BemSolver(Bathymetry([0.0, length], [0.0, 0.0], stillWaterLevel = depth), BemConfig(**settings))
    x = np.linspace(0.0, length, int(round(length / spacing)) + 1)
    solver.setSurface(np.column_stack([x, np.full_like(x, depth)]), np.zeros_like(x), regrid = False)

    return solver

def gaugeReading(solver: BemSolver, gauges: np.ndarray) -> np.ndarray:
    '''The surface over still water at the gauges [m].'''
    return np.interp(gauges, solver.surface[:, 0], solver.surface[:, 1]) - depth

def fixedStep(solver: BemSolver) -> float:
    '''The stable step of a small wave on the tank's spacing, held for the run so the gauges sample evenly [s].'''
    return solver.config.courantNumber * math.sqrt(solver.config.surfaceSpacing / gravity)

#----------------------------------------------------------------------#
# -- Layouts -- #
#----------------------------------------------------------------------#

def generationLayout(kd: float) -> dict:

    '''22a's check 6: ramp of 3 T, gauges over a wavelength from 3 d, read for 3 periods before any return.'''

    k = kd / depth
    omega = float(omegaOf(k))
    period, wavelength = 2.0 * math.pi / omega, 2.0 * math.pi / k
    rampTime, start = 3.0 * period, 3.0 * depth
    readFrom = rampTime + (start + wavelength) / float(groupSpeed(k)) + 2.0 * period
    readTo = readFrom + 3.0 * period
    # The far wall: nothing it sends back, at the long-wave speed, reaches the gauges before the read ends
    length = 0.5 * ((readTo + period) * math.sqrt(gravity * depth) + start + wavelength)

    return {'k': k, 'omega': omega, 'period': period, 'wavelength': wavelength, 'rampTime': rampTime,
            'gauges': start + np.linspace(0.0, wavelength, 17), 'readFrom': readFrom, 'end': readTo, 'length': length,
            'spacing': spacingFor(wavelength)}

def packetComponents(kd: float, length: float, crestShare: float = 1.0) -> tuple[np.ndarray, np.ndarray]:

    '''

    The packet's wavenumbers [rad/m] and amplitudes [m] about x = 0: a Gaussian of width 0.4 k_0
    made odd in k (so the packet holds no mean level), on a step of 2 pi / (16 length), scaled to a
    crest of 0.005 d times `crestShare`.

    '''

    k0 = kd / depth
    width = packetWidth * k0
    step = 2.0 * math.pi / (16.0 * length)
    k = np.arange(1, int((k0 + 5.0 * width) / step) + 1) * step
    weight = np.exp(-((k - k0) / width)**2) - np.exp(-((k + k0) / width)**2)
    x = np.linspace(-3.0 / width, 3.0 / width, 2001)
    crest = np.max(np.abs(np.cos(np.outer(x, k)) @ weight))

    return k, crestShare * packetCrest * depth * weight / crest

def packetSignals(k: np.ndarray, amplitude: np.ndarray, center: float, x: float, times: np.ndarray,
                  length: float | None = None) -> dict:

    '''

    Linear theory's packet at x [m] over `times` [s]: the incident packet travelling toward the
    piston from `center`, its full reflection from the wall at x = 0, and, with `length`, that
    reflection's return from the far wall.

    '''

    omega = omegaOf(k)
    phase = np.outer(times, omega)
    signals = {'incident': np.cos(k * (x - center) + phase) @ amplitude,
               'reflected': np.cos(k * (x + center) - phase) @ amplitude}
    if length is not None:
        # The reflected packet's image about the far wall, at 2 L + center, travelling toward -x
        signals['returned'] = np.cos(k * (2.0 * length - x + center) - phase) @ amplitude

    return signals

def pistonField(times: np.ndarray, displacement: np.ndarray, x: float, pad: int = 16) -> np.ndarray:

    '''

    The linear travelling wave [m] a piston's displacement history [m], sampled evenly from rest at
    `times` [s], makes x [m] down a channel without end: each frequency line of the zero-padded
    history times i TF(kd) e^(-i k x), the transform taken as numpy's e^(+i omega t). With x the
    image point 2 L - x of a far wall at L, it is that wall's full reflection.

    '''

    step = times[1] - times[0]
    count = pad * times.size
    lines = np.fft.rfft(displacement, count)
    omega = 2.0 * math.pi * np.fft.rfftfreq(count, step)
    k = np.array([float(dispersionWavenumber(w, depth, gravity)) if w > 0 else 0.0 for w in omega])
    gain = np.where(k > 0, 1j * transferFunction(np.where(k > 0, k, 1.0) * depth, 'piston') * np.exp(-1j * k * x), 0.0)

    return np.fft.irfft(lines * gain, count)[:times.size]

def packetLayout(kd: float, fine: bool = False) -> dict:

    '''

    The packet's tank: four gauges from 3 d spanning 0.3 of the central wavelength, the packet's
    center a hundredth-amplitude half width beyond the last gauge, the record ending when the
    reflected packet has passed the last gauge (under a hundredth of the crest there), and the tank
    long enough that the reflected packet's return from the far wall stays under a hundredth of the
    crest at the gauges within the record.

    '''

    k0 = kd / depth
    wavelength = 2.0 * math.pi / k0
    width = packetWidth * k0
    halfWidth = 2.0 * math.sqrt(math.log(100.0)) / width
    gauges = 3.0 * depth + wavelength * np.array([0.0, 0.1, 0.2, 0.3])
    center = gauges[-1] + halfWidth + 0.5 * wavelength
    shortest = 2.0 * math.pi / (k0 + math.sqrt(math.log(5.0)) * width)
    spacing = spacingFor(shortest, fine)
    k, amplitude = packetComponents(kd, 4.0 * center)
    crest = packetCrest * depth

    slowest = float(groupSpeed(k0 + 2.0 * width))
    times = np.arange(0.0, 3.0 * (center + gauges[-1] + halfWidth) / slowest, 0.05)
    reflected = np.abs(packetSignals(k, amplitude, center, gauges[-1], times)['reflected'])
    peak = int(np.argmax(reflected))
    after = np.nonzero(reflected[peak:] > 0.01 * crest)[0]
    end = float(times[peak + after[-1]]) + 1.0 if after.size else float(times[peak]) + 1.0
    record = times[times <= end]

    length = center + halfWidth + 0.5 * wavelength
    while np.max(np.abs(packetSignals(k, amplitude, center, gauges[-1], record, length)['returned'])) > 0.01 * crest:
        length += 0.25 * wavelength

    return {'k0': k0, 'wavelength': wavelength, 'gauges': gauges, 'center': center, 'end': end, 'length': length,
            'spacing': spacing, 'halfWidth': halfWidth, 'band': (k0 - math.sqrt(math.log(5.0)) * width,
                                                                k0 + math.sqrt(math.log(5.0)) * width)}

def resonantLayout(kd: float) -> dict:

    '''Item 18c's tank: 8 pi d, 18 periods after a ramp of 3 T, gauges at 3 d, 3 d + L/10 and 3 d + L/4.'''

    k = kd / depth
    omega = float(omegaOf(k))
    period, wavelength = 2.0 * math.pi / omega, 2.0 * math.pi / k
    length = 8.0 * math.pi * depth
    # A whole number of elements, so the tank keeps its resonant length
    spacing = length / math.ceil(length / spacingFor(wavelength))

    return {'k': k, 'omega': omega, 'period': period, 'wavelength': wavelength, 'rampTime': 3.0 * period,
            'length': length, 'end': 18.0 * period, 'spacing': spacing,
            'gauges': 3.0 * depth + wavelength * np.array([0.0, 0.1, 0.25])}

def focusedLayout() -> dict:

    '''

    The focused group's tank: T_p from k_p d = 1; a ramp of 2 T_p; the focus time late enough that
    the slowest component (2.5 f_p) leaves the piston a period after the ramp ends; the record to
    3 T_p past the focus; the tank long enough that the far wall's full reflection of the piston's
    linear field (`pistonField` at the image point 2 L - x_f, the ramped signal from rest) stays
    under a thousandth of the crest at the focus within the record, grown from the focus plus a peak
    wavelength by a quarter of one.

    '''

    kPeak = 1.0 / depth
    omegaPeak = float(omegaOf(kPeak))
    peakPeriod = 2.0 * math.pi / omegaPeak
    wavelength = 2.0 * math.pi / kPeak
    focusX, rampTime = 15.0 * depth, 2.0 * peakPeriod
    kSlow = float(dispersionWavenumber(2.5 * omegaPeak, depth, gravity))
    focusTime = rampTime + peakPeriod + focusX / float(groupSpeed(kSlow))
    end = focusTime + 3.0 * peakPeriod
    motion = LinearPaddleMotion(focusedSea(peakPeriod, focusX, focusTime), 'piston', rampTime)
    times = np.arange(0.0, end + 0.02, 0.02)
    stroke = motion.displacement(times)
    length = focusX + wavelength
    while np.max(np.abs(pistonField(times, stroke, 2.0 * length - focusX, pad = 32))) > 1e-3 * focusCrest * depth:
        length += 0.25 * wavelength

    return {'peakPeriod': peakPeriod, 'focusX': focusX, 'focusTime': focusTime, 'rampTime': rampTime, 'end': end,
            'length': length, 'spacing': spacingFor(2.0 * math.pi / kSlow), 'gauges': np.array([focusX])}

def focusedSea(peakPeriod: float, focusX: float, focusTime: float):
    '''Item 17's NewWave group: JONSWAP gamma 3.3, 256 components 0.6 to 2.5 f_p, linear crest 0.005 d at the focus.'''
    spectrum = Spectrum('jonswap', 0.01 * depth, peakPeriod, 3.3)
    return focusedGroup(spectrum, depth, focusCrest * depth, focusX, focusTime, 256, (0.6, 2.5))

def layout(case: str) -> dict:
    '''The case's tank.'''
    settings = cases[case]
    match settings['kind']:
        case 'generation':
            return generationLayout(settings['kd'])
        case 'packet':
            return packetLayout(settings['kd'], settings.get('fine', False))
        case 'resonant':
            return resonantLayout(settings['kd'])
        case 'focused':
            return focusedLayout()

#----------------------------------------------------------------------#
# -- Runs -- #
#----------------------------------------------------------------------#

def runGeneration(kd: float, plan: dict) -> dict:

    '''22a's check 6 with the absorbing piston.'''

    solver = basin(plan['length'], plan['spacing'])
    motion = RegularPaddleMotion(heightShare * depth, plan['period'], depth, plan['rampTime'], secondOrder = False)
    solver.attachPiston(motion, absorbing = True)
    gauges, k, omega, period = plan['gauges'], plan['k'], plan['omega'], plan['period']
    times, records, corrections = [], [], []
    while solver.time < plan['end'] - 1e-9:
        solver.step(maxTimeStep = 0.05 * period)
        corrections.append(solver.pistonCorrection)
        if solver.time >= plan['readFrom']:
            times.append(solver.time)
            records.append(gaugeReading(solver, gauges))

    t, x = np.meshgrid(np.array(times), gauges, indexing = 'ij')
    t, x, eta = t.ravel(), x.ravel(), np.array(records).ravel()
    columns = [np.cos(k * x - omega * t), np.sin(k * x - omega * t), np.cos(k * x + omega * t), np.sin(k * x + omega * t),
               np.ones_like(t)]
    solution = np.linalg.lstsq(np.column_stack(columns), eta, rcond = None)[0]
    height = 2.0 * math.hypot(solution[0], solution[1])
    target = heightShare * depth
    error = height / target - 1.0
    stroke = float(motion.amplitudes[0])

    return {'height': height, 'target': target, 'error': error, 'reflected': 2.0 * math.hypot(solution[2], solution[3]),
            'correctionOverStroke': float(np.max(np.abs(corrections))) / stroke, 'steps': solver.steps,
            'passes': bool(abs(error) <= 0.02), 'criterion': 'within 2 percent of Biesel H/S'}

def runPacket(kd: float, absorbing: bool, plan: dict, crestShare: float = 1.0) -> dict:

    '''The packet against the absorbing piston or the wall, separated at four gauges.'''

    solver = basin(plan['length'], plan['spacing'])
    x = solver.surface[:, 0]
    k, amplitude = packetComponents(kd, 4.0 * plan['center'], crestShare)
    eta = np.cos(np.outer(x - plan['center'], k)) @ amplitude
    # A wave travelling toward -x: eta = a cos(k x + omega t), phi = -(g a / omega) sin(k x + omega t) at the surface
    phi = -np.sin(np.outer(x - plan['center'], k)) @ (gravity * amplitude / omegaOf(k))
    solver.setSurface(np.column_stack([x, depth + eta]), phi, regrid = False)
    if absorbing:
        solver.attachPiston(None, absorbing = True)
    gauges = plan['gauges']
    timeStep = fixedStep(solver)
    records, corrections = [gaugeReading(solver, gauges)], [0.0]
    while solver.time < plan['end'] - 1e-9:
        solver.step(timeStep = timeStep)
        records.append(gaugeReading(solver, gauges))
        corrections.append(solver.pistonCorrection)
    records = np.array(records).T

    # The records start and end in still water, so zero padding only refines the frequency lines
    padded = np.pad(records, ((0, 0), (0, 3 * records.shape[1])))
    waves = reflectionAnalysis(padded, gauges, timeStep, depth)
    frequency, away, toward = waves['frequency'], waves['incident'], waves['reflected']
    usable = np.isfinite(away) & np.isfinite(toward)
    band = usable & (toward >= 0.2 * np.nanmax(toward[usable]))
    kdLine = np.array([float(dispersionWavenumber(2.0 * math.pi * f, depth, gravity)) * depth if f > 0 else 0.0
                       for f in frequency])
    share = np.where(usable, away / np.where(toward > 0, toward, np.nan), np.nan)
    theory = absorptionReflection(np.where(kdLine > 0, kdLine, 1.0), 'piston', 0.0) if absorbing else np.ones_like(kdLine)
    error = np.abs(share - theory)
    worst = float(np.nanmax(error[band]))

    return {'kdBand': [float(kdLine[band].min()), float(kdLine[band].max())], 'worstError': worst,
            'meanShare': float(np.mean(share[band])), 'meanTheory': float(np.mean(theory[band])),
            'kd': kdLine[band].tolist(), 'share': share[band].tolist(), 'theory': theory[band].tolist(),
            'towardSpectrum': toward[band].tolist(), 'timeStep': timeStep, 'records': records.tolist(),
            'gauges': gauges.tolist(), 'faceTravel': float(np.max(np.abs(corrections))), 'steps': solver.steps,
            'passes': bool(worst <= 0.01), 'criterion': ('|R| within 0.01 of absorptionReflection' if absorbing
                                                         else '|R| within 0.01 of 1')}

def runResonant(kd: float, plan: dict) -> dict:

    '''Item 18c's resonant tank with the absorbing piston: the leaving wave over its target.'''

    solver = basin(plan['length'], plan['spacing'])
    motion = RegularPaddleMotion(heightShare * depth, plan['period'], depth, plan['rampTime'], secondOrder = False)
    solver.attachPiston(motion, absorbing = True)
    period, gauges = plan['period'], plan['gauges']
    perPeriod = int(math.ceil(period / fixedStep(solver)))
    timeStep = period / perPeriod
    records, corrections = [gaugeReading(solver, gauges)], [0.0]
    for _ in range(18 * perPeriod):
        solver.step(timeStep = timeStep)
        records.append(gaugeReading(solver, gauges))
        corrections.append(solver.pistonCorrection)
    records = np.array(records).T

    window = records[:, -4 * perPeriod:]
    waves = reflectionAnalysis(window, gauges, timeStep, depth)
    amplitude = 0.5 * heightShare * depth
    leaving, arriving = float(waves['incident'][4]) / amplitude, float(waves['reflected'][4]) / amplitude
    share = complex(absorptionReflection(kd, 'piston', 0.0, phase = True))
    length = solver.bathymetry.endX
    theory = 1.0 / abs(1.0 - share * np.exp(-2j * kd * length / depth))
    stroke = float(motion.amplitudes[0])

    return {'leavingOverTarget': leaving, 'arrivingOverTarget': arriving, 'theory': theory,
            'error': leaving - theory, 'perPeriod': perPeriod, 'records': records.tolist(),
            'gauges': gauges.tolist(), 'corrections': corrections,
            'correctionOverStroke': float(np.max(np.abs(corrections[-4 * perPeriod:]))) / stroke,
            'steps': solver.steps, 'passes': bool(abs(leaving - theory) <= 0.02),
            'criterion': 'leaving within 0.02 of 1/|1 - R exp(-2ikL)|'}

def runFocused(plan: dict) -> dict:

    '''The NewWave group made by the absorbing piston, against its linear sum at the focus.'''

    peakPeriod = plan['peakPeriod']
    sea = focusedSea(peakPeriod, plan['focusX'], plan['focusTime'])
    motion = LinearPaddleMotion(sea, 'piston', plan['rampTime'])
    solver = basin(plan['length'], plan['spacing'])
    solver.attachPiston(motion, absorbing = True)
    timeStep = fixedStep(solver)
    gauge = plan['gauges']
    times, records, corrections = [0.0], [float(gaugeReading(solver, gauge)[0])], [0.0]
    while solver.time < plan['end'] - 1e-9:
        solver.step(timeStep = timeStep)
        times.append(solver.time)
        records.append(float(gaugeReading(solver, gauge)[0]))
        corrections.append(solver.pistonCorrection)
    times, records = np.array(times), np.array(records)

    linear = np.cos(np.outer(times, -sea.omega) + sea.wavenumber * plan['focusX'] + sea.phase) @ sea.amplitude
    window = np.abs(times - plan['focusTime']) <= 2.0 * peakPeriod

    def crestOf(signal):
        '''The crest and its time, a parabola through the highest sample and its neighbors.'''
        index = int(np.argmax(np.where(window, signal, -np.inf)))
        left, middle, right = signal[index - 1:index + 2]
        offset = 0.5 * (left - right) / (left - 2.0 * middle + right)
        return middle - 0.25 * (left - right) * offset, times[index] + offset * timeStep

    crest, crestTime = crestOf(records)
    linearCrest, linearTime = crestOf(linear)
    crestError = crest / linearCrest - 1.0
    timeError = (crestTime - linearTime) / peakPeriod
    rms = float(np.sqrt(np.mean((records[window] - linear[window])**2))) / linearCrest
    early = times <= plan['rampTime']
    signal = np.sin(np.outer(times, sea.omega) - sea.phase) @ motion.amplitudes      # the signal without its ramp [m]

    return {'crest': crest, 'linearCrest': linearCrest, 'crestError': crestError, 'crestTime': crestTime,
            'linearTime': linearTime, 'timeErrorOverPeriod': timeError, 'rmsOverCrest': rms, 'times': times.tolist(),
            'record': records.tolist(), 'linear': linear.tolist(), 'corrections': corrections,
            'correctionOverStroke': float(np.max(np.abs(corrections)) / np.max(np.abs(signal))),
            'signalUnderRampOverPeak': float(np.max(np.abs(signal[early])) / np.max(np.abs(signal))),
            'steps': solver.steps,
            'passes': bool(abs(crestError) <= 0.02 and abs(timeError) <= 0.05 and rms <= 0.03),
            'criterion': 'crest within 2 percent, time within 0.05 T_p, rms within 3 percent of the crest'}

def run(case: str) -> dict:

    '''One case, with its settings, layout and wall time.'''

    settings, plan = cases[case], layout(case)
    began = timeModule.time()
    match settings['kind']:
        case 'generation':
            result = runGeneration(settings['kd'], plan)
        case 'packet':
            result = runPacket(settings['kd'], settings['absorbing'], plan, settings.get('crestShare', 1.0))
        case 'resonant':
            result = runResonant(settings['kd'], plan)
        case 'focused':
            result = runFocused(plan)
    result.update({'case': case, 'settings': settings, 'layout': plan, 'wallTime': timeModule.time() - began})

    return result

def toJson(value):
    '''NumPy values in a record as plain JSON.'''
    if isinstance(value, np.ndarray):
        return value.tolist()
    if hasattr(value, 'item'):
        return value.item()
    return str(value)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = __doc__.split('\n\n')[1])
    parser.add_argument('case', choices = sorted(cases) + ['plan'])
    arguments = parser.parse_args()
    if arguments.case == 'plan':
        for name in cases:
            plan = layout(name)
            nodes = int(round(plan['length'] / plan['spacing']))
            print(f"{name:14s} tank {plan['length']:6.1f} d, spacing {plan['spacing']:.4f} d, surface nodes {nodes:5d}, "
                  f"end {plan['end']:6.1f} s")
    else:
        result = run(arguments.case)
        resultsDir.mkdir(parents = True, exist_ok = True)
        text = json.dumps(result, indent = 1, default = toJson)
        (resultsDir / f'absorbingPiston_{arguments.case}.json').write_text(text, encoding = 'utf-8', newline = '\n')
        print(f"{arguments.case}: passes {result['passes']}, {result['wallTime']:.0f} s")
