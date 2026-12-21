# -- Item 22c: a pressure moving over the surface in the boundary element model -- #

'''

A patch of pressure put on still water at t = 0 and moving at U = F sqrt(gh) from then on
(`waveMakers.MovingPressure` through `BemSolver.applyPressure`), in a flat closed tank, h = 1 m. The
patch is Wu's (1987) eq. 18, p = (P / 2) (1 + cos(2 pi s / L)) over |s| <= L / 2 about its center.
Everything here is over h, sqrt(h / g) and rho g h.

    linear0.6      P = 1e-4, L = 2, F = 0.6 to t = 60: the transient and the lee wave behind it
    linear1        P = 1e-4, L = 2, F = 1 to t = 40; linear1fine at half the spacing
    linear1.3      P = 1e-4, L = 2, F = 1.3 to t = 40
    hydraulic0.5   P = 0.1, L = 60, F = 0.5 to t = 120; hydraulic0.5long in a longer tank
    hydraulic1.5   P = 0.1, L = 60, F = 1.5 to t = 90
    soliton0.1     P = 0.1, L = 2, F = 1 to t = 130; soliton0.1fine at half the spacing
    soliton0.05    P = 0.05, L = 2, F = 1 to t = 220
    soliton0.2     P = 0.2, L = 2, F = 1, a reading: the surface overturns under the patch

The linear surfaces take nodes a uniform spacing apart and no smoothing, which would take energy
from waves this short; the linear spacings come from short runs at h / 5, whose errors fall by four
per halving. The soliton runs take nodes half as far apart within 5 of the patch's center, moving
with it, and the five-point smoothing every 50 steps.

hydraulic0.5's starting wave comes back off the tank's left wall and reaches the patch's center from
t = 95 on: the exact linear level there at t = 120 is 5.9 percent off its steady value, against 0.0 with
the walls out of reach. hydraulic0.5long starts 65 from the left wall in a tank of 230, where the
reflections need until t = 200.

References, each computed here:

    linearSurface    the exact linear transient in the closed tank. The mode cos(k x), k = n pi over
                     the tank's length, obeys a'' + omega^2 a = -omega^2 p_n(t) / (rho g), p_n the
                     patch's share of it, and its Duhamel integral has a closed form, so the tank's
                     walls are in the reference
    leeWave          the steady wave behind a patch slower than sqrt(gh): tanh(k) / k = F^2, its
                     amplitude 2 P |f^(k)| k F^2 / (F^2 - sech^2(k)), f^ the patch's transform
    hydraulicLevel   the steady level under a patch long against the depth, fully nonlinear and
                     without dispersion: F^2 (1 / D^2 - 1) / 2 + D - 1 + P = 0
    forcedKdv        Wu's forced KdV equation (his eq. 15), in the patch's frame by a Fourier method
                     with an integrating factor. An approximate theory, exact as P goes to zero: its
                     comparison is a cross-check, not a validation

`reference` checks the forced KdV solver against Wu's exact forced soliton (his eq. 47) and, in his
regularized form (eq. 58), against his printed periods; and the lee wave's reading on the exact
transient.

Criteria, set before the build and any run (2026-12-18; particle methods roadmap, item 22c):
(A) linear runs: the surface over the whole tank at the end within 2 percent of the exact surface's
largest height, rms, and its highest crest within 2 percent; (B) lee wave at F = 0.6: the surface in
the patch's frame averaged over the last 22.4 (one period of the transient whose group keeps pace
with the patch), fitted at k over two lee wavelengths from 1.5 behind the patch's center, within 2
percent of the closed form; (C) hydraulic runs: the surface at the patch's center at the end within
2 percent of the closed form's deflection; (D) soliton runs, a cross-check: at P = 0.1 the period
between the first two drag maxima and the first soliton's height at the end within 10 percent of the
forced KdV solution's, read the same way, and both departures smaller at P = 0.05; (E) halving
the spacing moves linear1's crest, and soliton0.1's period and first soliton, by under 1 percent;
(F) the water's energy over still water within 1e-3 of the pressure's work at the end of every run.

Results (2026-12-19): (A), (B) and (E) pass; (C) passes but for hydraulic0.5, whose tank is too short;
(D) fails as set at P = 0.1 and its trend passes; (F) passes in the linear and hydraulic runs and
fails as set in the four soliton runs. Readings in README.md, The moving pressure.

    python movingPressure.py <case>       one run; writes results/movingPressure_<case>.json
    python movingPressure.py reference    the references' own checks; results/movingPressure_reference.json
    python movingPressure.py plan         each case's tank, nodes and record
    python movingPressure.py compare      (B), (D) and (E) across the finished runs, and a reading
                                          chosen after them: the first soliton's speed against the
                                          exact solitary wave of its height

References:
-----------
Wu, T.Y. (1987) -- Generation of upstream advancing solitons by moving disturbances, J. Fluid Mech.
    184, 75-99.

Sean Bowman [12/18/2026]

'''

import argparse
import json
import math
import sys
import time as timeModule
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1] / 'src'))

from pysurf import constants  # noqa: E402
from pysurf.bathymetry import Bathymetry  # noqa: E402
from pysurf.bemSolver import BemConfig, BemSolver  # noqa: E402
from pysurf.waveMakers import MovingPressure  # noqa: E402
from pysurf.waveTheory import exactSolitaryWave  # noqa: E402

resultsDir = here / 'results'
depth, gravity, density = 1.0, constants.gravity, constants.freshwaterDensity   # [m], [m/s^2], [kg/m^3]
timeScale = math.sqrt(depth / gravity)                                          # [s]
leeFroude, leeGap, leePeriod = 0.6, 1.5, 22.4
# start: the patch's center at t = 0; tank: its length; spacing: the surface nodes', all over h
cases = {
    'linear0.6': dict(kind = 'linear', pressure = 1e-4, width = 2.0, froude = 0.6, end = 60.0, start = 24.0, tank = 78.0, spacing = 0.05),
    'linear1': dict(kind = 'linear', pressure = 1e-4, width = 2.0, froude = 1.0, end = 40.0, start = 18.0, tank = 70.0, spacing = 0.1),
    'linear1fine': dict(kind = 'linear', pressure = 1e-4, width = 2.0, froude = 1.0, end = 40.0, start = 18.0, tank = 70.0, spacing = 0.05),
    'linear1.3': dict(kind = 'linear', pressure = 1e-4, width = 2.0, froude = 1.3, end = 40.0, start = 18.0, tank = 80.0, spacing = 0.08),
    'hydraulic0.5': dict(kind = 'hydraulic', pressure = 0.1, width = 60.0, froude = 0.5, end = 120.0, start = 40.0, tank = 170.0, spacing = 0.4),
    'hydraulic0.5long': dict(kind = 'hydraulic', pressure = 0.1, width = 60.0, froude = 0.5, end = 120.0, start = 65.0, tank = 230.0, spacing = 0.4),
    'hydraulic1.5': dict(kind = 'hydraulic', pressure = 0.1, width = 60.0, froude = 1.5, end = 90.0, start = 35.0, tank = 205.0, spacing = 0.4),
    'soliton0.1': dict(kind = 'soliton', pressure = 0.1, width = 2.0, froude = 1.0, end = 130.0, start = 30.0, tank = 190.0, spacing = 0.2, patchSpacing = 0.1),
    'soliton0.1fine': dict(kind = 'soliton', pressure = 0.1, width = 2.0, froude = 1.0, end = 130.0, start = 30.0, tank = 190.0, spacing = 0.1, patchSpacing = 0.05),
    'soliton0.05': dict(kind = 'soliton', pressure = 0.05, width = 2.0, froude = 1.0, end = 220.0, start = 30.0, tank = 275.0, spacing = 0.2, patchSpacing = 0.1),
    'soliton0.2': dict(kind = 'soliton', pressure = 0.2, width = 2.0, froude = 1.0, end = 30.0, start = 30.0, tank = 80.0, spacing = 0.1, patchSpacing = 0.05),
}
criteria = {
    'linear': 'surface over the tank within 2 percent of its largest height, rms; highest crest within 2 percent',
    'hydraulic': "surface at the patch's center within 2 percent of the closed form's deflection",
    'soliton': 'cross-check: period and first soliton within 10 percent of the forced KdV solution at P = 0.1',
}

#----------------------------------------------------------------------#
# -- References -- #
#----------------------------------------------------------------------#

def patchTransform(k, width: float) -> np.ndarray:

    '''The integral of Wu's patch, unit height, against cos(k s): (L / 2) sin(q) / q / (1 - (q / pi)^2), q = k L / 2.'''

    q = 0.5 * np.asarray(k, dtype = float) * width
    denominator = 1.0 - (q / math.pi)**2
    edge = np.abs(denominator) < 1e-6                           # q = pi, where the limit is 1/2

    return 0.5 * width * np.where(edge, 0.5, np.sinc(q / math.pi) / np.where(edge, 1.0, denominator))

def linearSurface(x, t: float, froude: float, width: float, start: float, tank: float, kMax: float = 60.0) -> np.ndarray:

    '''

    The exact linear surface at x and t over P / (rho g), the patch starting at `start` in a closed
    tank of length `tank`.

    '''

    k = np.arange(1, int(kMax * tank / math.pi) + 1) * math.pi / tank
    omega, sigma = np.sqrt(k * np.tanh(k)), k * froude

    def phaseIntegral(rate: np.ndarray) -> np.ndarray:
        # The integral of e^(i rate tau) from 0 to t, finite where rate = 0
        return t * np.exp(0.5j * rate * t) * np.sinc(rate * t / (2.0 * math.pi))

    response = -omega / 2.0j * (np.exp(1j * omega * t) * phaseIntegral(-(omega + sigma))
                                - np.exp(-1j * omega * t) * phaseIntegral(omega - sigma))
    modes = 2.0 / tank * patchTransform(k, width) * np.real(np.exp(-1j * k * start) * response)
    x = np.atleast_1d(np.asarray(x, dtype = float))

    return np.concatenate([np.cos(np.outer(part, k)) @ modes for part in np.array_split(x, max(1, len(x) // 200))])

def leeWave(froude: float, width: float) -> tuple[float, float]:

    '''The steady lee wave's wavenumber and its amplitude over P / (rho g).'''

    k = brentq(lambda q: math.tanh(q) / q - froude**2, 1e-6, 500.0)

    return k, float(2.0 * abs(patchTransform(k, width)) * k * froude**2 / (froude**2 - 1.0 / math.cosh(k)**2))

def leeAmplitude(offsets: np.ndarray, profile: np.ndarray, k: float) -> float:

    '''The amplitude at k of a profile over the two lee wavelengths from `leeGap` behind the patch's center.'''

    window = (offsets < -leeGap) & (offsets >= -leeGap - 4.0 * math.pi / k)
    basis = np.column_stack([np.cos(k * offsets[window]), np.sin(k * offsets[window]), np.ones(window.sum())])

    return float(np.hypot(*np.linalg.lstsq(basis, profile[window], rcond = None)[0][:2]))

def hydraulicLevel(pressure: float, froude: float) -> float:

    '''The steady surface under a long patch, over its still level: the root on the incoming flow's own branch.'''

    critical = froude**(2.0 / 3.0)
    energy = lambda d: 0.5 * froude**2 * (1.0 / d**2 - 1.0) + d - 1.0 + pressure

    return (brentq(energy, critical, 5.0) if froude < 1.0 else brentq(energy, 0.1, critical)) - 1.0

def forcedKdv(pressure: float, width: float, froude: float, end: float, regularized: bool = False, length: float = 500.0,
              count: int = 4096, timeStep: float = 0.02, shape = None, initial = None) -> dict:

    '''

    Wu's forced KdV equation for a patch moving toward +x, in the patch's frame, xi = x - F t:

        eta_t + (1 - F + 3 eta / 2) eta_xi + eta_xixixi / 6 = -p_xi / 2

    by a Fourier method in space (two-thirds dealiased) and fourth-order Runge-Kutta behind an
    integrating factor; `regularized` trades the third derivative for -eta_xxt / 6 (his eq. 58), as
    his printed numbers do. The outer 60 of each end absorbs, so short waves do not come round.
    Returns the grid, the times, the drag (the integral of p eta_xi) and the surfaces every 0.1.

    '''

    x = (np.arange(count) - count // 2) * length / count
    k = 2.0 * math.pi * np.fft.rfftfreq(count, length / count)
    patch = (np.where(np.abs(x) < 0.5 * width, 0.5 * pressure * (1.0 + np.cos(2.0 * math.pi * x / width)), 0.0)
             if shape is None else shape(x))
    slope = np.fft.irfft(1j * k * np.fft.rfft(patch), count)
    if regularized:
        inverse = 1.0 / (1.0 + k**2 / 6.0)
        linear = -1j * k * (1.0 - froude - froude * k**2 / 6.0) * inverse
    else:
        inverse = np.ones_like(k)
        linear = -1j * k * (1.0 - froude) + 1j * k**3 / 6.0
    forcing = -0.5j * k * np.fft.rfft(patch) * inverse
    kept = k < 2.0 / 3.0 * k[-1]
    whole, half = np.exp(linear * timeStep), np.exp(0.5 * linear * timeStep)

    def rate(spectrum: np.ndarray) -> np.ndarray:
        return kept * (forcing - 0.75j * k * inverse * np.fft.rfft(np.fft.irfft(spectrum, count)**2))

    edge = np.clip((np.abs(x) - 0.5 * length + 60.0) / 60.0, 0.0, 1.0)
    every = int(round(0.1 / timeStep))
    damping = np.exp(-0.5 * every * timeStep * edge**2) if initial is None else np.ones_like(x)
    spectrum = np.zeros(len(k), dtype = complex) if initial is None else np.fft.rfft(initial(x))
    times, drag, surfaces = [], [], []
    for step in range(1, int(round(end / timeStep)) + 1):
        a = rate(spectrum)
        b = rate(half * (spectrum + 0.5 * timeStep * a))
        c = rate(half * spectrum + 0.5 * timeStep * b)
        d = rate(whole * spectrum + timeStep * half * c)
        spectrum = whole * spectrum + timeStep / 6.0 * (whole * a + 2.0 * half * (b + c) + d)
        if step % every == 0:
            surface = np.fft.irfft(spectrum, count) * damping
            spectrum = np.fft.rfft(surface)
            times.append(step * timeStep)
            drag.append(-float(np.sum(slope * surface)) * length / count)
            surfaces.append(surface)

    return {'x': x, 'times': np.array(times), 'drag': np.array(drag), 'surfaces': np.array(surfaces)}

#----------------------------------------------------------------------#
# -- Readings -- #
#----------------------------------------------------------------------#

def dragMaxima(times: np.ndarray, drag: np.ndarray, separation: float = 12.0) -> list[float]:

    '''

    Times of the drag's maxima, each the highest within `separation` either side, on the drag
    averaged over 2 in time: a short ripple rides on the first part of the record.

    '''

    even = np.arange(times[0], times[-1], 0.1)
    values = np.interp(even, times, drag)
    smooth = np.convolve(np.pad(values, 10, mode = 'edge'), np.ones(21) / 21.0, mode = 'valid')
    reach = int(round(separation / 0.1))
    found = []
    for index in range(1, len(even) - 1):
        near = smooth[max(0, index - reach):index + reach + 1]
        if smooth[index] == near.max() and index + 10 < len(even) and smooth[index] > 0.0:
            found.append(float(even[index]))

    return found

def solitons(offsets: np.ndarray, surface: np.ndarray, pressure: float) -> list[tuple[float, float]]:

    '''Crests ahead of the patch higher than sqrt(P) / 3, nearest first: offset from its center and height.'''

    spline = CubicSpline(offsets, surface)
    crests = []
    for root in spline.derivative().roots(extrapolate = False):
        height = float(spline(root))
        if root > 1.5 and height > math.sqrt(pressure) / 3.0 and float(spline(root, 2)) < 0.0:
            crests.append((float(root), height))

    return sorted(crests)

def transcritical(offsets: np.ndarray, surface: np.ndarray, times: np.ndarray, drag: np.ndarray, pressure: float) -> dict:

    '''A transcritical run's readings: drag maxima, their first period, the crests ahead, and the level behind.'''

    maxima, crests = dragMaxima(times, drag), solitons(offsets, surface, pressure)
    behind = (offsets > -10.0) & (offsets < -3.0)
    first, last = (maxima[0], maxima[-1]) if len(maxima) > 1 else (0.5 * times[-1], times[-1])
    cycle = (times >= first) & (times <= last)

    return {'dragMaxima': maxima, 'period': maxima[1] - maxima[0] if len(maxima) > 1 else None,
            'crests': crests, 'firstSoliton': crests[-1][1] if crests else None,
            'levelBehind': float(np.mean(np.interp(np.linspace(-10.0, -3.0, 71), offsets, surface))) if behind.any() else None,
            'meanDrag': float(np.mean(np.interp(np.linspace(first, last, 500), times[cycle], drag[cycle])))}

def shedSoliton(record: dict, frames: int = 6) -> dict:

    '''

    The foremost crest of a soliton run over its last frames: its height, its speed over sqrt(gh)
    and the exact solitary wave's speed at that height (`waveTheory.exactSolitaryWave`). It runs
    onto still water, so once clear of the patch it should be that wave.

    '''

    settings = record['settings']
    grid = np.linspace(0.0, settings['tank'], len(record['frames'][0]))
    places, heights = [], []
    for t, frame in zip(record['frameTimes'][-frames:], record['frames'][-frames:]):
        center = settings['start'] + settings['froude'] * t
        offset, height = solitons(grid - center, np.array(frame), settings['pressure'])[-1]
        places.append(center + offset)
        heights.append(height)
    speed = float(np.polyfit(record['frameTimes'][-frames:], places, 1)[0])
    exact = float(exactSolitaryWave(round(heights[-1], 6)).froudeNumber)

    return {'height': heights[-1], 'heightChange': heights[-1] / heights[0] - 1.0, 'speed': speed, 'exactSpeed': exact,
            'error': speed / exact - 1.0}

#----------------------------------------------------------------------#
# -- Runs -- #
#----------------------------------------------------------------------#

def basin(case: dict) -> BemSolver:

    '''

    A case's flat closed tank of still water: surface nodes `spacing` apart, and `patchSpacing`
    within 5 h of the patch where the case gives one; the bed's nodes twice the surface's, at most
    h / 5, or the surface's own spacing where that is longer.

    '''

    spacing, length = case['spacing'] * depth, case['tank'] * depth
    settings = dict(surfaceSpacing = spacing, crestSpacing = spacing, crestBehind = 0.0, crestAhead = 0.0,
                    transition = 1.0, bedSpacing = max(spacing, min(2.0 * spacing, 0.2 * depth)), smoothingInterval = 0)
    if 'patchSpacing' in case:
        # The solver refines around the surface's highest node in `crestRange`; `run` holds that
        # range on the patch, and a zero steep angle keeps the fine spacing on a gentle surface
        settings.update(crestSpacing = case['patchSpacing'] * depth, crestBehind = 5.0 * depth, crestAhead = 5.0 * depth,
                        transition = 4.0 * depth, steepAngle = 0.0, smoothingInterval = 50,
                        crestRange = ((case['start'] - 1.0) * depth, (case['start'] + 1.0) * depth))
    solver = BemSolver(Bathymetry([0.0, length], [0.0, 0.0], stillWaterLevel = depth), BemConfig(**settings))
    x = np.linspace(0.0, length, int(round(length / spacing)) + 1)
    solver.setSurface(np.column_stack([x, np.full_like(x, depth)]), np.zeros_like(x), regrid = 'patchSpacing' in case)

    return solver

def run(name: str) -> dict:

    '''One case: the run, its record over h and sqrt(h / g), and its own criteria.'''

    case = cases[name]
    solver = basin(case)
    patch = MovingPressure(case['pressure'] * density * gravity * depth, case['width'] * depth,
                           case['froude'] * math.sqrt(gravity * depth), case['start'] * depth)
    solver.applyPressure(patch, density = density)
    started, shown = timeModule.perf_counter(), 0.0
    # Forty frames; the lee wave's average takes one every 0.5 over its period
    dueTimes = np.linspace(0.0, case['end'], 41)[1:]
    if case['kind'] == 'linear' and case['froude'] == leeFroude:
        dueTimes = np.union1d(dueTimes[dueTimes < case['end'] - leePeriod], np.arange(case['end'], case['end'] - leePeriod, -0.5))
    grid = np.linspace(0.0, case['tank'], int(round(case['tank'] / max(case['spacing'], 0.1))) + 1)
    times, drag, center, highest, frames, frameTimes = [], [], [], [], [], []
    overhangs = False
    while len(frames) < len(dueTimes):
        due = float(dueTimes[len(frames)]) * timeScale
        if 'patchSpacing' in case:
            place = patch.center(solver.time)
            solver.config.crestRange = (place - depth, place + depth)
        solver.step(maxTimeStep = max(due - solver.time, 1e-9))
        surface = solver.surface
        if np.any(np.diff(surface[:, 0]) <= 0.0):
            overhangs = True
            break
        times.append(solver.time / timeScale)
        drag.append(patch.drag(surface, solver.time) / (density * gravity * depth**2))
        level = CubicSpline(surface[:, 0] / depth, surface[:, 1] / depth - 1.0)
        center.append(float(level(patch.center(solver.time) / depth)))
        highest.append(float(surface[:, 1].max() / depth - 1.0))
        if solver.time >= due - 1e-9:
            frames.append(level(grid))
            frameTimes.append(times[-1])
        if timeModule.perf_counter() - shown > 60.0:
            shown = timeModule.perf_counter()
            print(f'{name}: t {times[-1]:7.2f} of {case["end"]:g}, highest {highest[-1]:.4g} h, {shown - started:.0f} s', flush = True)

    energy, work = sum(solver.energy(density)), solver.pressureWork
    surface = solver.surface
    x, eta = surface[:, 0] / depth, surface[:, 1] / depth - 1.0
    record = {'case': name, 'nodes': len(surface), 'settings': case, 'times': times, 'drag': drag, 'center': center, 'highest': highest,
              'x': x.tolist(), 'surface': eta.tolist(), 'frameTimes': frameTimes,
              'frames': [np.round(frame, 9).tolist() for frame in frames], 'overhangs': overhangs,
              'energyOverWorkLessOne': float(energy / work - 1.0), 'volume': float(solver.volume() / depth**2),
              'steps': solver.steps, 'wallTime': timeModule.perf_counter() - started}
    if overhangs:
        offset = x - patch.center(solver.time) / depth
        turned = int(np.argmin(np.diff(x)))
        record.update(passes = False, criterion = criteria[case['kind']] + '; the surface overhung first',
                      overhangTime = times[-1] if times else 0.0, overhangOffset = float(offset[turned]),
                      overhangHeight = float(eta[turned]))
        return record
    record.update(judge(case, record))
    record['passesEnergy'] = bool(abs(record['energyOverWorkLessOne']) < 1e-3)

    return record

def judge(case: dict, record: dict) -> dict:

    '''A finished run against its own reference.'''

    x, eta, end = np.array(record['x']), np.array(record['surface']), record['times'][-1]
    if case['kind'] == 'linear':
        fine = np.linspace(0.0, case['tank'], 8001)
        exact = case['pressure'] * linearSurface(fine, end, case['froude'], case['width'], case['start'], case['tank'])
        model = CubicSpline(x, eta)(fine)
        largest = float(np.max(np.abs(exact)))
        rms = float(np.sqrt(np.mean((model - exact)**2))) / largest
        crest = float(model.max() / exact.max() - 1.0)
        verdict = {'rmsOverLargest': rms, 'worstOverLargest': float(np.max(np.abs(model - exact))) / largest,
                   'crestError': crest, 'exactCrest': float(exact.max()), 'passes': rms < 0.02 and abs(crest) < 0.02}
        if case['froude'] == leeFroude:
            k, amplitude = leeWave(case['froude'], case['width'])
            offsets = np.linspace(-14.0, -1.0, 521)
            grid = np.linspace(0.0, case['tank'], len(record['frames'][0]))
            chosen = [(t, frame) for t, frame in zip(record['frameTimes'], record['frames']) if t > end - leePeriod + 1e-6]
            mean = np.mean([CubicSpline(grid, frame)(case['start'] + case['froude'] * t + offsets) for t, frame in chosen], axis = 0)
            read = leeAmplitude(offsets, mean, k) / case['pressure']
            verdict['lee'] = {'wavenumber': k, 'closedForm': amplitude, 'read': read, 'error': read / amplitude - 1.0,
                              'frames': len(chosen), 'passes': abs(read / amplitude - 1.0) < 0.02}
    elif case['kind'] == 'hydraulic':
        level = hydraulicLevel(case['pressure'], case['froude'])
        error = record['center'][-1] / level - 1.0
        earlier = float(np.interp(end - 10.0, record['times'], record['center']))
        verdict = {'closedForm': level, 'linear': -case['pressure'] / (1.0 - case['froude']**2), 'error': error,
                   'changeOverLastTen': record['center'][-1] / earlier - 1.0, 'passes': abs(error) < 0.02}
    else:
        offsets = x - case['start'] - case['froude'] * end
        model = transcritical(offsets, eta, np.array(record['times']), np.array(record['drag']), case['pressure'])
        theory = forcedKdv(case['pressure'], case['width'], case['froude'], case['end'])
        kdv = transcritical(theory['x'], theory['surfaces'][-1], theory['times'], theory['drag'], case['pressure'])
        departures = {key: model[key] / kdv[key] - 1.0 if model[key] and kdv[key] else None for key in ('period', 'firstSoliton')}
        close = all(value is not None and abs(value) < 0.1 for value in departures.values())
        verdict = {'model': model, 'forcedKdv': kdv, 'departures': departures, 'passes': close}
    verdict['criterion'] = criteria[case['kind']]

    return verdict

def referenceChecks() -> dict:

    '''The forced KdV solver against Wu's exact soliton and printed periods; the lee wave's reading on the exact transient.'''

    k = 0.6124                                                  # Wu's figure 5: a = 4 k^2 / 3 = 0.5 at F = 1
    height = 4.0 * k**2 / 3.0
    kept = forcedKdv(0.0, 2.0, 1.0, 60.0, shape = lambda x: -height**2 / np.cosh(k * x)**2,
                     initial = lambda x: height / np.cosh(k * x)**2)
    drift = float(np.max(np.abs(kept['surfaces'][-1] - height / np.cosh(k * kept['x'])**2)) / height)
    printed = {0.1: 58.0, 0.2: 32.4}
    periods = {}
    for pressure, end in ((0.1, 175.0), (0.2, 105.0)):
        for regularized in (True, False):
            solution = forcedKdv(pressure, 2.0, 1.0, end, regularized = regularized)
            maxima = dragMaxima(solution['times'], solution['drag'])
            mean = float(np.mean(np.diff(maxima)))
            periods[f'{pressure:g} {"regularized" if regularized else "equation 15"}'] = {
                'dragMaxima': maxima, 'meanPeriod': mean, 'printed': printed[pressure], 'error': mean / printed[pressure] - 1.0}
    wavenumber, amplitude = leeWave(leeFroude, 2.0)
    offsets, end = np.linspace(-14.0, -1.0, 521), cases['linear0.6']['end']
    frames = [linearSurface(300.0 + leeFroude * t + offsets, t, leeFroude, 2.0, 300.0, 900.0)
              for t in np.arange(end, end - leePeriod + 1e-6, -0.5)]
    read = leeAmplitude(offsets, np.mean(frames, axis = 0), wavenumber)

    return {'case': 'reference', 'forcedSolitonDrift': drift, 'periods': periods,
            'lee': {'closedForm': amplitude, 'readOnTransient': read, 'error': read / amplitude - 1.0}}

def compare() -> None:

    '''The criteria that take more than one run: (B), (D)'s trend and (E).'''

    def load(name: str) -> dict | None:
        path = resultsDir / f'movingPressure_{name}.json'
        return json.loads(path.read_text()) if path.exists() else None

    records = {name: load(name) for name in cases}
    for name, record in records.items():
        if record is None:
            print(f'{name}: not run')
            continue
        print(name, {key: value for key, value in record.items() if isinstance(value, (bool, int, float, str))})
        for key in ('lee', 'departures', 'model', 'forcedKdv'):
            if key in record:
                print('   ', key, record[key])
        if 'model' in record:
            print('    shed soliton against the exact solitary wave', shedSoliton(record))
    coarse, fine = records['linear1'], records['linear1fine']
    if coarse and fine:
        print('(E) linear1 crest moves', (1.0 + fine['crestError']) / (1.0 + coarse['crestError']) - 1.0)
    coarse, fine = records['soliton0.1'], records['soliton0.1fine']
    if coarse and fine and 'model' in coarse and 'model' in fine:
        for key in ('period', 'firstSoliton'):
            print(f'(E) soliton0.1 {key} moves', fine['model'][key] / coarse['model'][key] - 1.0)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'A moving pressure in the boundary element model')
    parser.add_argument('case', choices = [*cases, 'reference', 'plan', 'compare'])
    chosen = parser.parse_args().case
    if chosen == 'plan':
        for name, case in cases.items():
            print(f'{name:15s} tank {case["tank"]:6.1f} h, spacing {case["spacing"]:.2f} h, surface nodes '
                  f'{int(round(case["tank"] / case["spacing"])) + 1:5d}, end {case["end"]:6.1f}, '
                  f'patch ends at {case["start"] + case["froude"] * case["end"]:6.1f} h')
    elif chosen == 'compare':
        compare()
    else:
        result = referenceChecks() if chosen == 'reference' else run(chosen)
        resultsDir.mkdir(exist_ok = True)
        (resultsDir / f'movingPressure_{chosen}.json').write_text(json.dumps(result), newline = '\n')
        print({key: value for key, value in result.items() if not isinstance(value, list)})
