# -- Item 22e-ii: the chamber in the boundary element model against Porter's linear theory -- #

'''

The pneumatic chamber run in the boundary element model (`bemChamber.ChamberSolver`) at small
amplitude, against Porter's (2025) linear theory (`chamberTheory`), at figures 3 to 5's geometry:
h = 1 m, a/h = 0.696 (lip center to back wall), b/h = 0.25, lip thickness t/h = 0.01, surfaces at
h/25, the lip's faces graded from t/4 at the tip by 1.05.

    radiation      the left wall still, the chamber's gauge pressure P = P_0 r(t) sin(omega t), P_0 =
                   0.002 rho g h, r a half-cosine ramp over two periods; the outgoing wave at nine sea
                   gauges from 3 h to 3 h + one wavelength from the lip and the chamber's flux Q, fitted
                   at omega over six periods from 8 T: A^R = rho g a_out / P^ (a_out the coefficient of
                   e^(-ikx)) and q^R = i rho omega Q^ / P^, P^ = i P_0
    scattering     the piston makes a wave of H/h = 0.004 (Biesel's stroke, the same ramp) and a linear
                   turbine sets P (lambda_1 = lambda_1~ / (rho (g/a)^(1/2)), lambda_2 = a lambda_2~ /
                   (rho g)); incident and reflected waves fitted at the same gauges, a_in e^(ikx) + a_ref
                   e^(-ikx), over six periods from the incident wave's arrival plus 8 T: E = mean(P Q) /
                   (rho g |a_in|^2 c_g / 2), p_i = P^ / (rho g a_in), R = a_ref / a_in

The sea is long enough that nothing the left wall or the piston sends back reaches a gauge inside the
window, taken at 1.3 c_g for the earliest arrival.

Cases: radiation0.8, radiation1.5, radiation2.5; scattering0.8, scattering1.5, scattering2.5 (lambda_1~ = 1,
lambda_2~ = 0); compressible1.5 (lambda_1~ = 1, lambda_2~ = 0.35); resolution1.5 (radiation at h/50);
thick1.5 (radiation at t/h = 0.02), resolution2.5 (radiation at h/50) and thin2.5 (radiation at t/h = 0.005),
readings.

Criteria, set before the build and any run (2026-12-18; particle methods roadmap, item 22e-ii): (2) the
radiated amplitude within 3 percent of |A^R| P_0 / (rho g), q^R within 3 percent in magnitude and 3
degrees in phase; (3) E within 0.03 of theory, |p_i| within 5 percent; (4) h/50 moves the radiated
amplitude and |q^R| by under 1 percent. Readings: the thicker lip; 1 - |R|^2 against E; the phase of
A^R and p_i; the energy balance in the radiation runs.

    python chamberBem.py <case>          one run; writes results/chamberBem_<case>.json
    python chamberBem.py plan            each case's sea length, nodes and steps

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
from pysurf.bemChamber import ChamberConfig, ChamberGeometry, ChamberSolver  # noqa: E402
from pysurf.chamberTheory import chamberCoefficients  # noqa: E402
from pysurf.waveMakers import transferFunction  # noqa: E402
from pysurf.waveTheory import dispersionWavenumber  # noqa: E402

resultsDir = here / 'results'
depth, gravity, density = 1.0, constants.gravity, constants.freshwaterDensity        # [m], [m/s^2], [kg/m^3]
chamberRatio, draftRatio = 0.696, 0.25
pressureShare, heightShare = 0.002, 0.004
cases = {f'radiation{value}': {'kind': 'radiation', 'frequency': value} for value in (0.8, 1.5, 2.5)}
cases.update({f'scattering{value}': {'kind': 'scattering', 'frequency': value, 'flowTerm': 1.0, 'compressibility': 0.0}
              for value in (0.8, 1.5, 2.5)})
cases['compressible1.5'] = {'kind': 'scattering', 'frequency': 1.5, 'flowTerm': 1.0, 'compressibility': 0.35}
cases['resolution1.5'] = {'kind': 'radiation', 'frequency': 1.5, 'spacing': 0.02}
cases['thick1.5'] = {'kind': 'radiation', 'frequency': 1.5, 'thickness': 0.02}
cases['resolution2.5'] = {'kind': 'radiation', 'frequency': 2.5, 'spacing': 0.02}
cases['thin2.5'] = {'kind': 'radiation', 'frequency': 2.5, 'thickness': 0.005}

def waveScales(frequency: float) -> dict:
    '''omega, k, the period, wavelength and group speed at Kh, from linear dispersion.'''
    omega = math.sqrt(frequency * gravity / depth)
    k = float(dispersionWavenumber(omega, depth, gravity))
    groupSpeed = 0.5 * omega / k * (1.0 + 2.0 * k * depth / math.sinh(2.0 * k * depth))
    return {'omega': omega, 'k': k, 'period': 2.0 * math.pi / omega, 'wavelength': 2.0 * math.pi / k, 'groupSpeed': groupSpeed}

def layout(case: str) -> dict:
    '''Gauges, the reading window and the sea's length for a case.'''
    settings = cases[case]
    scales = waveScales(settings['frequency'])
    period, wavelength, speed = scales['period'], scales['wavelength'], scales['groupSpeed']
    gauges = -(3.0 * depth + np.linspace(0.0, wavelength, 9))
    farthest = float(-gauges[-1])
    if settings['kind'] == 'radiation':
        start, end = 8.0 * period, 14.0 * period
        # The earliest wave back from the left wall reaches the gauge nearest it, `farthest` from the lip, after `end`
        seaLength = 0.5 * (1.3 * speed * end + farthest) + depth
    else:
        # Window from the incident wave's arrival at the lip plus eight periods, six periods long, before the piston's
        # second reflection reaches the farthest gauge
        seaLength = (14.0 * period * speed + farthest / 1.3) / (3.0 / 1.3 - 1.0) + depth
        seaLength = max(seaLength, farthest + 3.0 * depth)
        start = seaLength / speed + 8.0 * period
        end = start + 6.0 * period
    return {'gauges': gauges, 'start': start, 'end': end, 'seaLength': seaLength, **scales}

class PistonMotion:
    '''X(t) = (S / 2) r(t) sin(omega t), r a half-cosine ramp over `rampTime`.'''
    def __init__(self, stroke: float, omega: float, rampTime: float) -> None:
        self.stroke, self.omega, self.rampTime = stroke, omega, rampTime
    def _ramp(self, t: float) -> tuple[float, float]:
        if t >= self.rampTime:
            return 1.0, 0.0
        if t <= 0.0:
            return 0.0, 0.0
        phase = math.pi * t / self.rampTime
        return 0.5 * (1.0 - math.cos(phase)), 0.5 * math.pi / self.rampTime * math.sin(phase)
    def displacement(self, t: float) -> float:
        ramp, _ = self._ramp(t)
        return 0.5 * self.stroke * ramp * math.sin(self.omega * t)
    def velocity(self, t: float) -> float:
        ramp, rate = self._ramp(t)
        return 0.5 * self.stroke * (rate * math.sin(self.omega * t) + ramp * self.omega * math.cos(self.omega * t))

def fitHarmonic(times: np.ndarray, values: np.ndarray, omega: float) -> complex:
    '''The complex amplitude C of values = c0 + Re(C e^(-i omega t)) by least squares.'''
    basis = np.column_stack([np.ones_like(times), np.cos(omega * times), np.sin(omega * times)])
    solution, *_ = np.linalg.lstsq(basis, values, rcond = None)
    return complex(solution[1], solution[2])

def run(case: str) -> dict:
    '''One case: the run, its fits and the theory beside them.'''
    settings = cases[case]
    plan = layout(case)
    omega, k, period = plan['omega'], plan['k'], plan['period']
    thickness = settings.get('thickness', 0.01) * depth
    geometry = ChamberGeometry(depth = depth, seaLength = plan['seaLength'], chamberLength = chamberRatio * depth,
                               lipDraft = draftRatio * depth, lipThickness = thickness)
    solver = ChamberSolver(geometry, ChamberConfig(surfaceSpacing = settings.get('spacing', 0.04) * depth, bedSpacing = 0.1 * depth),
                           density = density)
    theory = chamberCoefficients(settings['frequency'], chamberRatio, draftRatio)
    ramp = 2.0 * period
    gauges = plan['gauges']
    if settings['kind'] == 'radiation':
        pressureAmplitude = pressureShare * density * gravity * depth
        solver.imposePressure(lambda t: pressureAmplitude * (0.5 * (1.0 - math.cos(math.pi * min(t, ramp) / ramp)))
                              * math.sin(omega * t))
    else:
        chamberLength = chamberRatio * depth
        solver.attachTurbine(settings['flowTerm'] / (density * math.sqrt(gravity / chamberLength)),
                             chamberLength * settings['compressibility'] / (density * gravity))
        stroke = heightShare * depth / float(transferFunction(np.array([k * depth]), 'piston')[0])
        solver.attachPiston(PistonMotion(stroke, omega, ramp))
    started = timeModule.time()
    times, elevations, pressures, fluxes, energies = [], [], [], [], []
    while solver.time < plan['end'] - 1e-9:
        times.append(solver.time)
        elevations.append(solver.seaElevation(gauges))
        solver.step(min(solver.stableTimeStep(), plan['end'] - solver.time))
        pressures.append(solver.chamberPressure)
        fluxes.append(solver.chamberFlux)
        if settings['kind'] == 'radiation' and solver.steps % 200 == 0:
            kinetic, potential = solver.energy()
            energies.append([solver.time, kinetic + potential, -solver.turbineEnergy])
        if solver.steps % 100 == 0:
            print(f'{case}: t {solver.time:7.2f} of {plan["end"]:.2f} s, step {solver.steps}, chamber level '
                  f'{solver.chamberLevel():+.5f} m, {timeModule.time() - started:.0f} s', flush = True)
    times, elevations = np.array(times), np.array(elevations)
    pressures, fluxes = np.array(pressures), np.array(fluxes)
    window = (times >= plan['start']) & (times <= plan['end'])
    gaugeFits = np.array([fitHarmonic(times[window], elevations[window, g], omega) for g in range(len(gauges))])
    pressureFit = fitHarmonic(times[window], pressures[window], omega)
    fluxFit = fitHarmonic(times[window], fluxes[window], omega)
    record = {'case': case, 'settings': settings, 'seaLength': plan['seaLength'], 'window': [plan['start'], plan['end']],
              'omega': omega, 'k': k, 'period': period, 'groupSpeed': plan['groupSpeed'], 'thickness': thickness,
              'spacing': solver.config.surfaceSpacing, 'steps': solver.steps, 'wallTime': timeModule.time() - started,
              'gauges': gauges.tolist(), 'theory': {'scatterReflection': [theory.scatterReflection.real, theory.scatterReflection.imag],
                                                    'scatteredFlux': [theory.scatteredFlux.real, theory.scatteredFlux.imag],
                                                    'radiatedAmplitude': [theory.radiatedAmplitude.real, theory.radiatedAmplitude.imag],
                                                    'radiatedFlux': [theory.radiatedFlux.real, theory.radiatedFlux.imag]}}
    outgoing = np.exp(-1j * k * gauges)
    if settings['kind'] == 'radiation':
        pressureComplex = 1j * pressureShare * density * gravity * depth
        system = np.column_stack([outgoing, 1.0 / outgoing])
        (outward, inward), *_ = np.linalg.lstsq(system, gaugeFits, rcond = None)
        measuredA = density * gravity * outward / pressureComplex
        measuredQ = 1j * density * omega * fluxFit / pressureComplex
        amplitudeError = abs(measuredA) / abs(theory.radiatedAmplitude) - 1.0
        fluxError = abs(measuredQ) / abs(theory.radiatedFlux) - 1.0
        phaseError = math.degrees(np.angle(measuredQ / theory.radiatedFlux))
        record.update({'radiatedAmplitude': [measuredA.real, measuredA.imag], 'inwardShare': abs(inward) / abs(outward),
                       'radiatedFlux': [measuredQ.real, measuredQ.imag], 'amplitudeError': amplitudeError,
                       'fluxError': fluxError, 'fluxPhaseError': phaseError,
                       'amplitudePhaseError': math.degrees(np.angle(measuredA / theory.radiatedAmplitude)),
                       'pressureFit': [pressureFit.real, pressureFit.imag], 'energy': energies,
                       'passes': bool(abs(amplitudeError) <= 0.03 and abs(fluxError) <= 0.03 and abs(phaseError) <= 3.0)})
    else:
        system = np.column_stack([1.0 / outgoing, outgoing])
        (incident, reflected), *_ = np.linalg.lstsq(system, gaugeFits, rcond = None)
        power = float(np.mean(pressures[window] * fluxes[window]))
        efficiency = power / (0.5 * density * gravity * abs(incident) ** 2 * plan['groupSpeed'])
        measuredP = pressureFit / (density * gravity * incident)
        turbine = theory.turbineParameter(settings['flowTerm'], settings['compressibility'])
        theoryE, theoryP = theory.efficiency(turbine), theory.chamberPressure(turbine)
        theoryR = theory.reflection(turbine)
        reflection = reflected / incident
        record.update({'incidentAmplitude': abs(incident), 'incidentHeightShare': 2.0 * abs(incident) / depth,
                       'efficiency': efficiency, 'theoryEfficiency': theoryE, 'efficiencyError': efficiency - theoryE,
                       'chamberPressure': [measuredP.real, measuredP.imag], 'theoryChamberPressure': [theoryP.real, theoryP.imag],
                       'pressureError': abs(measuredP) / abs(theoryP) - 1.0,
                       'pressurePhaseError': math.degrees(np.angle(measuredP / theoryP)),
                       'reflection': [reflection.real, reflection.imag], 'theoryReflection': [theoryR.real, theoryR.imag],
                       'oneLessReflectionSquared': 1.0 - abs(reflection) ** 2, 'turbinePower': power,
                       'passes': bool(abs(efficiency - theoryE) <= 0.03 and abs(abs(measuredP) / abs(theoryP) - 1.0) <= 0.05)})
    return record

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = "The chamber in the boundary element model against Porter's theory.")
    parser.add_argument('case', choices = sorted(cases) + ['plan'])
    arguments = parser.parse_args()
    if arguments.case == 'plan':
        for name in cases:
            plan = layout(name)
            spacing = cases[name].get('spacing', 0.04)
            print(f'{name:16s} sea {plan["seaLength"]:6.1f} h, window {plan["start"]:6.1f} to {plan["end"]:6.1f} s, '
                  f'surface nodes {plan["seaLength"] / spacing:6.0f}, T {plan["period"]:.2f} s, c_g {plan["groupSpeed"]:.2f} m/s')
    else:
        result = run(arguments.case)
        resultsDir.mkdir(parents = True, exist_ok = True)
        # NumPy scalars written as Python numbers
        text = json.dumps(result, indent = 1, default = lambda value: value.item() if hasattr(value, 'item') else str(value))
        (resultsDir / f'chamberBem_{arguments.case}.json').write_text(text, encoding = 'utf-8', newline = '\n')
        print(json.dumps({key: value for key, value in result.items() if key not in ('energy', 'gauges')}, indent = 1,
                         default = lambda value: value.item() if hasattr(value, 'item') else str(value)))
