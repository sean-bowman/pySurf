# -- Item 9a: the energy a confined dam break's plunging breaker loses, against Marrone et al. (2016) -- #

'''

The confined dam break of Marrone, Colagrossi, Di Mascio and Le Touzé (2016): a water column H =
0.6 m high and 2H wide at the left wall of a tank 5.366 H long, released from rest. It runs into the
right wall, throws a plunging breaker back across the tank and splashes up repeatedly. The walls are
free-slip and 2.5 H high with no roof, the bed flat, the start hydrostatic. pySurf's `WcsphSolver`
on the GPU, from a square lattice, to t (g/H)^1/2 = 10.

Reference: their figs. 4, 5 and 10, digitized (reference/marrone2016EnergyFigs.json), the water's
mechanical energy E_M, kinetic and potential, as (E_M - E_M0) / ΔE_P, ΔE_P = rho g H^3 (1 - 2H / L_W)
per unit width. Their single-phase δ-SPH at Re = H (gH)^1/2 / nu = 5000 converges from H/Δx = 200 to
800, and an incompressible level-set finite volume solver gives the same history; their two-phase
model loses the same energy by t* = 10. The energy lost by t* = 10: 0.468, 0.448 and 0.451 at H/Δx =
200, 400 and 800, 0.485 for the finite volume solver, 0.443 with air.

Forms (`forms`):

    scheme      the breaking runs' scheme: Wendland C2 at h = 3 spacings, limited viscosity at alpha
                0.01, hydrostatic diffusion at delta 0.1, the continuity correction, extrapolated wall
                pressure, density floor 0.9, c0 = 20 (gH)^1/2; no physical viscosity
    schemeRe    the same with the physical viscosity of Re 5000 (`SimulationConfig.kinematicViscosity`)
    schemeReMa  schemeRe at c0 = 100 (gH)^1/2, their Ma: a reading added after the first runs, which
                found the run-up jet at 3.4 (gH)^1/2, Ma 0.17 at c0 = 20 (gH)^1/2
    deltaSph    their model as near as pySurf comes: alpha 0, limiter off, Antuono et al.'s diffusion
                at delta 0.1, the viscosity of Re 5000, c0 = 100 (gH)^1/2 (their Ma 0.01)
    deltaSphNoCorrection, schemeNoCorrection
                deltaSph and scheme without the continuity equation's kernel gradient correction,
                which their δ-SPH does not carry: readings added after diagnostic runs at H/Δx = 100
                traced the loss in the wall impact to the correction

Criterion, set before the runs (2026-11-27): the energy lost by t* = 10 within 0.42 to 0.52 of ΔE_P,
the converged single-phase band widened by 0.03 for the reading and the models' differences; it
applies to schemeRe and deltaSph at H/Δx = 200 and 400. The scheme, the loss by t* = 8.0 (0.064 to
0.080 in the reference) and the cavity closure's drop from 8.2 to 8.8 (about 0.15) are readings
without a rule.

Recorded (2026-11-27 and 28), energy lost by t* = 10: every form with the continuity correction
fails, losing most of its energy in the wall impact and run-up where the reference loses almost
none (deltaSph 0.887 and schemeRe 1.031 at H/Δx = 200; scheme 0.914). Without the correction
deltaSphNoCorrection gives 0.465 at H/Δx = 200, within 0.008 of their 0.468 at every reading from
t* = 6 to 10, and schemeNoCorrection 0.439 and 0.415 at 100 and 200, 0.02 to 0.05 under theirs,
about their viscous share. The forms without the correction carry readings, not a verdict: the
criterion was set for the others.

    python damBreakEnergy.py <H/Δx> [--form scheme | schemeRe | schemeReMa | deltaSph | deltaSphNoCorrection
                                     | schemeNoCorrection] [--endTime 10]

Writes results/damBreakEnergy_<H/Δx>_<form>.json.

Sean Bowman [11/27/2026]

'''

import argparse
import math
import time

import numpy as np

import common
from common import verdict, writeResult

from pysurf import constants
from pysurf.bathymetry import Bathymetry
from pysurf.sphBoundaries import BedBoundary
from pysurf.sphParticles import ParticleSystem
from pysurf.sphSolver import SimulationConfig, WcsphSolver

columnHeight = 0.6                      # H [m]
tankLength = 5.366 * columnHeight       # L_W [m]
wallHeight = 2.5 * columnHeight         # [m]
reynolds = 5000.0                       # H (gH)^1/2 / nu
sampleEvery = 0.02                      # [-] of (H / g)^1/2 between energy samples
readingTimes = (6.0, 8.0, 8.2, 8.8, 9.0, 10.0)
energyBand = (0.42, 0.52)               # [-] of ΔE_P lost by t* = 10
criterionForms = ('schemeRe', 'deltaSph')
criterionResolution = 200               # H/Δx from which the criterion applies

scheme = dict(kernelType = 'wendlandC2', smoothingLengthRatio = 3.0, densityFilterInterval = 0, diffusionDelta = 0.1,
              xsphEpsilon = 0.0, wallPressure = 'extrapolated', continuityCorrection = True, densityFloor = 0.9)
forms = {'scheme': (dict(alphaViscosity = 0.01, viscosityLimiter = True, densityDiffusion = 'hydrostatic'), 20.0, False),
         'schemeRe': (dict(alphaViscosity = 0.01, viscosityLimiter = True, densityDiffusion = 'hydrostatic'), 20.0, True),
         'schemeReMa': (dict(alphaViscosity = 0.01, viscosityLimiter = True, densityDiffusion = 'hydrostatic'), 100.0, True),
         'deltaSph': (dict(alphaViscosity = 0.0, viscosityLimiter = False, densityDiffusion = 'antuono'), 100.0, True),
         'deltaSphNoCorrection': (dict(alphaViscosity = 0.0, viscosityLimiter = False, densityDiffusion = 'antuono',
                                       continuityCorrection = False), 100.0, True),
         'schemeNoCorrection': (dict(alphaViscosity = 0.01, viscosityLimiter = True, densityDiffusion = 'hydrostatic',
                                     continuityCorrection = False), 20.0, False)}

def potentialRelease() -> float:

    '''ΔE_P = rho g H^3 (1 - 2H / L_W) per unit width [J/m]: the column's potential energy less the water's at rest.'''

    return constants.freshwaterDensity * constants.gravity * columnHeight**3 * (1.0 - 2.0 * columnHeight / tankLength)

def makeSolver(resolution: int, form: str) -> tuple[WcsphSolver, ParticleSystem]:

    '''The dam break at H/Δx = `resolution` in the given form, initialized hydrostatically.'''

    options, soundFactor, viscous = forms[form]
    spacing = columnHeight / resolution
    bed = Bathymetry([0.0, tankLength], [0.0, 0.0], stillWaterLevel = columnHeight)
    boundary = BedBoundary(bed, spacing, nLayers = 6, wallTop = wallHeight, endWallTop = wallHeight)
    columns = int(round(2.0 * columnHeight / spacing))
    x, z = np.meshgrid((np.arange(columns) + 0.5) * spacing, (np.arange(resolution) + 0.5) * spacing)
    fluid = np.column_stack([x.ravel(), z.ravel()])
    particles = ParticleSystem.assemble(fluid, boundary.positions(), spacing, constants.freshwaterDensity,
                                        np.zeros_like(fluid))
    speed = math.sqrt(constants.gravity * columnHeight)
    margin = 7.0 * spacing
    config = SimulationConfig(domainMin = np.array([-margin, -margin]), domainMax = np.array([tankLength + margin, wallHeight]),
                              particleSpacing = spacing, referenceDensity = constants.freshwaterDensity,
                              gravity = np.array([0.0, -constants.gravity]), maxTimeStep = 1.0, backend = 'gpu',
                              speedOfSound = soundFactor * speed,
                              initialSurface = lambda xs: np.where(xs < 2.0 * columnHeight, columnHeight, 0.0),
                              kinematicViscosity = columnHeight * speed / reynolds if viscous else None,
                              **{**scheme, **options})
    solver = WcsphSolver(config, boundary = boundary)
    solver.initialize(particles)

    return solver, particles

def energies(solver: WcsphSolver) -> tuple[float, float]:

    '''The water's mechanical energy, kinetic and potential, and its elastic energy [J/m].'''

    state = solver.currentState
    return state.kineticEnergy + state.potentialEnergy, solver.elasticEnergy

def main(resolution: int, form: str, endTime: float = 10.0) -> dict:

    '''Run the dam break and report its energy against the reference.'''

    started = time.perf_counter()
    solver, particles = makeSolver(resolution, form)
    unit = math.sqrt(columnHeight / constants.gravity)          # [s]
    release = potentialRelease()
    startMechanical, startElastic = energies(solver)
    # The lattice's potential energy against the column's, rho g H^3 for midpoints in each cell
    columnEnergy = constants.freshwaterDensity * constants.gravity * columnHeight**3
    print(f'dam break, H/dx {resolution}, {form}: {int(particles.isFluid.sum())} fluid and {int((~particles.isFluid).sum())} '
          f'boundary particles; E_M0 {startMechanical:.3f} J/m against rho g H^3 {columnEnergy:.3f} '
          f'({100.0 * (startMechanical / columnEnergy - 1.0):+.4f} percent), dE_P {release:.3f} J/m', flush = True)
    times, lost, elastic = [0.0], [0.0], [0.0]
    samples = int(round(endTime / sampleEvery))
    for k in range(1, samples + 1):
        solver.advance(k * sampleEvery * unit)
        mechanical, elasticNow = energies(solver)
        times.append(solver.time / unit)
        lost.append((startMechanical - mechanical) / release)
        elastic.append((elasticNow - startElastic) / release)
        if k % 50 == 0:
            print(f'  t* {times[-1]:5.2f}: lost {lost[-1]:.4f}, elastic {elastic[-1]:+.4f} of dE_P, step {solver.clock["step"]}, '
                  f'{time.perf_counter() - started:.0f} s', flush = True)
    times, lost, elastic = np.array(times), np.array(lost), np.array(elastic)
    readings = {f'{when:.1f}': float(np.interp(when, times, lost)) for when in readingTimes if when <= times[-1] + 1e-9}
    record = {'case': 'damBreakEnergy', 'resolution': resolution, 'form': form,
              'settings': {**scheme, **forms[form][0], 'soundSpeedFactor': forms[form][1], 'reynolds': reynolds if forms[form][2] else None},
              'fluidParticles': int(particles.isFluid.sum()), 'boundaryParticles': int((~particles.isFluid).sum()),
              'startMechanicalEnergy': startMechanical, 'columnEnergy': columnEnergy, 'potentialRelease': release,
              'steps': int(solver.clock['step']), 'wall': time.perf_counter() - started, 'readings': readings,
              'series': {'t': np.round(times, 5).tolist(), 'lost': np.round(lost, 6).tolist(),
                         'elastic': np.round(elastic, 6).tolist()}}
    if '8.2' in readings and '8.8' in readings:
        record['closureDrop'] = readings['8.8'] - readings['8.2']
    line = '  '.join(f'{when}: {value:.3f}' for when, value in readings.items())
    print(f'H/dx {resolution}, {form}: energy lost, of dE_P, {line}', flush = True)
    if '10.0' in readings:
        inside = energyBand[0] <= readings['10.0'] <= energyBand[1]
        applies = form in criterionForms and resolution >= criterionResolution
        record['criterion'] = {'band': energyBand, 'lost': readings['10.0'], 'inside': inside, 'applies': applies}
        print(f'  lost by t* = 10: {readings["10.0"]:.3f}, band {energyBand[0]} to {energyBand[1]}: '
              + (verdict(inside) if applies else f'{"inside" if inside else "outside"} (a reading)'), flush = True)
    writeResult(f'damBreakEnergy_{resolution}_{form}', record)
    return record

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = "The energy of Marrone et al.'s confined dam break.")
    parser.add_argument('resolution', type = int, help = 'particles per column height, H/dx')
    parser.add_argument('--form', choices = tuple(forms), default = 'schemeRe', help = 'the scheme, with or without Re 5000')
    parser.add_argument('--endTime', type = float, default = 10.0, help = 'the end, in (H / g)^1/2')
    arguments = parser.parse_args()
    main(arguments.resolution, arguments.form, arguments.endTime)
