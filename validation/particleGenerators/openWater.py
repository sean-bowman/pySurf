# -- Item 22h: a pressure moving over open water in the particle model -- #

'''

Wu's (1987) patch of pressure (`waveMakers.MovingPressure`) put on still water at t = 0 and moved at
U = F sqrt(gh), as item 22c ran it in the boundary element model (validation/bemGenerators/
movingPressure.py), through `WcsphSolver.attachSurfacePressure`. h = 1 m; everything here is over h,
sqrt(h / g) and rho g h.

    hydraulic1.5        P = 0.1, L = 60, F = 1.5 to t' = 90, 64 particles per depth: the steady level under
                        a patch long against the depth, whose closed form is fully nonlinear
    transient0.6        P = 0.02, L = 2, F = 0.6 to t' = 30, 64 particles per depth: the transient and the
                        lee wave; transient0.6fine at 128
    overturn0.2         P = 0.2, L = 2, F = 1 to t' = 16, 64 particles per depth: the surface under the patch
                        overturns at t' = 10.7, where the boundary element model stops
    bemTransient0.6     transient0.6 in the boundary element model, on the CPU

Criteria, set before the build (2026-12-19; particle methods roadmap, item 22h): (2) hydraulic1.5: the
surface at the patch's center at the end within 3 percent of the closed form's deflection, a validation;
(3) transient0.6: the surface over the tank at the end within 5 percent of the boundary element run's
largest height, rms, and closer at 128 particles per depth; (4) overturn0.2: before the overturn the surface
within 5 percent of the boundary element run's highest crest, rms, within 10 of the patch, read at
t' = 8.25, the item 22c record's frame nearest the 8 the criterion names. (3) and (4) are cross-checks.

    python openWater.py <case> [--particles file.npz]      one run; writes results/openWater_<case>.json
    python openWater.py compare                            the criteria over the records

Sean Bowman [12/19/2026]

'''

import argparse
import json
import math
import time as timeModule

import numpy as np

from common import bemResultsDir, columnWeights, density, gravity, readRecord, rootMeanSquare, waterScheme, writeRecord
import movingPressure as bem  # common puts its folder on the path
from pysurf.bathymetry import Bathymetry
from pysurf.sphBoundaries import BedBoundary
from pysurf.sphParticles import ParticleSystem, latticePoints
from pysurf.sphSolver import WcsphSolver
from pysurf.surfacePressure import PrescribedPressure
from pysurf.waveMakers import MovingPressure

depth = 1.0                                                                     # [m]
timeScale = math.sqrt(depth / gravity)                                          # [s]
transient = dict(pressure = 0.02, width = 2.0, froude = 0.6, end = 30.0, start = 32.0, tank = 84.0)
cases = {'hydraulic1.5': dict(bem.cases['hydraulic1.5'], perDepth = 64),
         'transient0.6': dict(transient, perDepth = 64),
         'transient0.6fine': dict(transient, perDepth = 128),
         'overturn0.2': dict(bem.cases['soliton0.2'], end = 16.0, perDepth = 64)}

def run(name: str, particlesFile: str = '') -> dict:

    '''One particle run: the surface over the tank forty times, and the level at the patch's center.'''

    case = cases[name]
    spacing, length = depth / case['perDepth'], case['tank'] * depth
    bed = Bathymetry([0.0, length], [0.0, 0.0], stillWaterLevel = depth)
    boundary = BedBoundary(bed, spacing, nLayers = 6, wallTop = 2.0 * depth, endWallTop = 2.0 * depth)
    particles = ParticleSystem.assemble(latticePoints([0.0, 0.0], [length, depth], spacing), boundary.positions(), spacing, density)
    solver = WcsphSolver(waterScheme(length, 2.0 * depth, depth, spacing), boundary = boundary)
    solver.initialize(particles)
    patch = MovingPressure(case['pressure'] * density * gravity * depth, case['width'] * depth,
                           case['froude'] * math.sqrt(gravity * depth), case['start'] * depth)
    solver.attachSurfacePressure(PrescribedPressure(patch.pressure))

    fluid = particles.isFluid
    masses = particles.masses[fluid]
    nodes = np.arange(round(length / spacing) + 1) * spacing
    grid = np.linspace(0.0, length, int(round(case['tank'] / 0.1)) + 1)
    still = columnWeights(particles.positions[fluid, 0], masses, nodes, spacing)
    def surface() -> np.ndarray:
        # The windows the end walls cut are scaled by what they held at rest
        return depth * (columnWeights(particles.positions[fluid, 0], masses, nodes, spacing) / still - 1.0)
    # Frames where the boundary element record has them (every end / 40), or every quarter for the overturn
    frames, frameTimes, center, times, saved, savedTimes = [], [], [], [], [], []
    every = 0.25 if name == 'overturn0.2' else case['end'] / 40.0
    savedEvery = 0.05 if particlesFile else math.inf
    due = np.arange(1, int(round(case['end'] / every)) + 1) * every
    stops = np.union1d(due, np.arange(savedEvery, case['end'] + 1e-9, savedEvery) if particlesFile else [])
    started = timeModule.perf_counter()
    for stop in stops:
        solver.advance(float(stop) * timeScale)
        eta = surface()
        place = patch.center(solver.time)
        times.append(solver.time / timeScale)
        # The level at the center, over a tenth of the depth about it
        center.append(float(np.mean(eta[np.abs(nodes - place) <= 0.1 * depth])) / depth)
        if np.min(np.abs(due - stop)) < 1e-9:
            frames.append(np.interp(grid, nodes, eta) / depth)
            frameTimes.append(solver.time / timeScale)
            print(f'{name}: t {frameTimes[-1]:7.2f} of {case["end"]:g}, highest {frames[-1].max():+.4f} h, center '
                  f'{center[-1]:+.4f} h, {timeModule.perf_counter() - started:.0f} s', flush = True)
        if particlesFile:
            x = particles.positions[fluid]
            near = np.abs(x[:, 0] - place) < 5.0 * depth
            saved.append(np.column_stack([x[near, 0] - place, x[near, 1], np.linalg.norm(particles.velocities[fluid][near], axis = 1)])
                         .astype(np.float32))
            savedTimes.append(solver.time / timeScale)
    if particlesFile:
        np.savez_compressed(particlesFile, times = np.array(savedTimes), **{f'f{k}': frame for k, frame in enumerate(saved)})

    return {'case': name, 'settings': case, 'fluidParticles': int(fluid.sum()), 'steps': solver.clock['step'],
            'wallTime': timeModule.perf_counter() - started, 'times': times, 'center': center, 'frameTimes': frameTimes,
            'frames': [np.round(frame, 6).tolist() for frame in frames]}

def bemTransient() -> dict:

    '''transient0.6 in the boundary element model, through item 22c's own run.'''

    name = 'transient0.6'
    bem.cases[name] = dict(transient, kind = 'linear', spacing = 0.05)
    # The judgment in `run` is against linear theory, a reading here: the patch is 200 times 22c's

    return bem.run(name)

def frameAt(record: dict, time: float) -> np.ndarray:
    '''The frame nearest a time, on x every tenth of the depth.'''
    return np.array(record['frames'][int(np.argmin(np.abs(np.array(record['frameTimes']) - time)))])

def compare() -> dict:

    '''Criteria (2) to (4) over the records there are.'''

    readings = {}
    hydraulic = readRecord('openWater_hydraulic1.5')
    if hydraulic:
        case = hydraulic['settings']
        level = bem.hydraulicLevel(case['pressure'], case['froude'])
        error = hydraulic['center'][-1] / level - 1.0
        boundary = readRecord('movingPressure_hydraulic1.5', bemResultsDir)
        readings['hydraulic1.5'] = {'center': hydraulic['center'][-1], 'closedForm': level, 'error': error,
                                    'boundaryElementError': boundary['error'], 'passes': bool(abs(error) < 0.03)}
    reference = readRecord('openWater_bemTransient0.6')
    errors = {}
    for name in ('transient0.6', 'transient0.6fine'):
        record = readRecord(f'openWater_{name}')
        if record and reference:
            model, expected = np.array(record['frames'][-1]), frameAt(reference, record['frameTimes'][-1])
            errors[name] = rootMeanSquare(model - expected) / float(np.max(np.abs(expected)))
            readings[name] = {'rms': errors[name], 'crest': float(model.max() / expected.max() - 1.0),
                              'trough': float(model.min() / expected.min() - 1.0), 'passes': bool(errors[name] < 0.05)}
    if len(errors) == 2:
        readings['transient0.6fine']['passes'] = bool(errors['transient0.6fine'] < errors['transient0.6'])
    overturn, boundary = readRecord('openWater_overturn0.2'), readRecord('movingPressure_soliton0.2', bemResultsDir)
    if overturn and boundary:
        case, series = overturn['settings'], {}
        grid = np.linspace(0.0, case['tank'], len(overturn['frames'][0]))
        for time in boundary['frameTimes']:
            near = np.abs(grid - case['start'] - case['froude'] * time) < 10.0
            model, expected = frameAt(overturn, time)[near], frameAt(boundary, time)[near]
            series[f'{time:g}'] = {'rms': rootMeanSquare(model - expected) / float(expected.max()),
                                   'crest': float(model.max() / expected.max() - 1.0)}
        judged = series[min(series, key = lambda time: abs(float(time) - 8.25))]
        readings['overturn0.2'] = {**judged, 'series': series, 'boundaryElementOverturn': boundary['overhangTime'],
                                   'passes': bool(judged['rms'] < 0.05)}

    return readings

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'A moving pressure in the particle model')
    parser.add_argument('case', choices = [*cases, 'bemTransient0.6', 'compare'])
    parser.add_argument('--particles', default = '', help = 'an .npz file for the water within 5 h of the patch')
    arguments = parser.parse_args()
    if arguments.case == 'compare':
        print(json.dumps(compare(), indent = 1))
    else:
        result = bemTransient() if arguments.case == 'bemTransient0.6' else run(arguments.case, arguments.particles)
        writeRecord(f'openWater_{arguments.case}', result)
        print({key: value for key, value in result.items() if not isinstance(value, (list, dict))})
