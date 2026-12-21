# -- Item 22h: a block rising in the bed in the particle model -- #

'''

Hammack's (1973) tsunami generator in water made of particles: a block of the bed b wide beside the
tank's end wall rises as zeta_0 (1 - exp(-alpha t)), alpha = 1.11 / t_c (his eq. 18;
`waveMakers.BlockBedMotion`), in water h = 1 m deep, b / h = 12.2. Item 22b ran the same motions in the
boundary element model (validation/bemGenerators/hammackBlock.py).

The block is a body of boundary particles lifted by its motion (`waveMakers.TowedBody`, axis 1). It
reaches its rise and the kernel's support below the bed, so its side face is whole when it stands out
of the bed. Its edge falls on the particles' lattice, within half a spacing of b.

    impulsive       zeta_0 / h 0.2, t_c (gh)^(1/2) / b 0.069, gauges x = 0 and b, record t' 50
    transitional    zeta_0 / h 0.1, ratio 0.39, the same gauges and record

t' is t (g/h)^(1/2). Both run at 64 particles per depth; impulsiveFine and transitionalFine at 128. The
far wall stands where nothing it sends back at the long-wave speed reaches x = b within the record.

The block's speed comes up over the first 0.4 t', the period of the depth's lowest sound mode at the
particles' c_0 = 10 (gh)^(1/2). Started at full speed, as eq. 18 does, the impulsive block strikes the
water with rho c_0 v = 2.6 rho g h, throws it, and drives it into the block. The ramp delays the motion by
0.2 t'; in the boundary element model it moves the impulsive peaks by 0.2 percent.

The surface comes from the water's mass over nodes a spacing apart through a smooth window four
spacings wide, over what the window held at rest, plus the block's own height through the same window.
Beside a wall, and over the gap the particles keep along the block's side face, the window loses mass the
surface does not show, so both gauges read clear of them: x = 0 is the mean of the nodes 4 to 8 spacings
from the wall, and x = b a cubic through the nodes 5 to 12 spacings off the edge on both sides, at the
edge.

Criterion 9, set before the build (2026-12-19; particle methods roadmap, item 22h): the leading wave's
peak within 10 percent of Hammack's measured at x = 0, a validation, and within 5 percent of the boundary
element model's at x = b, a cross-check: that model itself stands outside Hammack's 10 percent there. The
water driven into the block is counted; nothing in the model keeps it out.

Validation status (2026-12-21): both motions pass at 64 and 128 particles per depth. Peaks over zeta_0:

                        x = 0                               x = b
                        particles  Hammack  error           particles  boundary elements  error   Hammack
    impulsive           1.002      0.958    +4.6 percent    0.463      0.463              +0.2    0.530
    transitional        0.892      0.871    +2.4 percent    0.479      0.474              +1.1    0.431
    impulsiveFine       1.001      0.958    +4.4 percent    0.465      0.463              +0.4    0.530
    transitionalFine    0.890      0.871    +2.2 percent    0.476      0.474              +0.4    0.431

At x = b the particles stand -12.6 and +11.2 percent from Hammack at 64 particles per depth and -12.3 and
+10.5 at 128, as the boundary element model does (-12.7 and +10.1), so water free to separate at the
block's edge does not close that gap. From 32 to 64 particles per depth the peaks move by 1.1 percent or
less, and from 64 to 128 by 0.7 percent or less. At most one particle of water enters the block.

    python risingBed.py <case> [--perDepth 32] [--particles file.npz]   one run; writes results/risingBed_<case>.json
    python risingBed.py compare                                        the criterion over the records

Sean Bowman [12/20/2026]

'''

import argparse
import json
import math
import time as timeModule
from dataclasses import replace

import numpy as np

from common import bemResultsDir, columnWeights, density, gravity, layers, readRecord, rootMeanSquare, waterScheme, writeRecord
import hammackBlock as bem  # common puts its folder on the path
from pysurf.bathymetry import Bathymetry
from pysurf.sphBoundaries import BedBoundary
from pysurf.sphParticles import ParticleSystem, latticePoints
from pysurf.sphSolver import WcsphSolver
from pysurf.waveMakers import BlockBedMotion, TowedBody

depth = bem.depth                                                               # [m]
timeScale = math.sqrt(depth / gravity)                                          # [s]
cases = {'impulsive': 64, 'transitional': 64, 'impulsiveFine': 128, 'transitionalFine': 128}    # particles per depth
experimentBand, modelBand = 0.10, 0.05
soundPeriod = 0.4                                                               # 4 h / c_0 at c_0 = 10 (gh)^(1/2) [t']

def motionOf(name: str) -> str:
    '''The motion a case runs, as item 22b names it.'''
    return name.replace('Fine', '')

def run(name: str, perDepth: int = 0, particlesFile: str = '', ramp: float = soundPeriod) -> dict:

    '''One run: the surface at the gauges every 0.1 t', over the tank every 2.5 t', and the water inside the block.'''

    settings = bem.cases[motionOf(name)]
    perDepth = perDepth or cases[name]
    spacing = depth / perDepth
    edge = round(bem.blockWidth / spacing) * spacing
    rise = settings['rise'] * depth
    characteristicTime, _ = bem.caseTimes(motionOf(name))
    motion = BlockBedMotion(edge, rise, characteristicTime, rampTime = ramp * timeScale)
    length = math.ceil(0.5 * (settings['record'] + 2.0 * edge / depth) + 5.0) * depth

    bed = Bathymetry([0.0, length], [0.0, 0.0], stillWaterLevel = depth)
    boundary = BedBoundary(bed, spacing, nLayers = layers, wallTop = 2.0 * depth, endWallTop = 2.0 * depth)
    walls = boundary.positions()
    # The block takes the bed's particles from the end wall to its edge, and reaches deeper by its rise
    walls = walls[~((walls[:, 0] > 0.0) & (walls[:, 0] < edge) & (walls[:, 1] < 0.0))]
    blockDepth = (layers + math.ceil(rise / spacing)) * spacing
    block = latticePoints([0.0, -blockDepth], [edge, 0.0], spacing)
    fluid = latticePoints([0.0, 0.0], [length, depth], spacing)
    particles = ParticleSystem.assemble(fluid, np.vstack([walls, block]), spacing, density)
    config = replace(waterScheme(length, 2.0 * depth, depth, spacing),
                     domainMin = np.array([-(layers + 1.0) * spacing, -blockDepth - spacing]))
    solver = WcsphSolver(config, boundary = boundary)
    solver.initialize(particles)
    solver.attachBody(TowedBody(particles, len(fluid) + len(walls) + np.arange(len(block)), motion, axis = 1))

    water = particles.isFluid
    masses = particles.masses[water]
    nodes = np.arange(round(length / spacing) + 1) * spacing
    still = columnWeights(particles.positions[water, 0], masses, nodes, spacing)
    fine = (np.arange(round(edge / spacing) * 8) + 0.5) * spacing / 8.0
    # The block's height through the same window, for a rise of 1 m
    raised = columnWeights(fine, np.full(fine.size, density * spacing / 8.0), nodes, spacing)
    wallNodes = np.arange(4, 9)
    edgeOffsets = np.concatenate([np.arange(-12, -4), np.arange(5, 13)])
    edgeNodes = round(edge / spacing) + edgeOffsets
    # The cubic's value at the edge as weights on its nodes: the last row of the fit's pseudo-inverse
    edgeWeights = np.linalg.pinv(np.vander(edgeOffsets / 12.0, 4))[-1]

    stamps = np.arange(1, round(settings['record'] / 0.1) + 1) * 0.1
    times, series, frames, frameTimes, inside, saved = [0.0], [[0.0, 0.0]], [], [], [0], []
    started = timeModule.perf_counter()
    for k, stamp in enumerate(stamps, start = 1):
        solver.advance(float(stamp) * timeScale)
        lifted = motion.displacement(solver.time)
        place = particles.positions[water]
        column = columnWeights(place[:, 0], masses, nodes, spacing) + lifted * raised
        eta = column / still - 1.0
        times.append(solver.time / timeScale)
        series.append([float(np.mean(eta[wallNodes])), float(edgeWeights @ eta[edgeNodes])])
        # Water more than half a spacing inside the block's top and side
        inside.append(int(np.count_nonzero((place[:, 1] < lifted - 0.5 * spacing) & (place[:, 0] < edge - 0.5 * spacing))))
        if k % 25 == 0:
            frames.append(np.round(eta, 6).tolist())
            frameTimes.append(times[-1])
            print(f"{name} {perDepth} ppd: t {times[-1]:6.2f} of {settings['record']:g}, gauges {series[-1][0]:+.4f} "
                  f'{series[-1][1]:+.4f} h, {inside[-1]} inside the block, {timeModule.perf_counter() - started:.0f} s', flush = True)
        if particlesFile:
            near = np.abs(place[:, 0] - edge) < 4.0 * depth
            saved.append(np.column_stack([place[near], np.linalg.norm(particles.velocities[water][near], axis = 1)]).astype(np.float32))
    if particlesFile:
        np.savez_compressed(particlesFile, times = np.array(times[1:]), edge = edge, rise = rise,
                            lifted = np.array([motion.displacement(t * timeScale) for t in times[1:]]),
                            **{f'f{k}': frame for k, frame in enumerate(saved)})

    series = np.array(series)
    peaks = series.max(axis = 0) / settings['rise']

    return {'case': name, 'motion': motionOf(name), 'perDepth': perDepth, 'rise': settings['rise'], 'edge': edge, 'length': length,
            'characteristicTime': characteristicTime, 'ramp': ramp, 'fluidParticles': int(water.sum()), 'blockParticles': len(block),
            'steps': solver.clock['step'], 'wallTime': timeModule.perf_counter() - started, 'times': times,
            'eta': np.round(series, 6).tolist(), 'peaks': peaks.tolist(),
            'peakTimes': [times[k] for k in np.argmax(series, axis = 0)], 'inside': inside, 'nodes': spacing,
            'frameTimes': frameTimes, 'frames': frames}

def compare() -> dict:

    '''Criterion 9 over the records there are.'''

    readings = {}
    for name in cases:
        record = readRecord(f'risingBed_{name}')
        if not record:
            continue
        motion = motionOf(name)
        measured = bem.reference['figure7a'][motion]['measured']
        model = readRecord(f'hammackBlock_{motion}_0.05', bemResultsDir)
        rise = record['rise']
        modelPeaks = np.array(model['peaks']) / rise
        errors = [record['peaks'][0] / measured['x0'] - 1.0, record['peaks'][1] / modelPeaks[1] - 1.0]
        gauges = np.array([np.interp(record['times'], model['times'], np.array(model['eta'])[:, k]) for k in range(2)]).T
        readings[name] = {'peaks': record['peaks'], 'measured': [measured['x0'], measured['xb']],
                          'boundaryElement': modelPeaks.tolist(), 'errorAgainstMeasuredAtWall': errors[0],
                          'errorAgainstModelAtEdge': errors[1],
                          'errorAgainstMeasuredAtEdge': record['peaks'][1] / measured['xb'] - 1.0,
                          'errorAgainstModelAtWall': record['peaks'][0] / modelPeaks[0] - 1.0,
                          'rmsAgainstModel': [rootMeanSquare(np.array(record['eta'])[:, k] - gauges[:, k]) / rise for k in range(2)],
                          'insideMost': max(record['inside']), 'insideShare': max(record['inside']) / record['blockParticles'],
                          'passes': bool(abs(errors[0]) < experimentBand and abs(errors[1]) < modelBand)}

    return readings

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'A block rising in the bed in the particle model')
    parser.add_argument('case', choices = [*cases, 'compare'])
    parser.add_argument('--perDepth', type = int, default = 0, help = 'particles per depth; the case\'s own by default')
    parser.add_argument('--particles', default = '', help = 'an .npz file for the water within 4 h of the block\'s edge')
    parser.add_argument('--ramp', type = float, default = soundPeriod, help = 'the block\'s start-up ramp [t\']')
    arguments = parser.parse_args()
    if arguments.case == 'compare':
        print(json.dumps(compare(), indent = 1))
    else:
        result = run(arguments.case, arguments.perDepth, arguments.particles, arguments.ramp)
        writeRecord(f'risingBed_{arguments.case}', result)
        print({key: value for key, value in result.items() if not isinstance(value, (list, dict))}, result['peaks'])
