# -- Item 18, check 6: the absorbing paddle in a closed tank -- #

'''

A piston making regular waves at one end of a flat 2D tank whose far end is a vertical wall, with no
damping anywhere: every wave it sends comes back. A paddle that only follows its signal sends it out
again; an absorbing one (`waveMakers.Paddle(absorbing = True)`) should take it in, so the wave leaving
the paddle keeps the height its signal asks for.

The tank: depth d = 1 m, 32 particles per depth, the δ-SPH scheme of the breaking runs on the GPU,
waves of height H = 0.05 d. It is 8 pi d long from the paddle's rest face to the far wall, two
wavelengths at kd = 0.5 and four at kd = 1.0, so the tank resonates: a paddle that reflects whole adds
each returning wave in phase with the last. The paddle starts over two periods T and the run lasts
18 T. The reflected wave is back at the paddle, the ramp past, by 6.3 T at kd = 0.5 and 12.3 T at
kd = 1.0.

Reading: the surface at three gauges, the first 3 d from the rest face (the near field there is
under 1e-3 of the paddle's motion), the others L/10 and L/4 further, from the mass of the water column
over each (a cubic B-spline window four spacings wide, against the still water's), 40 times a period.
Mansard and Funke's (1980) least squares (`seaStates.reflectionAnalysis`) separates the wave leaving
the paddle from the one arriving, over the last four periods.

Criterion, set before building (2026-12-01): the amplitude leaving the paddle at the wave's frequency
within 10 percent of the target H / 2 at kd = 0.5. At kd = 1.0 it is reported as read. The same run
with a paddle that only follows its signal is the control.

Linear theory's prediction (`waveMakers.absorptionReflection`, with the surface read four spacings in
front of the face), computed before the runs: the paddle sends back 3.9 percent of the arriving wave at
kd = 0.5 and 10.2 percent at kd = 1.0.

Recorded (2026-12-03), the wave leaving the paddle over its target, the last four periods:

    kd      theory   absorbing   control   absorbing without the continuity correction
    0.5     0.983    0.916       4.075     0.978
    1.0     0.953    0.931       2.038     0.954

The check passes. The theory is the steady wave in this tank, 1 / (1 - K exp(-2ikL)), K the complex
share the paddle sends back. At kd = 0.5 the run with the scheme's continuity correction reads 0.981
from 7 to 10 T; from 11 T the standing wave breaks up over the whole depth (`standingWave.py`) and the
paddle follows the disturbed surface, up to 0.14 d from rest. The runs without the correction are
readings added after that, and stay clean to the end.

    python absorption.py <kd> [--control] [--noContinuityCorrection] [--perDepth 32] [--periods 18]

Writes results/absorption_<kd>[_control][_noCorrection].json, and the surface over the tank through
the run to temp/item18/ under the same name for the figures. `--noContinuityCorrection` runs without
the continuity equation's kernel gradient correction: a reading, not the check.

Sean Bowman [12/03/2026]

'''

import argparse
import json
import math
import os
import sys
import time as timeModule
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
repoRoot = here.parents[1]
sys.path.insert(0, str(repoRoot / 'src'))

from pysurf import constants  # noqa: E402
from pysurf.bathymetry import Bathymetry  # noqa: E402
from pysurf.seaStates import Sea, reflectionAnalysis  # noqa: E402
from pysurf.sphBoundaries import BedBoundary  # noqa: E402
from pysurf.sphParticles import ParticleSystem, latticePoints  # noqa: E402
from pysurf.sphSolver import SimulationConfig, WcsphSolver  # noqa: E402
from pysurf.waveMakers import LinearPaddleMotion, Paddle, absorptionReflection  # noqa: E402

resultsDir = Path(os.environ.get('PYSURF_VALIDATION_RESULTS', here / 'results'))
depth, heightRatio, restX = 1.0, 0.05, 0.75                  # [m], [-], [m]: the paddle swings behind its rest face
perPeriod, readPeriods = 40, 4

def columnWeights(x: np.ndarray, masses: np.ndarray, nodes: np.ndarray, spacing: float) -> np.ndarray:

    '''The fluid's mass over each node through a cubic B-spline four spacings wide, nodes a spacing apart [kg].'''

    place = (x - nodes[0]) / spacing
    first = np.floor(place).astype(int) - 1
    total = np.zeros(nodes.size)
    for offset in range(4):
        node = first + offset
        away = np.abs(place - node)
        weight = np.where(away < 1.0, 2.0 / 3.0 - away**2 + 0.5 * away**3, np.maximum(2.0 - away, 0.0)**3 / 6.0)
        inside = (node >= 0) & (node < nodes.size)
        np.add.at(total, node[inside], weight[inside] * masses[inside])

    return total

def run(kd: float, absorbing: bool, perDepth: int, periods: float, correction: bool = True) -> dict:

    spacing = depth / perDepth
    k = kd / depth
    omega = math.sqrt(constants.gravity * k * math.tanh(kd))
    period, wavelength = 2.0 * math.pi / omega, 2.0 * math.pi / k
    amplitude = 0.5 * heightRatio * depth
    length = restX + round(8.0 * math.pi * depth / spacing) * spacing

    layers = 6                                               # fills 2h at h = 3 spacings
    bed = Bathymetry([0.0, length], [0.0, 0.0], stillWaterLevel = depth)
    boundary = BedBoundary(bed, spacing, nLayers = layers, wallTop = 2.0 * depth, endWallTop = 2.0 * depth)
    fluid = latticePoints([restX, 0.0], [length, depth], spacing)
    particles = ParticleSystem.assemble(fluid, boundary.positions(), spacing, constants.freshwaterDensity)
    motion = LinearPaddleMotion(Sea(1.0 / period, amplitude, 0.0, 0.0, depth), 'piston', rampTime = 2.0 * period)
    paddle = Paddle(boundary, particles, motion, 'piston', restX = restX, absorbing = absorbing)
    margin = (layers + 1.0) * spacing
    config = SimulationConfig(domainMin = np.array([-margin, -margin]), domainMax = np.array([length + margin, 2.0 * depth]),
                              particleSpacing = spacing, smoothingLengthRatio = 3.0,
                              referenceDensity = constants.freshwaterDensity, gravity = np.array([0.0, -constants.gravity]),
                              maxTimeStep = 1.0, speedOfSound = 10.0 * math.sqrt(constants.gravity * depth),
                              alphaViscosity = 0.01, backend = 'gpu', initialSurface = lambda x: depth + 0.0 * x,
                              kernelType = 'wendlandC2', densityFilterInterval = 0, densityDiffusion = 'hydrostatic',
                              xsphEpsilon = 0.0, wallPressure = 'extrapolated', continuityCorrection = correction,
                              densityFloor = 0.9, viscosityLimiter = True)
    solver = WcsphSolver(config, boundary = boundary)
    solver.initialize(particles)
    solver.attachPaddle(paddle)

    mask = particles.isFluid
    masses = particles.masses[mask]
    nodes = np.arange(math.floor((restX - 0.5 * depth) / spacing), round(length / spacing) + 1) * spacing
    # A window cut by the still water's ends is scaled by what it would hold if the water went on
    still = columnWeights(particles.positions[mask, 0], masses, nodes, spacing)
    fullColumn = float(np.median(still))

    gauges = restX + np.array([3.0 * depth, 3.0 * depth + wavelength / 10.0, 3.0 * depth + wavelength / 4.0])
    count = int(round(periods * perPeriod))
    times, surfaces, records, faces = np.zeros(count), np.zeros((count, nodes.size), dtype = np.float32), np.zeros((3, count)), []
    started = timeModule.perf_counter()
    for index in range(count):
        solver.advance(index * period / perPeriod)
        column = columnWeights(particles.positions[mask, 0], masses, nodes, spacing)
        elevation = depth * (column / fullColumn - 1.0)
        times[index], surfaces[index] = solver.time, elevation
        records[:, index] = np.interp(gauges, nodes, elevation)
        shift = boundary.wallX - restX
        faces.append((shift, float(motion.displacement(solver.time)), paddle.measured, paddle.target))
        if index % (4 * perPeriod) == 0:
            print(f'kd {kd:g} {"absorbing" if absorbing else "control"}: t {solver.time / period:5.1f} T, face {shift / depth:+.4f} d, '
                  f'{timeModule.perf_counter() - started:.0f} s', flush = True)
    runTime = timeModule.perf_counter() - started

    def leaving(window: slice) -> tuple[float, float]:
        '''Amplitudes leaving and arriving at the wave's frequency over a window of whole periods, over the target.'''
        size = records[:, window].shape[1]
        waves = reflectionAnalysis(records[:, window], gauges, period / perPeriod, depth)
        line = int(round(size / perPeriod))
        return float(waves['incident'][line]) / amplitude, float(waves['reflected'][line]) / amplitude

    history = []
    for end in range(4 * perPeriod, count + 1, perPeriod // 2):
        sent, arriving = leaving(slice(end - 2 * perPeriod, end))
        history.append({'time': (end - perPeriod) / perPeriod, 'leaving': sent, 'arriving': arriving})
    sent, arriving = leaving(slice(count - readPeriods * perPeriod, count))
    faces = np.array(faces)
    predicted = float(absorptionReflection(kd, 'piston', paddle.gaugeDistance / depth))
    checked = kd == 0.5 and absorbing and correction

    record = {'kd': kd, 'absorbing': absorbing, 'perDepth': perDepth, 'heightRatio': heightRatio, 'period': period,
              'wavelength': wavelength, 'tankLength': length - restX, 'runPeriods': periods, 'steps': solver.clock['step'],
              'fluidParticles': int(mask.sum()), 'wallTime': runTime,
              'leavingOverTarget': sent, 'arrivingOverTarget': arriving, 'readPeriods': readPeriods,
              'continuityCorrection': correction,
              'criterion': 'leaving within 10 percent of the target at kd 0.5, absorbing' if checked else 'none: a reading',
              'passes': bool(abs(sent - 1.0) <= 0.1) if checked else None,
              'theoryReflection': predicted if absorbing else 1.0,
              'faceRange': [float(faces[:, 0].min()), float(faces[:, 0].max())],
              'signalRange': [float(faces[:, 1].min()), float(faces[:, 1].max())],
              'meanFaceLastPeriods': float(faces[-readPeriods * perPeriod:, 0].mean()), 'history': history}
    name = f'absorption_{kd:g}' + ('' if absorbing else '_control') + ('' if correction else '_noCorrection')
    resultsDir.mkdir(parents = True, exist_ok = True)
    (resultsDir / f'{name}.json').write_text(json.dumps(record, indent = 1), encoding = 'utf-8', newline = '\n')
    fields = repoRoot / 'temp' / 'item18' if 'PYSURF_VALIDATION_RESULTS' not in os.environ else resultsDir
    fields.mkdir(parents = True, exist_ok = True)
    np.savez_compressed(fields / f'{name}.npz', times = times, nodes = nodes, surfaces = surfaces, records = records,
                        gauges = gauges, faces = faces, period = period, depth = depth, restX = restX, length = length,
                        amplitude = amplitude, kd = kd, absorbing = absorbing)
    verdict = '' if record['passes'] is None else (', passes' if record['passes'] else ', fails')
    print(f'{name}: leaving {sent:.3f}, arriving {arriving:.3f} of the target amplitude over the last {readPeriods} periods'
          f'{verdict}; face from {faces[:, 0].min() / depth:+.3f} to {faces[:, 0].max() / depth:+.3f} d; {runTime:.0f} s', flush = True)

    return record

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'The absorbing paddle in a closed tank.')
    parser.add_argument('kd', type = float)
    parser.add_argument('--control', action = 'store_true', help = 'a paddle that only follows its signal')
    parser.add_argument('--noContinuityCorrection', action = 'store_true',
                        help = "run without the continuity equation's kernel gradient correction")
    parser.add_argument('--perDepth', type = int, default = 32)
    parser.add_argument('--periods', type = float, default = 18.0)
    arguments = parser.parse_args()
    run(arguments.kd, not arguments.control, arguments.perDepth, arguments.periods,
        not arguments.noContinuityCorrection)
