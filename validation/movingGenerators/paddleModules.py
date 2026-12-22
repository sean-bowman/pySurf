# -- Item 21b: paddle modules along a wall, against linear snake wave maker theory -- #

'''

Item 18's piston split across a 3D channel's offshore wall into modules, each with its own signal
(`waveMakers.PaddleModules`), in a flat channel periodic across its width. Phased as a snake, the
modules make an oblique wave; linear theory (`waveMakers.snakeAmplitude`, Dean and Dalrymple 1991,
ch. 6; Dalrymple 1989) gives its amplitude,

    a = (S / 2) TF(kd) sinc(k_y b / 2) / cos(theta),    k_y = k sin(theta),

for modules b wide moving with stroke S, TF the 2D piston's H / S.

The tank: d = 1 m, kd = 1.5 (lambda = 4.19 d, T = 1.72 s), H = 0.05 d; the modules resting 0.75 d
ahead of the bed's start, which the boundary's fallback face keeps; a damping zone
(`waveMakers.DampingZone`) of 1.5 x-wavelengths at the far end, before a wall; the δ-SPH scheme of
the breaking runs on the GPU (`validation/waveMaker/common.waveScheme`), 12 periods with a 2-period
ramp. The surface over an (x, y) grid comes from the water column's mass through cubic B-splines a
spacing wide in x and y, 20 times a period. Over the last 4 periods and two x-wavelengths starting
1 d past the rest face, a least-squares fit takes the waves a cos(k_x x + s k_y y - omega t + phase)
for s = +1, -1 and their reflections (-k_x), with k_x from linear dispersion.

Cases:

    inPhase     four modules in phase across a channel 1 d wide: the 2D transfer function
    snake30     sixteen modules across one period of the snake, theta = 30 degrees, W = lambda / sin
                theta = 8.38 d (b = 0.52 d, sinc 0.994): the oblique wave, about 5.1 million fluid
                particles at 32 particles per depth

Criteria, set before the runs (2026-12-11), at 32 particles per depth: (inPhase) the wave's height
within 5 percent of H; (snake30) the oblique wave's amplitude within 10 percent of linear theory's
H / 2, and the mirror wave at -30 degrees under 10 percent of it. 24 particles per depth is a
resolution reading.

    python paddleModules.py <inPhase | snake30> [--perDepth 32] [--checkpoint file [--pauseFile file]]
                            [--frames file.npz]

Writes results/paddleModules_<case>_<perDepth>.json. With --checkpoint the run writes its state to
that file every `checkpointFrames` surface frames and, when the file exists at the start, takes up
from it bit for bit; snake30 at 32 ppd runs about 37 GPU hours, which a reboot or a display driver
reset would otherwise lose. With --pauseFile as well, the run stops after its next checkpoint while
that file exists. With --frames the run also writes the surface over the whole tank at every frame,
from the start, with each module's displacement, to an .npz file for figures; the record is the same
without it.

Sean Bowman [12/11/2026]

'''

import argparse
import json
import math
import os
import pickle
import sys
import time as timeModule
from dataclasses import fields, replace
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / 'waveMaker'))

from common import depth, layers, waveScheme  # noqa: E402
from pysurf import constants  # noqa: E402
from pysurf.bathymetry import Bathymetry  # noqa: E402
from pysurf.sphBoundaries import BedBoundary  # noqa: E402
from pysurf.sphParticles import ParticleSystem, latticePoints  # noqa: E402
from pysurf.sphSolver import WcsphSolver  # noqa: E402
from pysurf.waveMakers import DampingZone, PaddleModules, snakeAmplitude, snakeMotions  # noqa: E402
from pysurf.waveTheory import dispersionWavenumber  # noqa: E402

resultsDir = here / 'results'
kd, heightRatio, restX = 1.5, 0.05, 0.75
periods, rampPeriods, fitPeriods, perPeriod = 12.0, 2.0, 4.0, 20
# Surface frames between checkpoints: 0.1 T, about 19 minutes of snake30 at 32 ppd
checkpointFrames = 2
cases ={'inPhase': {'angle': 0.0, 'width': 1.0, 'modules': 4, 'band': 0.05},
         'snake30': {'angle': math.radians(30.0), 'width': None, 'modules': 16, 'band': 0.10}}

def surfaceGrid(positions: np.ndarray, masses: np.ndarray, xNodes: np.ndarray, yNodes: np.ndarray, spacing: float,
                width: float) -> np.ndarray:

    '''

    The fluid's mass over each (x, y) node through cubic B-splines a spacing wide in x and in y,
    periodic across `width` in y; nodes a spacing apart [kg], shape (Ny, Nx).

    '''

    def spline(place: np.ndarray, count: int, periodic: bool):
        first = np.floor(place).astype(int) - 1
        for offset in range(4):
            node = first + offset
            away = np.abs(place - node)
            weight = np.where(away < 1.0, 2.0 / 3.0 - away**2 + 0.5 * away**3, np.maximum(2.0 - away, 0.0)**3 / 6.0)
            yield (np.mod(node, count) if periodic else node), weight

    total = np.zeros((yNodes.size, xNodes.size))
    xPlace = (positions[:, 0] - xNodes[0]) / spacing
    yPlace = (positions[:, 1] - yNodes[0]) / spacing
    for xNode, xWeight in spline(xPlace, xNodes.size, False):
        inside = (xNode >= 0) & (xNode < xNodes.size)
        for yNode, yWeight in spline(yPlace, yNodes.size, True):
            np.add.at(total, (yNode[inside], xNode[inside]), (xWeight * yWeight * masses)[inside])
    return total

def fitWaves(times: np.ndarray, xNodes: np.ndarray, yNodes: np.ndarray, surfaces: np.ndarray, kx: float, ky: float,
             omega: float) -> dict:

    '''

    Least-squares amplitudes of a cos(k_x x + s k_y y - omega t + phase) for s = +1, -1 and of their
    reflections, over the given surfaces, shape (times, Ny, Nx) [m].

    '''

    t, y, x = np.meshgrid(times, yNodes, xNodes, indexing = 'ij')
    t, y, x, eta = t.ravel(), y.ravel(), x.ravel(), surfaces.ravel()
    components = {'oblique': (kx, ky), 'mirror': (kx, -ky), 'obliqueReflected': (-kx, ky), 'mirrorReflected': (-kx, -ky)}
    if ky == 0.0:
        components = {'oblique': (kx, 0.0), 'obliqueReflected': (-kx, 0.0)}
    columns = []
    for waveX, waveY in components.values():
        phase = waveX * x + waveY * y - omega * t
        columns += [np.cos(phase), np.sin(phase)]
    columns.append(np.ones_like(eta))
    solution, residual, _, _ = np.linalg.lstsq(np.column_stack(columns), eta, rcond = None)
    amplitudes = {name: float(math.hypot(solution[2 * k], solution[2 * k + 1])) for k, name in enumerate(components)}
    fitted = np.column_stack(columns) @ solution
    amplitudes['residualRms'] = float(np.sqrt(np.mean((eta - fitted)**2)))
    amplitudes['surfaceRms'] = float(np.sqrt(np.mean(eta**2)))
    return amplitudes

def runSettings(case: str, perDepth: int) -> dict:
    '''The settings a checkpoint must have been written under to be taken up.'''
    return {'case': case, 'perDepth': perDepth, 'kd': kd, 'heightRatio': heightRatio, 'restX': restX, 'periods': periods,
            'rampPeriods': rampPeriods, 'fitPeriods': fitPeriods, 'perPeriod': perPeriod}

def saveCheckpoint(path: Path, state: dict) -> None:
    '''Pickle `state` to a partial file, then put it in place of any earlier checkpoint, so a crash while writing leaves the earlier one whole.'''
    partial = path.with_name(path.name + '.partial')
    with open(partial, 'wb') as handle:
        pickle.dump(state, handle, protocol = 5)
    os.replace(partial, path)

def run(case: str, perDepth: int, checkpoint: str | Path | None = None, pauseFile: str | Path | None = None,
        frames: str | Path | None = None) -> dict | None:

    '''

    Run one case and fit its waves.

    Parameters:
    -----------
    case : str
        A key of `cases`
    perDepth : int
        Particles per depth
    checkpoint : str | Path | None
        A file the run writes its state to every `checkpointFrames` surface frames: the particles,
        the solver's clock, the surfaces so far and the wall time. When the file exists at the start
        the run takes up from it, bit for bit; it is removed once the record is written. Load only
        checkpoints this script wrote: the file is a pickle.
    pauseFile : str | Path | None
        With a checkpoint, the run stops after writing one while this file exists
    frames : str | Path | None
        An .npz file for the surface over the whole tank at every frame [m, float32, shape (frames,
        Ny, Nx)], its nodes, times and each module's displacement; written when the run ends

    Returns:
    --------
    dict | None : The record, or None for a run paused by `pauseFile`

    Raises:
    -------
    ValueError : If the checkpoint was written for other settings.

    '''

    settings = cases[case]
    spacing = depth / perDepth
    omega = math.sqrt(constants.gravity * kd / depth * math.tanh(kd))
    period = 2.0 * math.pi / omega
    k = kd / depth
    angle = settings['angle']
    wavelength = 2.0 * math.pi / k
    width = settings['width'] if settings['width'] is not None else wavelength / math.sin(angle)
    # The channel's width on whole lattice cells: the snake's period sets it to within half a spacing
    width = round(width / spacing) * spacing
    ky = 2.0 * math.pi / width if angle > 0.0 else 0.0
    kx = math.sqrt(k**2 - ky**2)
    xWavelength = 2.0 * math.pi / kx
    zone = 1.5 * xWavelength
    length = restX + 1.0 + 2.0 * xWavelength + zone
    length = round(length / spacing) * spacing

    bed = Bathymetry([0.0, length], [0.0, 0.0], stillWaterLevel = depth)
    boundary = BedBoundary(bed, spacing, nLayers = layers, wallTop = 2.0 * depth, width = width, endWallTop = 2.0 * depth,
                           periodic = True)
    fluid = latticePoints([restX, 0.0, 0.0], [length, width, depth], spacing)
    particles = ParticleSystem.assemble(fluid, boundary.positions(), spacing, constants.freshwaterDensity)
    motions = snakeMotions(heightRatio * depth, period, depth, angle, width, settings['modules'], rampTime = rampPeriods * period)
    modules = PaddleModules(boundary, particles, motions, restX)
    # The breaking runs' scheme, carried to 3D with a periodic y axis
    flat = waveScheme(length, spacing)
    config = replace(flat, dimensions = 3, periodicWidth = width, gravity = np.array([0.0, 0.0, -constants.gravity]),
                     domainMin = np.array([flat.domainMin[0], -spacing, flat.domainMin[1]]),
                     domainMax = np.array([flat.domainMax[0], width + spacing, flat.domainMax[1]]))
    solver = WcsphSolver(config, boundary = boundary)
    solver.initialize(particles)

    # The still surface from the start's particles, which a checkpoint keeps in the same order
    mask = particles.isFluid
    masses = particles.masses[mask]
    xNodes = np.arange(math.floor((restX + 1.0) / spacing), math.ceil((restX + 1.0 + 2.0 * xWavelength) / spacing) + 1) * spacing
    yNodes = (np.arange(round(width / spacing)) + 0.5) * spacing
    still = surfaceGrid(particles.positions[mask], masses, xNodes, yNodes, spacing, width)
    # The whole tank's nodes for --frames, from a spacing past the modules' rest face to a spacing
    # short of the far wall
    xTank = np.arange(math.ceil(restX / spacing) + 1, math.floor(length / spacing)) * spacing
    stillTank = surfaceGrid(particles.positions[mask], masses, xTank, yNodes, spacing, width) if frames is not None else None
    count = int(round(periods * perPeriod))
    fitStart = int(round((periods - fitPeriods) * perPeriod))
    first, times, surfaces, wallBefore = 0, [], [], 0.0
    tankTimes, tankSurfaces, displacements = [], [], []
    checkpoint = Path(checkpoint) if checkpoint is not None else None
    if checkpoint is not None and checkpoint.exists():
        with open(checkpoint, 'rb') as handle:
            saved = pickle.load(handle)
        if saved['settings'] != runSettings(case, perDepth):
            raise ValueError(f'{checkpoint} was written for other settings: {saved["settings"]}')
        # Built as at the start, then the saved state in place of the start's; the modules are placed
        # by the time alone, so they attach after the restore (`WcsphSolver.attachBody`)
        particles = ParticleSystem(**saved['particles'])
        solver.restore(particles, **saved['clock'])
        for body in modules.bodies:
            body.markPlaced(solver.time)
        first, times, surfaces, wallBefore = saved['index'] + 1, saved['times'], saved['surfaces'], saved['wallTime']
        if frames is not None:
            tankTimes, tankSurfaces, displacements = saved['tank']['times'], saved['tank']['surfaces'], saved['tank']['displacements']
        print(f'{case} {perDepth} ppd: taken up at t {solver.time / period:5.2f} T from {checkpoint}', flush = True)
    modules.attach(solver)
    solver.attachDamping(DampingZone.forWave(length - zone, length, period, depth))

    started = timeModule.perf_counter()
    for index in range(first, count + 1):
        solver.advance(index * period / perPeriod)
        if index >= fitStart:
            column = surfaceGrid(particles.positions[mask], masses, xNodes, yNodes, spacing, width)
            times.append(solver.time)
            surfaces.append(depth * (column / still - 1.0))
        if frames is not None:
            column = surfaceGrid(particles.positions[mask], masses, xTank, yNodes, spacing, width)
            tankTimes.append(solver.time)
            tankSurfaces.append((depth * (column / stillTank - 1.0)).astype(np.float32))
            displacements.append([float(motion.displacement(solver.time)) for motion in motions])
        wall = wallBefore + timeModule.perf_counter() - started
        if index % perPeriod == 0:
            print(f'{case} {perDepth} ppd: t {solver.time / period:5.1f} T of {periods:.0f}, {wall:.0f} s', flush = True)
        if checkpoint is not None and index % checkpointFrames == 0 and 0 < index < count:
            saveCheckpoint(checkpoint, {'settings': runSettings(case, perDepth), 'index': index, 'clock': solver.clock,
                                        'particles': {field.name: getattr(particles, field.name) for field in fields(particles)},
                                        'times': times, 'surfaces': surfaces, 'wallTime': wall,
                                        'tank': {'times': tankTimes, 'surfaces': tankSurfaces, 'displacements': displacements}})
            if pauseFile is not None and Path(pauseFile).exists():
                print(f'{case} {perDepth} ppd: paused at t {solver.time / period:5.2f} T, {wall:.0f} s', flush = True)
                return None

    surfaces = np.array(surfaces)
    waves = fitWaves(np.array(times), xNodes, yNodes, surfaces, kx, ky, omega)
    target = snakeAmplitude(2.0 * motions[0].amplitudes[0], kd, angle, width / settings['modules'] / depth)
    error = waves['oblique'] / target - 1.0
    record = {'case': case, 'perDepth': perDepth, 'kd': kd, 'heightRatio': heightRatio, 'angle': math.degrees(angle),
              'width': width, 'modules': settings['modules'], 'length': length, 'period': period, 'kx': kx, 'ky': ky,
              'stroke': 2.0 * float(motions[0].amplitudes[0]), 'targetAmplitude': target, 'waves': waves, 'error': error,
              'mirrorShare': waves.get('mirror', 0.0) / waves['oblique'], 'band': settings['band'],
              'fluidParticles': int(mask.sum()), 'steps': solver.clock['step'], 'wallTime': wallBefore + timeModule.perf_counter() - started}
    passes = abs(error) <= settings['band'] and (case == 'inPhase' or record['mirrorShare'] < 0.10)
    record['passes'] = bool(passes) if perDepth == 32 else None
    print(f'{case} {perDepth} ppd: oblique amplitude {waves["oblique"]:.5f} d against {target:.5f} ({100.0 * error:+.2f} percent, '
          f'band {100.0 * settings["band"]:.0f}); mirror {100.0 * record["mirrorShare"]:.2f} percent; reflected '
          f'{waves["obliqueReflected"] / waves["oblique"] * 100.0:.2f} percent; {record["wallTime"]:.0f} s', flush = True)
    resultsDir.mkdir(parents = True, exist_ok = True)
    (resultsDir / f'paddleModules_{case}_{perDepth}.json').write_text(json.dumps(record, indent = 1), encoding = 'utf-8',
                                                                       newline = '\n')
    if frames is not None:
        np.savez_compressed(frames, times = np.array(tankTimes), surfaces = np.array(tankSurfaces), x = xTank, y = yNodes,
                            displacements = np.array(displacements), restX = restX, length = length, width = width,
                            zoneStart = length - zone, period = period, depth = depth, spacing = spacing, kx = kx, ky = ky,
                            angle = angle, modules = settings['modules'], targetAmplitude = target, perDepth = perDepth)
    if checkpoint is not None:
        checkpoint.unlink(missing_ok = True)
    return record

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'Paddle modules along a wall, against linear snake theory.')
    parser.add_argument('case', choices = list(cases))
    parser.add_argument('--perDepth', type = int, default = 32)
    parser.add_argument('--checkpoint', default = None, help = 'state file, written as the run goes and taken up if present')
    parser.add_argument('--pauseFile', default = None, help = 'with --checkpoint, stop after the next checkpoint while it exists')
    parser.add_argument('--frames', default = None, help = 'an .npz file for the surface over the whole tank at every frame')
    arguments = parser.parse_args()
    run(arguments.case, arguments.perDepth, arguments.checkpoint, arguments.pauseFile, arguments.frames)
