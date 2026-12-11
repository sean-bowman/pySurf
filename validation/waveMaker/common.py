# -- Shared tank, scheme and surface reading for the wave maker runs -- #

'''

The runs in this folder put water d = 1 m deep in a flat 2D channel on the δ-SPH scheme of the breaking
runs, on the GPU, and read the surface from the mass of the water column. Records go to results/, and
the runs' fields to temp/item18 for the figures. The environment variable PYSURF_VALIDATION_RESULTS sends
both to another folder, for trial runs at low resolution.

Sean Bowman [12/03/2026]

'''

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
from pysurf.waveMakers import LinearPaddleMotion, Paddle  # noqa: E402

trialFolder = os.environ.get('PYSURF_VALIDATION_RESULTS')
resultsDir = Path(trialFolder) if trialFolder else here / 'results'
fieldsDir = Path(trialFolder) if trialFolder else repoRoot / 'temp' / 'item18'

depth = 1.0                                                  # [m]
layers = 6                                                   # of boundary particles: they fill 2h at h = 3 spacings
restX = 0.75                                                 # [m], the paddle's rest face: it swings behind it
perPeriod = 40                                               # surface readings a wave period

def flatTank(length: float, fluidFrom: float, spacing: float, velocity = None) -> tuple[BedBoundary, ParticleSystem]:

    '''

    Still water d deep over a flat bed, from x = 0 to `length` with a wall 2 d high at each end, the
    fluid starting at `fluidFrom` [m]; `velocity` is the particles' starting velocity, shape (N, 2),
    or a function of their positions.

    '''

    bed = Bathymetry([0.0, length], [0.0, 0.0], stillWaterLevel = depth)
    boundary = BedBoundary(bed, spacing, nLayers = layers, wallTop = 2.0 * depth, endWallTop = 2.0 * depth)
    fluid = latticePoints([fluidFrom, 0.0], [length, depth], spacing)
    moving = velocity(fluid) if callable(velocity) else velocity

    return boundary, ParticleSystem.assemble(fluid, boundary.positions(), spacing, constants.freshwaterDensity,
                                             *(() if moving is None else (moving,)))

def waveScheme(length: float, spacing: float, **options) -> SimulationConfig:

    '''The δ-SPH scheme of the breaking runs for a tank `length` long; `options` replace its settings.'''

    margin = (layers + 1.0) * spacing
    settings = dict(smoothingLengthRatio = 3.0, referenceDensity = constants.freshwaterDensity,
                    gravity = np.array([0.0, -constants.gravity]), maxTimeStep = 1.0,
                    speedOfSound = 10.0 * math.sqrt(constants.gravity * depth), alphaViscosity = 0.01, backend = 'gpu',
                    initialSurface = lambda x: depth + 0.0 * x, kernelType = 'wendlandC2', densityFilterInterval = 0,
                    densityDiffusion = 'hydrostatic', xsphEpsilon = 0.0, wallPressure = 'extrapolated',
                    continuityCorrection = True, densityFloor = 0.9, viscosityLimiter = True)

    return SimulationConfig(domainMin = np.array([-margin, -margin]), domainMax = np.array([length + margin, 2.0 * depth]),
                            particleSpacing = spacing, **{**settings, **options})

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

def writeRecord(name: str, record: dict) -> None:

    '''Write a run's record to results/<name>.json.'''

    resultsDir.mkdir(parents = True, exist_ok = True)
    (resultsDir / f'{name}.json').write_text(json.dumps(record, indent = 1), encoding = 'utf-8', newline = '\n')

def wavelengthAndPeriod(kd: float) -> tuple[float, float]:

    '''A wave's length [m] and period [s] by linear dispersion.'''

    return 2.0 * math.pi / (kd / depth), 2.0 * math.pi / math.sqrt(constants.gravity * kd / depth * math.tanh(kd))

def runPaddleTank(kd: float, length: float, periods: float, perDepth: int, heightRatio: float = 0.05, absorbing: bool = False,
                  zones: tuple = (), label: str = '', motion = None, returnTime: float | None = None, **options) -> dict:

    '''

    A piston making regular waves of height `heightRatio` d into a flat tank from x = 0 to `length` [m],
    ramped over two periods; `zones` (`waveMakers.DampingZone`) damp the water. `motion` takes the place
    of the linear signal; `returnTime` [s] pulls an absorbing paddle's correction back toward its rest
    place (`Paddle`). The surface over the tank is read 40 times a period, against the still water's
    column.

    Returns:
    --------
    dict : 'times' [s], 'nodes' [m], 'surfaces' (times, nodes) [m], 'faces' (times, 4) with the face's
        displacement, the signal's, and the surface an absorbing paddle reads and aims at, and the
        run's 'period', 'wavelength', 'amplitude', 'steps', 'fluidParticles', 'wallTime', 'paddle'

    '''

    spacing = depth / perDepth
    wavelength, period = wavelengthAndPeriod(kd)
    amplitude = 0.5 * heightRatio * depth
    boundary, particles = flatTank(length, restX, spacing)
    if motion is None:
        motion = LinearPaddleMotion(Sea(1.0 / period, amplitude, 0.0, 0.0, depth), 'piston', rampTime = 2.0 * period)
    paddle = Paddle(boundary, particles, motion, 'piston', restX = restX, absorbing = absorbing, returnTime = returnTime)
    solver = WcsphSolver(waveScheme(length, spacing, **options), boundary = boundary)
    solver.initialize(particles)
    solver.attachPaddle(paddle)
    solver.attachDamping(*zones)

    mask = particles.isFluid
    masses = particles.masses[mask]
    nodes = np.arange(math.floor((restX - 0.5 * depth) / spacing), round(length / spacing) + 1) * spacing
    # A window cut by the still water's ends is scaled by what it would hold if the water went on
    fullColumn = float(np.median(columnWeights(particles.positions[mask, 0], masses, nodes, spacing)))

    count = int(round(periods * perPeriod))
    times, surfaces, faces = np.zeros(count), np.zeros((count, nodes.size)), []
    started = timeModule.perf_counter()
    for index in range(count):
        solver.advance(index * period / perPeriod)
        column = columnWeights(particles.positions[mask, 0], masses, nodes, spacing)
        times[index], surfaces[index] = solver.time, depth * (column / fullColumn - 1.0)
        shift = boundary.wallX - restX
        faces.append((shift, float(motion.displacement(solver.time)), paddle.measured, paddle.target))
        if index % (4 * perPeriod) == 0:
            print(f'{label}: t {solver.time / period:5.1f} T, face {shift / depth:+.4f} d, '
                  f'{timeModule.perf_counter() - started:.0f} s', flush = True)

    return {'times': times, 'nodes': nodes, 'surfaces': surfaces, 'faces': np.array(faces), 'period': period,
            'wavelength': wavelength, 'amplitude': amplitude, 'steps': solver.clock['step'], 'fluidParticles': int(mask.sum()),
            'wallTime': timeModule.perf_counter() - started, 'paddle': paddle}

def gaugeRecords(run: dict, gauges: np.ndarray) -> np.ndarray:

    '''The surface at each gauge x [m] through the run, shape (gauges, times).'''

    return np.array([np.interp(gauges, run['nodes'], surface) for surface in run['surfaces']]).T

def separatedWaves(run: dict, gauges: np.ndarray, window: slice) -> tuple[float, float]:

    '''

    The amplitudes leaving the paddle and coming back, at the wave's frequency, over the target, over a
    window of whole periods at three gauges (`seaStates.reflectionAnalysis`).

    '''

    records = gaugeRecords(run, gauges)[:, window]
    waves = reflectionAnalysis(records, gauges, run['period'] / perPeriod, depth)
    line = int(round(records.shape[1] / perPeriod))

    return float(waves['incident'][line]) / run['amplitude'], float(waves['reflected'][line]) / run['amplitude']

def saveFields(name: str, run: dict, gauges: np.ndarray, length: float, **more) -> None:

    '''Save a run's surface over the tank, its faces and gauges for the figures.'''

    fieldsDir.mkdir(parents = True, exist_ok = True)
    np.savez_compressed(fieldsDir / f'{name}.npz', times = run['times'], nodes = run['nodes'],
                        surfaces = run['surfaces'].astype(np.float32), records = gaugeRecords(run, gauges), gauges = gauges,
                        faces = run['faces'], period = run['period'], depth = depth, restX = restX, length = length,
                        amplitude = run['amplitude'], **more)
