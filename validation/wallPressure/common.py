# -- Shared tank, scheme, probes and records for the wall pressure runs -- #

'''

The runs in this folder roll SPHERIC test 10's closed tank about the center of its floor
(`WcsphSolver.attachRoll`) and read the pressure on its walls (`WcsphSolver.attachProbes`), on the
δ-SPH scheme of the breaking runs, on the GPU. Records go to results/; the environment variable
PYSURF_VALIDATION_RESULTS sends them to another folder, for trial runs.

The tank's axes put the pivot at the origin: the floor at y = 0 from x = -0.45 to 0.45 m, the roof
at y = 0.508 m. The sensors sit where the benchmark's figure 1 puts them. Each probe averages the
pressure over its sensor's face, five points across a diameter of `sensorDiameter` along the wall.
The tank's faces carry the container's standoff force (`ContainerBoundary.standoffAccelerations`,
beta = `standoffStrength`), which keeps the fluid off the faces: without it the fluid the walls
press on walks onto them and stays, a tenth of the low fill by the fourth impact at L / 968.

Sean Bowman [12/22/2026]

'''

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt

here = Path(__file__).resolve().parent
repoRoot = here.parents[1]
sys.path[:0] = [str(repoRoot / 'src'), str(here)]

from pysurf import constants  # noqa: E402
from pysurf.sphBoundaries import ContainerBoundary  # noqa: E402
from pysurf.sphParticles import ParticleSystem, latticePoints  # noqa: E402
from pysurf.sphSolver import SimulationConfig  # noqa: E402

resultsDir = Path(os.environ.get('PYSURF_VALIDATION_RESULTS', here / 'results'))
gravity = constants.gravity                                                     # [m/s^2]
tankLength, tankHeight = 0.9, 0.508                                             # [m]
tankBreadth = 0.062                                                             # [m], front to back
halfLength = 0.5 * tankLength                                                   # [m]
layers = 6                                                                      # of boundary particles: they fill 2h
standoffStrength = 0.1                                                          # beta of the faces' standoff force
sensorDiameter = 5.0e-3                                                         # [m], Kulite XTL-190(M) (Part 0, section 2.3.1)
faceShares = np.array([-0.4, -0.2, 0.0, 0.2, 0.4])                              # the face's five points, over its diameter
# Each sensor's center on the wall and the wall's direction along its face
sensors = {1: ((-halfLength, 0.093), (0.0, 1.0)), 2: ((-halfLength, 0.299), (0.0, 1.0)),
           3: ((-halfLength + 0.025, tankHeight), (1.0, 0.0)), 4: ((halfLength - 0.050, tankHeight), (1.0, 0.0)),
           5: ((halfLength, 0.483), (0.0, 1.0)), 6: ((halfLength, 0.222), (0.0, 1.0))}

def probePoints(numbers: list[int], diameter: float = sensorDiameter) -> np.ndarray:

    '''The probe points of each sensor in `numbers`, five per sensor in order, across its face [m].'''

    points = []
    for number in numbers:
        center, along = (np.array(value, dtype = float) for value in sensors[number])
        points.extend(center + share * diameter * along for share in faceShares)

    return np.array(points)

def facePressures(pressures: np.ndarray, count: int) -> np.ndarray:

    '''Each sensor's face average from the probes' record, (K, 5 count) to (K, count) [Pa].'''

    return pressures.reshape(len(pressures), count, len(faceShares)).mean(axis = 2)

def tankSpacing(cells: int) -> float:

    '''The spacing that puts `cells` lattice cells along the tank [m]: L / 484, L / 968 and L / 1936 give H/dx 50, 100 and 200 at the low fill.'''

    return tankLength / cells

def latticeDepth(fill: float, spacing: float) -> float:

    '''The water's depth on the lattice: `fill` [m] rounded to whole rows of cells.'''

    return round(fill / spacing) * spacing

def closedTank(spacing: float, fill: float, density: float) -> tuple[ContainerBoundary, ParticleSystem]:

    '''The closed tank with water at rest to `fill` rounded to whole rows (`latticeDepth`), on a lattice `spacing` apart [m].'''

    low, high = np.array([-halfLength, 0.0]), np.array([halfLength, tankHeight])
    boundary = ContainerBoundary(low, high, spacing, nLayers = layers, openTop = False, standoffStrength = standoffStrength)
    fluid = latticePoints([-halfLength, 0.0], [halfLength, latticeDepth(fill, spacing) - 0.25 * spacing], spacing)

    return boundary, ParticleSystem.assemble(fluid, boundary.positions(), spacing, density)

def tankScheme(spacing: float, fill: float, density: float, soundSpeed: float, **options) -> SimulationConfig:

    '''The δ-SPH scheme of the breaking runs in the closed tank, water at rest to `fill` on whole rows; `options` replace its settings.'''

    margin = (layers + 1.0) * spacing
    settings = dict(smoothingLengthRatio = 3.0, referenceDensity = density, maxTimeStep = 1.0, speedOfSound = soundSpeed,
                    alphaViscosity = 0.01, backend = 'gpu', initialSurface = latticeDepth(fill, spacing),
                    kernelType = 'wendlandC2',
                    densityFilterInterval = 0, densityDiffusion = 'hydrostatic', xsphEpsilon = 0.0,
                    wallPressure = 'extrapolated', continuityCorrection = True, densityFloor = 0.9, viscosityLimiter = True)

    return SimulationConfig(domainMin = np.array([-halfLength - margin, -margin]),
                            domainMax = np.array([halfLength + margin, tankHeight + margin]), particleSpacing = spacing,
                            **{**settings, **options})

def binMeans(times: np.ndarray, values: np.ndarray, interval: float, end: float) -> tuple[np.ndarray, np.ndarray]:

    '''

    A record taken at uneven steps averaged into samples `interval` apart [s], as an instrument
    sampling at 1 / interval would read it: each sample the mean of the steps in [t - interval, t).
    A sample no step falls in takes the step before it.

    '''

    edges = np.arange(1, math.floor(end / interval + 1e-9) + 1) * interval
    index = np.searchsorted(edges, times, side = 'right')
    values = np.atleast_2d(np.asarray(values, dtype = float).T).T
    sums = np.zeros((edges.size + 1, values.shape[1]))
    counts = np.zeros(edges.size + 1)
    np.add.at(sums, index, values)
    np.add.at(counts, index, 1.0)
    means = np.empty((edges.size, values.shape[1]))
    for k in range(edges.size):
        if counts[k] > 0:
            means[k] = sums[k] / counts[k]
        else:
            means[k] = values[max(np.searchsorted(times, edges[k] - interval, side = 'right') - 1, 0)]

    return edges, means

def lowPass(signal: np.ndarray, sampleInterval: float, cutoff: float) -> np.ndarray:

    '''A 4th order Butterworth low-pass at `cutoff` [Hz] run forward and back (zero phase), along axis 0.'''

    b, a = butter(4, cutoff / (0.5 / sampleInterval))

    return filtfilt(b, a, signal, axis = 0)

def rootMeanSquare(values: np.ndarray) -> float:
    '''sqrt(mean(values^2)).'''
    return float(np.sqrt(np.mean(np.square(values))))

def writeRecord(name: str, record: dict) -> Path:
    '''A run's record as results/<name>.json.'''
    resultsDir.mkdir(parents = True, exist_ok = True)
    path = resultsDir / f'{name}.json'
    path.write_text(json.dumps(record), encoding = 'utf-8')
    return path

def readRecord(name: str, folder: Path | None = None) -> dict | None:
    '''A run's record, or None when it has not run.'''
    path = (folder or resultsDir) / f'{name}.json'
    return json.loads(path.read_text(encoding = 'utf-8')) if path.exists() else None
