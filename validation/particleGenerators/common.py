# -- Shared scheme, surface reading and records for the particle generator runs -- #

'''

The runs in this folder press on the surface of water made of particles (`surfacePressure`,
`particleGenerator`) on the delta-SPH scheme of the breaking runs, on the GPU. Records go to results/;
the environment variable PYSURF_VALIDATION_RESULTS sends them to another folder, for trial runs.

Sean Bowman [12/19/2026]

'''

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
repoRoot = here.parents[1]
sys.path[:0] = [str(repoRoot / 'src'), str(here), str(here.parent / 'bemGenerators')]

from pysurf import constants  # noqa: E402
from pysurf.sphSolver import SimulationConfig  # noqa: E402

resultsDir = Path(os.environ.get('PYSURF_VALIDATION_RESULTS', here / 'results'))
bemResultsDir = here.parent / 'bemGenerators' / 'results'
gravity, density = constants.gravity, constants.freshwaterDensity               # [m/s^2], [kg/m^3]
layers = 6                                                                      # of boundary particles: they fill 2h

def waterScheme(length: float, top: float, depth: float, spacing: float, **options) -> SimulationConfig:

    '''The delta-SPH scheme of the breaking runs over a bed from x = 0 to `length` [m], walls up to `top` [m].'''

    margin = (layers + 1.0) * spacing
    settings = dict(smoothingLengthRatio = 3.0, referenceDensity = density, maxTimeStep = 1.0,
                    speedOfSound = 10.0 * math.sqrt(gravity * depth), alphaViscosity = 0.01, backend = 'gpu',
                    initialSurface = depth, kernelType = 'wendlandC2', densityFilterInterval = 0,
                    densityDiffusion = 'hydrostatic', xsphEpsilon = 0.0, wallPressure = 'extrapolated',
                    continuityCorrection = True, densityFloor = 0.9, viscosityLimiter = True)

    return SimulationConfig(domainMin = np.array([-margin, -margin]), domainMax = np.array([length + margin, top]),
                            particleSpacing = spacing, **{**settings, **options})

def columnWeights(x: np.ndarray, masses: np.ndarray, nodes: np.ndarray, spacing: float) -> np.ndarray:

    '''The fluid's mass over each node through a cubic B-spline four spacings wide, nodes a spacing apart [kg/m].'''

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

def elevations(particles, places: np.ndarray, depth: float, spacing: float, count: int = 5) -> np.ndarray:

    '''

    The surface over still water at each place along the channel, from the water's mass over the `count`
    spacings about it through a smooth window [m]. Places stand clear of walls by half the window and two
    spacings.

    '''

    fluid = particles.isFluid
    x, masses = particles.positions[fluid, 0], particles.masses[fluid]
    result = np.zeros(len(places))
    for k, place in enumerate(places):
        nodes = place + (np.arange(count) - 0.5 * (count - 1)) * spacing
        near = np.abs(x - place) < (0.5 * count + 3.0) * spacing
        result[k] = np.mean(columnWeights(x[near], masses[near], nodes, spacing)) / (density * spacing) - depth

    return result

def rootMeanSquare(values: np.ndarray) -> float:
    '''Of evenly spaced values.'''
    return float(np.sqrt(np.mean(np.asarray(values, dtype = float)**2)))

def writeRecord(name: str, record: dict) -> None:

    '''results/<name>.json, NumPy scalars as Python numbers.'''

    resultsDir.mkdir(parents = True, exist_ok = True)
    text = json.dumps(record, default = lambda value: value.item() if hasattr(value, 'item') else str(value))
    (resultsDir / f'{name}.json').write_text(text + '\n', encoding = 'utf-8', newline = '\n')

def readRecord(name: str, folder: Path | None = None) -> dict | None:

    '''A record by name, from results/ or another folder; None where there is none.'''

    path = (folder or resultsDir) / f'{name}.json'

    return json.loads(path.read_text(encoding = 'utf-8')) if path.exists() else None
