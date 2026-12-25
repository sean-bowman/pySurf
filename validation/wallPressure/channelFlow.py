# -- pySurf: Wall Friction in a Channel -- #

'''

No-slip walls (`SimulationConfig.wallFriction`) against the closed form of a channel's flow from rest.

Fluid between two walls D apart, periodic along them, takes a body force g along the walls from
t = 0. With nu the kinematic viscosity (Batchelor, An Introduction to Fluid Dynamics, 1967, sec. 4.3),

    u(x, t) = g x (D - x) / (2 nu) - (4 g D^2 / (nu pi^3)) sum_odd sin(n pi x / D) exp(-n^2 pi^2 nu t / D^2) / n^3

Two readings, at Reynolds number u_max D / nu = 2, on test 10's kernel (Wendland C2, h = 3 spacings)
and its oil scheme (no artificial viscosity):

    steady   the profile at nu t / D^2 = 0.6, the RMS of u less the closed form over its largest
             value, and the largest speed's error; with free-slip walls beside it, which move as a block
    layer    the momentum the walls have taken, g t less the mean velocity, while the layers are thin:
             its error against the closed form's 4 g t sqrt(nu t / pi) / D as sqrt(nu t) grows from a
             fraction of the kernel's h, which is how well a run at a set spacing carries a wall's
             drag before it resolves the layer

Results (numpy, 2026-12-23): steady, an RMS error of 0.92, 0.81 and 0.64 percent of the largest speed
at 20, 30 and 40 spacings across, the largest speed 1.1, 0.7 and 0.5 percent low. Layer, the walls
take 51, 81, 97 and 100 percent of the exact momentum at sqrt(nu t) = 0.25, 0.5, 1 and 1.5 h, the
same at 40 and 60 spacings: a layer thinner than half of h drags too little.

    python channelFlow.py [--backend numpy|gpu]        writes results/channelFlow.json

Sean Bowman [12/23/2026]

'''

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from common import writeRecord
from pysurf.sphParticles import ParticleSystem
from pysurf.sphSolver import SimulationConfig, WcsphSolver

density, viscosity, width = 900.0, 5e-5, 0.02                                    # [kg/m^3], [m^2/s] the oil's, D [m]
reynolds = 2.0                                                                  # u_max D / nu
largest = reynolds * viscosity / width                                          # u_max [m/s]
force = 8.0 * viscosity * largest / width**2                                    # g [m/s^2]
soundSpeed = 20.0 * largest                                                     # [m/s]
layers = 6

def channelVelocity(x: np.ndarray, time: float, terms: int = 400) -> np.ndarray:

    '''The closed form u(x, t) between walls at 0 and `width` [m/s].'''

    n = np.arange(1, 2 * terms, 2)[:, None]
    decay = np.exp(-(n * np.pi / width)**2 * viscosity * time) / n**3
    series = np.sum(np.sin(n * np.pi * np.atleast_1d(x) / width) * decay, axis = 0)

    return force * x * (width - x) / (2.0 * viscosity) - 4.0 * force * width**2 / (viscosity * np.pi**3) * series

def meanVelocity(time: float, terms: int = 400) -> float:

    '''The closed form averaged across the channel [m/s].'''

    n = np.arange(1, 2 * terms, 2)
    decay = np.exp(-(n * np.pi / width)**2 * viscosity * time) / n**4

    return force * width**2 / viscosity * (1.0 / 12.0 - 8.0 / np.pi**4 * float(np.sum(decay)))

def channel(cells: int, friction: bool, backend: str, maxTimeStep: float = 1.0, **options) -> tuple[WcsphSolver, ParticleSystem]:

    '''The channel at `cells` spacings across, its walls six rows of resting particles; `options` go to the scheme.'''

    spacing = width / cells
    rows = 16                                                                   # over twice the kernel's support
    x = (np.arange(-layers, cells + layers) + 0.5) * spacing
    y = (np.arange(rows) + 0.5) * spacing
    points = np.column_stack([grid.ravel() for grid in np.meshgrid(x, y)])
    inside = (points[:, 0] > 0.0) & (points[:, 0] < width)
    margin = (layers + 1.0) * spacing
    config = SimulationConfig(domainMin = np.array([-margin, 0.0]), domainMax = np.array([width + margin, rows * spacing]),
                              particleSpacing = spacing, smoothingLengthRatio = 3.0, referenceDensity = density,
                              gravity = np.array([0.0, force]), maxTimeStep = maxTimeStep, speedOfSound = soundSpeed,
                              alphaViscosity = 0.0, kinematicViscosity = viscosity, wallFriction = friction,
                              backend = backend, kernelType = 'wendlandC2', densityFilterInterval = 0,
                              densityDiffusion = 'antuono', xsphEpsilon = 0.0, wallPressure = 'extrapolated',
                              continuityCorrection = True, periodicWidth = rows * spacing, **options)
    particles = ParticleSystem.assemble(points[inside], points[~inside], spacing, density)
    solver = WcsphSolver(config, boundary = None)
    solver.initialize(particles)

    return solver, particles

def advance(solver: WcsphSolver, until: float) -> None:

    '''Step to `until` [s] on either backend.'''

    if solver.config.backend == 'gpu':
        solver.advance(until)
        return
    while solver.time < until - 1e-12:
        solver.step()

def steady(cells: int, friction: bool, backend: str, scaledTime: float = 0.6) -> dict:

    '''The profile at nu t / D^2 = `scaledTime` against the closed form.'''

    solver, particles = channel(cells, friction, backend)
    advance(solver, scaledTime * width**2 / viscosity)
    water = particles.isFluid
    x, u = particles.positions[water, 0], particles.velocities[water, 1]
    exact = channelVelocity(x, solver.time)

    return {'cells': cells, 'friction': friction, 'time': solver.time, 'steps': solver.clock['step'],
            'rmsError': float(np.sqrt(np.mean((u - exact)**2)) / largest),
            'largestSpeedError': float(u.max() / channelVelocity(np.array([0.5 * width]), solver.time)[0] - 1.0),
            'acrossOverLargest': float(np.abs(particles.velocities[water, 0]).max() / largest),
            'x': np.round(x, 7).tolist(), 'u': np.round(u, 9).tolist()}

def layer(cells: int, backend: str, thicknesses: tuple = (0.25, 0.5, 1.0, 1.5, 2.0)) -> dict:

    '''The walls' share of the momentum while sqrt(nu t) is `thicknesses` of h, against the closed form.'''

    h = 3.0 * width / cells
    # Twenty steps to the first reading, so the explicit step does not limit it
    solver, particles = channel(cells, True, backend, (thicknesses[0] * h)**2 / viscosity / 20.0)
    ratios = []
    for thickness in thicknesses:
        advance(solver, (thickness * h)**2 / viscosity)
        given = force * solver.time
        taken = given - float(particles.velocities[particles.isFluid, 1].mean())
        ratios.append(taken / (given - meanVelocity(solver.time)))

    return {'cells': cells, 'layerOverH': list(thicknesses), 'takenOverExact': ratios}

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'No-slip walls against the start-up of a channel\'s flow')
    parser.add_argument('--backend', default = 'numpy', choices = ['numpy', 'gpu'])
    arguments = parser.parse_args()
    # The runs are independent; each takes one core
    with ProcessPoolExecutor(max_workers = 6) as pool:
        steadyRuns = [pool.submit(steady, cells, friction, arguments.backend)
                      for cells, friction in ((20, False), (20, True), (30, True), (40, True))]
        layerRuns = [pool.submit(layer, cells, arguments.backend) for cells in (40, 60)]
        record = {'reynolds': reynolds, 'width': width, 'viscosity': viscosity, 'soundSpeed': soundSpeed,
                  'backend': arguments.backend, 'steady': [run.result() for run in steadyRuns],
                  'layer': [run.result() for run in layerRuns]}
    writeRecord('channelFlow', record)
    for entry in record['steady']:
        print({key: value for key, value in entry.items() if key not in ('x', 'u')}, flush = True)
    for entry in record['layer']:
        print(entry, flush = True)
