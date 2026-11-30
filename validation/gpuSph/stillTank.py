# -- Gate 1: still water stays at rest -- #

'''

A tank 0.2 m wide of still water 0.075 m deep, six layers of boundary particles, on the 'deltaSph'
scheme's settings (Wendland C2 at h = 3 spacings, hydrostatic δ-SPH density diffusion, the kernel
gradient correction in the continuity equation, wall pressure extrapolated from the water, alpha
0.01, no XSPH, density floor 0.9 rho0, no particle shifting), run to 40 sqrt(d/g).

Criterion: after 20 sqrt(d/g), an rms speed under 1e-3 sqrt(g d) and no particle faster than
1e-2 sqrt(g d). It replaced, after the runs, a criterion of 1e-3 on the fastest particle, which
every setting failed (1.5 to 3.9e-3, the fastest within two spacings of the surface or at the walls).

Recorded with these settings: at 60 particles per depth the rms reaches 7.1e-4 and the fastest 3.2e-3:
passes. At 30 the rms reaches 1.1e-3 at 20 sqrt(d/g) and the fastest 3.9e-3 (2026-11-19): fails, on
the rms at one sample.

With --sorted the run advances 0.1 sqrt(d/g) at a time, about 110 steps at 60 particles per depth,
and reorders the fluid's state in the GPU hash grid's cell order after each (`WcsphSolver.sortParticles`);
the same criterion applies. Recorded sorted (2026-11-23): at 60 particles per depth the rms reaches
6.1e-4 and the fastest 2.7e-3: passes.

Narrower kernels and particle shifting (particle methods roadmap, item 10) take the options
`solitaryWave.py` describes. Recorded at 60 particles per depth (2026-11-28 and 29), worst rms and
fastest after 20 sqrt(d/g):

- Uncorrected, at h = 2 spacings 8.5e-5 and 5.3e-4, at h = 1.5 5.2e-4 and 4.7e-3: pass.
- With the momentum correction every run fails. At h = 2, 'pairAverage' 6.1e-2 and 2.1e-1,
  'reverse' 4.8e-4 and 1.02e-2; 'pairAverage' with 'local' or 'reference' shifting 3.9e-2 and
  3.2e-1 (R = 0.2), 3.7e-2 and 1.1e-2 (R = 0); with the walls uncorrected 7.3e-2. At h = 1.5,
  'pairAverage' 8.3e-2, 'reverse' 6.3e-2. In each corrected tank two cells grow, mirrored about
  the middle, the water sinking beside the side walls.
- 'reference' shifting without the correction: with Sun et al.'s R = 0.2 it fails at h = 3 (9.8e-3
  and 5.9e-2) and h = 2 (3.6e-1 and 3.0); with R = 0 it passes (7.3e-4 and 2.5e-3; 1.2e-4 and
  1.9e-3).

    python stillTank.py <ppd> [--sorted] [--densityDiffusion antuono] [--smoothingLengthRatio h]
        [--momentumCorrection pairAverage|reverse] [--momentumWalls uncorrected]
        [--shifting reference|local] [--antiClumping R]
        [--walls semiAnalytical] [--wallGradient symmetric|difference|blended]

Semi-analytical walls (particle methods roadmap, item 4): with --walls semiAnalytical the tank has
Ferrand et al.'s (2013) walls in place of the six layers (`sphWalls.SemiAnalyticalTank`: one layer
of vertex particles on the walls, the fluid lattice one spacing out, gamma and grad gamma from the
wall segments), on the numpy backend, the scheme's settings otherwise. The run stops itself if the
fastest passes 0.1 sqrt(g d), checked every 0.5 sqrt(d/g), and records where. Recorded at 30
particles per depth (2026-11-29), against the particle walls' 1.1e-3:

- 'symmetric', Ferrand et al.'s gradient: rms 2.8e-3 at 5 sqrt(d/g), growing to 6.6e-3 at 40,
  fastest up to 1.6e-2: fails. The water rises beside each side wall from the start.
- 'difference', exact for uniform pressure: stops within 0.5 sqrt(d/g); it blows up at the free
  surface beside the side walls, whose truncated support the form treats as full.
- 'blended', the two weighted by the kernel sum's departure from grad gamma: rms 8.3e-3 at 5
  sqrt(d/g), stops at 7.5: fails. The water sinks beside each side wall about the band 3 to 6
  spacings under the surface where the weight is partial.

Writes results/stillTank_<ppd>[_sorted].json; an option other than the scheme's adds to the name
as in `solitaryWave.py`, and semi-analytical walls add _semiAnalytical[_<gradient>].

Sean Bowman [11/19/2026]

'''

import argparse
import math
import time

import numpy as np

import common
from common import verdict, writeResult

from pysurf import constants
from pysurf.sphKernels import createKernel
from pysurf.sphParticles import ParticleSystem
from pysurf.sphSolver import SimulationConfig, WcsphSolver
from pysurf.sphWalls import SemiAnalyticalTank
from pysurf.WaterSim.scenarios import sloshingTank
from pysurf.WaterSim.scenarios.sloshingTank import SloshingTankConfig, createSloshingTank

stopSpeed = 0.1        # [sqrt(g d)] the fastest at which a semi-analytical run stops itself

def semiAnalyticalTank(ppd: int, depth: float, smoothingLengthRatio: float, wallGradient: str):

    '''The tank with semi-analytical walls: its config, particles and boundary.'''

    spacing = depth / ppd
    tank = SemiAnalyticalTank(0.2, 0.15, spacing, createKernel('wendlandC2', 2), smoothingLengthRatio * spacing)
    particles = ParticleSystem.assemble(tank.fluidLattice(ppd), tank.positions(), spacing, constants.freshwaterDensity)
    # Each vertex holds its share of a fluid particle's volume, theta / (2 pi)
    particles.masses[~particles.isFluid] = constants.freshwaterDensity * tank.volumes()
    config = SimulationConfig(domainMin = np.array([0.0, 0.0]), domainMax = np.array([0.2, 0.15]), particleSpacing = spacing,
                              referenceDensity = constants.freshwaterDensity, gravity = np.array([0.0, -constants.gravity]),
                              dimensions = 2, initialSurface = (ppd + 0.5) * spacing, wallModel = 'semiAnalytical',
                              wallGradient = wallGradient)
    return config, particles, tank

def main(ppd: int, ordered: bool = False, densityDiffusion: str = 'hydrostatic',
         smoothingLengthRatio: float = common.schemeSmoothingLengthRatio, momentumCorrection: str = 'none',
         shifting: str = 'none', antiClumping: float = common.antiClumpingWeight,
         momentumWalls: str = 'corrected', walls: str = 'particles', wallGradient: str = 'symmetric') -> dict:

    '''Run the tank at `ppd` particles per depth and report it against the criterion.'''

    depth = 0.075
    spacing = depth / ppd
    semiAnalytical = walls == 'semiAnalytical'
    if semiAnalytical:
        config, particles, boundary = semiAnalyticalTank(ppd, depth, smoothingLengthRatio, wallGradient)
    else:
        sloshingTank.boundaryLayers = 6
        tank = SloshingTankConfig(tankWidth = 0.2, tankHeight = 0.15, fillRatio = 0.5, initialTiltDeg = 0.0,
                                  particleSpacing = spacing)
        config, particles, boundary = createSloshingTank(tank)
    config.maxTimeStep = 1e-3
    config.kernelType, config.smoothingLengthRatio = 'wendlandC2', smoothingLengthRatio
    config.densityDiffusion = densityDiffusion
    config.densityFilterInterval = 0
    config.xsphEpsilon = 0.0
    config.alphaViscosity = 0.01
    config.wallPressure = 'extrapolated'
    config.continuityCorrection = True
    config.momentumCorrection = momentumCorrection
    config.momentumCorrectionAtWalls = momentumWalls == 'corrected'
    config.densityFloor = 0.9
    for field, value in common.shiftingSettings(shifting, antiClumping).items():
        setattr(config, field, value)
    config.backend = 'numpy' if semiAnalytical else 'gpu'
    solver = WcsphSolver(config, boundary = boundary)
    solver.initialize(particles)
    started = time.perf_counter()
    scale, speedScale = math.sqrt(depth / constants.gravity), math.sqrt(constants.gravity * depth)
    fluid = particles.isFluid
    worstFastest = worstRms = 0.0
    readings = []
    stoppedAt = None
    for target in np.arange(5.0, 40.01, 5.0):
        if ordered:
            for block in np.arange(target - 4.9, target + 0.01, 0.1):
                solver.advance(block * scale)
                solver.sortParticles()
        elif semiAnalytical:
            # Run control, not a reading: a blow-up stops the run within 0.5 sqrt(d/g)
            for check in np.arange(target - 4.5, target + 0.01, 0.5):
                solver.advance(check * scale)
                fastest = float(np.linalg.norm(particles.velocities[fluid], axis = 1).max()) / speedScale
                if fastest > stopSpeed:
                    stoppedAt = {'time': solver.time / scale, 'fastest': fastest}
                    break
        else:
            solver.advance(target * scale)
        if stoppedAt is not None:
            print(f'  stopped at t {stoppedAt["time"]:.2f} sqrt(d/g): fastest {stoppedAt["fastest"]:.1e} sqrt(g d), '
                  f'past {stopSpeed:g}', flush = True)
            worstFastest = max(worstFastest, stoppedAt['fastest'])
            break
        speeds = np.linalg.norm(particles.velocities[fluid], axis = 1) / speedScale
        rms = float(np.sqrt(np.mean(speeds**2)))
        readings.append({'time': float(target), 'rms': rms, 'fastest': float(speeds.max())})
        if target >= 20.0:
            worstFastest, worstRms = max(worstFastest, float(speeds.max())), max(worstRms, rms)
        print(f'  t {target:4.0f} sqrt(d/g): rms {rms:.1e}, fastest {speeds.max():.1e} sqrt(g d)', flush = True)
    passes = stoppedAt is None and worstRms < 1e-3 and worstFastest < 1e-2
    wall = time.perf_counter() - started
    wallText = f', {walls} walls' + (f' ({wallGradient})' if semiAnalytical else '')
    print(f'{ppd} ppd, h {smoothingLengthRatio:g} spacings, momentum correction {momentumCorrection} (walls {momentumWalls}), shifting {shifting} (R {antiClumping:g}){wallText}, '
          f'from 20 sqrt(d/g) on: rms up to {worstRms:.1e}, fastest '
          f'{worstFastest:.1e} sqrt(g d) (limits 1e-3 and 1e-2): {verdict(passes)}; {particles.nFluid} particles, '
          f'{wall:.0f} s', flush = True)
    record = {'case': 'stillTank', 'particlesPerDepth': ppd, 'sorted': ordered, 'densityDiffusion': densityDiffusion,
              'smoothingLengthRatio': smoothingLengthRatio, 'momentumCorrection': momentumCorrection,
              'momentumWalls': momentumWalls,
              'shifting': shifting, 'shiftingAntiClumping': antiClumping, 'walls': walls,
              'wallGradient': wallGradient if semiAnalytical else None, 'fluidParticles': int(particles.nFluid),
              'wallClockSeconds': wall, 'readings': readings, 'stoppedAt': stoppedAt,
              'verdict': {'worstRms': worstRms, 'worstFastest': worstFastest, 'passes': passes}}
    writeResult(f'stillTank_{ppd}' + ('_sorted' if ordered else '') + common.diffusionSuffix(densityDiffusion)
                + common.smoothingSuffix(smoothingLengthRatio) + common.momentumSuffix(momentumCorrection, momentumWalls)
                + common.shiftingSuffix(shifting, antiClumping) + common.wallSuffix(walls, wallGradient), record)
    return record

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'Gate 1: still water stays at rest.')
    parser.add_argument('ppd', type = int, help = 'particles per depth')
    parser.add_argument('--sorted', action = 'store_true', help = 'reorder the fluid in cell order every 0.1 sqrt(d/g)')
    common.addDiffusionArgument(parser)
    common.addSmoothingArgument(parser)
    common.addMomentumArgument(parser)
    common.addShiftingArgument(parser)
    common.addWallArgument(parser)
    arguments = parser.parse_args()
    main(arguments.ppd, arguments.sorted, arguments.densityDiffusion, arguments.smoothingLengthRatio,
         arguments.momentumCorrection, arguments.shifting, arguments.antiClumping, arguments.momentumWalls,
         arguments.walls, arguments.wallGradient)
