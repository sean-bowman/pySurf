# -- Item 22h: still water and a held level under a pressure -- #

'''

Two checks of `WcsphSolver.attachSurfacePressure` whose answers are known exactly, part of criterion 1.

    still    gate 1's still tank (validation/gpuSph/stillTank.py: 0.2 m wide, 0.075 m deep, 60 particles per
             depth) with a uniform pressure of half the water's head, raised over 5 sqrt(d/g) and held to 40
    held     a chamber behind a lip, 0.5 m of water at 48 particles per depth, its pressure raised to a
             fifth of the head over 4 s and held: the chamber stands P / (rho g) under the sea

Criteria, set before the build (2026-12-19; particle methods roadmap, item 22h): `still` keeps to the gate,
an rms speed under 1e-3 sqrt(g d) and no particle over 1e-2 sqrt(g d) after 20 sqrt(d/g); `held` has the
two levels P / (rho g) apart within 2 percent, read as the mean over the held time, since the water still
sloshes.

    python checks.py still|held         writes results/checks_<name>.json

Sean Bowman [12/19/2026]

'''

import argparse
import math
import time as timeModule

import numpy as np

from common import density, gravity, rootMeanSquare, waterScheme, writeRecord
from pysurf.bathymetry import Bathymetry
from pysurf.bemChamber import ChamberGeometry
from pysurf.particleGenerator import ChamberTanks
from pysurf.sphBoundaries import BedBoundary
from pysurf.sphParticles import ParticleSystem, latticePoints
from pysurf.sphSolver import WcsphSolver
from pysurf.surfacePressure import PrescribedPressure, stretchMasses

def rise(share: float) -> float:
    '''A cosine ramp from 0 to 1.'''
    return 0.5 - 0.5 * math.cos(math.pi * min(max(share, 0.0), 1.0))

def still() -> dict:

    '''Gate 1's tank under a uniform pressure.'''

    depth, width, perDepth = 0.075, 0.2, 60
    spacing, unit = depth / perDepth, math.sqrt(depth / gravity)
    width = round(width / spacing) * spacing
    bed = Bathymetry([0.0, width], [0.0, 0.0], stillWaterLevel = depth)
    boundary = BedBoundary(bed, spacing, nLayers = 6, wallTop = 2.0 * depth, endWallTop = 2.0 * depth)
    particles = ParticleSystem.assemble(latticePoints([0.0, 0.0], [width, depth], spacing), boundary.positions(), spacing, density)
    solver = WcsphSolver(waterScheme(width, 2.0 * depth, depth, spacing), boundary = boundary)
    solver.initialize(particles)
    pressure = 0.5 * density * gravity * depth
    solver.attachSurfacePressure(PrescribedPressure(lambda x, t: pressure * rise(t / (5.0 * unit)) + 0.0 * x))
    fluid, speed = particles.isFluid, math.sqrt(gravity * depth)
    times, rms, fastest = [], [], []
    for t in np.arange(1.0, 40.5, 1.0):
        solver.advance(t * unit)
        speeds = np.linalg.norm(particles.velocities[fluid], axis = 1) / speed
        times.append(float(t))
        rms.append(rootMeanSquare(speeds))
        fastest.append(float(speeds.max()))
        print(f'still: t {t:.0f} of 40, rms {rms[-1]:.2e}, fastest {fastest[-1]:.2e}', flush = True)
    late = np.array(times) >= 20.0
    # The water's own pressure against P and the head over it, away from the surface rows
    z = particles.positions[fluid, 1]
    expected = pressure + density * gravity * (depth - z)
    deep = z < depth - 6.0 * spacing
    departure = rootMeanSquare(particles.pressures[fluid][deep] - expected[deep]) / pressure
    record = {'case': 'still', 'pressure': pressure, 'perDepth': perDepth, 'times': times, 'rms': rms, 'fastest': fastest,
              'worstRms': float(np.array(rms)[late].max()), 'worstFastest': float(np.array(fastest)[late].max()),
              'pressureDeparture': departure}
    record['passes'] = record['worstRms'] < 1e-3 and record['worstFastest'] < 1e-2

    return record

def held() -> dict:

    '''A chamber's water held down by a steady pressure.'''

    depth, perDepth, risingTime, endTime = 0.5, 48, 4.0, 16.0
    spacing = depth / perDepth
    half = 6.0 * spacing
    geometry = ChamberGeometry(depth = depth, seaLength = 1.5 + half, chamberLength = 0.5 + half, lipDraft = 0.25,
                               lipThickness = 2.0 * half)
    tanks = ChamberTanks(geometry, spacing)
    particles = tanks.particles
    solver = WcsphSolver(waterScheme(tanks.length, tanks.wallTop, depth, spacing), boundary = tanks.boundary)
    solver.initialize(particles)
    pressure = 0.2 * density * gravity * depth
    start, end = tanks.chambers[0]
    solver.attachSurfacePressure(PrescribedPressure(
        lambda x, t: np.where((x >= start) & (x < end), pressure * rise(t / risingTime), 0.0)))
    fluid = particles.isFluid
    stretch = np.array([(start, end, 4.0 * spacing)])
    weigh = lambda: float(stretchMasses(particles.positions[fluid, 0], particles.masses[fluid], stretch)[0])
    rest, times, levels = weigh(), [], []
    for t in np.arange(0.05, endTime + 0.01, 0.05):
        solver.advance(t)
        times.append(float(t))
        levels.append((weigh() - rest) / (density * 0.5))
        if len(times) % 40 == 0:
            print(f'held: t {t:.0f} of {endTime:.0f} s, chamber {levels[-1]:+.4f} m', flush = True)
    times, levels = np.array(times), np.array(levels)
    # What leaves the chamber raises the sea, three times as long
    apart = -levels * (1.0 + 0.5 / 1.5)
    reading = float(np.mean(apart[times > risingTime + 1.0]))
    expected = pressure / (density * gravity)

    return {'case': 'held', 'pressure': pressure, 'perDepth': perDepth, 'times': times.tolist(), 'levels': levels.tolist(),
            'apart': reading, 'expected': expected, 'error': reading / expected - 1.0,
            'passes': bool(abs(reading / expected - 1.0) < 0.02)}

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'Still water and a held level under a pressure')
    parser.add_argument('case', choices = ['still', 'held'])
    chosen = parser.parse_args().case
    started = timeModule.perf_counter()
    result = still() if chosen == 'still' else held()
    result['wallTime'] = timeModule.perf_counter() - started
    writeRecord(f'checks_{chosen}', result)
    print({key: value for key, value in result.items() if not isinstance(value, list)})
