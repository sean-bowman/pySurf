# -- Item 18c: a long-lived standing wave in the particle model -- #

'''

A low standing wave in a closed flat 2D tank one wavelength long, with no paddle: kd = 0.5, crest to
trough 0.1 d at the antinodes (the middle and both walls), 32 particles per depth, 18 periods T. It
isolates what broke up the water in check 6's tank (`absorption.py`) after about 11 T, where a wave
sent back by the far wall stood for a long time.

Reference: linear theory. The wave keeps its height and its period 2 pi / sqrt(g k tanh kd), and the
scheme's viscosity lowers the height. At this height the period is 0.13 percent shorter than linear
theory's, by Tadjbakhsh and Keller's (1960) third-order standing wave (`finiteHeightPeriod`). Their
formula is written from memory, the paper not having been read; it gives the deep-water limit, a
frequency lower by (ka)^2 / 8, and changes sign at kd = 1.06, the frequency rising with height in
shallower water as their abstract says.

Forms, each changing one part of the δ-SPH scheme of the breaking runs:

    base            the scheme: continuity correction, limited viscosity at alpha 0.01, no shifting
    noCorrection    without the continuity equation's kernel gradient correction
    noLimiter       without the viscosity limiter
    shifting        with particle shifting (the reference speed's size)

Readings, with no criterion: the roughness of the water column's mass within d of the antinode
against its own average over nine spacings, over d, whose growth past 0.004 is taken as the break-up;
the height at the antinode over the first; and the period.

Recorded (2026-12-03): the scheme breaks up at 9.7 T, at 10.6 T without the limiter and 7.9 T with
shifting; without the continuity correction it does not break up in 18 T. The break-up is an overturning
of the whole depth about the antinode. How the correction brings it on is not known: in the upper third
of the water the packing falls below the density the particles carry, and the top rows draw together
into a line, with the correction (1.3 percent by 10 T) and without it (1.1 percent) alike.

    python standingWave.py <form> [--perDepth 32] [--periods 18]
    python standingWave.py <form> --reread

Writes results/standingWave_<form>.json and, for the figures, the run to temp/item18/standingWave_<form>.npz;
`--reread` writes the record from a saved run.

Sean Bowman [12/03/2026]

'''

import argparse
import json
import math
import sys
import time as timeModule
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
repoRoot = here.parents[1]
sys.path.insert(0, str(repoRoot / 'src'))
sys.path.insert(0, str(here))

from absorption import columnWeights, resultsDir  # noqa: E402
from pysurf import constants  # noqa: E402
from pysurf.bathymetry import Bathymetry  # noqa: E402
from pysurf.sphBoundaries import BedBoundary  # noqa: E402
from pysurf.sphParticles import ParticleSystem, latticePoints  # noqa: E402
from pysurf.sphSolver import SimulationConfig, WcsphSolver  # noqa: E402

depth, kd, heightRatio = 1.0, 0.5, 0.1
perPeriod, breakUpRoughness = 20, 0.004
forms = {'base': {}, 'noCorrection': {'continuityCorrection': False}, 'noLimiter': {'viscosityLimiter': False},
         'shifting': {'particleShifting': True}}
fieldsDir = repoRoot / 'temp' / 'item18'

def finiteHeightPeriod(kd: float, steepness: float) -> float:

    '''A standing wave's period over linear theory's, to second order in its steepness ka (Tadjbakhsh and Keller 1960).'''

    frequency = math.sqrt(math.tanh(kd))
    correction = (9.0 * frequency**-7 - 12.0 * frequency**-3 - 3.0 * frequency - 2.0 * frequency**5) / 32.0

    return 1.0 / (1.0 + 0.5 * steepness**2 * correction / frequency)

def run(form: str, perDepth: int, periods: float) -> None:

    spacing = depth / perDepth
    length = round(2.0 * math.pi / kd / spacing) * spacing
    k = 2.0 * math.pi / length
    omega = math.sqrt(constants.gravity * k * math.tanh(k * depth))
    period, amplitude = 2.0 * math.pi / omega, 0.5 * heightRatio * depth
    layers = 6
    bed = Bathymetry([0.0, length], [0.0, 0.0], stillWaterLevel = depth)
    boundary = BedBoundary(bed, spacing, nLayers = layers, wallTop = 2.0 * depth, endWallTop = 2.0 * depth)
    fluid = latticePoints([0.0, 0.0], [length, depth], spacing)
    # A flat surface moving at t = 0: eta = A sin(omega t) cos(k x)
    velocity = amplitude * omega / math.sinh(k * depth) * np.column_stack([
        -np.cosh(k * fluid[:, 1]) * np.sin(k * fluid[:, 0]), np.sinh(k * fluid[:, 1]) * np.cos(k * fluid[:, 0])])
    particles = ParticleSystem.assemble(fluid, boundary.positions(), spacing, constants.freshwaterDensity, velocity)
    margin = (layers + 1.0) * spacing
    options = {'continuityCorrection': True, 'viscosityLimiter': True, 'particleShifting': False, **forms[form]}
    config = SimulationConfig(domainMin = np.array([-margin, -margin]), domainMax = np.array([length + margin, 2.0 * depth]),
                              particleSpacing = spacing, smoothingLengthRatio = 3.0,
                              referenceDensity = constants.freshwaterDensity, gravity = np.array([0.0, -constants.gravity]),
                              maxTimeStep = 1.0, speedOfSound = 10.0 * math.sqrt(constants.gravity * depth),
                              alphaViscosity = 0.01, backend = 'gpu', initialSurface = lambda x: depth + 0.0 * x,
                              kernelType = 'wendlandC2', densityFilterInterval = 0, densityDiffusion = 'hydrostatic',
                              xsphEpsilon = 0.0, wallPressure = 'extrapolated', densityFloor = 0.9, **options)
    solver = WcsphSolver(config, boundary = boundary)
    solver.initialize(particles)
    mask = particles.isFluid
    nodes = np.arange(round(length / spacing) + 1) * spacing
    full = float(np.median(columnWeights(particles.positions[mask, 0], particles.masses[mask], nodes, spacing)))
    times, surfaces, frames, frameTimes = [], [], [], []
    started = timeModule.perf_counter()
    for index in range(int(periods * perPeriod) + 1):
        solver.advance(index * period / perPeriod)
        times.append(solver.time / period)
        surfaces.append(columnWeights(particles.positions[mask, 0], particles.masses[mask], nodes, spacing) / full - 1.0)
        if index % (perPeriod // 2) == 0:
            frames.append(np.column_stack([particles.positions[mask], particles.velocities[mask], particles.densities[mask]]).astype(np.float32))
            frameTimes.append(solver.time / period)
    fieldsDir.mkdir(parents = True, exist_ok = True)
    np.savez_compressed(fieldsDir / f'standingWave_{form}.npz', times = np.array(times), nodes = nodes,
                        surfaces = np.array(surfaces, dtype = np.float32), frames = np.array(frames),
                        frameTimes = np.array(frameTimes), length = length, A = amplitude, period = period, spacing = spacing)
    print(f'{form}: {timeModule.perf_counter() - started:.0f} s', flush = True)

def summarize(form: str) -> dict:

    '''The readings of a saved run, written to results/standingWave_<form>.json.'''

    data = np.load(fieldsDir / f'standingWave_{form}.npz')
    times, nodes, surfaces = data['times'], data['nodes'], data['surfaces'].astype(float)
    length, amplitude = float(data['length']), float(data['A'])
    middle = int(np.argmin(np.abs(nodes - 0.5 * length)))
    near = np.abs(nodes - 0.5 * length) < depth
    smooth = np.apply_along_axis(lambda row: np.convolve(row, np.ones(9) / 9.0, 'same'), 1, surfaces)
    roughness = np.sqrt(np.mean((surfaces - smooth)[:, near]**2, axis = 1))
    broken = np.flatnonzero(roughness > breakUpRoughness)
    # Height and phase at the antinode, the mean over nine spacings, by a fit over each two periods
    eta = smooth[:, middle]
    windows = []
    for start in np.arange(0.0, times[-1] - 1.99, 1.0):
        inside = (times >= start) & (times < start + 2.0)
        basis = np.column_stack([np.sin(2.0 * math.pi * times[inside]), np.cos(2.0 * math.pi * times[inside]), np.ones(inside.sum())])
        (sine, cosine, _), *_ = np.linalg.lstsq(basis, eta[inside], rcond = None)
        windows.append({'time': float(start + 1.0), 'height': math.hypot(sine, cosine) / amplitude,
                        'phase': math.atan2(cosine, -sine)})
    clean = [w for w in windows if not broken.size or w['time'] + 1.0 < times[broken[0]]]
    # The phase's drift over the clean windows is the period's departure from linear theory's
    drift = np.polyfit([w['time'] for w in clean], np.unwrap([w['phase'] for w in clean]), 1)[0] if len(clean) > 2 else math.nan
    record = {'form': form, 'options': {key: value for key, value in forms[form].items()}, 'kd': kd, 'heightRatio': heightRatio,
              'perDepth': round(depth / float(data['spacing'])), 'periods': float(times[-1]),
              'breakUpTime': float(times[broken[0]]) if broken.size else None, 'largestRoughness': float(roughness.max()),
              'roughnessAt': {f'{t:g}': float(roughness[min(int(perPeriod * t), roughness.size - 1)]) for t in (2, 6, 10, 14, 18)},
              'heightOverFirst': [{'time': w['time'], 'height': w['height'] / windows[0]['height']} for w in windows],
              'periodOverLinear': 1.0 / (1.0 - drift / (2.0 * math.pi)) if math.isfinite(drift) else None,
              'periodOverLinearExpected': finiteHeightPeriod(kd, kd * 0.5 * heightRatio)}
    resultsDir.mkdir(parents = True, exist_ok = True)
    (resultsDir / f'standingWave_{form}.json').write_text(json.dumps(record, indent = 1), encoding = 'utf-8', newline = '\n')
    end = record['breakUpTime'] or record['periods']
    kept = [w for w in record['heightOverFirst'] if w['time'] + 1.0 <= end]
    print(f'{form}: {"breaks up at " + format(record["breakUpTime"], ".1f") + " T" if broken.size else "does not break up in " + format(times[-1], ".0f") + " T"}; '
          f'height kept {kept[-1]["height"]:.3f} at {kept[-1]["time"]:.0f} T; period over the linear one {record["periodOverLinear"]:.4f} '
          f'(expected {record["periodOverLinearExpected"]:.4f})', flush = True)

    return record

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'A long-lived standing wave in a closed tank.')
    parser.add_argument('form', choices = tuple(forms))
    parser.add_argument('--perDepth', type = int, default = 32)
    parser.add_argument('--periods', type = float, default = 18.0)
    parser.add_argument('--reread', action = 'store_true', help = 'write the record from a saved run')
    arguments = parser.parse_args()
    if not arguments.reread:
        run(arguments.form, arguments.perDepth, arguments.periods)
    summarize(arguments.form)
