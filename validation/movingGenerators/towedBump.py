# -- Item 21a: a bump towed along a flume, against Lee, Yates and Wu (1989) -- #

'''

A two-dimensional circular-arc bump towed along the bed of a shallow flume at transcritical speed
sheds solitary waves ahead of it, one after another. Lee, Yates and Wu (1989, J. Fluid Mech. 199)
towed a bump of chord 4.9 cm and height 0.65 cm along a 7.5 m flume, at depths h0 = 5.33 cm
(L / h0 = 0.92) and 4.0 cm (L / h0 = 1.23), and measured the surface at fixed gauges ahead of the
start: their figure 10, (a) at 52.5 and 68.1 h0, (b) at 49.3 and 70.0 h0.

The run: the δ-SPH scheme of the breaking runs on the GPU (`validation/waveMaker/common.waveScheme`),
water h0 = 1 m deep in a walled flume 110 h0 long; the bump (`waveMakers.arcBodyPoints`) at its own
height on the bed, its rear end 10 h0 from the wall behind it, towed (`waveMakers.TowedBody`) up to
F sqrt(g h0) over 2 sqrt(h0/g) by `TowMotion`'s smooth ramp (the experiment's carriage record is not
given). The gauge sits as the paper's do, its distance measured ahead of the bump's starting leading
edge (their X = 0 is the disturbance's initial leading edge, eq. 35; figure 10 places the gauges
"upstream of the starting position of the disturbance"). The surface at the gauge is read every
0.1 sqrt(h0/g) from the water column's mass (`common.columnWeights`) plus the bump's height under the
gauge, so a wave riding over the bump reads as a fixed gauge reads it. The first precursor
(`firstPrecursor`) is the first local maximum above half the highest surface before the bump's rear
end passes the gauge.

Reference, digitized from the 400 dpi scan of their figure 10, calibrated per panel from its axis
ticks (reading uncertainty about 0.015 h0 and 0.3 sqrt(h0/g)): the first precursor's peak at the
gauge, (a) F 0.90: 0.20 at T 68.0; F 1.01: 0.35 at 65.5; F 1.11: 0.38 at 62.7; (b) F 0.89: 0.25 at
67.5; F 1.01: 0.42 at 63.2; F 1.12: 0.53 at 60.7.

Criteria, set before the runs (2026-12-11): at 64 particles per depth the first precursor's peak
within 20 percent of the measured in each of the six transcritical cases; from 64 to 128 particles
per depth it moves by under 10 percent at F 1.01 for both depths. Readings without criteria: the
arrival times, the four subcritical cases, the bump at the effective height of 0.8 cm the paper's
models use (`--effective`), fluid inside the bump at the end.

The six transcritical cases at 64 particles per depth are judged on the records in results/.
results/firstRead holds an earlier batch whose gauge sat one chord nearer the bump's start (10 + gauge
h0 from the wall, over the arc's starting rear end) and whose column reading left out the bump: all
ten cases and the effective height at 64 particles per depth, and F 1.01 at 128. The convergence
criterion is read from that set, whose 64 and 128 runs share the gauge, as are the subcritical cases
and the effective height.

    python towedBump.py <case | transcritical | all> [--perDepth 64] [--effective]

Cases: a0.72 a0.79 a0.90 a1.01 a1.11 b0.73 b0.82 b0.89 b1.01 b1.12. Writes
results/towedBump_<case>_<perDepth>[_effective].json.

Sean Bowman [12/11/2026]

'''

import argparse
import json
import math
import sys
import time as timeModule
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / 'waveMaker'))

from common import columnWeights, depth, layers, waveScheme  # noqa: E402
from pysurf import constants  # noqa: E402
from pysurf.bathymetry import Bathymetry  # noqa: E402
from pysurf.sphBoundaries import BedBoundary  # noqa: E402
from pysurf.sphParticles import ParticleSystem, latticePoints  # noqa: E402
from pysurf.sphSolver import WcsphSolver  # noqa: E402
from pysurf.waveMakers import TowedBody, TowMotion, arcBodyPoints, arcSurface  # noqa: E402

resultsDir = here / 'results'
chordCm, heightCm, effectiveHeightCm = 4.9, 0.65, 0.8                # [cm]
flumeLength, startX, rampTime = 110.0, 10.0, 2.0                     # [h0], [h0], [sqrt(h0/g)]
readEvery = 0.1                                                      # [sqrt(h0/g)]
cases = {'a0.72': (5.33, 0.72, 52.5), 'a0.79': (5.33, 0.79, 52.5), 'a0.90': (5.33, 0.90, 68.1), 'a1.01': (5.33, 1.01, 68.1),
         'a1.11': (5.33, 1.11, 68.1), 'b0.73': (4.0, 0.73, 49.3), 'b0.82': (4.0, 0.82, 49.3), 'b0.89': (4.0, 0.89, 70.0),
         'b1.01': (4.0, 1.01, 70.0), 'b1.12': (4.0, 1.12, 70.0)}         # depth [cm], F, gauge [h0]
measured = {'a0.90': (0.20, 68.0), 'a1.01': (0.35, 65.5), 'a1.11': (0.38, 62.7), 'b0.89': (0.25, 67.5),
            'b1.01': (0.42, 63.2), 'b1.12': (0.53, 60.7)}               # first precursor: peak [h0], time [sqrt(h0/g)]
fKdV = {'a0.90': 0.20, 'a1.01': 0.33, 'a1.11': 0.21, 'b0.89': 0.32, 'b1.01': 0.49, 'b1.12': 0.61}
peakBand = 0.20
timeScale = math.sqrt(depth / constants.gravity)                     # [s]

def flumeWithBump(chord: float, height: float, spacing: float) -> tuple[BedBoundary, ParticleSystem, np.ndarray]:

    '''Still water h0 deep in a walled flume with the bump on its bed: the boundary, the particles, the bump's indices.'''

    bed = Bathymetry([0.0, flumeLength], [0.0, 0.0], stillWaterLevel = depth)
    boundary = BedBoundary(bed, spacing, nLayers = layers, wallTop = 2.0 * depth, endWallTop = 2.0 * depth)
    fluid = latticePoints([0.0, 0.0], [flumeLength, depth], spacing)
    fluid = fluid[fluid[:, 1] > arcSurface(fluid[:, 0], chord, height, startX, 0.0)]
    body = arcBodyPoints(chord, height, startX, 0.0, spacing)
    walls = boundary.positions()
    particles = ParticleSystem.assemble(fluid, np.vstack([walls, body]), spacing, constants.freshwaterDensity)

    return boundary, particles, len(fluid) + len(walls) + np.arange(len(body))

def firstPrecursor(times: np.ndarray, surface: np.ndarray, passed: float) -> dict:

    '''

    The first precursor at the gauge: the first local maximum above half the highest surface before
    the bump's rear end passes the gauge at `passed` [sqrt(h0/g)], refined by a parabola through its
    three readings. Ahead of the critical speed it is the first wave shed upstream; above it, the wave
    riding over the bump.

    '''

    window = times < passed
    if not window.any() or surface[window].max() <= 0.0:
        return {'peak': float('nan'), 'time': float('nan')}
    threshold = 0.5 * surface[window].max()
    for k in range(1, int(window.sum()) - 1):
        if surface[k] >= threshold and surface[k] >= surface[k - 1] and surface[k] > surface[k + 1]:
            low, middle, high = surface[k - 1], surface[k], surface[k + 1]
            curvature = low - 2.0 * middle + high
            offset = 0.5 * (low - high) / curvature if curvature < 0.0 else 0.0
            step = times[k + 1] - times[k]
            return {'peak': float(middle - 0.25 * (low - high) * offset), 'time': float(times[k] + offset * step)}
    return {'peak': float('nan'), 'time': float('nan')}

def run(case: str, perDepth: int, effective: bool = False) -> dict:

    '''Tow the bump for one case and read the surface at its gauge.'''

    depthCm, froude, gauge = cases[case]
    spacing = depth / perDepth
    chord, height = chordCm / depthCm, (effectiveHeightCm if effective else heightCm) / depthCm
    boundary, particles, indices = flumeWithBump(chord, height, spacing)
    solver = WcsphSolver(waveScheme(flumeLength, spacing), boundary = boundary)
    solver.initialize(particles)
    speed = froude * math.sqrt(constants.gravity * depth)
    motion = TowMotion(speed, rampTime = rampTime * timeScale)
    solver.attachBody(TowedBody(particles, indices, motion))

    # The gauge is `gauge` ahead of the bump's starting leading edge, which stands a chord ahead of startX.
    # The column over nodes around it, against the still water's, falls by the bump's height while the
    # bump passes under it, so that height is added back.
    mask = particles.isFluid
    masses = particles.masses[mask]
    gaugeX = startX + chord + gauge
    nodes = (np.round(gaugeX / spacing) + np.arange(-3, 4)) * spacing
    still = columnWeights(particles.positions[mask, 0], masses, nodes, spacing)
    endTime = gauge / froude + 0.5 * rampTime + 6.0
    count = int(round(endTime / readEvery)) + 1
    times, surface, bodyHeight = np.zeros(count), np.zeros(count), np.zeros(count)
    started = timeModule.perf_counter()
    for k in range(count):
        solver.advance(k * readEvery * timeScale)
        column = columnWeights(particles.positions[mask, 0], masses, nodes, spacing)
        times[k] = solver.time / timeScale
        bodyHeight[k] = float(arcSurface(gaugeX - float(motion.displacement(solver.time)), chord, height, startX, 0.0))
        surface[k] = float(np.interp(gaugeX, nodes, depth * (column / still - 1.0))) + bodyHeight[k]
        if k % 100 == 0:
            print(f'{case} {perDepth} ppd: T {times[k]:6.1f} of {endTime:.1f}, surface {surface[k]:+.4f} h0, '
                  f'{timeModule.perf_counter() - started:.0f} s', flush = True)

    # The bump's leading edge reaches the gauge once the tow has covered `gauge` (half the ramp lost to
    # the start); its rear end passes a chord later
    arrival = gauge / froude + 0.5 * rampTime
    passed = arrival + chord / froude
    precursor = firstPrecursor(times, surface, passed)
    shift = float(motion.displacement(solver.time))
    fluid = particles.positions[mask]
    inside = int(np.count_nonzero(fluid[:, 1] < arcSurface(fluid[:, 0] - shift, chord, height, startX, 0.0) - 0.25 * spacing))
    record = {'case': case, 'depthCm': depthCm, 'froude': froude, 'gauge': gauge, 'gaugeFrom': 'starting leading edge',
              'gaugeX': gaugeX, 'perDepth': perDepth, 'effective': effective, 'chordOverDepth': chord,
              'heightOverDepth': height, 'rampTime': rampTime, 'bumpArrival': arrival, 'bumpPassed': passed,
              'firstPrecursor': precursor, 'fluidInsideBody': inside, 'steps': solver.clock['step'],
              'fluidParticles': int(mask.sum()), 'wallTime': timeModule.perf_counter() - started,
              'times': np.round(times, 4).tolist(), 'surface': np.round(surface, 5).tolist(),
              'bodyHeight': np.round(bodyHeight, 5).tolist()}
    if case in measured:
        peak, arrivalTime = measured[case]
        error = precursor['peak'] / peak - 1.0
        record['measured'] = {'peak': peak, 'time': arrivalTime, 'fKdV': fKdV[case]}
        record['peakError'] = error
        record['timeDifference'] = precursor['time'] - arrivalTime
        record['passes'] = bool(abs(error) <= peakBand) if not effective and perDepth == 64 else None
        print(f'{case} {perDepth} ppd: first precursor {precursor["peak"]:.4f} h0 at T {precursor["time"]:.2f} against '
              f'{peak} at {arrivalTime} ({100.0 * error:+.1f} percent, band {100.0 * peakBand:.0f}); fluid inside the bump '
              f'{inside}; {record["wallTime"]:.0f} s', flush = True)
    else:
        print(f'{case} {perDepth} ppd: first upstream peak {precursor["peak"]:.4f} h0 at T {precursor["time"]:.2f}; '
              f'{record["wallTime"]:.0f} s', flush = True)
    resultsDir.mkdir(parents = True, exist_ok = True)
    name = f'towedBump_{case}_{perDepth}' + ('_effective' if effective else '')
    (resultsDir / f'{name}.json').write_text(json.dumps(record, indent = 1), encoding = 'utf-8', newline = '\n')
    return record

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'A bump towed along a flume, against Lee, Yates and Wu (1989).')
    parser.add_argument('case', help = 'a case, "transcritical" or "all"')
    parser.add_argument('--perDepth', type = int, default = 64)
    parser.add_argument('--effective', action = 'store_true', help = "the models' effective height of 0.8 cm")
    arguments = parser.parse_args()
    chosen = (list(measured) if arguments.case == 'transcritical' else list(cases) if arguments.case == 'all'
              else [arguments.case])
    for name in chosen:
        run(name, arguments.perDepth, arguments.effective)
