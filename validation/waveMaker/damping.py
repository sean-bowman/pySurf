# -- Item 18, check 7: the damping zone at the far end of a tank -- #

'''

A piston making regular waves into a flat 2D tank that ends in a damping zone (`waveMakers.DampingZone`)
and a vertical wall. The zone should take the wave out, so nothing comes back past the gauges.

The tank: depth d = 1 m, 32 particles per depth, the δ-SPH scheme on the GPU without the continuity
correction, as long runs of waves that do not break go, waves of height H = 0.05 d. From the paddle's
rest face, 12.6 d (4 pi d) of open water, then a zone 1.5 wavelengths long, the wall at its end. The
zone damps the horizontal velocity at a rate rising as the square of the distance into it, to 2.19
times the wave's angular frequency: the strength linear theory puts the least reflection at
(`waveMakers.dampingStrength`), chosen by that theory before the runs and not from them. The piston only
follows its signal.

Reading: the surface at three gauges in front of the zone, the first 3 d from the rest face, the others
L/10 and L/4 further, over the last four of 16 periods. Mansard and Funke's (1980) least squares
(`seaStates.reflectionAnalysis`) separates the wave going to the zone from the one coming back, at the
wave's frequency; the reflection is the ratio of the two.

Criterion, set before building (2026-12-01): the zone reflects under 10 percent at kd = 0.5 and 1.0.
The same tank without the zone, its wall bare, is the control.

Linear theory's prediction (`waveMakers.dampingReflection`), computed before the runs: 0.01 percent. A
reading below a few tenths of a percent is the method's own noise, the separation and the run's surface
both having some.

Recorded (2026-12-03): the zone reflects 0.18 percent at kd = 0.5 and 0.15 percent at kd = 1.0; both
pass. The wave's height along the zone follows linear theory to the wall. With the wall bare the wave
comes back at 0.95 to 0.97 of the target at kd = 0.5 and 0.87 to 1.07 at kd = 1.0 before the paddle has sent
it round again; the record's `reflection` for a control is lower, because the wave going in has by then
grown with what the paddle sends back.

    python damping.py <kd> [--control] [--perDepth 32] [--periods 16]

Writes results/damping_<kd>[_control].json, and the surface over the tank through the run to
temp/item18/ under the same name for the figures.

Sean Bowman [12/03/2026]

'''

import argparse

import numpy as np

from common import depth, perPeriod, restX, runPaddleTank, saveFields, separatedWaves, wavelengthAndPeriod, writeRecord
from pysurf.waveMakers import DampingZone, dampingReflection, dampingStrength

heightRatio, zoneWavelengths = 0.05, 1.5
openWater = 4.0 * np.pi * depth                              # [m], from the paddle's rest face to the zone
readPeriods = 4

def run(kd: float, damped: bool, perDepth: int, periods: float) -> dict:

    spacing = depth / perDepth
    wavelength, period = wavelengthAndPeriod(kd)
    start = restX + round(openWater / spacing) * spacing
    length = start + round(zoneWavelengths * wavelength / spacing) * spacing
    zone = DampingZone.forWave(start, length, period, depth)
    name = f'damping_{kd:g}' + ('' if damped else '_control')
    tank = runPaddleTank(kd, length, periods, perDepth, heightRatio, zones = (zone,) if damped else (),
                         label = f'kd {kd:g} {"damped" if damped else "control"}', continuityCorrection = False)
    gauges = restX + np.array([3.0 * depth, 3.0 * depth + wavelength / 10.0, 3.0 * depth + wavelength / 4.0])
    count = tank['times'].size

    history = []
    for end in range(4 * perPeriod, count + 1, perPeriod // 2):
        going, back = separatedWaves(tank, gauges, slice(end - 2 * perPeriod, end))
        history.append({'time': (end - perPeriod) / perPeriod, 'going': going, 'back': back})
    going, back = separatedWaves(tank, gauges, slice(count - readPeriods * perPeriod, count))
    reflection = back / going
    zoneLengths = (length - start) / wavelength

    record = {'kd': kd, 'damped': damped, 'perDepth': perDepth, 'heightRatio': heightRatio, 'period': period,
              'wavelength': wavelength, 'openWater': start - restX, 'zoneWavelengths': zoneLengths, 'runPeriods': periods,
              'steps': tank['steps'], 'fluidParticles': tank['fluidParticles'], 'wallTime': tank['wallTime'],
              'zoneRate': zone.rate if damped else 0.0, 'zoneRateOverOmega': zone.rate * period / (2.0 * np.pi) if damped else 0.0,
              'reflection': reflection, 'goingOverTarget': going, 'backOverTarget': back, 'readPeriods': readPeriods,
              'theoryReflection': dampingReflection(zoneLengths, dampingStrength(zoneLengths)) if damped else 1.0,
              'criterion': 'reflection under 10 percent' if damped else 'none: the control',
              'passes': bool(reflection < 0.1) if damped else None, 'history': history}
    writeRecord(name, record)
    saveFields(name, tank, gauges, length, kd = kd, zoneStart = start, zoneRate = record['zoneRate'])
    verdict = '' if record['passes'] is None else (', passes' if record['passes'] else ', fails')
    print(f'{name}: reflection {100.0 * reflection:.2f} %{verdict} (going {going:.3f}, back {back:.4f} of the target; theory '
          f'{100.0 * record["theoryReflection"]:.2f} %); {tank["wallTime"]:.0f} s', flush = True)

    return record

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'A damping zone at the far end of a tank.')
    parser.add_argument('kd', type = float)
    parser.add_argument('--control', action = 'store_true', help = 'the same tank with no zone')
    parser.add_argument('--perDepth', type = int, default = 32)
    parser.add_argument('--periods', type = float, default = 16.0)
    arguments = parser.parse_args()
    run(arguments.kd, not arguments.control, arguments.perDepth, arguments.periods)
