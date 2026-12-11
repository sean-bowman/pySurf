# -- Item 18, check 6: the absorbing paddle in a closed tank -- #

'''

A piston making regular waves at one end of a flat 2D tank whose far end is a vertical wall, with no
damping anywhere: every wave it sends comes back. A paddle that only follows its signal sends it out
again; an absorbing one (`waveMakers.Paddle(absorbing = True)`) should take it in, so the wave leaving
the paddle keeps the height its signal asks for.

The tank: depth d = 1 m, 32 particles per depth, the δ-SPH scheme of the breaking runs on the GPU,
waves of height H = 0.05 d. It is 8 pi d long from the paddle's rest face to the far wall, two
wavelengths at kd = 0.5 and four at kd = 1.0, so the tank resonates: a paddle that reflects whole adds
each returning wave in phase with the last. The paddle starts over two periods T and the run lasts
18 T. The reflected wave is back at the paddle, the ramp past, by 6.3 T at kd = 0.5 and 12.3 T at
kd = 1.0.

Reading: the surface at three gauges, the first 3 d from the rest face (the near field there is
under 1e-3 of the paddle's motion), the others L/10 and L/4 further, from the mass of the water column
over each (a cubic B-spline window four spacings wide, against the still water's), 40 times a period.
Mansard and Funke's (1980) least squares (`seaStates.reflectionAnalysis`) separates the wave leaving
the paddle from the one arriving, over the last four periods.

Criterion, set before building (2026-12-01): the amplitude leaving the paddle at the wave's frequency
within 10 percent of the target H / 2 at kd = 0.5. At kd = 1.0 it is reported as read. The same run
with a paddle that only follows its signal is the control.

Linear theory's prediction (`waveMakers.absorptionReflection`, with the surface read four spacings in
front of the face), computed before the runs: the paddle sends back 3.9 percent of the arriving wave at
kd = 0.5 and 10.2 percent at kd = 1.0.

Recorded (2026-12-03), the wave leaving the paddle over its target, the last four periods:

    kd      theory   absorbing   control   absorbing without the continuity correction
    0.5     0.983    0.916       4.075     0.978
    1.0     0.953    0.931       2.038     0.954

The check passes. The theory is the steady wave in this tank, 1 / (1 - K exp(-2ikL)), K the complex
share the paddle sends back. At kd = 0.5 the run with the scheme's continuity correction reads 0.981
from 7 to 10 T; from 11 T the standing wave breaks up over the whole depth (`standingWave.py`) and the
paddle follows the disturbed surface, up to 0.14 d from rest. The runs without the correction are
readings added after that, and stay clean to the end.

The return time (`Paddle(returnTime = tau)`), runs without the continuity correction. Criteria, set
before the runs (2026-12-11): at tau = 10 T, the leaving wave within 1 point of the run without a
return, which theory moves by under 0.1 point; at tau = T/4, within 2 points of the theory with the
return (`absorptionReflection(..., returnTime)`), where the runs without a return sit within 0.5
point of theirs. Recorded (2026-12-11), the leaving wave over its target and the face's mean place
over the last four periods:

    kd     tau      theory   leaving   change    verdict      mean face
    0.5    none     0.983    0.978                            -0.0111 d
    0.5    10 T     0.984    0.985     +0.7 pt   pass         -0.0095 d
    0.5    T/4      1.043    1.062     +1.9 pt   pass         -0.0016 d
    1.0    none     0.953    0.954                            -0.0137 d
    1.0    10 T     0.953    0.957     +0.3 pt   pass         -0.0106 d
    1.0    T/4      1.022    1.144     +12.2 pt  fails        -0.0010 d

A return of ten periods leaves the absorption as it was. A return of a quarter period, which tests
the theory rather than a setting anyone would use, sends back 19 and 36 percent of the arriving wave
by theory, and at kd = 1.0 the tank reads 12 points above it: the resonant tank's steady wave
1 / |1 - K exp(-2ikL)| turns sharply with K's phase when |K| is large, so a small error in that
phase, or in the model's wavelength, moves the reading far (the likely cause; the records hold
magnitudes only, so it is not isolated). Over 18 periods the free paddle drifts 0.011 and 0.014 d
back from rest at kd = 0.5 and 1.0; ten periods of return hold it to 0.010 and 0.011 d, still
settling, and a quarter period to 0.002 and 0.001 d.

    python absorption.py <kd> [--control] [--noContinuityCorrection] [--perDepth 32] [--periods 18]
                              [--returnPeriods tau/T]

Writes results/absorption_<kd>[_control][_noCorrection][_return<tau/T>].json, and the surface over the tank through
the run to temp/item18/ under the same name for the figures. `--noContinuityCorrection` runs without
the continuity equation's kernel gradient correction: a reading, not the check.

Sean Bowman [12/03/2026]

'''

import argparse
import math

import numpy as np

from common import (depth, perPeriod, restX, runPaddleTank, saveFields, separatedWaves, wavelengthAndPeriod, writeRecord)
from pysurf import constants
from pysurf.waveMakers import absorptionReflection

heightRatio = 0.05
readPeriods = 4

def run(kd: float, absorbing: bool, perDepth: int, periods: float, correction: bool = True,
        returnPeriods: float | None = None) -> dict:

    spacing = depth / perDepth
    length = restX + round(8.0 * math.pi * depth / spacing) * spacing
    name = (f'absorption_{kd:g}' + ('' if absorbing else '_control') + ('' if correction else '_noCorrection')
            + ('' if returnPeriods is None else f'_return{returnPeriods:g}'))
    period = wavelengthAndPeriod(kd)[1]
    returnTime = None if returnPeriods is None else returnPeriods * period
    tank = runPaddleTank(kd, length, periods, perDepth, heightRatio, absorbing,
                         label = f'kd {kd:g} {"absorbing" if absorbing else "control"}', continuityCorrection = correction,
                         returnTime = returnTime)
    wavelength, period = tank['wavelength'], tank['period']
    gauges = restX + np.array([3.0 * depth, 3.0 * depth + wavelength / 10.0, 3.0 * depth + wavelength / 4.0])
    count = tank['times'].size

    history = []
    for end in range(4 * perPeriod, count + 1, perPeriod // 2):
        sent, arriving = separatedWaves(tank, gauges, slice(end - 2 * perPeriod, end))
        history.append({'time': (end - perPeriod) / perPeriod, 'leaving': sent, 'arriving': arriving})
    sent, arriving = separatedWaves(tank, gauges, slice(count - readPeriods * perPeriod, count))
    faces = tank['faces']
    timeScale = math.sqrt(depth / constants.gravity)
    share = complex(absorptionReflection(kd, 'piston', tank['paddle'].gaugeDistance / depth,
                                         None if returnTime is None else returnTime / timeScale, phase = True))
    predicted = abs(share)
    # The steady wave in the resonant tank, 1 / (1 - K exp(-2ikL)), L from the rest face to the far wall
    leavingTheory = 1.0 / abs(1.0 - share * np.exp(-2j * kd * (length - restX) / depth))
    checked = kd == 0.5 and absorbing and correction and returnPeriods is None

    record = {'kd': kd, 'absorbing': absorbing, 'perDepth': perDepth, 'heightRatio': heightRatio, 'period': period,
              'wavelength': wavelength, 'tankLength': length - restX, 'runPeriods': periods, 'steps': tank['steps'],
              'fluidParticles': tank['fluidParticles'], 'wallTime': tank['wallTime'],
              'leavingOverTarget': sent, 'arrivingOverTarget': arriving, 'readPeriods': readPeriods,
              'continuityCorrection': correction, 'returnPeriods': returnPeriods,
              'theoryLeaving': leavingTheory if absorbing else None,
              'criterion': 'leaving within 10 percent of the target at kd 0.5, absorbing' if checked else 'none: a reading',
              'passes': bool(abs(sent - 1.0) <= 0.1) if checked else None,
              'theoryReflection': predicted if absorbing else 1.0,
              'faceRange': [float(faces[:, 0].min()), float(faces[:, 0].max())],
              'signalRange': [float(faces[:, 1].min()), float(faces[:, 1].max())],
              'meanFaceLastPeriods': float(faces[-readPeriods * perPeriod:, 0].mean()), 'history': history}
    writeRecord(name, record)
    saveFields(name, tank, gauges, length, kd = kd, absorbing = absorbing)
    verdict = '' if record['passes'] is None else (', passes' if record['passes'] else ', fails')
    print(f'{name}: leaving {sent:.3f}, arriving {arriving:.3f} of the target amplitude over the last {readPeriods} periods'
          f'{verdict}; face from {faces[:, 0].min() / depth:+.3f} to {faces[:, 0].max() / depth:+.3f} d; {tank["wallTime"]:.0f} s',
          flush = True)

    return record

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'The absorbing paddle in a closed tank.')
    parser.add_argument('kd', type = float)
    parser.add_argument('--control', action = 'store_true', help = 'a paddle that only follows its signal')
    parser.add_argument('--noContinuityCorrection', action = 'store_true',
                        help = "run without the continuity equation's kernel gradient correction")
    parser.add_argument('--perDepth', type = int, default = 32)
    parser.add_argument('--periods', type = float, default = 18.0)
    parser.add_argument('--returnPeriods', type = float, default = None,
                        help = "the absorbing paddle's return time, in wave periods")
    arguments = parser.parse_args()
    run(arguments.kd, not arguments.control, arguments.perDepth, arguments.periods,
        not arguments.noContinuityCorrection, arguments.returnPeriods)
