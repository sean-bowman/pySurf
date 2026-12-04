# -- Item 18, check 8: the second harmonic a piston leaves in a tank -- #

'''

A regular wave's own second harmonic travels with it. A purely sinusoidal piston also sheds a free second
harmonic at the same frequency, which travels at its own speed, so the two beat along the tank and the
wave's shape changes as it goes. Madsen's (1971) second-order stroke (`waveMakers.RegularPaddleMotion`)
should take the free one out.

The tank: depth d = 1 m, 32 particles per depth, the δ-SPH scheme on the GPU without the continuity
correction, as long runs of waves that do not break go. Waves at kd = 0.5, H = 0.15 d. The piston's rest
face is followed by 6.1 wavelengths L of open water, then a damping zone 1.5 L long. 18 periods T.

Reading: the surface along the tank over the last four periods, its amplitude at the wave's frequency and
at twice it, `A_1(x)` and `A_2(x)`, from 2 to 6 wavelengths from the rest face.

Criteria, set before building (2026-12-01), read as follows (2026-12-04, before the runs):

1. With Madsen's stroke, the largest less the smallest |A_2|, its magnitude averaged over half a depth,
   under 20 percent of the second harmonic of the exact steady wave of this height and period
   (`steadyWaves.steadyWave`, no mean flow along the closed tank), 0.0176 d.
2. Without it, the beat length within 10 percent of 2 pi / |k_2 - 2k| by linear dispersion, 46.0 d. `A_2`
   is fitted by two waves, B e^(i b x) + F e^(i f x), in b and f, and the beat length is 2 pi / |f - b|.

Expected, from linear dispersion and the steady wave, and not a criterion: this wave's own height
shortens its wavelength, so 2k is 1 percent lower and the beat length 42.7 d, 7 percent below the value
the criterion names.

Recorded (2026-12-04), both criteria pass:

                          second harmonic, 2 to 6 L     its variation          free wave
    Madsen's stroke       0.0181 d (exact 0.0176)       9 percent of exact     0.0002 d
    sinusoidal piston     0.0202 d                      142 percent            0.0127 d, beating every 41.8 d

The beat length is 9 percent under linear dispersion's 46.0 d, inside the bound and within 2 percent of
the 42.7 d expected from the wave's own height. The first harmonic is 0.0725 d where the exact steady
wave of this height and period has 0.0712.

    python secondHarmonic.py [--linear] [--perDepth 32] [--periods 18]

`--linear` runs the sinusoidal piston, criterion 2. Writes results/secondHarmonic_<madsen|linear>.json,
and the surface over the tank through the run to temp/item18/ under the same name for the figures.

Sean Bowman [12/04/2026]

'''

import argparse
import math

import numpy as np
from scipy.optimize import least_squares

from common import depth, perPeriod, restX, runPaddleTank, saveFields, wavelengthAndPeriod, writeRecord
from pysurf import waveTheory
from pysurf.steadyWaves import steadyWave
from pysurf.waveMakers import DampingZone, RegularPaddleMotion

kd, heightRatio = 0.5, 0.15
openWavelengths, zoneWavelengths = 6.1, 1.5
readFrom, readTo, readPeriods = 2.0, 6.0, 4                  # [wavelengths], [wavelengths], [periods]

def harmonic(run: dict, order: int) -> np.ndarray:

    '''The surface's complex amplitude at `order` times the wave's frequency, at every node over the last periods [m].'''

    count = readPeriods * perPeriod
    phase = np.exp(2j * np.pi * order * run['times'][-count:] / run['period'])

    return 2.0 * (phase @ run['surfaces'][-count:]) / count

def fitTwoWaves(x: np.ndarray, amplitude: np.ndarray, guess: tuple[float, float]) -> tuple[float, float, complex, complex, float]:

    '''

    The two travelling waves whose sum is nearest `amplitude` along x: their wavenumbers [1/m], their
    complex amplitudes [m], and what is left over the amplitude's own size. The amplitudes are linear in
    the sum, so the search is over the two wavenumbers alone.

    '''

    def waves(numbers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        basis = np.exp(1j * np.outer(x - x[0], numbers))
        coefficients, *_ = np.linalg.lstsq(basis, amplitude, rcond = None)
        return coefficients, basis @ coefficients - amplitude

    def residual(numbers: np.ndarray) -> np.ndarray:
        left = waves(numbers)[1]
        return np.concatenate([left.real, left.imag])

    found = least_squares(residual, guess, x_scale = 0.01, xtol = 1e-12, ftol = 1e-12)
    coefficients, left = waves(found.x)

    return (float(found.x[0]), float(found.x[1]), complex(coefficients[0]), complex(coefficients[1]),
            float(np.sqrt(np.mean(np.abs(left)**2)) / np.sqrt(np.mean(np.abs(amplitude)**2))))

def run(secondOrder: bool, perDepth: int, periods: float) -> dict:

    spacing = depth / perDepth
    wavelength, period = wavelengthAndPeriod(kd)
    height = heightRatio * depth
    start = restX + round(openWavelengths * wavelength / spacing) * spacing
    length = start + round(zoneWavelengths * wavelength / spacing) * spacing
    name = 'secondHarmonic_' + ('madsen' if secondOrder else 'linear')
    motion = RegularPaddleMotion(height, period, depth, rampTime = 2.0 * period, secondOrder = secondOrder)
    tank = runPaddleTank(kd, length, periods, perDepth, heightRatio, zones = (DampingZone.forWave(start, length, period, depth),),
                         label = name, motion = motion, continuityCorrection = False)

    steady = steadyWave(depth, height, period = period, current = 'stokes')
    shape = steady.surfaceElevation(np.linspace(0.0, steady.wavelength, 4096, endpoint = False))
    exact = 2.0 * np.abs(np.fft.rfft(shape)) / shape.size                   # [m], the steady wave's harmonics

    inside = (tank['nodes'] >= restX + readFrom * wavelength) & (tank['nodes'] <= restX + readTo * wavelength)
    x = tank['nodes'][inside] - restX
    first, second = harmonic(tank, 1)[inside], harmonic(tank, 2)[inside]
    window = np.ones(round(0.5 * depth / spacing)) / round(0.5 * depth / spacing)
    level = np.convolve(np.abs(second), window, 'valid')
    variation = float(level.max() - level.min())
    k2 = float(waveTheory.dispersionWavenumber(4.0 * np.pi / period, depth))
    bound, free, boundAmplitude, freeAmplitude, left = fitTwoWaves(x, second, (2.0 * steady.wavenumber, k2))
    beat = 2.0 * np.pi / abs(free - bound)
    linearBeat = 2.0 * np.pi / abs(k2 - 2.0 * kd / depth)

    record = {'secondOrder': secondOrder, 'kd': kd, 'heightRatio': heightRatio, 'perDepth': perDepth, 'period': period,
              'wavelength': wavelength, 'runPeriods': periods, 'steps': tank['steps'], 'fluidParticles': tank['fluidParticles'],
              'wallTime': tank['wallTime'], 'readPeriods': readPeriods, 'readFromWavelengths': readFrom, 'readToWavelengths': readTo,
              'firstHarmonic': float(np.mean(np.abs(first))), 'firstHarmonicExact': float(exact[1]),
              'secondHarmonic': float(np.mean(np.abs(second))), 'secondHarmonicExact': float(exact[2]),
              'secondHarmonicLargest': float(level.max()), 'secondHarmonicSmallest': float(level.min()),
              'variation': variation, 'variationOverExact': variation / float(exact[2]),
              'boundWavenumber': bound, 'freeWavenumber': free, 'twiceWaveNumberExact': 2.0 * steady.wavenumber, 'freeLinear': k2,
              'boundAmplitude': abs(boundAmplitude), 'freeAmplitude': abs(freeAmplitude), 'fitResidual': left,
              'beatLength': beat, 'beatLengthLinear': linearBeat, 'beatOverLinear': beat / linearBeat}
    if secondOrder:
        record['criterion'] = 'second harmonic varies under 20 percent of the exact bound harmonic, 2 to 6 wavelengths'
        record['passes'] = bool(variation < 0.2 * exact[2])
    else:
        record['criterion'] = 'beat length within 10 percent of 2 pi / |k2 - 2k| by linear dispersion'
        record['passes'] = bool(abs(beat / linearBeat - 1.0) <= 0.1)
    writeRecord(name, record)
    gauges = restX + np.array([4.0 * wavelength, 4.0 * wavelength, 4.0 * wavelength])
    saveFields(name, tank, gauges, length, kd = kd, zoneStart = start, height = height)
    print(f'{name}: second harmonic {record["secondHarmonic"] / depth:.4f} d (exact {exact[2] / depth:.4f}), varies {variation / depth:.4f} d '
          f'= {100.0 * variation / exact[2]:.0f} % of the exact; free {abs(freeAmplitude) / depth:.4f} d, beat {beat / depth:.1f} d '
          f'(linear {linearBeat / depth:.1f}); {"passes" if record["passes"] else "fails"}; {tank["wallTime"]:.0f} s', flush = True)

    return record

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'The second harmonic a piston leaves in a tank.')
    parser.add_argument('--linear', action = 'store_true', help = "a sinusoidal piston, without Madsen's stroke")
    parser.add_argument('--perDepth', type = int, default = 32)
    parser.add_argument('--periods', type = float, default = 18.0)
    arguments = parser.parse_args()
    run(not arguments.linear, arguments.perDepth, arguments.periods)
