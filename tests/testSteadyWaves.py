
# -- pySurf: Steady Periodic Waves -- #

'''

Checks of pysurf.steadyWaves, roadmap item 17a, set before the solver was built, with the two
revisions the roadmap records.

    linear limit    c_E^2 against (g/k) tanh(kd) within 1e-8 at kH/2 = 1e-6 and kd = infinity, 1,
                    0.2; at kd = 0.2 the departure grows as (kH/2)^2, the second-order correction
                    (set at 1e-5, moved to 1e-6 after the prototype read 7.1e-8 there, quadratic)
    bed             the Cauchy integral's velocity at the bed: its mean zero within 1e-10 c_E, and
                    the mean of (u - c_E)^2 equal to the Bernoulli constant within 1e-10
    group celerity  F / (K + V) against the linear group speed as the height falls, the gap
                    quadratic in the steepness; deep water against kd = 14
    surface         the mean level at zero, the crest at x = 0, a given period met
    solitary limit  (slow) the steep cnoidal wave L/d = 71, H/d = 0.802 against Clamond and
                    Dutykh's H/d_inf = 0.8236847804878956 within 1e-6; the cnoidal wave L/d = 71,
                    H/d = 0.6 read as a solitary wave, its Froude number against pySurf's exact
                    solitary wave within 1e-6 (moved from 0.802, which lies above the solitary
                    solver's 0.79, before running)
    Bernoulli peak  (slow) the steepness of B's first maximum against Maklakov's (Clamond and
                    Dutykh 2018, table 3) within 1e-4 at kd = infinity and 1; all five depths are in
                    validation/steadyWaves/results/bernoulliMaximum.json

Sean Bowman [11/30/2026]

'''

import math
import sys
from pathlib import Path

import numpy as np
import pytest

from pysurf import constants, waveTheory
from pysurf.errors import InvalidInputError
from pysurf.steadyWaves import highestComputableSteepness, solveConformal, steadyWave

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'validation' / 'steadyWaves'))

from bernoulliMaximum import bernoulliPeak

g = constants.gravity

@pytest.mark.parametrize('kd', [math.inf, 1.0, 0.2])
def testTheLinearLimitIsLinearDispersion(kd):

    solution = solveConformal(kd, 1e-6, modes = 64)
    linear = math.tanh(solution.k * solution.d) / solution.k if math.isfinite(solution.d) else 1.0

    assert solution.celerityEulerian**2 / linear - 1.0 == pytest.approx(0.0, abs = 1e-8)

def testTheShallowDepartureFromLinearIsSecondOrder():

    linear = math.tanh(0.2) / 0.2
    departure = [solveConformal(0.2, steepness, modes = 64).celerityEulerian**2 / linear - 1.0 for steepness in (1e-4, 1e-5)]

    assert departure[0] / departure[1] == pytest.approx(100.0, rel = 1e-3)

@pytest.mark.parametrize('depth, height', [(1.0, 0.25), (1.0, 0.05), (math.inf, 0.4)])
def testTheBedReadsTheBernoulliConstantAndNoMeanFlow(depth, height):

    wave = steadyWave(depth, height, wavelength = 2.0 * math.pi, modes = 1024)
    x = np.linspace(-math.pi, math.pi, 512, endpoint = False)
    # In deep water the 'bed' is taken five wavelengths down, where the wave's motion has died away
    bed = -depth if math.isfinite(depth) else -10.0 * math.pi
    u, _ = wave.velocity(x, np.full_like(x, bed))

    assert np.mean(u) == pytest.approx(0.0, abs = 1e-10 * wave.celerityEulerian)
    assert np.mean((u - wave.celerityEulerian)**2) == pytest.approx(wave.bernoulli, rel = 1e-10)

@pytest.mark.parametrize('depth', [1.0, math.inf])
def testTheGroupCelerityTendsToTheLinearOne(depth):

    period = 2.0 * math.pi / math.sqrt(g * math.tanh(min(depth, 1e3)))
    linear = float(waveTheory.linearGroupSpeed(period, min(depth, 1e3)))
    gaps = [steadyWave(depth, height, wavelength = 2.0 * math.pi, modes = 64).integralQuantities()['groupCelerity'] / linear - 1.0
            for height in (2e-3, 4e-3)]

    assert abs(gaps[0]) < 1e-5
    assert gaps[1] / gaps[0] == pytest.approx(4.0, rel = 0.02)

def testDeepWaterIsTheLimitOfFiniteDepth():

    deep = steadyWave(math.inf, 0.4, wavelength = 2.0 * math.pi, modes = 512)
    finite = steadyWave(14.0, 0.4, wavelength = 2.0 * math.pi, modes = 512)
    for key, value in deep.integralQuantities().items():
        if value is not None:
            assert value == pytest.approx(finite.integralQuantities()[key], rel = 1e-7, abs = 1e-12), key
    assert deep.celerityEulerian == pytest.approx(finite.celerityEulerian, rel = 1e-12)

def testTheSurfaceSitsOnItsMeanLevelWithTheCrestAtTheOrigin():

    wave = steadyWave(2.0, 0.6, wavelength = 12.0, modes = 1024)
    x = np.linspace(-6.0, 6.0, 1024, endpoint = False)
    eta = wave.surfaceElevation(x)

    assert np.mean(eta) == pytest.approx(0.0, abs = 1e-12)
    assert wave.surfaceElevation(0.0) == pytest.approx(wave.crest, abs = 1e-12)
    assert eta.max() == pytest.approx(wave.crest, abs = 1e-12)
    assert wave.crest - wave.trough == pytest.approx(0.6, abs = 1e-12)
    # A wave travelling toward +x stands where it was a period later
    assert wave.surfaceElevation(x, t = wave.period) == pytest.approx(eta, abs = 1e-10)

@pytest.mark.parametrize('current', ['eulerian', 'stokes'])
def testAGivenPeriodIsMet(current):

    wave = steadyWave(3.0, 1.5, period = 10.0, current = current, modes = 1024)

    assert wave.period == pytest.approx(10.0, rel = 1e-10)

def testAWaveBeyondTheHighestComputableIsRefused():

    with pytest.raises(InvalidInputError):
        solveConformal(1.0, 0.32)
    assert highestComputableSteepness(math.inf) == pytest.approx(0.44)
    assert highestComputableSteepness(1.0) == pytest.approx(0.3146)

#----------------------------------------------------------------------#
# -- Slow: the solitary limit and Maklakov's Bernoulli peaks -- #
#----------------------------------------------------------------------#

@pytest.mark.slow
def testTheSteepCnoidalWaveIsTheirSolitaryWave():

    '''Clamond and Dutykh (2018), section 6.5: L/d = 71, H/d = 0.802 read on its trough depth.'''

    kd = 2.0 * math.pi / 71.0
    modes = 2**14
    solution = solveConformal(kd, 0.5 * kd * 0.802, modes = modes)
    troughDepth = 1.0 + solution.upsilon[modes] + solution.delta

    assert 0.802 / troughDepth == pytest.approx(0.8236847804878956, abs = 1e-6)

@pytest.mark.slow
def testALongCnoidalWaveMovesAsTheExactSolitaryWave():

    kd = 2.0 * math.pi / 71.0
    modes = 2**13
    solution = solveConformal(kd, 0.5 * kd * 0.6, modes = modes)
    troughDepth = 1.0 + solution.upsilon[modes] + solution.delta
    # The water under the trough moves at -c_E / x_alpha in the wave's frame: the solitary wave's speed over it
    slopeX = 1.0 + np.real(np.fft.ifft(solution.operatorC() * np.fft.fft(solution.upsilon - solution.upsilon.mean())))
    froude = solution.celerityEulerian / slopeX[modes] / math.sqrt(troughDepth)
    exact = waveTheory.exactSolitaryWave(0.6 / troughDepth).froudeNumber

    assert froude == pytest.approx(exact, abs = 1e-6)

@pytest.mark.slow
@pytest.mark.parametrize('kd, reference', [(math.inf, 0.435907), (1.0, 0.309415)])
def testTheBernoulliPeaksWhereMaklakovFoundIt(kd, reference):

    result = bernoulliPeak(kd, reference, 4096 if not math.isfinite(kd) else 8192)

    assert abs(result['difference']) < 1e-4, result
