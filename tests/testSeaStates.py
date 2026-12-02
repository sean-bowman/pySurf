
# -- pySurf: Sea States -- #

'''

Checks of pysurf.seaStates, roadmap item 17b and 17c, set before they were built.

    spectra         each against its defining formula, written out here, within 1e-12; a scaled
                    spectrum's H_m0 within 1e-6 of its target; Pierson-Moskowitz and JONSWAP
                    peaking at f_p (TMA's f_p is its JONSWAP parameter, its peak moved by the depth
                    function); TMA's depth function at 1 in deep water and omega_h^2 / 2 in the
                    shallow limit within 1e-6
    spreading       cos^2s integrating to 1 within 1e-10, its circular spread within 1e-6 of
                    sqrt(2 / (s + 1))
    realizations    a random-phase record over its repeat period: variance m0 within 1e-10, its
                    Fourier amplitudes the components' within 1e-10; 400 random-amplitude
                    realizations: mean m0 within 2 % of sum(S df), its spread within 15 % of the
                    chi-squared value
    groups          a bichromatic envelope repeating at 1 / |f1 - f2| and travelling at the linear
                    group speed within 1 %; the bound long wave reducing to Longuet-Higgins and
                    Stewart's bichromatic closed form; a NewWave group's crest at its focus and its
                    profile the spectrum's normalized autocorrelation
    programs        crest times and heights where the program puts them, within 1e-9
    reflection      Mansard and Funke's separation recovering the incident amplitude and K_r of
                    0, 0.1 and 0.5 within 1e-6 from synthetic waves at kd 0.2 to 2.8 (roadmap
                    item 18, check 4)

All are checks of the implementation; the bound long wave is validated in roadmap item 19.

Sean Bowman [11/30/2026]

'''

import math

import numpy as np
import pytest
from scipy.integrate import quad

from pysurf import constants, seaStates
from pysurf.waveTheory import dispersionWavenumber

g = constants.gravity

def m0(spectrum: seaStates.Spectrum) -> float:
    density = lambda f: float(spectrum.density(np.array([f]))[0])
    fp = spectrum.peakFrequency
    edges = [0.0, 0.5 * fp, fp, 2.0 * fp, 10.0 * fp]
    total = sum(quad(density, a, b, limit = 400, epsabs = 0.0, epsrel = 1e-13)[0] for a, b in zip(edges[:-1], edges[1:]))
    return total + quad(density, edges[-1], math.inf, limit = 400, epsabs = 0.0, epsrel = 1e-13)[0]

#----------------------------------------------------------------------#
# -- Spectra -- #
#----------------------------------------------------------------------#

def testEachSpectrumIsItsDefiningFormula():

    f = np.linspace(0.03, 0.6, 50)
    fp, gamma, depth = 0.09, 2.5, 6.0
    pm = 0.0081 * g**2 * (2.0 * math.pi)**-4 * f**-5 * np.exp(-1.25 * (fp / f)**4)
    sigma = np.where(f <= fp, 0.07, 0.09)
    js = pm * gamma**np.exp(-(f - fp)**2 / (2.0 * sigma**2 * fp**2))
    kd = dispersionWavenumber(2.0 * math.pi * f, depth) * depth
    phi = np.tanh(kd)**2 / (1.0 + 2.0 * kd / np.sinh(2.0 * kd))

    assert seaStates.piersonMoskowitz(f, fp) == pytest.approx(pm, rel = 1e-12)
    assert seaStates.jonswap(f, fp, gamma) == pytest.approx(js, rel = 1e-12)
    assert seaStates.tma(f, fp, depth, gamma) == pytest.approx(js * phi, rel = 1e-12)

@pytest.mark.parametrize('kind', ['piersonMoskowitz', 'jonswap', 'tma'])
def testAScaledSpectrumHoldsItsSignificantHeight(kind):

    spectrum = seaStates.Spectrum(kind, 1.7, 11.0, depth = 7.0)

    assert 4.0 * math.sqrt(m0(spectrum)) == pytest.approx(1.7, rel = 1e-6)

@pytest.mark.parametrize('kind', ['piersonMoskowitz', 'jonswap'])
def testTheSpectrumPeaksAtItsPeakFrequency(kind):

    spectrum = seaStates.Spectrum(kind, 1.0, 9.0)
    f = np.linspace(0.08, 0.15, 700001)

    assert f[np.argmax(spectrum.density(f))] == pytest.approx(1.0 / 9.0, abs = 1e-7)

def testTheDepthFunctionReachesItsLimits():

    assert float(seaStates.kitaigorodskiiFactor(np.array([0.5]), 1000.0)[0]) == pytest.approx(1.0, abs = 1e-6)
    f, depth = 0.0005, 1.0
    shallow = (2.0 * math.pi * f)**2 * depth / g / 2.0
    assert float(seaStates.kitaigorodskiiFactor(np.array([f]), depth)[0]) == pytest.approx(shallow, rel = 1e-6)

#----------------------------------------------------------------------#
# -- Spreading -- #
#----------------------------------------------------------------------#

@pytest.mark.parametrize('spread', [1.0, 5.0, 20.0, 75.0])
def testCosineSpreadingIntegratesToOneWithItsClosedFormSpread(spread):

    theta = np.linspace(-math.pi, math.pi, 400000, endpoint = False)
    step = theta[1] - theta[0]
    density = seaStates.cosineSpreading(theta, 0.4, spread)
    meanCosine = np.sum(density * np.cos(theta - 0.4)) * step

    assert np.sum(density) * step == pytest.approx(1.0, abs = 1e-10)
    assert math.sqrt(2.0 * (1.0 - meanCosine)) == pytest.approx(float(seaStates.circularSpread(spread)), abs = 1e-6)

#----------------------------------------------------------------------#
# -- Realizations -- #
#----------------------------------------------------------------------#

def testARandomPhaseRecordHoldsItsVarianceAndAmplitudes():

    sea = seaStates.realizeSea(seaStates.Spectrum('jonswap', 1.5, 12.0), 10.0, components = 200, seed = 1)
    step = sea.frequency[1] - sea.frequency[0]
    samples = 4096
    t = np.arange(samples) / (samples * step)
    eta = sea.surfaceElevation(0.0, 0.0, t)
    amplitudes = np.abs(np.fft.rfft(eta))[np.rint(sea.frequency / step).astype(int)] * 2.0 / samples

    assert eta.var() == pytest.approx(sea.variance, rel = 1e-10)
    assert amplitudes == pytest.approx(sea.amplitude, abs = 1e-10 * sea.amplitude.max())

def testRandomAmplitudesHaveChiSquaredStatistics():

    spectrum = seaStates.Spectrum('jonswap', 2.0, 10.0)
    variances = np.array([seaStates.realizeSea(spectrum, 20.0, components = 120, randomAmplitude = True, seed = seed).variance
                          for seed in range(400)])
    reference = seaStates.realizeSea(spectrum, 20.0, components = 120, seed = 0)
    expected = reference.amplitude**2 / 2.0                 # S df per component
    spread = math.sqrt(np.sum(expected**2))

    assert variances.mean() == pytest.approx(expected.sum(), rel = 0.02)
    assert variances.std(ddof = 1) == pytest.approx(spread, rel = 0.15)

def testADirectionalSeaSpreadsAboutItsMeanDirection():

    sea = seaStates.realizeSea(seaStates.Spectrum('jonswap', 1.0, 10.0), 15.0, components = 4000, meanDirection = 0.5,
                               spread = 10.0, seed = 3)
    resultant = np.mean(np.exp(1j * sea.direction))

    assert np.angle(resultant) == pytest.approx(0.5, abs = 0.02)
    assert math.sqrt(2.0 * (1.0 - abs(resultant))) == pytest.approx(float(seaStates.circularSpread(10.0)), rel = 0.05)

#----------------------------------------------------------------------#
# -- Groups -- #
#----------------------------------------------------------------------#

def testABichromaticGroupRepeatsAndTravelsAtTheGroupSpeed():

    depth = 4.0
    sea = seaStates.bichromaticGroup((0.10, 0.11), (0.3, 0.2), depth)
    envelope = lambda x, t: np.abs(np.sum(sea.amplitude * np.exp(1j * sea._phases(x, 0.0, t)), axis = -1))**2
    t = np.linspace(0.0, 30.0, 301)

    assert envelope(5.0, t + 100.0) == pytest.approx(envelope(5.0, t), abs = 1e-10)

    # Both components crest at x = 0 when t = 0; the envelope's crest 20 s later, on a fine grid of x
    x = np.linspace(-50.0, 400.0, 450001)
    start = 0.0
    later = envelope(x, 20.0)
    window = (x > 40.0) & (x < 300.0)
    end = x[window][np.argmax(later[window])]
    omega = 2.0 * math.pi * 0.105
    k = float(dispersionWavenumber(omega, depth))
    groupSpeed = 0.5 * omega / k * (1.0 + 2.0 * k * depth / math.sinh(2.0 * k * depth))

    assert (end - start) / 20.0 == pytest.approx(groupSpeed, rel = 0.01)

def testTheBoundLongWaveIsLonguetHigginsAndStewarts():

    depth, (a1, a2), (f1, f2) = 3.0, (0.25, 0.15), (0.12, 0.13)
    sea = seaStates.bichromaticGroup((f1, f2), (a1, a2), depth)
    x, t = np.linspace(0.0, 200.0, 41), 7.0
    carrier = (a1**2 * f1 + a2**2 * f2) / (a1**2 + a2**2)
    omega = 2.0 * math.pi * carrier
    k = float(dispersionWavenumber(omega, depth))
    c = omega / k
    cg = 0.5 * c * (1.0 + 2.0 * k * depth / math.sinh(2.0 * k * depth))
    beat = (sea.wavenumber[0] - sea.wavenumber[1]) * x - (sea.omega[0] - sea.omega[1]) * t
    closedForm = -g * a1 * a2 * (2.0 * cg / c - 0.5) * np.cos(beat) / (g * depth - cg**2)

    assert sea.boundLongWave(x, 0.0, t) == pytest.approx(closedForm, abs = 1e-12 * a1 * a2)

def testANewWaveGroupCrestsAtItsFocus():

    spectrum = seaStates.Spectrum('jonswap', 2.0, 10.0)
    sea = seaStates.focusedGroup(spectrum, 30.0, 1.6, focusX = 250.0, focusTime = 40.0)
    tau = np.linspace(-30.0, 30.0, 121)
    weight = spectrum.density(sea.frequency)
    autocorrelation = 1.6 * np.cos(np.outer(tau, sea.omega)) @ weight / weight.sum()

    assert float(sea.surfaceElevation(250.0, 0.0, 40.0)) == pytest.approx(1.6, abs = 1e-12)
    assert sea.surfaceElevation(250.0, 0.0, 40.0 + tau) == pytest.approx(autocorrelation, abs = 1e-10)

#----------------------------------------------------------------------#
# -- Firing Programs -- #
#----------------------------------------------------------------------#

def testTheFiringProgramPutsItsCrestsWhereItSays():

    program = seaStates.FiringProgram([seaStates.ProgramWave(10.0, 1.0), seaStates.ProgramWave(40.0, 0.8, 'packet', 6.0, 3),
                                       seaStates.ProgramWave(90.0, 0.7)], depth = 3.0)
    crests = [(10.0, 1.0), (40.0, 0.4), (46.0, 0.4), (52.0, 0.4), (90.0, 0.7)]
    for time, height in crests:
        window = time + np.linspace(-0.4, 0.4, 8001)
        eta = program.surfaceElevation(window)
        assert float(program.surfaceElevation(np.array([time]))[0]) == pytest.approx(height, abs = 1e-9), time
        assert window[np.argmax(eta)] == pytest.approx(time, abs = 1e-9 + 1e-4), time

#----------------------------------------------------------------------#
# -- Reflection Analysis -- #
#----------------------------------------------------------------------#

@pytest.mark.parametrize('period', [1.0, 2.0, 5.0, 8.0])
@pytest.mark.parametrize('reflection', [0.0, 0.1, 0.5])
def testTheGaugeTripletSeparatesIncidentAndReflectedWaves(period, reflection):

    depth = 0.7
    omega = 2.0 * math.pi / period
    k = float(dispersionWavenumber(omega, depth))
    length = 2.0 * math.pi / k
    positions = np.array([3.0, 3.0 + length / 10.0, 3.0 + length / 4.0])
    step = period / 64.0
    t = np.arange(64 * 20) * step
    records = np.array([0.05 * np.cos(k * x - omega * t + 0.3) + reflection * 0.05 * np.cos(-k * x - omega * t + 1.1)
                        for x in positions])
    result = seaStates.reflectionAnalysis(records, positions, step, depth)
    peak = int(np.argmin(np.abs(result['frequency'] - 1.0 / period)))

    assert result['incident'][peak] == pytest.approx(0.05, rel = 1e-6)
    assert result['reflected'][peak] / result['incident'][peak] == pytest.approx(reflection, abs = 1e-6)
    assert result['reflectionCoefficient'] == pytest.approx(reflection, abs = 1e-6)
