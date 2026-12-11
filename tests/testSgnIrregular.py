
# -- pySurf: Irregular and Grouped Waves in the SGN Model -- #

'''

Tests of roadmap item 19's parts: Sharma and Dean's second-order coefficients against Stokes's
second-order wave and Longuet-Higgins and Stewart's set-down, the bound waves of a sea against the
coefficients, the reflection analysis on any number of gauges, the spectral source against the
regular source and against its target in the solver, and the relaxation zones.

Sean Bowman [12/05/2026]

'''

# Standard library imports
import math

# Third-party imports
import numpy as np
import pytest

# Local imports
from pysurf import constants, seaStates, waveTheory
from pysurf.bathymetry import Bathymetry
from pysurf.sgnSolver import SgnConfig, SgnSolver, SpectralSource, WaveSource, serreWavenumbers

g = constants.gravity

#----------------------------------------------------------------------#
# -- Second-Order Coefficients -- #
#----------------------------------------------------------------------#

@pytest.mark.parametrize('kd', [0.3, 0.9, 1.5, 3.0])
def testSumCoefficientIsStokesSecondOrder(kd):

    '''For one component, (1/4) a^2 K+ is Stokes's second-order amplitude, k a^2 cosh(kd) (2 + cosh 2kd) / (4 sinh^3 kd).'''

    depth = 1.0
    k = kd / depth
    frequency = math.sqrt(g * k * math.tanh(kd)) / (2.0 * math.pi)
    _, kPlus = seaStates.secondOrderCoefficients(frequency, frequency, depth)
    stokes = k * math.cosh(kd) * (2.0 + math.cosh(2.0 * kd)) / math.sinh(kd)**3

    assert float(kPlus) == pytest.approx(stokes, rel = 1e-9)

@pytest.mark.parametrize('frequency', [0.30, 0.441, 0.633])
def testDifferenceCoefficientTendsToTheNarrowBandSetDown(frequency):

    '''As the two frequencies close in, (1/2) K- tends to -g (2 cg / c - 1/2) / (g d - cg^2).'''

    depth = 0.85
    omega = 2.0 * math.pi * frequency
    k = float(waveTheory.dispersionWavenumber(omega, depth))
    c = omega / k
    cg = 0.5 * c * (1.0 + 2.0 * k * depth / math.sinh(2.0 * k * depth))
    setDown = -2.0 * g * (2.0 * cg / c - 0.5) / (g * depth - cg**2)
    kMinus, _ = seaStates.secondOrderCoefficients(frequency * 1.001, frequency * 0.999, depth)

    assert float(kMinus) == pytest.approx(setDown, rel = 1e-4)

def testCoefficientsAreSymmetric():
    first = seaStates.secondOrderCoefficients(0.42, 0.462, 0.85)
    second = seaStates.secondOrderCoefficients(0.462, 0.42, 0.85)

    assert np.allclose(first, second, rtol = 1e-12)

def testBoundWavesOfABichromaticGroup():

    '''Two components give one difference, two self-sums and one cross-sum, with the coefficients' amplitudes.'''

    sea = seaStates.bichromaticGroup((0.42, 0.462), (0.09, 0.01), 0.85)
    sea.phase = np.array([0.3, -1.1])
    bound = seaStates.boundWaves(sea, differenceBelow = 0.26)
    kMinus, kPlus = seaStates.secondOrderCoefficients(0.462, 0.42, 0.85)
    difference = bound.kind < 0

    assert np.sum(difference) == 1 and np.sum(~difference) == 3
    assert bound.frequency[difference][0] == pytest.approx(0.042)
    assert bound.amplitude[difference][0] == pytest.approx(0.5 * 0.09 * 0.01 * kMinus)
    # The difference's phase: the higher component's less the lower's
    assert bound.phase[difference][0] == pytest.approx(-1.1 - 0.3)
    cross = (bound.kind > 0) & (bound.parents[:, 0] != bound.parents[:, 1])
    assert bound.amplitude[cross][0] == pytest.approx(0.5 * 0.09 * 0.01 * kPlus)
    # The bound surface the components add up to, against the pair formula at a point
    x, t = 3.7, 12.9
    psi = sea.wavenumber * x - sea.omega * t + sea.phase
    _, selfPlus = seaStates.secondOrderCoefficients(sea.frequency, sea.frequency, 0.85)
    expected = (0.5 * 0.09 * 0.01 * (kMinus * math.cos(psi[1] - psi[0]) + kPlus * math.cos(psi[0] + psi[1]))
                + 0.25 * np.sum(sea.amplitude**2 * selfPlus * np.cos(2.0 * psi)))
    assert float(bound.surfaceElevation(x, t)) == pytest.approx(expected, rel = 1e-10)

def testBoundWavesRefuseAShortCrestedSea():
    sea = seaStates.Sea(np.array([0.4, 0.5]), np.array([0.01, 0.01]), np.zeros(2), np.array([0.0, 0.3]), 1.0)

    with pytest.raises(Exception):
        seaStates.boundWaves(sea)

#----------------------------------------------------------------------#
# -- Reflection Analysis -- #
#----------------------------------------------------------------------#

@pytest.mark.parametrize('gauges', [3, 7])
def testReflectionAnalysisRecoversAmplitudesAndPhases(gauges):

    '''An incident and a reflected wave on exact bins, read back from any number of gauges.'''

    depth, timeStep, samples = 0.85, 0.05, 4000
    frequency = 40 / (samples * timeStep)
    omega = 2.0 * math.pi * frequency
    k = float(waveTheory.dispersionWavenumber(omega, depth))
    positions = np.linspace(2.0, 3.3, gauges)
    t = np.arange(samples) * timeStep
    records = (0.03 * np.cos(k * positions[:, None] - omega * t + 0.7)
               + 0.01 * np.cos(-k * positions[:, None] - omega * t - 0.4))
    result = seaStates.reflectionAnalysis(records, positions, timeStep, depth)
    index = int(np.argmin(np.abs(result['frequency'] - frequency)))

    assert result['incident'][index] == pytest.approx(0.03, rel = 1e-9)
    assert result['reflected'][index] == pytest.approx(0.01, rel = 1e-9)
    assert result['incidentPhase'][index] == pytest.approx(0.7, abs = 1e-9)
    assert result['reflectedPhase'][index] == pytest.approx(-0.4, abs = 1e-9)

def testReflectionAnalysisTakesTheModelsDispersion():

    '''With the SGN wavenumber passed in, a wave built on it separates exactly.'''

    depth, timeStep, samples, alpha = 0.85, 0.05, 4000, 1.159
    frequency = 60 / (samples * timeStep)
    omega = 2.0 * math.pi * frequency
    k = float(serreWavenumbers(np.array([omega]), depth, alpha = alpha)[0])
    positions = np.array([1.0, 1.4, 2.1, 2.6])
    t = np.arange(samples) * timeStep
    records = 0.02 * np.cos(k * positions[:, None] - omega * t)
    result = seaStates.reflectionAnalysis(records, positions, timeStep, depth,
                                          wavenumber = lambda w: serreWavenumbers(np.array([w]), depth, alpha = alpha)[0])
    index = int(np.argmin(np.abs(result['frequency'] - frequency)))

    assert result['incident'][index] == pytest.approx(0.02, rel = 1e-9)
    assert result['reflected'][index] == pytest.approx(0.0, abs = 1e-12)

#----------------------------------------------------------------------#
# -- Spectral Source -- #
#----------------------------------------------------------------------#

def testOneComponentHasTheRegularSourcesStrength():

    '''A one-component spectral source drives the regular source's amplitude and width.'''

    depth, height, period, alpha = 1.0, 0.01, 2.5, 1.159
    regular = WaveSource(height, period, depth, 7.0, alpha = alpha)
    sea = seaStates.Sea(np.array([1.0 / period]), np.array([0.5 * height]), np.zeros(1), 0.0, depth)
    spectral = SpectralSource(sea, depth, 7.0, alpha = alpha, boundWaves = False)

    assert spectral.gamma == pytest.approx(regular.gamma, rel = 1e-12)
    assert spectral.strength[0] == pytest.approx(regular.amplitude, rel = 1e-12)

def testTheTabulatedSignalMatchesTheSum():

    '''On a frequency grid the inverse FFT table interpolates the direct sum within 1e-4 of its size.'''

    step = 1.0 / 400.0
    frequency = np.arange(120, 200) * step
    rng = np.random.default_rng(3)
    sea = seaStates.Sea(frequency, 0.002 * rng.uniform(0.5, 1.0, frequency.size), rng.uniform(0, 2 * math.pi, frequency.size),
                        0.0, 0.85)
    direct = SpectralSource(sea, 0.85, 3.0, alpha = 1.159, differenceBelow = 0.26, sumBelow = 1.2)
    table = SpectralSource(sea, 0.85, 3.0, alpha = 1.159, differenceBelow = 0.26, sumBelow = 1.2, frequencyStep = step,
                           sampleRate = 256.0)
    times = np.linspace(0.0, 400.0, 997)
    exact = np.array([direct.signal(time) for time in times])
    tabulated = np.array([table.signal(time) for time in times])

    assert direct.boundCount > 0
    assert np.max(np.abs(tabulated - exact)) < 1e-4 * np.max(np.abs(exact))

def flatChannel(depth: float, wavelength: float, alpha: float, relax: bool = False) -> tuple[Bathymetry, SgnConfig]:
    channel = Bathymetry([0.0, 7.0 * wavelength], [0.0, 0.0], stillWaterLevel = depth)
    omega = float(waveTheory.serreAngularFrequency(2.0 * math.pi / wavelength, depth, alpha = alpha))
    if relax:
        config = SgnConfig(cellSize = wavelength / 80, dispersionAlpha = alpha, relaxLeft = 1.5 * wavelength,
                           relaxRight = 1.5 * wavelength)
    else:
        config = SgnConfig(cellSize = wavelength / 80, dispersionAlpha = alpha, spongeLeft = 1.5 * wavelength,
                           spongeRight = 1.5 * wavelength, spongeRate = 4.0 * omega)
    return channel, config

@pytest.mark.parametrize('kd', [0.5, 1.5])
def testTheSourceMatchesItsTargetAtTheReferencePoint(kd):

    '''A small wave of one component reaches the reference point at the target's amplitude and phase.'''

    depth, alpha = 1.0, 1.159
    wavelength = 2.0 * math.pi * depth / kd
    omega = float(waveTheory.serreAngularFrequency(kd / depth, depth, alpha = alpha))
    period = 2.0 * math.pi / omega
    channel, config = flatChannel(depth, wavelength, alpha)
    referenceX, phase = 3.6 * wavelength, 0.9
    sea = seaStates.Sea(np.array([1.0 / period]), np.array([0.005]), np.array([phase]), 0.0, depth)
    source = SpectralSource(sea, depth, 2.0 * wavelength, referenceX = referenceX, alpha = alpha, rampTime = 3.0 * period,
                            boundWaves = False)
    solver = SgnSolver(channel, config, source = source)
    gauge = int(np.argmin(np.abs(solver.x - referenceX)))
    settle = 3.0 * period + 3.0 * wavelength / float(waveTheory.linearGroupSpeed(period, depth))
    times, levels = [], []
    while solver.time < settle + 4.0 * period:
        solver.step(period / 200.0)
        if solver.time > settle:
            times.append(solver.time)
            levels.append(solver.surface[gauge] - depth)
    times, levels = np.array(times), np.array(levels)
    # The target at the gauge's own x: a cos(k_A x_r + e + k_M (x_g - x_r) - omega t)
    kAiry = float(sea.wavenumber[0])
    kModel = float(serreWavenumbers(np.array([omega]), depth, alpha = alpha)[0])
    argument = kAiry * referenceX + phase + kModel * (solver.x[gauge] - referenceX) - omega * times
    basis = np.column_stack([np.cos(argument), np.sin(argument)])
    (inPhase, quadrature), *_ = np.linalg.lstsq(basis, levels, rcond = None)

    assert math.hypot(inPhase, quadrature) == pytest.approx(0.005, rel = 0.015)
    assert abs(math.degrees(math.atan2(quadrature, inPhase))) < 3.0

def testTheRelaxationZoneReflectsLittle():

    '''A regular wave from the source into a far relaxation zone: the envelope ahead of it stays within 1 percent of uniform.'''

    depth, alpha, kd = 1.0, 1.159, 1.0
    wavelength = 2.0 * math.pi * depth / kd
    omega = float(waveTheory.serreAngularFrequency(kd / depth, depth, alpha = alpha))
    period = 2.0 * math.pi / omega
    channel, config = flatChannel(depth, wavelength, alpha, relax = True)
    solver = SgnSolver(channel, config, source = WaveSource(0.01, period, depth, 2.0 * wavelength, alpha = alpha))
    gauges = (solver.x > 2.5 * wavelength) & (solver.x < 4.5 * wavelength)
    settle = 3.0 * period + 5.0 * wavelength / float(waveTheory.linearGroupSpeed(period, depth))
    high, low = np.full(np.sum(gauges), -np.inf), np.full(np.sum(gauges), np.inf)
    while solver.time < settle + 4.0 * period:
        solver.step()
        if solver.time > settle:
            elevation = solver.surface[gauges] - depth
            high, low = np.maximum(high, elevation), np.minimum(low, elevation)
    envelope = high - low

    assert (envelope.max() - envelope.min()) / (envelope.max() + envelope.min()) < 0.01
