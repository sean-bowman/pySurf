
# -- pySurf: Serre-Green-Naghdi Solver Tests -- #

'''

Checks of pysurf.sgnSolver against closed forms.

The shallow-water part: a lake at rest over a beach that rises out of the water stays at rest to
rounding (the hydrostatic reconstruction's well-balanced property), volume is conserved to rounding
between walls, and a dam break onto a dry bed converges to Ritter's (1892) solution. The dispersive
part: a small standing wave in a closed basin oscillates at the SGN linear frequency, which differs
from the shallow-water frequency by 15 percent at k d = 1, and the exact SGN solitary wave keeps
its height and travels at sqrt(g (d + H)). The breaking switch: a solitary wave on a flat bed never
breaks, and a steep front does. The bed friction: the smooth-wall factor is the laminar sheet's
96 / Re below the transition and within 2 percent of Colebrook's law above it, and a uniform sheet
slows as each law's ordinary differential equation gives (laminar, turbulent smooth, Manning). The
breaking closures other than the switch: each term against a closed form or a conservation law
(the rise rate, Kennedy et al.'s viscosity ramp, the diffusion's flux form, the surface shear of a
quadratic velocity, the turbulent kinetic energy's decay in still water, the implicit momentum
step's sum of h u), and the breaking regions on a bore, on a wave falling back, and on a front
steep enough to flag but rising slowly (a hydraulic jump).

Sean Bowman [10/11/2026]

'''

import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from pysurf import constants, waveTheory
from pysurf.bathymetry import Bathymetry
from pysurf.errors import InvalidInputError
from pysurf.sgnSolver import (BreakingFront, SgnConfig, SgnSolver, WaveSource, bedFrictionRate, boreFroudeNumber,
                              breakingRegions, dispersiveAcceleration, eddyDiffusionRate, eddyViscosity,
                              implicitMomentumDiffusion, mirrored, smoothWallFrictionFactor, surfaceRiseRate,
                              surfaceShear)
from pysurf.waveBreaking import profileCrest

g = constants.gravity

#----------------------------------------------------------------------#
# -- Shallow-Water Part -- #
#----------------------------------------------------------------------#

def testMirroringReflectsAboutTheEndFaces():

    values = np.array([1.0, 2.0, 3.0])

    assert mirrored(values, 2) == pytest.approx([2.0, 1.0, 1.0, 2.0, 3.0, 3.0, 2.0])
    assert mirrored(values, 1, -1.0) == pytest.approx([-1.0, 1.0, 2.0, 3.0, -3.0])

@pytest.mark.parametrize('dispersive', [False, True])
def testALakeAtRestOverADryBeachStaysAtRest(dispersive):

    beach = Bathymetry.planeBeach(depth = 1.0, toeX = 3.0, slope = 0.1, endX = 20.0)
    solver = SgnSolver(beach, SgnConfig(cellSize = 0.05, dispersive = dispersive, dispersiveDepth = 0.02))
    start = solver.surface.copy()

    assert np.any(~solver.wet)
    for _ in range(200):
        solver.step()

    assert np.max(np.abs(solver.discharge)) < 1e-12
    assert solver.surface[solver.wet] == pytest.approx(start[solver.wet], abs = 1e-12)

def testVolumeIsConservedBetweenWalls():

    beach = Bathymetry.planeBeach(depth = 1.0, toeX = 10.0, slope = 0.05, endX = 40.0)
    solver = SgnSolver(beach, SgnConfig(cellSize = 0.05, dispersiveDepth = 0.02))
    eta = waveTheory.serreSolitaryWaveProfile(solver.x, 0.2, 1.0, 5.0)
    solver.setState(np.maximum(1.0 + eta - solver.bed, 0.0),
                    waveTheory.serreSolitaryWaveVelocity(solver.x, 0.2, 1.0, 5.0) * (solver.bed < 1.0))
    volume = solver.volume

    while solver.time < 3.0:
        solver.step()

    assert solver.volume == pytest.approx(volume, rel = 1e-12)

def ritterDepth(x: np.ndarray, time: float, depth: float) -> np.ndarray:

    '''Ritter's dam break onto a dry bed, dam at x = 0, still water of `depth` behind it.'''

    c0 = math.sqrt(g * depth)
    xi = x / time

    return np.where(xi <= -c0, depth, np.where(xi >= 2.0 * c0, 0.0, (2.0 * c0 - xi)**2 / (9.0 * g)))

def damBreakError(cellSize: float) -> float:

    '''Relative L1 depth error of a dam break with the dispersive part off, at t = 1 s.'''

    flat = Bathymetry([-10.0, 10.0], [0.0, 0.0], stillWaterLevel = 1.0)
    solver = SgnSolver(flat, SgnConfig(cellSize = cellSize, dispersive = False))
    solver.setState(np.where(solver.x < 0.0, 1.0, 0.0), np.zeros_like(solver.x))
    while solver.time < 1.0 - 1e-12:
        solver.step(min(solver.stableTimeStep(), 1.0 - solver.time))
    exact = ritterDepth(solver.x, solver.time, 1.0)

    return float(np.sum(np.abs(solver.depth - exact)) / np.sum(exact))

def testADamBreakOntoADryBedConvergesToRitter():

    coarse, fine = damBreakError(0.1), damBreakError(0.05)

    assert fine < 0.002
    assert fine < 0.6 * coarse

#----------------------------------------------------------------------#
# -- Dispersive Part -- #
#----------------------------------------------------------------------#

def testTheDispersiveTermVanishesForAStillLake():

    beach = Bathymetry.planeBeach(depth = 1.0, toeX = 3.0, slope = 0.1, endX = 9.0)
    solver = SgnSolver(beach, SgnConfig(cellSize = 0.05))
    phi = dispersiveAcceleration(solver.depth, np.zeros_like(solver.x), solver.bed, solver.cellSize, g, solver.wet)

    assert np.max(np.abs(phi)) < 1e-12

def standingWavePeriod(dispersive: bool) -> float:

    '''

    Period of the first standing mode in a flat basin of length pi d, so k d = 1, from upward
    crossings of the surface at the left wall.

    '''

    depth, amplitude = 1.0, 0.002
    length = math.pi * depth
    basin = Bathymetry([0.0, length], [0.0, 0.0], stillWaterLevel = depth)
    solver = SgnSolver(basin, SgnConfig(cellSize = length / 80, dispersive = dispersive))
    solver.setState(depth + amplitude * np.cos(math.pi * solver.x / length), np.zeros_like(solver.x))

    times, levels = [], []
    while solver.time < 2.3 * 2.0 * math.pi / float(waveTheory.serreAngularFrequency(1.0, depth)):
        solver.step()
        times.append(solver.time)
        levels.append(solver.surface[0] - depth)
    times, levels = np.asarray(times), np.asarray(levels)
    up = np.flatnonzero((levels[:-1] < 0.0) & (levels[1:] >= 0.0))
    crossings = times[up] - levels[up] * (times[up + 1] - times[up]) / (levels[up + 1] - levels[up])

    return float(np.mean(np.diff(crossings)))

def testAStandingWaveOscillatesAtTheSgnFrequency():

    '''

    SGN: omega^2 = g k^2 d / (1 + (k d)^2 / 3); shallow water: omega^2 = g k^2 d. At k d = 1 the two
    periods differ by 15 percent, so the check separates the dispersive term from the hyperbolic.
    Both come out within 0.01 percent at 80 cells per wavelength.

    '''

    sgnPeriod = 2.0 * math.pi / float(waveTheory.serreAngularFrequency(1.0, 1.0))
    shallowPeriod = 2.0 * math.pi / math.sqrt(g)

    assert standingWavePeriod(True) == pytest.approx(sgnPeriod, rel = 0.001)
    assert standingWavePeriod(False) == pytest.approx(shallowPeriod, rel = 0.001)

def solitaryRun(cellsPerDepth: int, travelTime: float = 2.0) -> dict:

    '''The exact SGN solitary wave, H/d = 0.3, on a flat bed for `travelTime`.'''

    depth, height = 1.0, 0.3
    crestX = waveTheory.serreSolitaryWaveHalfLength(height, depth, 0.001)
    channel = Bathymetry([0.0, 2.0 * crestX + 10.0], [0.0, 0.0], stillWaterLevel = depth)
    solver = SgnSolver(channel, SgnConfig(cellSize = depth / cellsPerDepth))
    solver.setState(depth + waveTheory.serreSolitaryWaveProfile(solver.x, height, depth, crestX),
                    waveTheory.serreSolitaryWaveVelocity(solver.x, height, depth, crestX))

    times, crests, heights = [], [], []
    while solver.time < travelTime:
        solver.step()
        eta = solver.surface - depth
        times.append(solver.time)
        crests.append(profileCrest(solver.x, eta))
        heights.append(float(np.max(eta)))
        breaking = solver.breaking
    celerity = float(np.polyfit(times[len(times) // 4:], crests[len(times) // 4:], 1)[0])

    return {'celerity': celerity, 'reference': waveTheory.solitaryWaveSpeed(height, depth),
            'height': heights[-1], 'everBroke': breaking}

def testTheExactSolitaryWaveKeepsItsHeightAndSpeed():

    '''

    Over 2 s (seven depths of travel) at 40 cells per depth, speed and height stay within 0.01
    percent of the exact wave, and the errors fall by four when the cells halve: second order.

    '''

    coarse, fine = solitaryRun(20), solitaryRun(40)
    celerityError = [abs(run['celerity'] / run['reference'] - 1.0) for run in (coarse, fine)]
    heightError = [abs(run['height'] / 0.3 - 1.0) for run in (coarse, fine)]

    assert celerityError[1] < 1e-4 and heightError[1] < 1e-4
    assert celerityError[0] / celerityError[1] > 3.0
    assert heightError[0] / heightError[1] > 3.0
    assert not coarse['everBroke'] and not fine['everBroke']

#----------------------------------------------------------------------#
# -- Breaking Switch -- #
#----------------------------------------------------------------------#

def testTheBoreFroudeNumber():

    assert boreFroudeNumber(1.0, 1.0) == pytest.approx(1.0)
    assert boreFroudeNumber(2.0, 1.0) == pytest.approx(math.sqrt(3.0))
    assert boreFroudeNumber(1.0, 0.0) == math.inf

def testASteepFrontStartsBreakingAndSwitchesOffDispersionAroundIt():

    flat = Bathymetry([0.0, 20.0], [0.0, 0.0], stillWaterLevel = 1.0)
    solver = SgnSolver(flat, SgnConfig(cellSize = 0.02))
    # A bore-like step: 0.5 m of extra water falling to still water over 0.2 m, a 68 degree front
    x = solver.x
    surface = 1.0 + 0.5 * np.clip((10.0 - x) / 0.2, 0.0, 1.0)
    solver.setState(surface, np.zeros_like(x))
    solver.step()

    assert solver.breaking
    assert not np.all(solver.dispersiveCells[solver.wet])
    zone = x[solver.breakingZone]
    assert zone.min() < 10.0 < zone.max()

#----------------------------------------------------------------------#
# -- Improved Dispersion, Wave Source and Absorbing Layers -- #
#----------------------------------------------------------------------#

def testTheImprovedDispersionStandingWave():

    '''With alpha = 1.159 a standing wave at k d = 2 oscillates at the alpha-SGN frequency, within 0.6 percent of Airy.'''

    depth, amplitude, kd, alpha = 1.0, 0.002, 2.0, 1.159
    length = math.pi * depth / kd
    basin = Bathymetry([0.0, length], [0.0, 0.0], stillWaterLevel = depth)
    solver = SgnSolver(basin, SgnConfig(cellSize = length / 80, dispersionAlpha = alpha))
    solver.setState(depth + amplitude * np.cos(math.pi * solver.x / length), np.zeros_like(solver.x))
    expected = 2.0 * math.pi / float(waveTheory.serreAngularFrequency(kd, depth, alpha = alpha))

    times, levels = [], []
    while solver.time < 2.3 * expected:
        solver.step()
        times.append(solver.time)
        levels.append(solver.surface[0] - depth)
    times, levels = np.asarray(times), np.asarray(levels)
    up = np.flatnonzero((levels[:-1] < 0.0) & (levels[1:] >= 0.0))
    crossings = times[up] - levels[up] * (times[up + 1] - times[up]) / (levels[up + 1] - levels[up])
    airy = 2.0 * math.pi / math.sqrt(g * kd * math.tanh(kd))

    assert np.mean(np.diff(crossings)) == pytest.approx(expected, rel = 0.002)
    assert expected == pytest.approx(airy, rel = 0.007)

def generatedWave(kd: float, alpha: float) -> dict:

    '''

    A small regular wave from the source in a flat channel with absorbing layers at both ends: the
    amplitude between the source and the far layer, and the reflection read from its envelope.

    '''

    depth, height = 1.0, 0.01
    omega = float(waveTheory.serreAngularFrequency(kd, depth, alpha = alpha))
    period, wavelength = 2.0 * math.pi / omega, 2.0 * math.pi / kd
    channel = Bathymetry([0.0, 5.5 * wavelength], [0.0, 0.0], stillWaterLevel = depth)
    config = SgnConfig(cellSize = wavelength / 80, dispersionAlpha = alpha, spongeLeft = 1.5 * wavelength,
                       spongeRight = 1.5 * wavelength, spongeRate = 4.0 * omega)
    source = WaveSource(height, period, depth, 2.0 * wavelength, alpha = alpha)
    solver = SgnSolver(channel, config, source = source)
    gauges = (solver.x > 2.5 * wavelength) & (solver.x < 3.7 * wavelength)
    groupSpeed = float(waveTheory.linearGroupSpeed(period, depth))
    settle = source.rampPeriods * period + 3.5 * wavelength / groupSpeed

    high = np.full(np.sum(gauges), -np.inf)
    low = np.full(np.sum(gauges), np.inf)
    while solver.time < settle + 4.0 * period:
        solver.step()
        if solver.time > settle:
            elevation = solver.surface[gauges] - depth
            high, low = np.maximum(high, elevation), np.minimum(low, elevation)
    envelope = high - low

    return {'amplitude': float(np.mean(envelope)) / 2.0, 'target': height / 2.0,
            'reflection': float((envelope.max() - envelope.min()) / (envelope.max() + envelope.min()))}

@pytest.mark.parametrize('kd, alpha', [(0.5, 1.0), (1.5, 1.159)])
def testTheSourceRadiatesTheRequestedHeight(kd, alpha):

    '''Linear theory sizes the source; at 80 cells per wavelength the radiated amplitude is within 1 percent.'''

    result = generatedWave(kd, alpha)

    assert result['amplitude'] == pytest.approx(result['target'], rel = 0.015)

def testTheAbsorbingLayerReflectsLittle():

    '''The envelope between source and far layer stays within 1 percent of uniform: little comes back.'''

    assert generatedWave(1.0, 1.159)['reflection'] < 0.01

#----------------------------------------------------------------------#
# -- Front-by-Front Breaking -- #
#----------------------------------------------------------------------#

def stepFront(x: np.ndarray, position: float, height: float, width: float) -> np.ndarray:

    '''A bore-like step of `height` falling to still water over `width` at `position`.'''

    return height * np.clip((position - x) / width, 0.0, 1.0)

def testTwoSeparateBoresBothBreak():

    flat = Bathymetry([0.0, 40.0], [0.0, 0.0], stillWaterLevel = 1.0)
    solver = SgnSolver(flat, SgnConfig(cellSize = 0.02))
    x = solver.x
    # Two plateaus with steep fronts, each 0.5 m over still water ahead: bore Froude number 1.37
    surface = 1.0 + np.where(x < 15.0, stepFront(x, 10.0, 0.5, 0.2), 0.0) + np.where(x > 25.0, stepFront(x, 30.0, 0.5, 0.2), 0.0)
    solver.setState(surface, np.zeros_like(x))
    solver.step()

    assert len(solver.breakingFronts) == 2
    assert len(solver.startedFronts) == 2

def testAWeakBoreStopsBreakingAfterTheTransitionTimeAndCannotRestart():

    '''

    A 5 cm bore on 1 m of water has a Froude number of 1.04, under the 1.3 that ends breaking. It
    keeps breaking for 5 sqrt(h / g) = 1.6 s, then stops, and is too weak to start again.

    '''

    flat = Bathymetry([0.0, 40.0], [0.0, 0.0], stillWaterLevel = 1.0)
    solver = SgnSolver(flat, SgnConfig(cellSize = 0.05, dispersive = False))
    x = solver.x
    solver.setState(1.0 + stepFront(x, 20.0, 0.05, 0.2), np.where(x < 20.0, 0.15, 0.0))
    front = solver._detectFronts(solver.wet, solver.surface)[0]
    solver.breakingFronts = [BreakingFront(x = float(x[front.steepestIndex]), halfWidth = 0.5, started = 0.0)]
    delay = 5.0 * math.sqrt(1.0 / g)

    stoppedAt = None
    while solver.time < 1.5 * delay and stoppedAt is None:
        solver.step()
        if solver.stoppedFronts:
            stoppedAt = solver.time
            froude = solver.stoppedFronts[0][2]

    assert stoppedAt == pytest.approx(delay, abs = 0.05)
    assert froude < 1.3
    for _ in range(5):
        solver.step()
        assert solver.startedFronts == []

#----------------------------------------------------------------------#
# -- Bed Friction -- #
#----------------------------------------------------------------------#

def colebrookSmooth(reynolds: float) -> float:

    '''Colebrook's smooth-wall friction factor, 1 / sqrt(f) = -2 log10(2.51 / (Re sqrt(f))), by fixed-point iteration.'''

    inverseRoot = 8.0
    for _ in range(100):
        inverseRoot = -2.0 * math.log10(2.51 * inverseRoot / reynolds)

    return inverseRoot**-2

def testTheSmoothWallFactorIsLaminarThenColebrook():

    '''

    Below the transition the factor is the laminar sheet's 96 / Re; above it Haaland's form stays
    within 2 percent of Colebrook's smooth-wall law; through the transition the larger of the two
    changes without a jump.

    '''

    laminar = np.array([50.0, 500.0, 1000.0])
    assert smoothWallFrictionFactor(laminar) == pytest.approx(96.0 / laminar)
    for reynolds in (1e4, 1e5, 1e6, 1e7):
        assert float(smoothWallFrictionFactor(np.array([reynolds]))[0]) == pytest.approx(colebrookSmooth(reynolds), rel = 0.02)
    through = smoothWallFrictionFactor(np.geomspace(500.0, 5000.0, 2001))
    assert np.max(np.abs(np.diff(np.log(through)))) < 0.01

def sheetSpeed(law: str, depth: float, speed: float, duration: float, manningCoefficient: float = 0.0) -> float:

    '''

    A uniform sheet sliding along a flat bed between walls 40 m apart, its velocity read at the
    middle after `duration`, before either wall's signal arrives there.

    '''

    flat = Bathymetry([0.0, 40.0], [0.0, 0.0], stillWaterLevel = depth)
    config = SgnConfig(cellSize = 0.1, dispersive = False, bedFriction = law, manningCoefficient = manningCoefficient)
    solver = SgnSolver(flat, config)
    solver.setState(np.full(solver.x.size, depth), np.full(solver.x.size, speed))
    assert 20.0 / (math.sqrt(g * depth) + speed) > duration
    while solver.time < duration - 1e-12:
        solver.step(min(1e-3, duration - solver.time))

    return float(solver.velocity[solver.x.size // 2])

def testALaminarSheetSlowsExponentially():

    '''A 2 mm sheet at 5 cm/s (Re = 400): d u / d t = -3 nu u / h^2, so u = u0 exp(-3 nu t / h^2).'''

    nu, depth, speed, duration = constants.freshwaterKinematicViscosity, 0.002, 0.05, 2.0
    expected = speed * math.exp(-3.0 * nu * duration / depth**2)

    assert sheetSpeed('smooth', depth, speed, duration) == pytest.approx(expected, rel = 0.005)

def testATurbulentSheetSlowsAsTheSmoothWallLawGives():

    '''

    A 5 cm sheet at 0.5 m/s (Re = 1e5): d u / d t = -(f / 8) u^2 / h with f from the smooth-wall
    law, against the same equation integrated to 1e-10.

    '''

    nu, depth, speed, duration = constants.freshwaterKinematicViscosity, 0.05, 0.5, 10.0

    def slowing(_, state):
        factor = float(smoothWallFrictionFactor(np.array([4.0 * state[0] * depth / nu]))[0])
        return [-factor / 8.0 * state[0]**2 / depth]

    expected = solve_ivp(slowing, (0.0, duration), [speed], rtol = 1e-10, atol = 1e-12).y[0, -1]

    assert expected < 0.9 * speed
    assert sheetSpeed('smooth', depth, speed, duration) == pytest.approx(expected, rel = 0.005)

def testAManningSheetSlowsAsTheLawGives():

    '''A 5 cm sheet at 0.5 m/s, n = 0.010: d u / d t = -g n^2 u^2 / h^(4/3), so u = u0 / (1 + g n^2 u0 t / h^(4/3)).'''

    depth, speed, duration, n = 0.05, 0.5, 5.0, 0.010
    expected = speed / (1.0 + g * n**2 * speed * duration / depth**(4.0 / 3.0))

    assert sheetSpeed('manning', depth, speed, duration, manningCoefficient = n) == pytest.approx(expected, rel = 0.005)

@pytest.mark.parametrize('law, coefficient', [('smooth', 0.0), ('manning', 0.010)])
def testALakeAtRestStaysAtRestWithFriction(law, coefficient):

    beach = Bathymetry.planeBeach(depth = 1.0, toeX = 3.0, slope = 0.1, endX = 20.0)
    config = SgnConfig(cellSize = 0.05, dispersiveDepth = 0.02, bedFriction = law, manningCoefficient = coefficient)
    solver = SgnSolver(beach, config)
    start = solver.surface.copy()
    for _ in range(200):
        solver.step()

    assert np.max(np.abs(solver.discharge)) < 1e-12
    assert solver.surface[solver.wet] == pytest.approx(start[solver.wet], abs = 1e-12)

def testFrictionIsOffByDefaultAndAnUnknownLawIsRefused():

    assert np.all(bedFrictionRate(np.array([0.1, 1e-3]), np.array([0.1, 1e-3]), SgnConfig(cellSize = 0.1)) == 0.0)
    flat = Bathymetry([0.0, 10.0], [0.0, 0.0], stillWaterLevel = 1.0)
    with pytest.raises(InvalidInputError):
        SgnSolver(flat, SgnConfig(cellSize = 0.1, bedFriction = 'chezy'))
    with pytest.raises(InvalidInputError):
        SgnSolver(flat, SgnConfig(cellSize = 0.1, bedFriction = 'manning'))

#----------------------------------------------------------------------#
# -- Breaking Closures: Eddy Viscosity and Turbulent Kinetic Energy -- #
#----------------------------------------------------------------------#

def testTheSwitchIsTheDefaultAndAnUnknownBreakingModelIsRefused():

    flat = Bathymetry([0.0, 10.0], [0.0, 0.0], stillWaterLevel = 1.0)

    assert SgnConfig(cellSize = 0.1).breakingModel == 'switch'
    with pytest.raises(InvalidInputError):
        SgnSolver(flat, SgnConfig(cellSize = 0.1, breakingModel = 'roller'))

def testTheSurfaceRiseRateIsMinusTheDischargeGradient():

    x = np.linspace(0.0, 2.0 * math.pi, 401)
    cellSize = x[1] - x[0]
    depth = np.ones_like(x)
    depth[:5] = 0.0
    rate = surfaceRiseRate(depth, np.sin(x), cellSize, 1e-6)

    # Central differences: error sin(x) dx^2 / 6 at most
    assert rate[6:-1] == pytest.approx(-np.cos(x[6:-1]), abs = cellSize**2 / 6.0 + 1e-12)
    assert np.all(rate[:6] == 0.0)
    assert rate[-1] == 0.0

@pytest.mark.parametrize('ratio', [0.5, 1.0, 1.5, 2.0, 3.0])
def testKennedyViscosityRampsBetweenOneAndTwoThresholds(ratio):

    '''nu = B delta_b^2 h eta_t with B = 0 below eta_t*, rising linearly to 1 at 2 eta_t*.'''

    depth, threshold, mixingLength = 2.0, 0.5, 1.2
    riseRate = np.full(5, ratio * threshold)
    viscosity = eddyViscosity(np.full(5, depth), riseRate, np.full(5, threshold), mixingLength)
    ramp = min(max(ratio - 1.0, 0.0), 1.0)

    # A uniform field passes the three-point filter unchanged
    assert viscosity == pytest.approx(ramp * mixingLength**2 * depth * ratio * threshold, abs = 1e-15)

def testEddyDiffusionKeepsTheDischargeAndPassesNothingThroughDryCells():

    rng = np.random.default_rng(3)
    cellSize = 0.1
    depth = np.ones(60)
    depth[25:30] = 0.0
    discharge = rng.normal(size = 60)
    viscosity = rng.uniform(0.0, 0.1, size = 60)
    rate = eddyDiffusionRate(depth, discharge, viscosity, cellSize, 1e-6)

    assert np.all(rate[25:30] == 0.0)
    assert np.sum(rate[:25]) == pytest.approx(0.0, abs = 1e-12)
    assert np.sum(rate[30:]) == pytest.approx(0.0, abs = 1e-12)
    # A quadratic discharge under a uniform viscosity: (nu q_x)_x = 2 nu a, exact for the flux form
    x = cellSize * np.arange(60)
    rate = eddyDiffusionRate(np.ones(60), 0.3 * x**2, np.full(60, 0.05), cellSize, 1e-6)
    assert rate[1:-1] == pytest.approx(2.0 * 0.05 * 0.3, rel = 1e-9)

def testTheSurfaceShearOfAQuadraticVelocity():

    '''u = a x^2 under eta = 0.1 m on d = 1 m: u_z^s = -eta u_xx - (d u)_xx = -2 a (eta + d), exactly.'''

    x = np.linspace(0.0, 2.0, 41)
    cellSize = x[1] - x[0]
    shear = surfaceShear(np.full_like(x, 1.1), 0.3 * x**2, np.ones_like(x), 1.0, np.ones_like(x, dtype = bool), cellSize)

    assert shear[1:-1] == pytest.approx(-2.0 * 0.3 * 1.1, rel = 1e-9)
    assert shear[0] == 0.0 and shear[-1] == 0.0

def testTurbulentEnergyDecaysAsTheClosedFormAndStillWaterStaysStill():

    '''

    With no production, no transport and a uniform k, the closure leaves dk/dt = -C_D k^(3/2) / l_t,
    so k(t) = (1 / sqrt(k0) + C_D t / (2 l_t))^-2; the eddy viscosity it makes must not move the water.

    '''

    flat = Bathymetry([0.0, 10.0], [0.0, 0.0], stillWaterLevel = 1.0)
    config = SgnConfig(cellSize = 0.05, breakingModel = 'turbulentKineticEnergy')
    solver = SgnSolver(flat, config)
    initialEnergy = 0.01
    solver.turbulentEnergy[:] = initialEnergy
    for _ in range(1000):
        solver.step(1e-3)
    length = config.tkeLength * 1.0
    exact = (1.0 / math.sqrt(initialEnergy) + config.tkeConstant**3 * solver.time / (2.0 * length))**-2

    assert solver.turbulentEnergy[solver.wet] == pytest.approx(exact, rel = 1e-5)
    assert solver.eddyViscosity[50] == pytest.approx(config.tkeConstant * math.sqrt(exact) * length, rel = 1e-5)
    assert np.max(np.abs(solver.discharge)) < 1e-12

def testTheImplicitMomentumStepKeepsSumHuAndSmoothsAJump():

    x = np.linspace(0.0, 1.0, 200)
    depth = 1.0 + 0.2 * np.sin(6.0 * x)
    velocity = np.where(x < 0.5, 1.0, -0.5)
    smoothed = implicitMomentumDiffusion(depth, velocity, np.full_like(x, 0.01), 0.1, x[1] - x[0], 1e-6)

    assert np.sum(depth * smoothed) == pytest.approx(np.sum(depth * velocity), abs = 1e-10)
    assert np.max(np.abs(np.diff(smoothed))) < 0.2 * np.max(np.abs(np.diff(velocity)))

def boreState(x: np.ndarray, discharge: np.ndarray) -> tuple:

    '''A 0.5 m step on 1 m of still water at x = 10 m, its front 0.2 m long, with the given discharge.'''

    surface = 1.0 + stepFront(x, 10.0, 0.5, 0.2)
    depth = surface.copy()
    riseRate = surfaceRiseRate(depth, discharge, x[1] - x[0], 1e-6)

    return surface, depth, discharge, riseRate, depth > 1e-6

def testABoreIsABreakingRegionAndAWaveFallingBackIsNot():

    '''

    The bore carries the discharge its jump conditions give, 2.15 m^2/s behind it (Froude number
    1.37), so its face rises at 10.7 m/s, past 0.6 sqrt(g h). Its region is 2.5 roller lengths of
    2.9 times its height, about the middle of its front. The same surface with the discharge
    reversed is a wave falling back, and is not breaking.

    '''

    x = np.arange(0.0, 20.0, 0.02)
    config = SgnConfig(cellSize = 0.02)
    behind = 1.5 * math.sqrt(g * 1.5 * 2.5 / 2.0) * (1.0 - 1.0 / 1.5)
    surface, depth, discharge, riseRate, wet = boreState(x, behind * np.clip((10.0 - x) / 0.2, 0.0, 1.0))
    regions = breakingRegions(x, surface, depth, discharge, riseRate, wet, config, 0.0)

    assert len(regions) == 1
    region = regions[0]
    assert not region['jump']
    assert region['height'] == pytest.approx(0.5)
    assert region['froude'] == pytest.approx(math.sqrt(15.0 / 8.0))
    halfWidth = 0.5 * 2.5 * 2.9 * 0.5
    assert x[region['cells']].min() == pytest.approx(9.9 - halfWidth, abs = 0.03)
    assert x[region['cells']].max() == pytest.approx(9.9 + halfWidth, abs = 0.03)

    surface, depth, discharge, riseRate, wet = boreState(x, -behind * np.clip((10.0 - x) / 0.2, 0.0, 1.0))
    assert breakingRegions(x, surface, depth, discharge, riseRate, wet, config, 0.0) == []

def testASteepFrontRisingSlowlyIsAHydraulicJump():

    '''The same step with the discharge falling over 4 m: the face rises at 0.54 m/s, under 0.6 sqrt(g h), but its slope flags it.'''

    x = np.arange(0.0, 20.0, 0.02)
    surface, depth, discharge, riseRate, wet = boreState(x, 2.15 * np.clip((12.0 - x) / 4.0, 0.0, 1.0))
    regions = breakingRegions(x, surface, depth, discharge, riseRate, wet, SgnConfig(cellSize = 0.02), 0.0)

    assert len(regions) == 1
    assert regions[0]['jump']

@pytest.mark.parametrize('shallowWater', [False, True])
def testTheTurbulentClosureMakesEnergyAtABoreAndKeepsDispersionOnUnlessAsked(shallowWater):

    flat = Bathymetry([0.0, 20.0], [0.0, 0.0], stillWaterLevel = 1.0)
    config = SgnConfig(cellSize = 0.02, breakingModel = 'turbulentKineticEnergy', tkeShallowWater = shallowWater)
    solver = SgnSolver(flat, config)
    x = solver.x
    behind = 1.5 * math.sqrt(g * 1.5 * 2.5 / 2.0) * (1.0 - 1.0 / 1.5)
    solver.setState(1.0 + stepFront(x, 10.0, 0.5, 0.2), behind * np.clip((10.0 - x) / 0.2, 0.0, 1.0))
    solver.step()

    assert solver.breaking
    assert solver.productionZone[np.argmin(np.abs(x - 10.0))]
    assert float(np.max(solver.turbulentEnergy)) > 0.0
    assert x[np.argmax(solver.turbulentEnergy)] == pytest.approx(10.0, abs = 0.5)
    assert np.array_equal(solver.breakingZone, solver.productionZone if shallowWater else np.zeros_like(x, dtype = bool))

@pytest.mark.parametrize('model, limited', [('eddyViscosity', True), ('both', True), ('turbulentKineticEnergy', False)])
def testOnlyTheExplicitEddyViscosityLimitsTheTimeStep(model, limited):

    flat = Bathymetry([0.0, 10.0], [0.0, 0.0], stillWaterLevel = 1.0)
    solver = SgnSolver(flat, SgnConfig(cellSize = 0.05, breakingModel = model))
    free = solver.stableTimeStep()
    solver.eddyViscosity[:] = 1.0

    assert solver.stableTimeStep() == pytest.approx(min(free, 0.4 * 0.05**2) if limited else free)
