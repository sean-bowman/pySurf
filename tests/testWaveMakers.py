
# -- pySurf: Wave Maker Tests -- #

'''

Checks of pysurf.waveMakers against closed forms.

The piston stroke comes from the Biesel transfer function, which reduces to H/S = kd in shallow
water and H/S = 2 in deep water; the stroke is checked against both, and the wavenumber against
the dispersion relation. The paddle's displacement and velocity are checked against each other by
central difference once the ramp is complete. The second-order stroke is checked against the
condition it exists to meet: through the transfer function at 2 omega, its motion radiates a free
wave equal and opposite to the free second harmonic of Madsen's (1971) eq. 26.

The solitary initial condition is checked against its definition: the particles fill the profile to
within the lattice spacing, their count carries the still water plus the wave volume 2 H / kappa,
and the velocity field satisfies continuity (du/dx + dw/dy = 0), the bed condition (w = 0) and the
kinematic surface condition (w = u eta_x + eta_t with eta_t = -c eta_x). The exact wave laid in
bed-fitted columns stands half a spacing above a slope in every column and is the lattice's wave
over the flat bed.

The paddle signals of roadmap item 18a: the flap's transfer function against its shallow (kd / 2)
and deep (2 (1 - 1/kd)) limits; the linear paddle's Fourier amplitudes against each component's
a / TF; Goring's solitary paddle, whose stroke must equal the wave's volume over the depth and
whose fastest speed must equal c H / (d + H); a firing program's paddle, its velocity the
derivative of its displacement and back at rest after its return strokes.

What an absorbing paddle needs of linear theory (item 18c): the near field is checked by volume, the
water a paddle pushes being what the travelling wave and the near field take up; the surface at the
face against the sea itself far from the paddle; and the closed-form re-reflection against the wave
balance solved as a linear system.

Sean Bowman [10/11/2026]

'''

import math

import numpy as np
import pytest
from scipy.integrate import trapezoid

from pysurf import constants, seaStates, waveTheory
from pysurf.bathymetry import Bathymetry
from pysurf.errors import InvalidInputError
from pysurf.sphParticles import ParticleSystem
from pysurf.waveMakers import (LinearPaddleMotion, PistonWaveMaker, ProgramPaddleMotion, SolitaryPaddleMotion,
                               WaveMakerConfig, absorptionReflection, exactSolitaryWaveFluid, exactSurfaceElevation,
                               nearField, solitaryWaveFluid, solitaryWaveVelocityField, transferFunction)

#----------------------------------------------------------------------#
# -- Piston -- #
#----------------------------------------------------------------------#

def pistonFor(waveHeight: float, wavePeriod: float, waterDepth: float, **options) -> PistonWaveMaker:

    return PistonWaveMaker(WaveMakerConfig(waveHeight = waveHeight, wavePeriod = wavePeriod, waterDepth = waterDepth,
                                           **options))

def testTheWavenumberSolvesTheDispersionRelation():

    piston = pistonFor(0.05, 1.5, 0.5)
    omega = 2.0 * math.pi / 1.5

    assert omega**2 == pytest.approx(constants.gravity * piston.wavenumber * math.tanh(piston.wavenumber * 0.5), rel = 1e-12)
    assert piston.phaseSpeed * 1.5 == pytest.approx(piston.wavelength)

def testTheStrokeMatchesBieselInShallowWater():

    '''For kd << 1 the transfer function reduces to H/S = kd.'''

    piston = pistonFor(0.01, 30.0, 0.2)
    kd = piston.wavenumber * 0.2

    assert kd < 0.05
    assert 0.01 / piston.stroke == pytest.approx(kd, rel = 1e-3)

def testTheStrokeMatchesBieselInDeepWater():

    '''For kd >> 1 the transfer function reduces to H/S = 2.'''

    piston = pistonFor(0.05, 0.5, 5.0)

    assert piston.wavenumber * 5.0 > 20.0
    assert 0.05 / piston.stroke == pytest.approx(2.0, rel = 1e-9)

@pytest.mark.parametrize('secondOrder', [False, True])
def testThePaddleVelocityIsTheDerivativeOfItsDisplacement(secondOrder):

    piston = pistonFor(0.05, 1.5, 0.5, rampCycles = 1, useSecondOrder = secondOrder)
    dt = 1e-6

    for time in (1.6, 2.1, 2.9):
        derivative = (piston.getDisplacement(time + dt) - piston.getDisplacement(time - dt)) / (2.0 * dt)
        assert piston.getVelocity(time) == pytest.approx(derivative, rel = 1e-6, abs = 1e-9)

@pytest.mark.parametrize('wavePeriod', [3.0, 2.0, 1.5, 1.0])
def testTheSecondOrderStrokeCancelsTheFreeSecondHarmonic(wavePeriod):

    '''

    Madsen (1971): a paddle moving as -xi0 cos(omega t) sheds the free wave
    a_L cos(kappa x - 2 omega t), with omega^2 = g k tanh kd, 4 omega^2 = g kappa tanh kappa d and

        a_L = (a^2 / 2) (coth kd / d) (3 / (4 sinh^2 kd) - n1 / 2) tanh(kappa d) / n2    (eq. 26)

    By linear theory a motion A sin(2 omega t) radiates A T cos(kappa x - 2 omega t), T the
    transfer function at kappa d, so the two cancel when A = -a_L / T. A quarter period on, with the
    first harmonic at +(S / 2) sin(omega t), that motion is +(a_L / T) sin(2 omega t): S2 / 2 = a_L / T.
    The periods take kd from 0.49 to 2.08, across the change of sign at kd = 1.157.

    '''

    waveHeight, waterDepth = 0.04, 0.5
    piston = pistonFor(waveHeight, wavePeriod, waterDepth, rampCycles = 0)
    omega = 2.0 * math.pi / wavePeriod
    kd = piston.wavenumber * waterDepth
    kappaD = float(waveTheory.dispersionWavenumber(2.0 * omega, waterDepth)) * waterDepth
    n1 = 0.5 * (1.0 + 2.0 * kd / math.sinh(2.0 * kd))
    n2 = 0.5 * (1.0 + 2.0 * kappaD / math.sinh(2.0 * kappaD))
    amplitude = 0.5 * waveHeight
    freeWave = (0.5 * amplitude**2 / (math.tanh(kd) * waterDepth) * (0.75 / math.sinh(kd)**2 - 0.5 * n1)
                * math.tanh(kappaD) / n2)
    transfer = math.tanh(kappaD) / n2

    assert float(waveTheory.pistonTransferFunction(kappaD)) == pytest.approx(transfer, rel = 1e-12)
    assert 0.5 * piston.secondOrderStroke * transfer == pytest.approx(freeWave, rel = 1e-10)
    assert (piston.secondOrderStroke < 0.0) == (kd > 1.157)

    # The paddle moves with both harmonics, whatever the second's sign
    for time in (0.3, 0.7):
        phase = omega * time
        expected = 0.5 * piston.stroke * math.sin(phase) + 0.5 * piston.secondOrderStroke * math.sin(2.0 * phase)
        assert piston.getDisplacement(time) == pytest.approx(expected, rel = 1e-12)

def testTheSecondOrderStrokeIsOffOnRequest():

    piston = pistonFor(0.04, 1.0, 0.5, rampCycles = 0, useSecondOrder = False)

    assert piston.secondOrderStroke == 0.0
    assert piston.getDisplacement(0.2) == pytest.approx(0.5 * piston.stroke * math.sin(2.0 * math.pi * 0.2), rel = 1e-12)

def testTheRampStartsThePaddleAtRest():

    piston = pistonFor(0.05, 1.5, 0.5, rampCycles = 2)

    assert piston.getDisplacement(0.0) == 0.0
    assert piston.getVelocity(0.0) == 0.0

def testThePaddleMovesOnlyTheParticlesBehindItsFace():

    fluid = np.array([[0.1, 0.1], [0.2, 0.1]])
    boundary = np.array([[-0.01, 0.1], [-0.03, 0.1], [-0.2, 0.1], [0.1, -0.01]])
    particles = ParticleSystem.assemble(fluid, boundary, 0.02, 1000.0)
    piston = pistonFor(0.05, 1.5, 0.5, rampCycles = 0)
    piston.initializeBoundaryParticles(particles, pistonX = 0.0, tolerance = 0.05)

    piston.updateBoundaryMotion(particles, 0.3)
    shift = piston.getDisplacement(0.3)

    assert particles.positions[2:4, 0] == pytest.approx([-0.01 + shift, -0.03 + shift])
    assert particles.positions[4, 0] == -0.2
    assert particles.positions[5, 0] == 0.1
    assert particles.positions[:2, 0] == pytest.approx([0.1, 0.2])

def testAnUninitializedPaddleRefusesToMove():

    with pytest.raises(RuntimeError):
        pistonFor(0.05, 1.5, 0.5).updateBoundaryMotion(ParticleSystem.assemble(np.zeros((1, 2)), np.zeros((0, 2)), 0.02, 1000.0), 0.1)

#----------------------------------------------------------------------#
# -- Solitary Wave -- #
#----------------------------------------------------------------------#

height, depth, crestX = 0.3, 1.0, 6.0

def flatBed() -> Bathymetry:

    return Bathymetry([0.0, 30.0], [0.0, 0.0], stillWaterLevel = depth)

def testTheVelocityFieldSatisfiesContinuityAndTheBedCondition():

    x = np.linspace(2.0, 10.0, 41)
    step = 1e-5
    for y in (0.0, 0.4, 0.9):
        bed = np.zeros_like(x)
        velocity = solitaryWaveVelocityField(x, np.full_like(x, y), height, depth, crestX, bed)
        dudx = (solitaryWaveVelocityField(x + step, np.full_like(x, y), height, depth, crestX, bed)[:, 0]
                - solitaryWaveVelocityField(x - step, np.full_like(x, y), height, depth, crestX, bed)[:, 0]) / (2.0 * step)
        dwdy = (solitaryWaveVelocityField(x, np.full_like(x, y + step), height, depth, crestX, bed)[:, 1]
                - solitaryWaveVelocityField(x, np.full_like(x, y - step), height, depth, crestX, bed)[:, 1]) / (2.0 * step)

        assert dudx + dwdy == pytest.approx(0.0, abs = 1e-8)
        if y == 0.0:
            assert velocity[:, 1] == pytest.approx(0.0, abs = 1e-15)

def testTheSurfaceMovesWithTheWave():

    '''At y = d + eta, w = eta_t + u eta_x, with eta_t = -c eta_x for a wave translating at c.'''

    x = np.linspace(2.0, 10.0, 41)
    eta = waveTheory.solitaryWaveProfile(x, height, depth, crestX)
    step = 1e-6
    etaSlope = (waveTheory.solitaryWaveProfile(x + step, height, depth, crestX)
                - waveTheory.solitaryWaveProfile(x - step, height, depth, crestX)) / (2.0 * step)
    u, w = solitaryWaveVelocityField(x, depth + eta, height, depth, crestX, np.zeros_like(x)).T
    celerity = waveTheory.solitaryWaveSpeed(height, depth)

    assert w == pytest.approx(-celerity * etaSlope + u * etaSlope, abs = 1e-8)

def testTheFluidFillsTheProfile():

    spacing = 0.05
    positions, velocities = solitaryWaveFluid(flatBed(), height, crestX, spacing)
    eta = waveTheory.solitaryWaveProfile(positions[:, 0], height, depth, crestX)

    assert positions.shape == velocities.shape
    assert np.min(positions[:, 1]) == pytest.approx(0.5 * spacing)
    assert np.all(positions[:, 1] < depth + eta)

    # The top particle of each column lies within one spacing of the surface
    columns = np.round(positions[:, 0] / spacing).astype(int)
    for column in np.unique(columns)[::25]:
        inColumn = columns == column
        top = positions[inColumn, 1].max()
        assert depth + eta[inColumn][0] - top < spacing

def testTheFluidCarriesTheWaveVolume():

    '''Particle count times cell area against d L + 2 H / kappa, to within one cell per column.'''

    spacing = 0.025
    bed = flatBed()
    positions, _ = solitaryWaveFluid(bed, height, crestX, spacing)
    expected = depth * (bed.endX - bed.startX) + 2.0 * height / waveTheory.solitaryWaveDecay(height, depth)
    columns = (bed.endX - bed.startX) / spacing

    assert abs(len(positions) * spacing**2 - expected) < columns * spacing**2

def testABedFittedExactWaveStandsHalfASpacingAboveTheSlope():

    # Flat to x = 4, then 1:15; the crest over the flat part
    bed = Bathymetry([0.0, 4.0, 10.0], [0.0, 0.0, 0.4], stillWaterLevel = 1.0)
    spacing = 1.0 / 16.0
    fitted = exactSolitaryWaveFluid(bed, 0.3, 2.5, spacing, bedFitted = True)
    lattice = exactSolitaryWaveFluid(bed, 0.3, 2.5, spacing)

    def lowest(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        columns, inverse = np.unique(points[:, 0], return_inverse = True)
        bottom = np.full(columns.size, np.inf)
        np.minimum.at(bottom, inverse, points[:, 1])
        return columns, bottom - bed.elevation(columns)

    _, fittedGap = lowest(fitted[0])
    _, latticeGap = lowest(lattice[0])
    assert fittedGap == pytest.approx(0.5 * spacing)
    # The lattice's lowest row stands up to one and a half spacings over the slope
    assert latticeGap.max() > spacing and latticeGap.min() >= 0.5 * spacing - 1e-9

    # Over the flat bed the two are the same particles, flow and pressure
    def flatPart(start: tuple) -> list:
        positions, velocities, pressures = start
        keep = positions[:, 0] < 4.0
        order = np.lexsort(positions[keep].T[::-1])
        return [positions[keep][order], velocities[keep][order], pressures[keep][order]]

    for fittedPart, latticePart in zip(flatPart(fitted), flatPart(lattice)):
        assert fittedPart == pytest.approx(latticePart, abs = 1e-12)
    assert len(fitted[0]) > len(lattice[0])

def testAJitteredExactWaveKeepsItsWaterAndCarriesTheFlowWhereItLies():

    '''

    The bed-fitted exact wave over the same bed, every particle moved by up to 0.15 spacings: as
    many particles, all half a spacing or more above the bed and below the wave's surface, each
    with the exact flow and pressure at its own place; `exactSurfaceElevation` is the surface the
    flow reads.

    '''

    bed = Bathymetry([0.0, 4.0, 10.0], [0.0, 0.0, 0.4], stillWaterLevel = 1.0)
    spacing = 1.0 / 16.0
    fitted, _, _ = exactSolitaryWaveFluid(bed, 0.3, 2.5, spacing, bedFitted = True)
    positions, velocities, pressures = exactSolitaryWaveFluid(bed, 0.3, 2.5, spacing, bedFitted = True, jitter = 0.15,
                                                              seed = 3)
    flow, pressure, surface = waveTheory.exactSolitaryFlow(positions, 0.3, 1.0, 2.5, 1.0)

    assert len(positions) == len(fitted)
    assert np.count_nonzero(np.all(positions == fitted, axis = 1)) < 0.01 * len(fitted)
    assert np.all(positions[:, 1] >= bed.elevation(positions[:, 0]) + 0.5 * spacing - 1e-12)
    assert np.all(positions[:, 1] < 1.0 + surface)
    assert exactSurfaceElevation(positions[:, 0], 0.3, 1.0, 2.5) == pytest.approx(surface, abs = 1e-12)
    assert velocities == pytest.approx(flow, abs = 1e-12)
    assert pressures == pytest.approx(np.maximum(pressure, 0.0), abs = 1e-12)

def testThePackingHookMovesTheLaidPointsBeforeTheFlowIsSet():

    '''

    `exactSolitaryWaveFluid` hands its laid points and the wave's surface to `pack`, every point
    below that surface, and evaluates the exact flow and pressure where `pack` puts them.

    '''

    bed = Bathymetry([0.0, 4.0, 10.0], [0.0, 0.0, 0.4], stillWaterLevel = 1.0)
    spacing = 1.0 / 16.0
    laid, _, _ = exactSolitaryWaveFluid(bed, 0.3, 2.5, spacing, bedFitted = True)
    clearances = []

    def pack(points: np.ndarray, surface) -> np.ndarray:
        clearances.append(surface(points[:, 0]) - points[:, 1])
        return points - np.array([0.0, 0.1 * spacing])

    positions, velocities, pressures = exactSolitaryWaveFluid(bed, 0.3, 2.5, spacing, bedFitted = True, pack = pack)
    flow, pressure, _ = waveTheory.exactSolitaryFlow(positions, 0.3, 1.0, 2.5, 1.0)

    assert positions == pytest.approx(laid - np.array([0.0, 0.1 * spacing]), abs = 1e-12)
    assert len(clearances) == 1 and np.all(clearances[0] > 0.0)
    assert velocities == pytest.approx(flow, abs = 1e-12)
    assert pressures == pytest.approx(np.maximum(pressure, 0.0), abs = 1e-12)

#----------------------------------------------------------------------#
# -- Paddle Signals -- #
#----------------------------------------------------------------------#

def testTheFlapTransferFunctionReachesItsLimits():

    assert float(waveTheory.flapTransferFunction(1e-4)) == pytest.approx(0.5e-4, rel = 1e-6)
    # In deep water the asymptote 2 (1 - 1/kd) drops terms of order exp(-kd)
    assert float(waveTheory.flapTransferFunction(20.0)) == pytest.approx(2.0 * (1.0 - 1.0 / 20.0), rel = 1e-6)

@pytest.mark.parametrize('kind', ['piston', 'flap'])
def testALinearPaddleMovesEachComponentByItsTransferFunction(kind):

    sea = seaStates.realizeSea(seaStates.Spectrum('jonswap', 0.1, 2.0), 0.7, components = 60, seed = 2)
    paddle = LinearPaddleMotion(sea, kind)
    step = sea.frequency[1] - sea.frequency[0]
    samples = 8192
    t = np.arange(samples) / (samples * step)
    amplitudes = np.abs(np.fft.rfft(paddle.displacement(t)))[np.rint(sea.frequency / step).astype(int)] * 2.0 / samples
    expected = sea.amplitude / transferFunction(sea.wavenumber * sea.depth, kind)

    assert amplitudes == pytest.approx(expected, abs = 1e-10 * expected.max())

def testALinearPaddleRampsFromRestAndItsVelocityIsItsDerivative():

    sea = seaStates.bichromaticGroup((0.5, 0.55), (0.02, 0.02), 0.6)
    paddle = LinearPaddleMotion(sea, 'piston', rampTime = 4.0)
    t = np.linspace(0.0, 20.0, 200001)
    x = paddle.displacement(t)

    assert x[0] == 0.0 and paddle.velocity(np.array([0.0]))[0] == 0.0
    assert paddle.velocity(t)[1:-1] == pytest.approx(np.gradient(x, t)[1:-1], abs = 1e-6)

def testAPaddleRefusesAShortCrestedSea():

    sea = seaStates.realizeSea(seaStates.Spectrum('jonswap', 0.1, 2.0), 0.7, components = 20, spread = 10.0, seed = 1)
    with pytest.raises(InvalidInputError):
        LinearPaddleMotion(sea)

@pytest.mark.parametrize('heightRatio', [0.1, 0.4, 0.6])
def testTheSolitaryPaddleStrokeIsTheWavesVolumeOverTheDepth(heightRatio):

    paddle = SolitaryPaddleMotion(heightRatio * 0.5, 0.5, crestTime = 5.0)
    t = np.linspace(paddle.startTime, paddle.endTime, 400001)
    fastest = paddle.celerity * paddle.height / (paddle.depth + paddle.height)

    assert paddle.stroke == pytest.approx(paddle.volume / paddle.depth, rel = 1e-6)
    assert paddle.velocity(t).max() == pytest.approx(fastest, rel = 1e-6)
    assert float(paddle.displacement(paddle.startTime - 1.0)) == 0.0
    assert float(paddle.displacement(paddle.endTime + 1.0)) == pytest.approx(paddle.stroke, rel = 1e-12)

def testAFiringProgramsPaddleReturnsToRest():

    program = seaStates.FiringProgram([seaStates.ProgramWave(20.0, 0.15), seaStates.ProgramWave(45.0, 0.1, 'packet', 3.0, 3)], 0.6)
    motion = ProgramPaddleMotion(program, distance = 10.0, returnTime = 8.0)
    t = np.linspace(0.0, 70.0, 70001)
    x = motion.displacement(t)

    assert x[0] == pytest.approx(0.0, abs = 1e-12) and x[-1] == pytest.approx(0.0, abs = 1e-12)
    assert motion.velocity(t)[10:-10] == pytest.approx(np.gradient(x, t)[10:-10], abs = 1e-4)

#----------------------------------------------------------------------#
# -- Surface at the Paddle and Absorption -- #
#----------------------------------------------------------------------#

@pytest.mark.parametrize('kind, meanShape', [('piston', 1.0), ('flap', 0.5)])
@pytest.mark.parametrize('kd', [0.3, 1.0, 2.5])
def testThePaddlePushesTheWaterItsWavesTakeUp(kind, meanShape, kd):

    # Over a stroke X the paddle pushes X d (half that for a flap); the travelling wave takes up
    # TF X / k of it and the near field its integral over the distance from the face
    distance = np.linspace(0.0, 12.0, 12001)**2 / 12.0
    held = np.array([float(nearField(kd, kind, float(s), modes = 400)) for s in distance[::10]])
    volume = trapezoid(held, distance[::10])

    assert float(transferFunction(kd, kind)) / kd + volume == pytest.approx(meanShape, abs = 2e-4)

@pytest.mark.parametrize('kind', ['piston', 'flap'])
def testTheSurfaceFarFromALinearPaddleIsTheSea(kind):

    sea = seaStates.bichromaticGroup((0.5, 0.65), (0.02, 0.015), 0.6)
    paddle = LinearPaddleMotion(sea, kind)
    t = np.linspace(0.0, 30.0, 301)
    assert paddle.faceElevation(t, 6.0) == pytest.approx(sea.surfaceElevation(6.0, 0.0, t), abs = 1e-10)
    # At the face the near field stands in phase with the displacement
    beside = paddle.faceElevation(t) - sea.surfaceElevation(0.0, 0.0, t)
    expected = sum(float(nearField(k * 0.6, kind)) * a * np.sin(w * t - p) for k, a, w, p in
                   zip(sea.wavenumber, paddle.amplitudes, sea.omega, sea.phase))
    assert beside == pytest.approx(expected, abs = 1e-12)

def testTheSurfaceAtASolitaryPaddleFollowsItsMassFlux():

    # Goring's paddle: U = c eta / (d + eta) with eta at the moving face
    paddle = SolitaryPaddleMotion(0.15, 0.5, crestTime = 5.0)
    t = np.linspace(paddle.startTime, paddle.endTime, 2001)
    eta = paddle.faceElevation(t)
    assert paddle.velocity(t)[1:-1] == pytest.approx((paddle.celerity * eta / (0.5 + eta))[1:-1], abs = 1e-12)
    program = ProgramPaddleMotion(seaStates.FiringProgram([seaStates.ProgramWave(20.0, 0.15)], 0.5), distance = 10.0)
    assert program.faceElevation(t + 20.0) == pytest.approx(program._solitary[0].faceElevation(t + 20.0), abs = 1e-15)

@pytest.mark.parametrize('kind', ['piston', 'flap'])
@pytest.mark.parametrize('kd, distance', [(0.5, 0.0), (1.0, 0.0625), (2.0, 0.0625)])
def testTheAbsorptionReflectionSolvesTheWaveBalance(kind, kd, distance):

    # Unknowns: the paddle's velocity over sqrt(g d) / d, and the wave leaving the face; the arriving wave is 1
    omega = math.sqrt(kd * math.tanh(kd))
    gain = 2.0 if kind == 'flap' else 1.0
    made, held = float(transferFunction(kd, kind)), float(nearField(kd, kind, distance))
    out, back = np.exp(-1j * kd * distance), np.exp(1j * kd * distance)
    # The leaving wave is the full reflection plus the paddle's; the surface read is all of them and the near field
    system = np.array([[-made / omega, 1.0], [1.0 - 1j * gain * held / omega, gain * out]], dtype = complex)
    _, leaving = np.linalg.solve(system, np.array([1.0, -gain * back]))

    assert float(absorptionReflection(kd, kind, distance)) == pytest.approx(abs(leaving), rel = 1e-10)

def testAPistonAbsorbsLongWavesWhole():

    assert float(absorptionReflection(1e-3)) < 1e-6
    assert np.all(np.diff(absorptionReflection(np.linspace(0.1, 3.0, 30))) > 0.0)
