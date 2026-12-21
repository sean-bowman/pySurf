
# -- pySurf: Boundary Element Generator Tests -- #

'''

Checks of the boundary element model's generators (particle methods roadmap, item 22a): a pressure
applied to the free surface, a moving bed and the left wall moving as a piston, each against an
exact solution set before the runs.

    1   a uniform pressure on still water moves nothing
    2   the standing mode cos(kx), forced by p = P cos(kx) sin(Omega t), follows the forced linear
        oscillator
    3   the water's energy changes by the work the pressure does on it
    4   a whole bed rising uniformly lifts the surface with it, flat
    5   a block rising in the bed (Hammack's generator) leaves the water above still water equal to
        the water it displaced
    6   a piston's progressive wave stands at Biesel's H / S (a validation against closed-form linear
        theory; slow)

The moving pressure (item 22c) is checked for its shape, its place and its drag on a plane slope; its
validation runs are in validation/bemGenerators/movingPressure.py.

The absorbing piston (item 22f) is checked against its law: on still water it stays at rest, a
surface standing above still water at the face moves the face at -sqrt(g / d) times that height,
its return pulls a displaced face back at -X_c / tau, and it refuses settings it cannot run. Its
validation runs are in validation/bemGenerators/absorbingPiston.py.

With nothing attached, a step is the same bit for bit as before the generators existed.

Sean Bowman [12/14/2026]

'''

import math

import numpy as np
import pytest

from pysurf import constants
from pysurf.bathymetry import Bathymetry
from pysurf.bemSolver import BemConfig, BemSolver, FlowField, solveBoundary
from pysurf.errors import InvalidInputError
from pysurf.waveMakers import BlockBedMotion, MovingPressure, smoothRamp, transferFunction

g, rho = constants.gravity, constants.freshwaterDensity

def basin(width: float, spacing: float, depth: float = 1.0, **options) -> BemSolver:

    '''A flat closed basin of still water, its surface on nodes `spacing` apart.'''

    settings = dict(surfaceSpacing = spacing, crestSpacing = spacing, crestBehind = 0.0, crestAhead = 0.0,
                    transition = 1.0, bedSpacing = spacing)
    settings.update(options)
    solver = BemSolver(Bathymetry([0.0, width], [0.0, 0.0], stillWaterLevel = depth), BemConfig(**settings))
    x = np.linspace(0.0, width, int(round(width / spacing)) + 1)
    solver.setSurface(np.column_stack([x, np.full_like(x, depth)]), np.zeros_like(x), regrid = False)

    return solver

#----------------------------------------------------------------------#
# -- Surface Pressure -- #
#----------------------------------------------------------------------#

def testAUniformPressureOnStillWaterMovesNothing():

    solver = basin(4.0, 0.1, regridInterval = 0, smoothingInterval = 0)
    start = solver.surface.copy()
    solver.applyPressure(lambda surface, t: 500.0)
    for _ in range(20):
        solver.step()
        flux = solveBoundary(solver.surface, solver.potential, solver.bed, 0.1).normalDerivative
        assert np.max(np.abs(flux)) < 1e-10
        assert np.max(np.abs(solver.surface - start)) < 1e-12
    # The potential falls together everywhere, at p / rho
    assert solver.potential == pytest.approx(-500.0 / rho * solver.time, rel = 1e-9)

def forcedMode() -> dict:

    '''

    The standing mode cos(kx), k d = 1, in a closed basin one wavelength long, forced from rest by
    p = P cos(kx) sin(Omega t), Omega = omega_0 / 2, P = 1e-4 rho g d, over three forcing periods.
    Linear theory: a'' + omega_0^2 a = -(omega_0^2 / g) (P / rho) sin(Omega t), so from rest

        a(t) = -(P / rho g) omega_0^2 / (omega_0^2 - Omega^2) (sin(Omega t) - (Omega / omega_0) sin(omega_0 t))

    '''

    depth, k = 1.0, 1.0
    width = 2.0 * math.pi / k
    omega0 = math.sqrt(g * k * math.tanh(k * depth))
    forcing = 0.5 * omega0
    amplitude = 1e-4 * rho * g * depth
    solver = basin(width, width / 160, depth, regridInterval = 0, smoothingInterval = 0)
    solver.applyPressure(lambda surface, t: amplitude * np.cos(k * surface[:, 0]) * math.sin(forcing * t), density = rho)

    def exact(t: float) -> float:
        return (-(amplitude / (rho * g)) * omega0**2 / (omega0**2 - forcing**2)
                * (math.sin(forcing * t) - forcing / omega0 * math.sin(omega0 * t)))

    def modeAmplitude() -> float:
        x, eta = solver.surface[:, 0], solver.surface[:, 1] - depth
        weighted = eta * np.cos(k * x)
        return float(2.0 / width * np.sum(0.5 * (weighted[1:] + weighted[:-1]) * np.diff(x)))

    times, read, expected, energy, work = [], [], [], [], []
    while solver.time < 3.0 * 2.0 * math.pi / forcing:
        solver.step()
        times.append(solver.time)
        read.append(modeAmplitude())
        expected.append(exact(solver.time))
        if solver.steps % 10 == 0:
            energy.append(sum(solver.energy(rho)))
            work.append(solver.pressureWork)

    return {'read': np.array(read), 'exact': np.array(expected), 'energy': np.array(energy), 'work': np.array(work)}

@pytest.fixture(scope = 'module')
def forced() -> dict:
    return forcedMode()

@pytest.mark.slow
def testAPressureForcedStandingModeFollowsTheForcedOscillator(forced):

    '''Within 0.5 percent of the mode's largest amplitude over three forcing periods.'''

    scale = np.max(np.abs(forced['exact']))

    assert np.max(np.abs(forced['read'] - forced['exact'])) < 0.005 * scale

@pytest.mark.slow
def testTheEnergyChangesByThePressuresWork(forced):

    '''The water starts still, so its energy over still water is the work done on it, within 1e-4 of that energy.'''

    assert np.max(np.abs(forced['energy'] - forced['work'])) < 1e-4 * np.max(forced['energy'])

#----------------------------------------------------------------------#
# -- Moving Bed -- #
#----------------------------------------------------------------------#

def testAWholeBedRisingLiftsTheSurfaceFlat():

    rise, duration = 0.2, 2.0

    def lift(t: float) -> tuple[float, float]:
        share = min(t / duration, 1.0)
        speed = 0.5 * math.pi / duration * math.sin(math.pi * share) if t < duration else 0.0
        return rise * 0.5 * (1.0 - math.cos(math.pi * share)), rise * speed

    def motion(restBed: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray]:
        zeta, speed = lift(t)
        return restBed + [0.0, zeta], np.tile([0.0, speed], (len(restBed), 1))

    # A step lands where the motion stops, so none straddles the jump in the bed's acceleration
    solver = basin(4.0, 0.1)
    solver.moveBed(motion)
    while solver.time < 1.5 * duration:
        solver.step(maxTimeStep = duration - solver.time if solver.time < duration else None)
        assert solver.surface[:, 1] == pytest.approx(1.0 + lift(solver.time)[0], abs = 1e-8)

@pytest.mark.xfail(strict = True, reason = 'check 5 fails as set: the volume drifts 6.0e-5 of b zeta_0 at h/10 and '
                                          '1.5e-5 at h/20, second order, the flux balance of linear elements')
def testARisingBlockDisplacesItsOwnVolume():

    '''Water above still water equal to the block's b zeta(t), within 1e-6 of b zeta_0.'''

    depth, spacing = 1.0, 0.1
    block = BlockBedMotion(halfWidth = 2.0, rise = 0.1, characteristicTime = 0.5)
    solver = basin(20.0, spacing, depth)
    solver.moveBed(block)
    while solver.time < 3.0:
        solver.step()
        assert solver.volume() == pytest.approx(block.displacedArea(solver.time), abs = 1e-6 * block.halfWidth * block.rise)
    assert solver.bed[:, 1].max() == pytest.approx(block.displacement(solver.time))

def testAMovingBoundaryRefusesTheFixedBoundarySums():

    solver = basin(20.0, 0.1)
    solver.moveBed(BlockBedMotion(2.0, 0.1, 0.5))
    with pytest.raises(ValueError):
        solver.energy()
    with pytest.raises(ValueError):
        solver.trackSmoothing()
    with pytest.raises(ValueError):
        FlowField.fromSolver(solver)

def testAStillBoundaryGivenAsMovingSolvesAsAStillOne():

    '''Zero velocities on the bed and wall take the moving path and give the still solution to rounding.'''

    x = np.linspace(0.0, 2.0, 41)
    surface = np.column_stack([x, 1.0 + 0.01 * np.cos(math.pi * x)])
    bed = np.column_stack([x, np.zeros_like(x)])
    still = solveBoundary(surface, np.cos(math.pi * x), bed, 0.05)
    moving = solveBoundary(surface, np.cos(math.pi * x), bed, 0.05, bedVelocity = np.zeros_like(bed))

    assert moving.normalDerivative == pytest.approx(still.normalDerivative, abs = 1e-12)

#----------------------------------------------------------------------#
# -- Piston -- #
#----------------------------------------------------------------------#

class PistonSignal:

    '''A piston stroke S at frequency omega, ramped in over `rampTime` [s].'''

    def __init__(self, stroke: float, omega: float, rampTime: float) -> None:
        self.stroke, self.omega, self.rampTime = stroke, omega, rampTime

    def displacement(self, t: float) -> float:
        ramp, _ = smoothRamp(t, self.rampTime)
        return 0.5 * self.stroke * float(ramp) * math.sin(self.omega * t)

    def velocity(self, t: float) -> float:
        ramp, rate = smoothRamp(t, self.rampTime)
        return 0.5 * self.stroke * (float(rate) * math.sin(self.omega * t) + float(ramp) * self.omega * math.cos(self.omega * t))

def pistonWave(kd: float, heightRatio: float = 0.01) -> dict:

    '''

    The progressive wave a piston makes in a flat tank, d = 1 m, read by least squares over a
    wavelength of gauges from 3 d out (beyond the evanescent modes) once the ramped front has passed,
    for three periods before anything the far wall sends back can arrive.

    '''

    depth = 1.0
    k = kd / depth
    omega = math.sqrt(g * k * math.tanh(kd))
    period, wavelength = 2.0 * math.pi / omega, 2.0 * math.pi / k
    groupSpeed = 0.5 * omega / k * (1.0 + 2.0 * kd / math.sinh(2.0 * kd))
    transfer = float(transferFunction(kd, 'piston'))
    stroke = heightRatio * depth / transfer
    rampTime = 3.0 * period
    start = 3.0 * depth
    readFrom = rampTime + (start + wavelength) / groupSpeed + 2.0 * period
    readTo = readFrom + 3.0 * period
    # The far wall: nothing it sends back, at the long-wave speed, reaches the gauges before the read ends
    length = 0.5 * ((readTo + period) * math.sqrt(g * depth) + start + wavelength)
    spacing = min(wavelength / 30.0, 0.2 * depth)
    solver = basin(round(length / spacing) * spacing, spacing, depth)
    solver.attachPiston(PistonSignal(stroke, omega, rampTime))

    gauges = start + np.linspace(0.0, wavelength, 17)
    times, records = [], []
    while solver.time < readTo:
        solver.step(maxTimeStep = 0.05 * period)
        if solver.time >= readFrom:
            times.append(solver.time)
            records.append(np.interp(gauges, solver.surface[:, 0], solver.surface[:, 1]) - depth)

    t, x = np.meshgrid(np.array(times), gauges, indexing = 'ij')
    t, x, eta = t.ravel(), x.ravel(), np.array(records).ravel()
    columns = [np.cos(k * x - omega * t), np.sin(k * x - omega * t), np.cos(k * x + omega * t), np.sin(k * x + omega * t),
               np.ones_like(t)]
    solution = np.linalg.lstsq(np.column_stack(columns), eta, rcond = None)[0]
    height = 2.0 * math.hypot(solution[0], solution[1])

    return {'height': height, 'target': transfer * stroke, 'reflected': 2.0 * math.hypot(solution[2], solution[3]),
            'length': length, 'spacing': spacing}

@pytest.mark.slow
@pytest.mark.parametrize('kd', [0.5, 1.0, 2.0])
def testAPistonsWaveStandsAtBieselsTransferFunction(kd):

    '''Within 2 percent of Biesel's H / S at H / d = 0.01.'''

    result = pistonWave(kd)

    assert result['height'] == pytest.approx(result['target'], rel = 0.02)

#----------------------------------------------------------------------#
# -- Moving Pressure -- #
#----------------------------------------------------------------------#

def testAMovingPressureHasWusShapeAndMovesAtItsSpeed():

    '''P at the center, half of it a quarter length away, zero at the edges and beyond, and nothing before t = 0.'''

    patch = MovingPressure(500.0, 2.0, 3.0, 4.0)
    for t in (0.0, 1.5):
        center = 4.0 + 3.0 * t
        assert patch.center(t) == pytest.approx(center)
        assert patch.pressure(center + np.array([0.0, 0.5, -0.5, 1.0, -1.0, 5.0]), t) == pytest.approx(
            [500.0, 250.0, 250.0, 0.0, 0.0, 0.0], abs = 1e-9)
    assert np.all(patch.pressure(np.linspace(0.0, 10.0, 50), -0.1) == 0.0)
    # The mean of (1 + cos) / 2 is a half: the patch weighs P L / 2
    x = np.linspace(0.0, 8.0, 4001)
    assert np.sum(patch.pressure(x, 0.0)) * (x[1] - x[0]) == pytest.approx(500.0, rel = 1e-9)

def testAMovingPressuresDragIsTheSlopeItPushesOn():

    '''

    On a plane surface of slope m the drag is m P L / 2, positive when the water stands higher ahead;
    on still water it is zero, as it is where the patch covers no node.

    '''

    patch = MovingPressure(500.0, 2.0, 3.0, 4.0)
    x = np.linspace(0.0, 10.0, 51)
    assert patch.drag(np.column_stack([x, 1.0 + 0.1 * x]), 0.0) == pytest.approx(0.1 * 500.0, rel = 1e-4)
    assert patch.drag(np.column_stack([x, np.ones_like(x)]), 0.0) == pytest.approx(0.0, abs = 1e-9)
    assert patch.drag(np.column_stack([x, 1.0 + 0.1 * x]), 10.0) == 0.0

def testAMovingPressureRefusesALengthThatIsNotPositive():

    with pytest.raises(InvalidInputError):
        MovingPressure(500.0, 0.0, 3.0, 4.0)

#----------------------------------------------------------------------#
# -- Absorbing Piston -- #
#----------------------------------------------------------------------#

def testAnAbsorbingPistonOnStillWaterStaysAtRest():

    '''Absorption alone on still water: no node moves by 1e-12 m and the face stays at its rest place.'''

    solver = basin(4.0, 0.2)
    rest = solver.surface.copy()
    solver.attachPiston(None, absorbing = True)
    for _ in range(5):
        solver.step()

    assert np.max(np.abs(solver.surface - rest)) < 1e-12
    assert abs(solver.pistonCorrection) < 1e-12

def testAnAbsorbingPistonMovesAgainstTheSurfaceAtItsFace():

    '''

    A surface standing e above still water at the face moves the face at -sqrt(g / d) e: over a
    short step the face travels -sqrt(g / d) e dt, to the surface's own change in that step.

    '''

    depth, rise, timeStep = 1.0, 1e-4, 1e-4
    solver = basin(4.0, 0.2, depth)
    x = solver.surface[:, 0]
    solver.setSurface(np.column_stack([x, depth + rise * np.exp(-(x / 0.5)**2)]), np.zeros_like(x), regrid = False)
    solver.attachPiston(None, absorbing = True)
    solver.step(timeStep = timeStep)

    assert solver.surface[0, 0] == pytest.approx(-math.sqrt(g / depth) * rise * timeStep, rel = 1e-3)

def testAnAbsorbingPistonsReturnPullsItsCorrectionBack():

    '''

    With a return time tau, a face X_c from its rest place over still water moves at -X_c / tau, to
    the surface the face's own motion raises over a short step.

    '''

    depth, offset, returnTime, timeStep = 1.0, 0.01, 2.0, 1e-4
    solver = basin(4.0, 0.2, depth)
    solver.attachPiston(None, absorbing = True, returnTime = returnTime)
    x = solver.surface[:, 0].copy()
    x[0] = offset
    solver.setSurface(np.column_stack([x, np.full_like(x, depth)]), np.zeros_like(x), regrid = False)
    solver.step(timeStep = timeStep)

    assert solver.pistonCorrection == pytest.approx(offset * math.exp(-timeStep / returnTime), rel = 1e-6)

def testAnAbsorbingPistonRefusesBadSettings():

    '''No signal without absorption, a return time without absorption or not positive, a signal with no faceElevation.'''

    solver = basin(4.0, 0.2)
    with pytest.raises(ValueError):
        solver.attachPiston()
    with pytest.raises(ValueError):
        solver.attachPiston(PistonSignal(0.01, 1.0, 1.0), returnTime = 1.0)
    with pytest.raises(ValueError):
        solver.attachPiston(None, absorbing = True, returnTime = 0.0)
    with pytest.raises(ValueError):
        solver.attachPiston(PistonSignal(0.01, 1.0, 1.0), absorbing = True)
