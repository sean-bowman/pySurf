# -- pySurf: Paddle in the Particle Model Tests -- #

'''

Checks of `waveMakers.Paddle`, the wave maker's paddle in the SPH solver, and of the damping zone
that takes waves out at the other end (particle methods roadmap, items 18b to 18d).

Placement is checked against its construction: a piston's particles stand at their rest places
moved by the signal's displacement and move at its velocity; a flap's turn rigidly about the hinge
through atan(X / arm), and their velocities match the central difference of their places. The
tilted face's enforcement returns a particle behind it to a quarter spacing in front with no
velocity into it relative to the face, and the device enforces and places the paddle as the host
does.

Check 5 of item 18, set before building:

- the device's paddle against the host's within float32 rounding over 1000 steps, a piston and a
  flap moving through most of a period, the step fixed so both runs keep one clock;
- the still tank with the paddle at rest: the recorded still tank is a box with no offshore wall to
  drive, so the check runs as a still channel; a paddle resting at the bed's start runs bit for
  bit as the plain wall, and one resting ahead of the start moves the water no faster than it;
- a run taken up from a checkpoint mid-run, on the host and on the device, agrees with the run
  that did not stop bit for bit.

The absorbing paddle (18c): its reading of the surface at the face against water raised by whole
rows and slid by parts of a spacing, the device's reading against the host's, its move against the
long-wave law, and a run that repeats and resumes bit for bit. How well it absorbs is check 6, run
in validation/waveMaker. With a return time its correction follows the leaky integrator step for
step under a held surface error, and to its frequency response under a sinusoidal one; a state
written without the return time takes the paddle up with none.

Sean Bowman [12/01/2026]

'''

import math
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from pysurf import constants
from pysurf.bathymetry import Bathymetry
from pysurf.errors import InvalidInputError
from pysurf.seaStates import Sea
from pysurf.sphBoundaries import BedBoundary
from pysurf.sphParticles import ParticleSystem, latticePoints
from pysurf.sphSolver import SimulationConfig, WcsphSolver
from pysurf.waveMakers import DampingZone, LinearPaddleMotion, Paddle

try:
    import warp as wp
except ImportError:
    wp = None
needsWarp = pytest.mark.skipif(wp is None, reason = 'needs warp')
devices = (['cpu'] + (['cuda:0'] if wp.get_cuda_device_count() > 0 else [])) if wp is not None else []

depth, spacing, length = 0.5, 1.0 / 16.0, 4.0

class Ramp:

    '''A paddle signal X = a (1 - cos(pi t / T)) / 2 up to T, then held: a closed form to check placement against.'''

    def __init__(self, amplitude: float, duration: float) -> None:
        self.amplitude, self.duration = amplitude, duration

    def displacement(self, t):
        share = np.clip(np.asarray(t, dtype = float) / self.duration, 0.0, 1.0)
        return self.amplitude * 0.5 * (1.0 - np.cos(math.pi * share))

    def velocity(self, t):
        t = np.asarray(t, dtype = float)
        inside = (t > 0.0) & (t < self.duration)
        return np.where(inside, self.amplitude * 0.5 * math.pi / self.duration * np.sin(math.pi * t / self.duration), 0.0)

def channel(startX: float = 0.0, fluidFrom: float | None = None) -> tuple[BedBoundary, ParticleSystem]:

    '''A flat channel of still water, depth 0.5 m at 8 particles per depth, walled at both ends.'''

    bed = Bathymetry([startX, length], [0.0, 0.0], stillWaterLevel = depth)
    boundary = BedBoundary(bed, spacing, nLayers = 3, wallTop = 0.9, endWallTop = 0.9)
    fluid = latticePoints([startX if fluidFrom is None else fluidFrom, 0.0], [length, depth], spacing)
    particles = ParticleSystem.assemble(fluid, boundary.positions(), spacing, constants.freshwaterDensity)

    return boundary, particles

def waveMotion(kind: str, amplitude: float = 0.02, period: float = 0.8, rampTime: float = 0.2) -> LinearPaddleMotion:
    '''The paddle signal for one regular component over the channel's depth.'''
    return LinearPaddleMotion(Sea(1.0 / period, amplitude, 0.0, 0.0, depth), kind, rampTime = rampTime)

def solverFor(boundary: BedBoundary, particles: ParticleSystem, maxTimeStep: float = 5e-4) -> WcsphSolver:

    '''The channel's solver on the gpu backend, its step fixed below the CFL step so host and device keep one clock.'''

    config = SimulationConfig(domainMin = np.array([-0.5, -0.5]), domainMax = np.array([length + 0.5, 1.0]),
                              particleSpacing = spacing, maxTimeStep = maxTimeStep,
                              speedOfSound = 10.0 * math.sqrt(constants.gravity * depth), alphaViscosity = 0.02,
                              backend = 'gpu', initialSurface = lambda x: depth + 0.0 * x)
    solver = WcsphSolver(config, boundary = boundary)
    solver.initialize(particles)

    return solver

#----------------------------------------------------------------------#
# -- Placement -- #
#----------------------------------------------------------------------#

def testAPistonMovesItsParticlesByTheSignal():

    boundary, particles = channel(fluidFrom = 0.25)
    start = particles.positions.copy()
    motion = Ramp(0.1, 1.0)
    paddle = Paddle(boundary, particles, motion, 'piston', restX = 0.25)
    paddle.place(particles, 0.4)
    X, U = float(motion.displacement(0.4)), float(motion.velocity(0.4))
    ids = paddle.indices

    # The paddle is the offshore wall above the bed; its columns below the bed stay put
    wall = (~particles.isFluid) & (start[:, 0] < 0.0)
    assert np.all(start[ids, 1] > 0.0)
    assert np.array_equal(np.flatnonzero(wall & (start[:, 1] > 0.0)), ids)
    others = np.setdiff1d(np.arange(particles.nParticles), ids)
    assert np.array_equal(particles.positions[others], start[others])

    assert particles.positions[ids, 0] == pytest.approx(start[ids, 0] + 0.25 + X, abs = 1e-15)
    assert np.array_equal(particles.positions[ids, 1], start[ids, 1])
    assert np.all(particles.velocities[ids, 0] == U) and np.all(particles.velocities[ids, 1] == 0.0)
    assert boundary.wallX == pytest.approx(0.25 + X, abs = 1e-15)
    assert (boundary.wallSpeed, boundary.wallTilt, boundary.wallTurnRate) == (U, 0.0, 0.0)

def testAFlapTurnsRigidlyAboutItsHinge():

    boundary, particles = channel()
    motion = Ramp(0.1, 1.0)
    paddle = Paddle(boundary, particles, motion, 'flap')
    rest, ids = paddle.restPositions, paddle.indices
    hinge = np.array([paddle.hingeX, paddle.hingeZ])
    assert paddle.hingeZ == 0.0 and paddle.armLength == depth and paddle.turning.all()

    t = 0.4
    paddle.place(particles, t)
    theta = math.atan(float(motion.displacement(t)) / depth)
    turn = np.array([[math.cos(theta), math.sin(theta)], [-math.sin(theta), math.cos(theta)]])
    expected = hinge + (rest - hinge) @ turn.T
    assert particles.positions[ids] == pytest.approx(expected, abs = 1e-14)
    assert boundary.wallTilt == pytest.approx(theta, rel = 1e-14)

    # The velocity is the time derivative of the places, by central difference
    placed = particles.velocities[ids].copy()
    step = 1e-5
    paddle.place(particles, t + step)
    ahead = particles.positions[ids].copy()
    paddle.place(particles, t - step)
    behind = particles.positions[ids].copy()
    assert placed == pytest.approx((ahead - behind) / (2.0 * step), abs = 1e-8)

def testAPaddleRefusesWhatItCannotDrive():

    boundary, particles = channel(fluidFrom = 0.25)
    motion = Ramp(0.1, 1.0)
    with pytest.raises(InvalidInputError):
        Paddle(boundary, particles, motion, 'plunger')
    with pytest.raises(InvalidInputError):
        Paddle(boundary, particles, motion, 'piston', restX = -0.1)
    with pytest.raises(InvalidInputError):
        Paddle(boundary, particles, motion, 'piston', restX = 0.3)          # the fluid starts at 0.25
    with pytest.raises(InvalidInputError):
        Paddle(boundary, particles, motion, 'flap', restX = 0.25, armLength = 0.0)
    open = BedBoundary(boundary.bathymetry, spacing, nLayers = 3)
    with pytest.raises(InvalidInputError):
        Paddle(open, particles, motion)

def testAPaddleComesBackFromItsState():

    boundary, particles = channel(fluidFrom = 0.25)
    motion = Ramp(0.1, 1.0)
    paddle = Paddle(boundary, particles, motion, 'flap', restX = 0.25)
    paddle.place(particles, 0.3)
    state = pickle.loads(pickle.dumps(paddle.state))

    again, _ = channel(fluidFrom = 0.25)
    restored = Paddle.fromState(again, motion, state)
    for name in ('kind', 'restX', 'armLength', 'hingeX', 'hingeZ', 'time'):
        assert getattr(restored, name) == getattr(paddle, name), name
    for name in ('indices', 'restPositions', 'turning'):
        assert np.array_equal(getattr(restored, name), getattr(paddle, name)), name
    for name in ('wallX', 'wallSpeed', 'wallTilt', 'wallTurnRate', 'hingeZ'):
        assert getattr(again, name) == getattr(boundary, name), name

#----------------------------------------------------------------------#
# -- Enforcement of a Tilted Face -- #
#----------------------------------------------------------------------#

def scatteredFluid(seed: int = 5) -> tuple[BedBoundary, ParticleSystem]:
    '''Fluid scattered about a flap tilted toward the water and turning, some of it behind the face.'''
    rng = np.random.default_rng(seed)
    boundary, _ = channel()
    count = 3000
    fluid = np.column_stack([rng.uniform(-0.2, 1.0, count), rng.uniform(0.02, 0.8, count)])
    particles = ParticleSystem.assemble(fluid, boundary.positions(), spacing, constants.freshwaterDensity,
                                        rng.normal(0.0, 1.0, (count, 2)))
    boundary.wallX, boundary.wallSpeed, boundary.wallTilt, boundary.wallTurnRate = 0.0, 0.0, 0.3, 0.8
    return boundary, particles

def testATiltedFaceReturnsFluidInFrontOfIt():

    boundary, particles = scatteredFluid()
    tangent, cosine, sine = math.tan(0.3), math.cos(0.3), math.sin(0.3)
    start = particles.positions.copy()
    behind = particles.isFluid & (start[:, 0] < start[:, 1] * tangent + 0.25 * spacing / cosine)
    assert np.count_nonzero(behind) > 300
    boundary.enforce(particles)

    # A quarter spacing in front of the face along its normal, moving no slower than the face into the water
    x, z = particles.positions[behind, 0], particles.positions[behind, 1]
    assert (x - z * tangent) * cosine == pytest.approx(0.25 * spacing, abs = 1e-12)
    normal = particles.velocities[behind, 0] * cosine - particles.velocities[behind, 1] * sine
    faceSpeed = 0.8 * z / cosine
    assert np.all(normal >= faceSpeed - 1e-12)

@needsWarp
@pytest.mark.parametrize('device', devices)
def testTheDeviceEnforcesATiltedFaceAsTheHostDoes(device):

    from pysurf import sphGpu

    host = scatteredFluid()[1]
    boundary, resident = scatteredFluid()
    pairSums = sphGpu.PairSums(2, 1.3 * spacing, resident.positions.min(axis = 0), resident.positions.max(axis = 0),
                               device = device)
    pairSums.push(resident)
    pairSums.setBoundary(boundary, resident)
    pairSums.enforceBoundary()
    pairSums.pull(resident)

    boundary.enforce(host)
    assert resident.positions == pytest.approx(host.positions, abs = 1e-12)
    assert resident.velocities == pytest.approx(host.velocities, abs = 1e-12)

@needsWarp
@pytest.mark.parametrize('device', devices)
@pytest.mark.parametrize('kind', ['piston', 'flap'])
def testTheDevicePlacesThePaddleAsTheHostDoes(device, kind):

    from pysurf import sphGpu

    boundary, particles = channel(fluidFrom = 0.25)
    paddle = Paddle(boundary, particles, Ramp(0.1, 1.0), kind, restX = 0.25)
    pairSums = sphGpu.PairSums(2, 1.3 * spacing, particles.positions.min(axis = 0) - 0.2,
                               particles.positions.max(axis = 0) + 0.2, device = device)
    pairSums.push(particles)
    pairSums.setBoundary(boundary, particles)
    pairSums.setPaddle(paddle.indices, paddle.restPositions, paddle.turning, (paddle.hingeX, paddle.hingeZ))
    pairSums.movePaddle(paddle.wallState(0.45))
    resident = ParticleSystem(**{name: getattr(particles, name).copy() for name in
                                 ('positions', 'velocities', 'accelerations', 'densities', 'pressures', 'masses',
                                  'isFluid')})
    pairSums.pull(resident)
    paddle.place(particles, 0.45)

    assert resident.positions == pytest.approx(particles.positions, abs = 1e-15)
    assert resident.velocities == pytest.approx(particles.velocities, abs = 1e-15)
    inputs = pairSums._enforcement[1][pairSums._wallSlot:pairSums._wallSlot + 6]
    assert inputs == [boundary.wallX, boundary.wallSpeed, math.cos(boundary.wallTilt), math.sin(boundary.wallTilt),
                      boundary.hingeZ, boundary.wallTurnRate]

#----------------------------------------------------------------------#
# -- Check 5: the Paddle in the Solver -- #
#----------------------------------------------------------------------#

def drivenChannel(kind: str) -> tuple[WcsphSolver, ParticleSystem, Paddle]:
    '''The channel with a paddle resting 0.25 m ahead of the bed's start, making waves of period 0.8 s.'''
    boundary, particles = channel(fluidFrom = 0.25)
    paddle = Paddle(boundary, particles, waveMotion(kind), kind, restX = 0.25)
    solver = solverFor(boundary, particles)
    solver.attachPaddle(paddle)
    return solver, particles, paddle

@needsWarp
@pytest.mark.parametrize('kind', ['piston', 'flap'])
def testTheDevicePaddleFollowsTheHostPaddleOver1000Steps(kind):

    host, hostParticles, hostPaddle = drivenChannel(kind)
    for _ in range(1000):
        host.step()
    device, deviceParticles, _ = drivenChannel(kind)
    device.advance(10.0, maxSteps = 1000)

    # The step is fixed, so both clocks read 0.5 s, most of a period with the paddle well under way
    assert device.time == host.time == pytest.approx(0.5, rel = 1e-12)
    ids = hostPaddle.indices
    assert abs(float(hostPaddle.motion.displacement(host.time))) > 0.004
    scale = np.abs(hostParticles.positions[ids]).max()
    assert np.abs(deviceParticles.positions[ids] - hostParticles.positions[ids]).max() <= 4.0 * np.finfo(np.float32).eps * scale
    assert deviceParticles.velocities[ids] == pytest.approx(hostParticles.velocities[ids], abs = 1e-9)
    assert deviceParticles.positions == pytest.approx(hostParticles.positions, abs = 1e-6)

@needsWarp
@pytest.mark.parametrize('resident', [False, True])
def testAnIdlePaddleRunsAsThePlainWall(resident):

    def run(solver: WcsphSolver) -> None:
        if resident:
            solver.advance(0.3)
        else:
            while solver.time < 0.3:
                solver.step()

    # Resting at the bed's start: the same particles, the same run, bit for bit
    plainBoundary, plain = channel()
    plainSolver = solverFor(plainBoundary, plain, maxTimeStep = 1.0)
    run(plainSolver)
    idleBoundary, idle = channel()
    idleSolver = solverFor(idleBoundary, idle, maxTimeStep = 1.0)
    idleSolver.attachPaddle(Paddle(idleBoundary, idle, waveMotion('piston', amplitude = 0.0), 'piston'))
    run(idleSolver)
    assert idleSolver.clock == plainSolver.clock
    for name in ('positions', 'velocities', 'densities', 'pressures'):
        assert np.array_equal(getattr(idle, name), getattr(plain, name)), name

    # Resting ahead of the start, its columns below the bed left behind: no faster than the plain wall
    aheadBoundary, ahead = channel(fluidFrom = 0.25)
    aheadSolver = solverFor(aheadBoundary, ahead, maxTimeStep = 1.0)
    aheadSolver.attachPaddle(Paddle(aheadBoundary, ahead, waveMotion('piston', amplitude = 0.0), 'piston', restX = 0.25))
    run(aheadSolver)
    speeds = {label: np.linalg.norm(p.velocities[p.isFluid], axis = 1) for label, p in (('plain', plain), ('ahead', ahead))}
    assert speeds['ahead'].max() <= 1.05 * speeds['plain'].max()
    assert np.sqrt(np.mean(speeds['ahead']**2)) <= 1.05 * np.sqrt(np.mean(speeds['plain']**2))

@needsWarp
@pytest.mark.parametrize('resident', [False, True])
def testARunTakenUpFromACheckpointContinuesBitForBit(resident, tmp_path):

    def run(solver: WcsphSolver, until: float) -> None:
        if resident:
            solver.advance(until)
        else:
            while solver.time < until:
                solver.step()

    unbroken, particles, paddle = drivenChannel('flap')
    run(unbroken, 0.25)
    path = tmp_path / 'paddle.pkl'
    with open(path, 'wb') as handle:
        pickle.dump({'particles': {name: getattr(particles, name).copy() for name in
                                   ('positions', 'velocities', 'accelerations', 'densities', 'pressures', 'masses',
                                    'isFluid')},
                     'clock': unbroken.clock, 'paddle': paddle.state}, handle)
    run(unbroken, 0.5)

    with open(path, 'rb') as handle:
        saved = pickle.load(handle)
    # Built as at the start, then the saved state in place of the start's
    boundary, fresh = channel(fluidFrom = 0.25)
    resumed = solverFor(boundary, fresh)
    restored = ParticleSystem(**saved['particles'])
    resumed.restore(restored, **saved['clock'])
    resumed.attachPaddle(Paddle.fromState(boundary, waveMotion('flap'), saved['paddle']))
    run(resumed, 0.5)

    assert resumed.clock == unbroken.clock
    for name in ('positions', 'velocities', 'densities', 'pressures'):
        assert np.array_equal(getattr(restored, name), getattr(particles, name)), name

def testAPaddleDrivesOnlyItsOwnBoundary():

    boundary, particles = channel(fluidFrom = 0.25)
    paddle = Paddle(boundary, particles, Ramp(0.1, 1.0), 'piston', restX = 0.25)
    other, _ = channel(fluidFrom = 0.25)
    config = SimulationConfig(domainMin = np.array([-0.5, -0.5]), domainMax = np.array([length + 0.5, 1.0]),
                              particleSpacing = spacing, backend = 'numpy')
    solver = WcsphSolver(config, boundary = other)
    with pytest.raises(ValueError):
        solver.attachPaddle(paddle)

#----------------------------------------------------------------------#
# -- Absorption -- #
#----------------------------------------------------------------------#

def absorbingChannel(kind: str, returnTime: float | None = None) -> tuple[BedBoundary, ParticleSystem, Paddle]:
    boundary, particles = channel(fluidFrom = 0.25)
    return boundary, particles, Paddle(boundary, particles, waveMotion(kind), kind, restX = 0.25, absorbing = True,
                                       returnTime = returnTime)

def testTheSurfaceAtTheFaceReadsTheWaterInFrontOfIt():

    boundary, particles, paddle = absorbingChannel('piston')
    still = paddle.absorption['stillColumn']
    # Slid by any part of a spacing, the lattice reads the same
    for share in (0.2, 0.5, 0.9):
        slid = ParticleSystem.assemble(latticePoints([0.25, 0.0], [length, depth], spacing) + [(share - 0.5) * spacing, 0.0],
                                       boundary.positions(), spacing, constants.freshwaterDensity)
        assert paddle.columnMass(slid) == pytest.approx(still, rel = 1e-8)
    # A row more of water reads one spacing
    raised = ParticleSystem.assemble(latticePoints([0.25, 0.0], [length, depth + spacing], spacing), boundary.positions(),
                                     spacing, constants.freshwaterDensity)
    paddle.absorb(0.0, 1e-3, paddle.columnMass(raised))
    assert paddle.measured == pytest.approx(spacing, rel = 1e-8)

@pytest.mark.parametrize('kind, share', [('piston', 1.0), ('flap', 2.0)])
def testAnAbsorbingPaddleMovesByTheLongWaveLaw(kind, share):

    _, _, paddle = absorbingChannel(kind)
    time, timeStep = 0.35, 1e-3
    paddle.absorb(time, timeStep, paddle.absorption['stillColumn'] * 1.04)
    excess = 0.04 * depth - float(paddle.motion.faceElevation(time, 4.0 * spacing))
    speed = -share * math.sqrt(constants.gravity / depth) * excess

    assert paddle.measured == pytest.approx(0.04 * depth, rel = 1e-12)
    assert paddle.absorption['correctionSpeed'] == pytest.approx(speed, rel = 1e-10)
    assert paddle.absorption['correction'] == pytest.approx(speed * timeStep, rel = 1e-10)
    wall = paddle.wallState(time + timeStep)
    place = float(paddle.motion.displacement(time + timeStep)) + speed * timeStep
    if kind == 'piston':
        assert wall['shift'] == pytest.approx(place, rel = 1e-12)
    else:
        assert math.tan(wall['tilt']) * depth == pytest.approx(place, rel = 1e-12)

def testAReturningPaddleLeaksItsCorrectionBack():

    '''

    A surface error e held at the face: the correction steps as X_{n+1} = X_n + dt (u - X_n / tau),
    u = -G e, so X_n = u tau (1 - (1 - dt / tau)^n), settling at u tau where the free paddle's grows
    without end.

    '''

    returnTime, timeStep, steps = 0.5, 1e-3, 3000
    _, _, paddle = absorbingChannel('piston', returnTime)
    _, _, free = absorbingChannel('piston')
    column = paddle.absorption['stillColumn'] * 1.02
    for _ in range(steps):
        paddle.absorb(0.0, timeStep, column)
        free.absorb(0.0, timeStep, column)
    speed = -math.sqrt(constants.gravity / depth) * (0.02 * depth - float(paddle.motion.faceElevation(0.0, 4.0 * spacing)))

    assert paddle.absorption['correction'] == pytest.approx(speed * returnTime * (1.0 - (1.0 - timeStep / returnTime)**steps),
                                                            rel = 1e-9)
    assert paddle.absorption['correction'] == pytest.approx(speed * returnTime, rel = 0.003)
    assert free.absorption['correction'] == pytest.approx(speed * timeStep * steps, rel = 1e-9)
    assert paddle.state['absorption']['returnTime'] == returnTime

def testAReturningPaddlesCorrectionFollowsItsFrequencyResponse():

    '''A sinusoidal surface error of frequency omega: the correction's amplitude settles at G e / |i omega + 1 / tau|.'''

    returnTime, omega = 0.3, 2.0 * math.pi
    _, _, paddle = absorbingChannel('piston', returnTime)
    paddle.motion = SimpleNamespace(faceElevation = lambda time, distance: 0.0)
    still, steps, timeStep = paddle.absorption['stillColumn'], 8000, 1e-3
    corrections = []
    for step in range(steps):
        paddle.absorb(step * timeStep, timeStep, still * (1.0 + 0.01 * math.sin(omega * step * timeStep)))
        corrections.append(paddle.absorption['correction'])
    # The last two periods, past the start's transient (5 tau)
    settled = np.array(corrections[-2000:])
    gain = math.sqrt(constants.gravity / depth)

    assert 0.5 * np.ptp(settled) == pytest.approx(gain * 0.01 * depth / abs(1j * omega + 1.0 / returnTime), rel = 0.005)

def testAReturnTimeNeedsAnAbsorbingPaddleAndAnOldStateTakesNone():

    boundary, particles = channel(fluidFrom = 0.25)
    with pytest.raises(InvalidInputError):
        Paddle(boundary, particles, waveMotion('piston'), 'piston', restX = 0.25, returnTime = 1.0)
    with pytest.raises(InvalidInputError):
        Paddle(boundary, particles, waveMotion('piston'), 'piston', restX = 0.25, absorbing = True, returnTime = 0.0)
    _, _, paddle = absorbingChannel('piston')
    state = paddle.state
    del state['absorption']['returnTime']
    restored = Paddle.fromState(boundary, waveMotion('piston'), state)
    restored.absorb(0.0, 1e-3, restored.absorption['stillColumn'] * 1.01)
    assert restored.absorption['correction'] == pytest.approx(restored.absorption['correctionSpeed'] * 1e-3, rel = 1e-12)

def testAnAbsorbingPaddleNeedsWaterAndTheSignalsSurface():

    boundary, particles = channel(fluidFrom = 1.0)
    with pytest.raises(InvalidInputError):
        Paddle(boundary, particles, waveMotion('piston'), 'piston', restX = 0.25, absorbing = True)
    boundary, particles = channel(fluidFrom = 0.25)
    with pytest.raises(InvalidInputError):
        Paddle(boundary, particles, Ramp(0.1, 1.0), 'piston', restX = 0.25, absorbing = True)

@needsWarp
@pytest.mark.parametrize('device', devices)
@pytest.mark.parametrize('kind', ['piston', 'flap'])
def testTheDeviceReadsTheColumnAsTheHostDoes(device, kind):

    from pysurf import sphGpu

    boundary, particles, paddle = absorbingChannel(kind)
    rng = np.random.default_rng(3)
    particles.positions[particles.isFluid] += rng.uniform(-0.3, 0.3, (np.count_nonzero(particles.isFluid), 2)) * spacing
    paddle.place(particles, 0.45)
    pairSums = sphGpu.PairSums(2, 1.3 * spacing, particles.positions.min(axis = 0) - 0.2,
                               particles.positions.max(axis = 0) + 0.2, device = device)
    pairSums.push(particles)
    pairSums.setBoundary(boundary, particles)
    pairSums.setPaddle(paddle.indices, paddle.restPositions, paddle.turning, (paddle.hingeX, paddle.hingeZ))
    column = pairSums.columnMass(paddle.wallState(0.45), paddle.knotSpacing, paddle.massUnit, paddle.columnBits)

    assert column == pytest.approx(paddle.columnMass(particles), rel = 1e-7)

@needsWarp
@pytest.mark.parametrize('resident', [False, True])
@pytest.mark.parametrize('kind', ['piston', 'flap'])
def testAnAbsorbingRunRepeatsAndResumesBitForBit(kind, resident):

    def run(solver: WcsphSolver, until: float) -> None:
        if resident:
            solver.advance(until)
        else:
            while solver.time < until:
                solver.step()

    results = []
    for broken in (False, True):
        boundary, particles, paddle = absorbingChannel(kind)
        solver = solverFor(boundary, particles)
        solver.attachPaddle(paddle)
        run(solver, 0.25)
        if broken:
            state, clock = pickle.loads(pickle.dumps(paddle.state)), solver.clock
            saved = {name: getattr(particles, name).copy() for name in
                     ('positions', 'velocities', 'accelerations', 'densities', 'pressures', 'masses', 'isFluid')}
            boundary, fresh = channel(fluidFrom = 0.25)
            solver = solverFor(boundary, fresh)
            particles = ParticleSystem(**saved)
            solver.restore(particles, **clock)
            paddle = Paddle.fromState(boundary, waveMotion(kind), state)
            solver.attachPaddle(paddle)
        run(solver, 0.5)
        results.append((solver.clock, particles, paddle))

    (clockA, a, paddleA), (clockB, b, paddleB) = results
    assert clockA == clockB
    assert paddleA.absorption == paddleB.absorption and paddleA.absorption['correction'] != 0.0
    for name in ('positions', 'velocities', 'densities', 'pressures'):
        assert np.array_equal(getattr(a, name), getattr(b, name)), name

#----------------------------------------------------------------------#
# -- Damping Zone -- #
#----------------------------------------------------------------------#

def testADampingZoneDampsOnlyTheHorizontalVelocity():

    boundary, particles = channel()
    particles.velocities[particles.isFluid] = [2.0, 3.0]
    start = particles.velocities.copy()
    zone = DampingZone(1.0, 3.0, 5.0)
    zone.damp(particles, 0.01)
    fluid = particles.isFluid
    expected = 2.0 * np.exp(-0.01 * zone.rates(particles.positions[fluid, 0]))

    assert particles.velocities[fluid, 0] == pytest.approx(expected, rel = 1e-14)
    assert np.array_equal(particles.velocities[fluid, 1], start[fluid, 1])
    assert np.array_equal(particles.velocities[~fluid], start[~fluid])
    assert particles.velocities[fluid & (particles.positions[:, 0] < 1.0), 0] == pytest.approx(2.0)

def dampedChannel(resident: bool, zones: list) -> tuple[WcsphSolver, ParticleSystem]:
    boundary, particles = channel()
    solver = solverFor(boundary, particles)
    solver.attachDamping(*zones)
    particles.velocities[particles.isFluid, 0] = 0.1 * np.sin(math.pi * particles.positions[particles.isFluid, 0] / length)
    if resident:
        solver.advance(0.05)
    else:
        while solver.time < 0.05 - 1e-12:
            solver.step()
    return solver, particles

@needsWarp
def testTheDeviceDampsAsTheHostDoes():

    zones = [DampingZone(2.0, 4.0, 6.0), DampingZone(0.5, 0.0, 3.0)]
    host, hostParticles = dampedChannel(False, zones)
    device, deviceParticles = dampedChannel(True, zones)
    free, freeParticles = dampedChannel(True, [])
    fluid = hostParticles.isFluid

    assert device.time == host.time
    assert deviceParticles.velocities[fluid] == pytest.approx(hostParticles.velocities[fluid], abs = 1e-9)
    # The zones took speed out, and only where they are: past x = 3.5 the rate is 3.4 / s or more, 16 percent over the run
    inside = fluid & (hostParticles.positions[:, 0] > 3.5)
    outside = fluid & (hostParticles.positions[:, 0] > 1.0) & (hostParticles.positions[:, 0] < 1.8)
    speed = {name: np.sqrt(np.mean(p.velocities[inside, 0]**2)) for name, p in (('damped', hostParticles), ('free', freeParticles))}
    assert speed['damped'] < 0.9 * speed['free']
    assert hostParticles.velocities[outside, 0] == pytest.approx(freeParticles.velocities[outside, 0], abs = 2e-3)

def testADampingZoneAcrossTheChannelDampsByItsPlaceInY():

    # Across a 3D channel the rate follows y and both horizontal components lose speed
    bed = Bathymetry([0.0, length], [0.0, 0.0], stillWaterLevel = depth)
    boundary = BedBoundary(bed, spacing, nLayers = 3, wallTop = 0.9, endWallTop = 0.9, width = 1.0)
    particles = ParticleSystem.assemble(latticePoints([0.0, 0.0, 0.0], [length, 1.0, depth], spacing), boundary.positions(),
                                        spacing, constants.freshwaterDensity)
    fluid = particles.isFluid
    particles.velocities[fluid] = [2.0, 1.0, 3.0]
    zone = DampingZone(0.5, 1.0, 5.0, axis = 1)
    zone.damp(particles, 0.01)
    factor = np.exp(-0.01 * zone.rates(particles.positions[fluid, 1]))

    assert particles.velocities[fluid, 0] == pytest.approx(2.0 * factor, rel = 1e-14)
    assert particles.velocities[fluid, 1] == pytest.approx(1.0 * factor, rel = 1e-14)
    assert np.all(particles.velocities[fluid, 2] == 3.0)
    assert particles.velocities[fluid & (particles.positions[:, 1] < 0.5), 0] == pytest.approx(2.0)

    with pytest.raises(InvalidInputError):
        DampingZone(0.5, 1.0, 5.0, axis = 2)
    flat, flatParticles = channel()
    with pytest.raises(ValueError):
        solverFor(flat, flatParticles).attachDamping(DampingZone(0.5, 1.0, 5.0, axis = 1))

@needsWarp
def testTheDeviceDampsAcrossTheChannelAsTheHostDoes():

    bed = Bathymetry([0.0, length], [0.0, 0.0], stillWaterLevel = depth)
    boundary = BedBoundary(bed, spacing, nLayers = 3, wallTop = 0.9, endWallTop = 0.9, width = 1.0)

    def run(resident: bool) -> ParticleSystem:
        particles = ParticleSystem.assemble(latticePoints([0.0, 0.0, 0.0], [length, 1.0, depth], spacing), boundary.positions(),
                                            spacing, constants.freshwaterDensity)
        fluid = particles.isFluid
        particles.velocities[fluid, 1] = 0.1 * np.sin(math.pi * particles.positions[fluid, 1])
        config = SimulationConfig(dimensions = 3, domainMin = np.array([-0.5, -0.5, -0.5]),
                                  domainMax = np.array([length + 0.5, 1.5, 1.0]), particleSpacing = spacing, maxTimeStep = 5e-4,
                                  gravity = np.array([0.0, 0.0, -constants.gravity]),
                                  speedOfSound = 10.0 * math.sqrt(constants.gravity * depth), alphaViscosity = 0.02,
                                  backend = 'gpu', initialSurface = lambda x: depth + 0.0 * x)
        solver = WcsphSolver(config, boundary = boundary)
        solver.initialize(particles)
        solver.attachDamping(DampingZone(0.6, 1.0, 6.0, axis = 1))
        if resident:
            solver.advance(0.02)
        else:
            while solver.time < 0.02 - 1e-12:
                solver.step()
        return particles

    host, device = run(False), run(True)
    fluid = host.isFluid
    assert device.velocities[fluid] == pytest.approx(host.velocities[fluid], abs = 1e-9)

@needsWarp
def testTheEnergyBudgetAndADampingZoneRefuseEachOther():

    damped, _ = dampedChannel(True, [DampingZone(2.0, 4.0, 6.0)])
    boundary, particles = channel()
    solver = solverFor(boundary, particles)
    solver.trackEnergy()
    with pytest.raises(ValueError):
        solver.attachDamping(DampingZone(2.0, 4.0, 6.0))
    with pytest.raises(ValueError):
        damped.trackEnergy()
    damped.attachDamping()
    damped.trackEnergy()
