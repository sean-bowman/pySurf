
# -- pySurf: Wave Makers -- #

'''

The ways a wave enters an SPH simulation.

    PistonWaveMaker     a moving wall: boundary particles on the offshore face oscillate
                        horizontally, with the stroke sized by Biesel's transfer function so the
                        generated wave has the requested height, and Madsen's second harmonic
                        added so it leaves without a free second harmonic
    paddle signals      the motion a piston or a flap hinged at the bed needs for a given sea:
                        `LinearPaddleMotion` for any long-crested `seaStates.Sea` (each component
                        through Biesel's transfer function), `SolitaryPaddleMotion` for an exact
                        solitary wave (Goring's 1978 mass-flux paddle), `ProgramPaddleMotion` for a
                        surf pool's firing program
    solitaryWaveFluid   an initial condition: fluid particles laid under a first-order solitary
                        wave already in motion, with the velocity field that carries it
    exactSolitaryWaveFluid
                        the same under the exact potential flow solitary wave, with its pressure;
                        `exactSolitaryWaveFluid3D` lays it straight across a 3D bed. Both lay the
                        particles on the square lattice or, with `bedFitted`, in columns half a
                        spacing clear of the bed (`sphParticles.bedFittedPoints`); with `jitter`
                        each particle then moves off its place at random
                        (`sphParticles.jitterPoints`)

A periodic wave train needs the piston and a long run-in for the generated waves to settle. A
single solitary wave needs neither: it starts as a wave of permanent form, travels unchanged over
a flat bottom, and shoals and breaks on a slope, which is why it is the standard benchmark for
breaking.

References:
-----------
Biesel, F. & Suquet, F. (1951) -- Les appareils generateurs de houle en laboratoire, La Houille
    Blanche 37(2), 147-165.
Goring, D.G. (1978) -- Tsunamis: the propagation of long waves onto a shelf, W.M. Keck Laboratory
    report KH-R-38, California Institute of Technology (the solitary wave paddle).
Madsen, O.S. (1971) -- On the generation of long waves, J. Geophys. Res. 76(36), 8672-8683.
Dean, R.G. & Dalrymple, R.A. (1991) -- Water Wave Mechanics for Engineers and Scientists, ch. 6
    (wave makers) and ch. 11 (solitary waves).

----------------------------------------------------------------------
                            Validation status
----------------------------------------------------------------------

tests/testWaveMakers.py checks the piston stroke against the shallow and deep limits of
`waveTheory.pistonTransferFunction`, and the paddle velocity against the derivative of its
displacement. It checks the second-order stroke against the condition it is built to meet: carried
through the transfer function at 2 omega, it radiates a free wave equal and opposite to the one
Madsen's eq. 26 gives a purely sinusoidal paddle, from kd = 0.49 to 2.08, across the change of sign.
Not validated: the second harmonic of the wave an SPH tank generates has not been measured. It checks the solitary initial condition against its definition: the particles fill
the profile to within the lattice spacing and carry the wave's volume, and the velocity field
satisfies continuity, the bed condition and the kinematic free-surface condition. The wave it launches is validated against the solitary celerity in
tests/testValidationSolitary.py. The 3D exact wave over a flat height field matches the 2D one's
particles, velocities and pressures in every lattice row across the tank. A jittered start keeps
the ordered start's particle count, lies inside the water, and carries the exact flow at each
particle's final place, in 2D and 3D; `exactSurfaceElevation` matches the surface the flow reads.

The paddle signals are checked against their construction and closed forms: the flap's transfer
function against its shallow and deep limits within 1e-8 and 2e-10; the linear paddle's Fourier
amplitudes against a / TF within 1e-14; the solitary paddle's stroke against the wave's volume over
the depth within 1e-10 and its fastest speed against c H / (d + H) within 3e-9, at H/d 0.1 to 0.6
(the exact solitary wave's solver stalls near H/d 0.7). Not validated: the waves these signals
make in an SPH tank (roadmap item 18, checks 5 to 9).

Sean Bowman [10/11/2026]

'''

# Standard library imports
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

# Third-party imports
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

# Local imports
from pysurf import constants, waveTheory
from pysurf.bathymetry import Bathymetry, HeightField
from pysurf.errors import InvalidInputError
from pysurf.seaStates import FiringProgram, Sea
from pysurf.sphParticles import ParticleSystem, bedFittedPoints, fillRegion, jitterPoints, latticePoints

#----------------------------------------------------------------------#
# -- Piston Wave Maker -- #
#----------------------------------------------------------------------#

@dataclass
class WaveMakerConfig:

    '''

    A piston wave maker's target wave and start-up.

    Parameters:
    -----------
    waveHeight : float
        Target wave height H [m]
    wavePeriod : float
        Wave period T [s]
    waterDepth : float
        Still water depth at the paddle d [m]
    rampCycles : int
        Wave periods over which the stroke ramps from zero
    useSecondOrder : bool
        Add Madsen's (1971) second-order stroke, which suppresses the free second harmonic a
        purely sinusoidal paddle radiates

    '''

    waveHeight: float
    wavePeriod: float
    waterDepth: float
    rampCycles: int = 3
    useSecondOrder: bool = True

class PistonWaveMaker:

    '''

    A piston paddle made of boundary particles that move horizontally as a rigid wall.

        X(t) = [(S / 2) sin(omega t) + (S2 / 2) sin(2 omega t)] ramp(t),    S = H / (H/S)_Biesel

    A purely sinusoidal paddle sheds, besides the Stokes second-order wave, a free second harmonic
    that travels at its own speed and beats against it along the tank. The second-order stroke of
    Madsen (1971, eq. 32),

        S2 = S H (3 / (4 sinh^2 kd) - n / 2) / (4 d n),    n = (1 + 2kd / sinh 2kd) / 2,

    radiates by linear theory at 2 omega a free wave equal and opposite to that one (his eq. 26), so
    the wave leaves as a Stokes second-order wave of permanent form. S2 changes sign at kd = 1.157:
    in deeper water the second harmonic moves in antiphase. The theory holds while the Stokes
    second-order wave does, a L^2 / d^3 < 4 pi^2 / 3 with a = H / 2 (Madsen's eq. 22).

    Parameters:
    -----------
    config : WaveMakerConfig
        Target wave and start-up

    '''

    def __init__(self, config: WaveMakerConfig) -> None:

        self._config = config
        self._omega = 2.0 * math.pi / config.wavePeriod
        self._k = float(waveTheory.dispersionWavenumber(self._omega, config.waterDepth))
        kd = self._k * config.waterDepth
        self._stroke = config.waveHeight / float(waveTheory.pistonTransferFunction(kd))
        self._stroke2 = 0.0
        if config.useSecondOrder:
            # Madsen (1971) eq. 32; past kd = 25 the hyperbolic terms are zero to double precision
            inverseSinhSquared = 1.0 / math.sinh(kd)**2 if kd < 25.0 else 0.0
            groupRatio = 0.5 * (1.0 + 2.0 * kd / math.sinh(2.0 * kd)) if kd < 25.0 else 0.5
            self._stroke2 = (self._stroke * config.waveHeight * (0.75 * inverseSinhSquared - 0.5 * groupRatio)
                             / (4.0 * config.waterDepth * groupRatio))

        self._paddleMask: np.ndarray | None = None
        self._restX: np.ndarray | None = None

    @property
    def stroke(self) -> float:
        '''Piston stroke S, peak to peak [m].'''
        return self._stroke

    @property
    def secondOrderStroke(self) -> float:
        '''Second-order stroke S2, peak to peak, negative in antiphase; zero without it [m].'''
        return self._stroke2

    @property
    def wavenumber(self) -> float:
        '''Wavenumber k [rad/m].'''
        return self._k

    @property
    def wavelength(self) -> float:
        '''Wavelength L = 2 pi / k [m].'''
        return 2.0 * math.pi / self._k

    @property
    def phaseSpeed(self) -> float:
        '''Phase speed c = omega / k [m/s].'''
        return self._omega / self._k

    def _ramp(self, time: float) -> float:

        '''Linear start-up ramp from 0 to 1 over the configured number of periods.'''

        rampTime = self._config.rampCycles * self._config.wavePeriod

        return min(1.0, time / rampTime) if rampTime > 0.0 else 1.0

    def initializeBoundaryParticles(self, particles: ParticleSystem, pistonX: float, tolerance: float = 0.05) -> None:

        '''

        Take as the paddle every boundary particle behind the piston face and within `tolerance`
        of it. Bed particles in front of the face stay put.

        Raises:
        -------
        ValueError : If no boundary particle is near the face.

        '''

        x = particles.positions[:, 0]
        self._paddleMask = (~particles.isFluid) & (x < pistonX) & (x > pistonX - tolerance)
        self._restX = particles.positions[self._paddleMask, 0].copy()

        if not np.any(self._paddleMask):
            raise ValueError(f'No boundary particles found near piston at x={pistonX} (tolerance={tolerance}).')

    def getDisplacement(self, time: float) -> float:

        '''Paddle displacement from rest [m].'''

        phase = self._omega * time
        displacement = 0.5 * self._stroke * math.sin(phase) + 0.5 * self._stroke2 * math.sin(2.0 * phase)

        return displacement * self._ramp(time)

    def getVelocity(self, time: float) -> float:

        '''Paddle velocity [m/s], the derivative of the displacement with the ramp held fixed.'''

        phase = self._omega * time
        velocity = 0.5 * self._stroke * self._omega * math.cos(phase) + self._stroke2 * self._omega * math.cos(2.0 * phase)

        return velocity * self._ramp(time)

    def updateBoundaryMotion(self, particles: ParticleSystem, time: float) -> None:

        '''

        Move the paddle particles to their position at `time` and give them its velocity.

        Raises:
        -------
        RuntimeError : If the paddle particles were never identified.

        '''

        if self._paddleMask is None:
            raise RuntimeError('Wave maker not initialized. Call initializeBoundaryParticles first.')

        particles.positions[self._paddleMask, 0] = self._restX + self.getDisplacement(time)
        particles.velocities[self._paddleMask] = 0.0
        particles.velocities[self._paddleMask, 0] = self.getVelocity(time)

#----------------------------------------------------------------------#
# -- Paddle Signals -- #
#----------------------------------------------------------------------#

def transferFunction(kd: np.ndarray, kind: str) -> np.ndarray:

    '''H/S of a piston or of a flap hinged at the bed (`waveTheory`), S the stroke at the still-water level.'''

    match kind:
        case 'piston':
            return waveTheory.pistonTransferFunction(kd)
        case 'flap':
            return waveTheory.flapTransferFunction(kd)
        case _:
            raise InvalidInputError(f'Unknown paddle {kind!r}.', parameterName = 'kind', value = kind,
                                    validRange = "'piston' or 'flap'")

def smoothRamp(t: np.ndarray, rampTime: float) -> tuple[np.ndarray, np.ndarray]:

    '''A ramp from 0 to 1 over rampTime, (1 - cos(pi t / T)) / 2, and its rate.'''

    t = np.asarray(t, dtype = float)
    if rampTime <= 0.0:
        return np.ones_like(t), np.zeros_like(t)
    share = np.clip(t / rampTime, 0.0, 1.0)
    inside = (t > 0.0) & (t < rampTime)

    return 0.5 * (1.0 - np.cos(math.pi * share)), np.where(inside, 0.5 * math.pi / rampTime * np.sin(math.pi * share), 0.0)

class LinearPaddleMotion:

    '''

    The first-order paddle motion that generates a long-crested sea of linear components at the
    paddle's rest position, x = 0. A component a cos(k x - omega t + phase) comes from

        X(t) = (a / TF(kd)) sin(omega t - phase),

    TF the paddle's transfer function H/S, so a wave of height H = 2a needs a stroke S = 2a / TF.
    The displacement is at the still-water level; a flap turns through X / d about its hinge. A
    cosine ramp starts the motion from rest.

    Parameters:
    -----------
    sea : seaStates.Sea
        The sea to make, its components travelling along +x
    kind : str
        'piston' or 'flap'
    rampTime : float
        Seconds over which the motion ramps from rest

    '''

    def __init__(self, sea: Sea, kind: str = 'piston', rampTime: float = 0.0) -> None:
        if np.any(np.abs(np.angle(np.exp(1j * sea.direction))) > 1e-9):
            raise InvalidInputError('A single paddle makes long-crested waves travelling along +x.', parameterName = 'direction',
                                    value = float(np.max(np.abs(sea.direction))), validRange = '0')
        if not math.isfinite(sea.depth):
            raise InvalidInputError('A paddle needs a finite depth.', parameterName = 'depth', value = sea.depth,
                                    validRange = 'finite')
        self.sea, self.kind, self.rampTime = sea, kind, rampTime
        self.amplitudes = sea.amplitude / transferFunction(sea.wavenumber * sea.depth, kind)

    def displacement(self, t) -> np.ndarray:
        '''Paddle displacement at the still-water level [m] at times t [s].'''
        t = np.asarray(t, dtype = float)
        ramp, _ = smoothRamp(t, self.rampTime)
        return ramp * np.sum(self.amplitudes * np.sin(self.sea.omega * t[..., None] - self.sea.phase), axis = -1)

    def velocity(self, t) -> np.ndarray:
        '''Paddle velocity at the still-water level [m/s], the exact derivative of the displacement.'''
        t = np.asarray(t, dtype = float)
        ramp, rate = smoothRamp(t, self.rampTime)
        phase = self.sea.omega * t[..., None] - self.sea.phase
        motion = np.sum(self.amplitudes * np.sin(phase), axis = -1)
        speed = np.sum(self.amplitudes * self.sea.omega * np.cos(phase), axis = -1)
        return ramp * speed + rate * motion

class SolitaryPaddleMotion:

    '''

    Goring's (1978) piston for an exact solitary wave: the paddle moves with the wave's
    depth-averaged velocity where it stands,

        dX/dt = c eta(X - c (t - t_c)) / (d + eta),

    eta the exact potential flow solitary wave (`waveTheory.exactSolitarySurface`) of celerity c
    whose crest passes the paddle's rest position at t_c. The stroke is the wave's volume over the
    depth, and the paddle is fastest, c H / (d + H), as the crest passes it. Integrated once by an
    adaptive Runge-Kutta method to 1e-12 and held as a dense solution.

    Parameters:
    -----------
    height : float
        Crest height above still water H [m]
    depth : float
        Still-water depth at the paddle d [m]
    crestTime : float
        When the crest passes the paddle's rest position [s]

    '''

    def __init__(self, height: float, depth: float, crestTime: float = 0.0, gravity: float = constants.gravity) -> None:
        self.height, self.depth, self.crestTime, self.gravity = height, depth, crestTime, gravity
        self.celerity = waveTheory.exactSolitaryWaveSpeed(height, depth, gravity)
        wave = waveTheory.exactSolitaryWave(height / depth)
        self._profile = CubicSpline(wave.x * depth, wave.eta * depth)
        reach = float(wave.x[-1]) * depth
        # The whole wave passes the paddle between these times (past its reach eta is 1e-17 of the depth); it
        # passes the moving paddle at c - dX/dt >= c d / (d + H), so the two reaches take at most 2 reach (d + H) / (c d)
        self.startTime = crestTime - reach / self.celerity
        self.endTime = self.startTime + 2.2 * reach * (depth + height) / (self.celerity * depth)
        self.reach = reach
        solution = solve_ivp(lambda t, x: [self._speed(t, x[0])], (self.startTime, self.endTime), [0.0], method = 'DOP853',
                             rtol = 1e-12, atol = 1e-14 * depth, dense_output = True)
        self._solution = solution.sol
        self.stroke = float(solution.y[0, -1])
        self.volume = float(self._profile.integrate(-reach, reach))

    def _surface(self, relative: np.ndarray) -> np.ndarray:
        relative = np.asarray(relative, dtype = float)
        return np.where(np.abs(relative) < self.reach, self._profile(np.clip(relative, -self.reach, self.reach)), 0.0)

    def _speed(self, t, x) -> np.ndarray:
        eta = self._surface(x - self.celerity * (t - self.crestTime))
        return self.celerity * eta / (self.depth + eta)

    def displacement(self, t) -> np.ndarray:
        '''Paddle displacement [m] at times t [s]: 0 before the wave, the stroke after it.'''
        t = np.asarray(t, dtype = float)
        inside = np.clip(t, self.startTime, self.endTime)
        return np.where(t <= self.startTime, 0.0, np.where(t >= self.endTime, self.stroke, self._solution(inside.ravel())[0].reshape(t.shape)))

    def velocity(self, t) -> np.ndarray:
        '''Paddle velocity [m/s] at times t [s].'''
        t = np.asarray(t, dtype = float)
        return np.where((t > self.startTime) & (t < self.endTime), self._speed(t, self.displacement(t)), 0.0)

class ProgramPaddleMotion:

    '''

    A firing program (`seaStates.FiringProgram`) turned into one piston signal, the piston
    `distance` offshore of the program's reference point over the program's flat depth.

    Each solitary wave is Goring's paddle (`SolitaryPaddleMotion`), started so its crest reaches
    the reference point at the program's time, travelling at its own celerity; with `returnTime`
    the piston then returns its stroke over that many seconds along a cosine, which sends a small
    trough of the same volume after the wave. Each packet is the linear motion of its carrier
    (`LinearPaddleMotion` in effect), its crests leaving the paddle L / c before the program's
    times and its envelope L / c_g before.

    Parameters:
    -----------
    program : seaStates.FiringProgram
        The waves and the depth
    distance : float
        From the piston to the reference point [m]
    returnTime : float | None
        Seconds over which the piston returns after each solitary wave; None to stay forward

    '''

    def __init__(self, program: FiringProgram, distance: float, returnTime: float | None = None) -> None:
        self.program, self.distance, self.returnTime = program, distance, returnTime
        depth, g = program.depth, program.gravity
        self._solitary, self._packets = [], []
        for wave in program.waves:
            if wave.kind == 'solitary':
                speed = waveTheory.exactSolitaryWaveSpeed(wave.height, depth, g)
                self._solitary.append(SolitaryPaddleMotion(wave.height, depth, wave.time - distance / speed, g))
            else:
                omega = 2.0 * math.pi / wave.period
                k = float(waveTheory.dispersionWavenumber(omega, depth, g))
                celerity = omega / k
                groupSpeed = 0.5 * celerity * (1.0 + 2.0 * k * depth / math.sinh(2.0 * k * depth))
                amplitude = 0.5 * wave.height / float(waveTheory.pistonTransferFunction(k * depth))
                self._packets.append((wave, omega, amplitude, distance / celerity, distance / groupSpeed))

    def _packetEnvelope(self, wave, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        '''The program's packet envelope (`FiringProgram`) at the reference time t, and its rate.'''
        start, end = wave.time - wave.period, wave.time + (wave.count - 1) * wave.period
        rise = np.clip((t - start) / wave.period, 0.0, 1.0)
        fall = np.clip((end + wave.period - t) / wave.period, 0.0, 1.0)
        ramp = rise * fall
        rate = (np.where((t > start) & (t < start + wave.period), fall / wave.period, 0.0)
                - np.where((t > end) & (t < end + wave.period), rise / wave.period, 0.0))
        return 0.5 * (1.0 - np.cos(math.pi * ramp)), 0.5 * math.pi * np.sin(math.pi * ramp) * rate

    def _returnShape(self, t: np.ndarray, paddle: SolitaryPaddleMotion) -> tuple[np.ndarray, np.ndarray]:
        if self.returnTime is None:
            return np.zeros_like(t), np.zeros_like(t)
        share = np.clip((t - paddle.endTime) / self.returnTime, 0.0, 1.0)
        inside = (t > paddle.endTime) & (t < paddle.endTime + self.returnTime)
        return (paddle.stroke * 0.5 * (1.0 - np.cos(math.pi * share)),
                np.where(inside, paddle.stroke * 0.5 * math.pi / self.returnTime * np.sin(math.pi * share), 0.0))

    def displacement(self, t) -> np.ndarray:
        '''Piston displacement [m] at times t [s].'''
        t = np.asarray(t, dtype = float)
        total = np.zeros_like(t)
        for paddle in self._solitary:
            total += paddle.displacement(t) - self._returnShape(t, paddle)[0]
        for wave, omega, amplitude, phaseLag, groupLag in self._packets:
            envelope, _ = self._packetEnvelope(wave, t + groupLag)
            total += amplitude * envelope * np.sin(omega * (t + phaseLag - wave.time))
        return total

    def velocity(self, t) -> np.ndarray:
        '''Piston velocity [m/s] at times t [s].'''
        t = np.asarray(t, dtype = float)
        total = np.zeros_like(t)
        for paddle in self._solitary:
            total += paddle.velocity(t) - self._returnShape(t, paddle)[1]
        for wave, omega, amplitude, phaseLag, groupLag in self._packets:
            envelope, rate = self._packetEnvelope(wave, t + groupLag)
            phase = omega * (t + phaseLag - wave.time)
            total += amplitude * (rate * np.sin(phase) + envelope * omega * np.cos(phase))
        return total

#----------------------------------------------------------------------#
# -- Solitary Wave Initial Condition -- #
#----------------------------------------------------------------------#

def solitaryWaveVelocityField(x: np.ndarray, y: np.ndarray, height: float, depth: float, crestX: float,
                              bedElevation: np.ndarray) -> np.ndarray:

    '''

    The velocity of a first-order solitary wave at points (x, y), shape (N, 2) [m/s].

    The horizontal velocity is depth-uniform, u = c eta / (d + eta). The vertical velocity follows
    from continuity, du/dx + dw/dy = 0 with w = 0 on the bed:

        w = -(y - z_b) du/dx = -(y - z_b) c d eta' / (d + eta)^2

    At the free surface this equals -c d eta' / (d + eta), which is exactly the kinematic condition
    eta_t + u eta_x for a wave translating at c, so the surface starts moving with the wave.

    Parameters:
    -----------
    x, y : np.ndarray
        Point positions [m]
    height : float
        Wave height above still water H [m]
    depth : float
        Still water depth d [m]
    crestX : float
        Crest position [m]
    bedElevation : np.ndarray
        Bed elevation z_b under each point [m]

    '''

    celerity = waveTheory.solitaryWaveSpeed(height, depth)
    kappa = waveTheory.solitaryWaveDecay(height, depth)
    eta = waveTheory.solitaryWaveProfile(x, height, depth, crestX)
    etaSlope = -2.0 * kappa * eta * np.tanh(kappa * (x - crestX))

    u = celerity * eta / (depth + eta)
    w = -(y - bedElevation) * celerity * depth * etaSlope / (depth + eta)**2

    return np.column_stack([u, w])

def solitaryWaveFluid(bathymetry: Bathymetry, height: float, crestX: float, spacing: float) -> tuple[np.ndarray, np.ndarray]:

    '''

    Fluid particles under a solitary wave over a bed, and their velocities.

    Lattice points are kept from half a spacing above the bed up to the wave's free surface,
    SWL + eta(x); the boundary's first layer sits half a spacing below the bed, so the fluid starts
    one spacing from it. The depth that sets the wave's shape and speed is the still water depth at
    the crest, so the crest should sit over the flat part of the bed with the wave clear of the slope.

    Parameters:
    -----------
    bathymetry : Bathymetry
        The bed, with its still water level
    height : float
        Wave height above still water H [m]
    crestX : float
        Crest position [m]
    spacing : float
        Lattice spacing [m]

    Returns:
    --------
    tuple : (positions, velocities), each shaped (N, 2)

    '''

    depth = float(bathymetry.depth(crestX))
    swl = bathymetry.stillWaterLevel

    def inside(points: np.ndarray) -> np.ndarray:
        bed = bathymetry.elevation(points[:, 0])
        surface = swl + waveTheory.solitaryWaveProfile(points[:, 0], height, depth, crestX)
        # The tolerance keeps the lattice row exactly half a spacing above a flat bed
        return (points[:, 1] >= bed + (0.5 - 1e-9) * spacing) & (points[:, 1] < surface)

    lower = [bathymetry.startX, float(np.min(bathymetry.z))]
    upper = [bathymetry.endX, swl + height + spacing]
    positions = fillRegion(inside, lower, upper, spacing)

    velocities = solitaryWaveVelocityField(positions[:, 0], positions[:, 1], height, depth, crestX,
                                           bathymetry.elevation(positions[:, 0]))

    return positions, velocities

def exactSurfaceElevation(x: np.ndarray, height: float, depth: float, crestX: float) -> np.ndarray:

    '''

    The exact solitary wave's surface above still water at positions x [m], read as
    `waveTheory.exactSolitaryFlow` reads it (its third return) without evaluating the flow: along
    the conformal map's top level, and zero beyond the wave's interval.

    '''

    levelX, levelY, _, _ = waveTheory.exactSolitaryInterior(round(height / depth, 15))
    xq = (np.asarray(x, dtype = float) - crestX) / depth
    surface = np.interp(xq, levelX[-1], levelY[-1])
    still = (xq <= levelX[:, 0].max()) | (xq >= levelX[:, -1].min())

    return np.where(still, 0.0, surface) * depth

def exactSolitaryWaveFluid(bathymetry: Bathymetry, height: float, crestX: float, spacing: float,
                           bedFitted: bool = False, jitter: float = 0.0, seed: int = 1,
                           pack: Callable | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

    '''

    Fluid particles under the exact potential flow solitary wave over a bed, with their velocities
    and pressures (`waveTheory.exactSolitaryFlow`).

    Lattice points are kept from half a spacing above the bed up to the wave's free surface, as in
    `solitaryWaveFluid`; with `bedFitted`, the points of `sphParticles.bedFittedPoints` instead,
    whose lowest point sits half a spacing above the bed in every column, so the bed's pressure
    holds the water over a slope from the start. With `jitter`, every point then moves off its
    place at random (`sphParticles.jitterPoints`), reflected back into the water across the walls,
    the line half a spacing above the bed and the wave's surface; with `pack`, the points then
    move as it moves them (`sphPacking.packPoints`). The velocity is the fully
    nonlinear wave's, from its conformal map, and the pressure is unsteady Bernoulli's for a wave
    of permanent form, both at each particle's final place, so the water starts in the state the
    wave carries rather than settling into it from a hydrostatic one. The flow is that of a flat
    bed of the depth at the crest; the crest should sit over the flat part with the wave clear of
    any slope.

    Parameters:
    -----------
    bathymetry : Bathymetry
        The bed, with its still water level
    height : float
        Wave height above still water H [m]
    crestX : float
        Crest position [m]
    spacing : float
        Lattice spacing [m]
    bedFitted : bool
        Lay the particles in bed-fitted columns rather than on the square lattice
    jitter : float
        Largest random offset of each particle from its place along each axis, in spacings; zero
        for none
    seed : int
        Seed of the offsets
    pack : Callable | None
        Moves the laid points before the flow is evaluated: called with the points and the
        surface's elevation eta(x) [m], it returns the points' new places (`BreakingWave`'s
        `startPacking`); None leaves them

    Returns:
    --------
    tuple : positions and velocities, each shaped (N, 2) [m, m/s], and pressures over density,
        shape (N,) [m^2/s^2]

    '''

    depth = float(bathymetry.depth(crestX))
    level = bathymetry.stillWaterLevel

    def inside(points: np.ndarray) -> np.ndarray:
        bed = bathymetry.elevation(points[:, 0])
        _, _, surface = waveTheory.exactSolitaryFlow(points, height, depth, crestX, level)
        # The tolerance keeps the lattice row exactly half a spacing above a flat bed
        return (points[:, 1] >= bed + (0.5 - 1e-9) * spacing) & (points[:, 1] < level + surface)

    lower = [bathymetry.startX, float(np.min(bathymetry.z))]
    upper = [bathymetry.endX, level + height + spacing]
    if bedFitted:
        candidates = bedFittedPoints(lower, upper, spacing, bathymetry.elevation)
        positions = candidates[inside(candidates)]
    else:
        positions = fillRegion(inside, lower, upper, spacing)
    surface = lambda x: level + exactSurfaceElevation(x, height, depth, crestX)
    if jitter > 0.0:
        positions = jitterPoints(positions, spacing, jitter, seed, [bathymetry.startX], [bathymetry.endX],
                                 bathymetry.elevation, surface)
    if pack is not None:
        positions = pack(positions, surface)
    velocities, pressures, _ = waveTheory.exactSolitaryFlow(positions, height, depth, crestX, level)

    return positions, velocities, np.maximum(pressures, 0.0)

def exactSolitaryBoundaryPressure(bathymetry: Bathymetry, positions: np.ndarray, height: float, crestX: float,
                                  spacing: float, gravity: float = 9.80665) -> np.ndarray:

    '''

    The pressure over density each boundary particle starts with under the exact solitary wave
    [m^2/s^2], as `sphHandoff.boundaryPressure` sets it after a hand-off: that of the water at the
    nearest point half a spacing inside it (above the bed, or in from a wall), plus the hydrostatic
    increment down to the particle; zero where that point is above the surface.

    '''

    depth = float(bathymetry.depth(crestX))
    level = bathymetry.stillWaterLevel
    reference = np.column_stack([np.clip(positions[:, 0], bathymetry.startX + 0.5 * spacing,
                                         bathymetry.endX - 0.5 * spacing), positions[:, 1]])
    reference[:, 1] = np.maximum(reference[:, 1], bathymetry.elevation(reference[:, 0]) + 0.5 * spacing)
    _, pressure, surface = waveTheory.exactSolitaryFlow(reference, height, depth, crestX, level, gravity)
    wet = reference[:, 1] < level + surface

    return np.where(wet, np.maximum(pressure, 0.0) + gravity * (reference[:, 1] - positions[:, 1]), 0.0)

def exactFlowInChunks(points: np.ndarray, height: float, depth: float, crestX: float, stillWaterLevel: float,
                      gravity: float = 9.80665, chunk: int = 50000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

    '''

    `waveTheory.exactSolitaryFlow` over many points, a chunk at a time: each call holds every level
    of the wave's conformal map for every point it is given, about 3 kB a point.

    '''

    points = np.asarray(points, dtype = float)
    velocities, pressures, surface = np.zeros((len(points), 2)), np.zeros(len(points)), np.zeros(len(points))
    for start in range(0, len(points), chunk):
        part = slice(start, start + chunk)
        velocities[part], pressures[part], surface[part] = waveTheory.exactSolitaryFlow(
            points[part], height, depth, crestX, stillWaterLevel, gravity)

    return velocities, pressures, surface

def exactSolitaryWaveFluid3D(field: HeightField, height: float, depth: float, crestX: float, spacing: float,
                             floor: float | None = None, bedFitted: bool = False, jitter: float = 0.0,
                             seed: int = 1, pack: Callable | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

    '''

    Fluid particles under the exact potential flow solitary wave, its crest straight along y, over
    a 3D bed, with their velocities and pressures.

    The wave is `exactSolitaryWaveFluid`'s, the flow of a flat bed `depth` deep, the same in every
    vertical (x, z) plane. Lattice points inside the field's bounds are kept from half a spacing
    above the bed up to the wave's surface; with `bedFitted`, the points of
    `sphParticles.bedFittedPoints` instead, half a spacing above the bed in every column. With
    `jitter`, every point then moves off its place at random along x, y and z
    (`sphParticles.jitterPoints`), reflected back into the water across the side and end walls,
    the line half a spacing above the bed and the wave's surface; with `pack`, the points then move
    as it moves them (`sphPacking.packPoints`). Either way the flow is evaluated at each point's
    final place. The spanwise velocity is zero. Where the bed rises under the wave the flow
    does not meet the bed's slope, as in the boundary element model's exact start, which takes the
    same flat-bed wave over a slope.

    Parameters:
    -----------
    field : HeightField
        The bed, with its still water level and bounds
    height : float
        Wave height above still water H [m]
    depth : float
        Still water depth of the flat-bed wave [m]
    crestX : float
        Crest position [m]
    spacing : float
        Lattice spacing [m]
    floor : float | None
        The level the lattice's heights are counted from [m]; None for the bed's lowest point
    bedFitted : bool
        Lay the particles in bed-fitted columns rather than on the square lattice
    jitter : float
        Largest random offset of each particle from its place along each axis, in spacings; zero
        for none
    seed : int
        Seed of the offsets
    pack : Callable | None
        Moves the laid points before the flow is evaluated: called with the points and the
        surface's elevation eta(x, y) [m], it returns the points' new places (`BreakingWave3D`'s
        `startPacking`); None leaves them

    Returns:
    --------
    tuple : positions and velocities, each shaped (N, 3) [m, m/s], and pressures over density,
        shape (N,) [m^2/s^2]

    '''

    s, level = spacing, field.stillWaterLevel
    floor = field.lowestElevation() if floor is None else floor
    startX, endX, startY, endY = field.bounds

    if jitter > 0.0 or pack is not None:
        # Every point moves, so the flow is evaluated at each one rather than once per (x, z)
        upper = [endX, endY, level + height + s]
        if bedFitted:
            points = bedFittedPoints([startX, startY, floor], upper, s, field.elevation)
        else:
            points = latticePoints([startX, startY, floor], upper, s)
            # The tolerance keeps the lattice row exactly half a spacing above a flat bed
            points = points[points[:, 2] >= field.elevation(points[:, 0], points[:, 1]) + (0.5 - 1e-9) * s]
        points = points[points[:, 2] < level + exactSurfaceElevation(points[:, 0], height, depth, crestX)]
        surface = lambda x, y: level + exactSurfaceElevation(x, height, depth, crestX)
        points = jitterPoints(points, s, jitter, seed, [startX, startY], [endX, endY],
                              lambda x, y: np.maximum(field.elevation(x, y), floor), surface)
        if pack is not None:
            points = pack(points, surface)
        velocities, pressures, _ = exactFlowInChunks(points[:, [0, 2]], height, depth, crestX, level)
        flow = np.column_stack([velocities[:, 0], np.zeros(len(points)), velocities[:, 1]])
        return points, flow, np.maximum(pressures, 0.0)

    if bedFitted:
        # Each column's heights follow its own bed, so the flow is evaluated at every distinct
        # (x, z); over a bed flat across y the rows share theirs
        points = bedFittedPoints([startX, startY, floor], [endX, endY, level + height + s], s, field.elevation)
        planar, inverse = np.unique(points[:, [0, 2]], axis = 0, return_inverse = True)
        velocities, pressures, surface = exactFlowInChunks(planar, height, depth, crestX, level)
        inverse = inverse.reshape(-1)
        wet = points[:, 2] < level + surface[inverse]
        index = inverse[wet]
        flow = np.column_stack([velocities[index, 0], np.zeros(len(index)), velocities[index, 1]])
        return points[wet], flow, np.maximum(pressures[index], 0.0)

    # The flow on one (x, z) plane of the lattice, then that plane laid at every row across
    plane = latticePoints([startX, floor], [endX, level + height + s], s)
    velocities, pressures, surface = exactFlowInChunks(plane, height, depth, crestX, level)
    wet = plane[:, 1] < level + surface
    plane, velocities, pressures = plane[wet], velocities[wet], np.maximum(pressures[wet], 0.0)
    rows = np.arange(startY + 0.5 * s, endY, s)

    x, z = np.tile(plane[:, 0], rows.size), np.tile(plane[:, 1], rows.size)
    y = np.repeat(rows, len(plane))
    # The tolerance keeps the lattice row exactly half a spacing above a flat bed
    keep = z >= field.elevation(x, y) + (0.5 - 1e-9) * s
    count = len(plane)
    index = np.tile(np.arange(count), rows.size)[keep]
    positions = np.column_stack([x[keep], y[keep], z[keep]])
    flow = np.column_stack([velocities[index, 0], np.zeros(len(index)), velocities[index, 1]])

    return positions, flow, pressures[index]

def exactSolitaryBoundaryPressure3D(field: HeightField, positions: np.ndarray, height: float, depth: float,
                                    crestX: float, spacing: float, gravity: float = 9.80665) -> np.ndarray:

    '''

    The pressure over density each boundary particle of a 3D tank starts with under the exact
    solitary wave [m^2/s^2], by `exactSolitaryBoundaryPressure`'s rule: that of the water at the
    point half a spacing inside it (above the bed, and in from the walls), plus the hydrostatic
    increment down to the particle; zero where that point is above the surface.

    '''

    startX, endX, startY, endY = field.bounds
    level = field.stillWaterLevel
    referenceX = np.clip(positions[:, 0], startX + 0.5 * spacing, endX - 0.5 * spacing)
    referenceY = np.clip(positions[:, 1], startY + 0.5 * spacing, endY - 0.5 * spacing)
    referenceZ = np.maximum(positions[:, 2], field.elevation(referenceX, referenceY) + 0.5 * spacing)
    _, pressure, surface = exactFlowInChunks(np.column_stack([referenceX, referenceZ]), height, depth, crestX, level,
                                             gravity)
    wet = referenceZ < level + surface

    return np.where(wet, np.maximum(pressure, 0.0) + gravity * (referenceZ - positions[:, 2]), 0.0)
