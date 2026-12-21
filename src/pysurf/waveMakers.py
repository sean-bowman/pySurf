
# -- pySurf: Wave Makers -- #

'''

The ways a wave enters an SPH simulation, and leaves it.

    PistonWaveMaker     a moving wall: boundary particles on the offshore face oscillate
                        horizontally, with the stroke sized by Biesel's transfer function so the
                        generated wave has the requested height, and Madsen's second harmonic
                        added so it leaves without a free second harmonic
    paddle signals      the motion a piston or a flap hinged at the bed needs for a given sea:
                        `LinearPaddleMotion` for any long-crested `seaStates.Sea` (each component
                        through Biesel's transfer function), `RegularPaddleMotion` for a regular wave
                        with Madsen's second harmonic, `SolitaryPaddleMotion` for an exact
                        solitary wave (Goring's 1978 mass-flux paddle), `ProgramPaddleMotion` for a
                        surf pool's firing program
    Paddle              a paddle signal driving a bed's offshore wall in the solver, as a piston
                        or as a flap hinged at the bed, placed at every step from the host or on
                        the GPU; it can take in the waves that come back to it (`absorbing`)
    TowedBody           a rigid body of boundary particles towed along the channel (`TowMotion`),
                        such as the circular-arc bump `arcBodyPoints` lays on the bed, or lifted as a
                        block of the bed (`BlockBedMotion`), placed at every step from the host or on
                        the GPU
    PaddleModules       a piston split across a 3D channel's offshore wall into modules with signals
                        of their own, each a towed body; `snakeMotions` phases them as a snake and
                        `snakeAmplitude` gives the oblique wave linear theory expects of it
    DampingZone         a stretch of water whose horizontal velocity is damped, in front of a wall,
                        so the waves that reach it do not come back
    BlockBedMotion      a block of the bed beside the left wall rising or falling, as Hammack's
                        (1973) tsunami generator moved, for the boundary element model's moving bed
                        (`bemSolver.BemSolver.moveBed`) or a `TowedBody` of particles
    MovingPressure      a patch of pressure moving over the surface, Wu's (1987) shape, for the
                        boundary element model's surface pressure (`bemSolver.BemSolver.applyPressure`)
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
Hammack, J.L. (1973) -- A note on tsunamis: their generation and propagation in an ocean of uniform
    depth, J. Fluid Mech. 60(4), 769-799 (the block's two time histories, his eqs. 18 and 19).
Madsen, O.S. (1971) -- On the generation of long waves, J. Geophys. Res. 76(36), 8672-8683.
Schäffer, H.A. & Skourup, J. (1996) -- Active absorption of multidirectional waves, Proc. 25th Int.
    Conf. Coastal Engineering, 55-66 (the balance at an absorbing paddle).
Schäffer, H.A. & Klopman, G. (2000) -- Review of multidirectional active wave absorption methods,
    J. Waterway, Port, Coastal, Ocean Eng. 126(2), 88-97 (the long-wave absorption law at a piston,
    their eq. 1).
Domínguez, J.M. et al. (2022) -- DualSPHysics: from fluid dynamics to multiphysics problems, Comput.
    Particle Mech. 9, 867-895 (the same law in a particle model, their eq. 45).
Altomare, C., Domínguez, J.M., Crespo, A.J.C., González-Cao, J., Suzuki, T., Gómez-Gesteira, M. &
    Troch, P. (2017) -- Long-crested wave generation and absorption for SPH-based DualSPHysics model,
    Coastal Eng. 127, 37-54 (Madsen's second-order stroke in a particle model, their eq. 9).
Perić, R. & Abdel-Maksoud, M. (2018) -- Analytical prediction of reflection coefficients for wave
    absorbing layers in flow simulations of regular free-surface waves, Ocean Eng. 147, 132-147.
Dean, R.G. & Dalrymple, R.A. (1991) -- Water Wave Mechanics for Engineers and Scientists, ch. 6
    (wave makers, the snake) and ch. 11 (solitary waves).
Dalrymple, R.A. (1989) -- Directional wavemaker theory with sidewall reflection, J. Hydraulic Res.
Lee, S.-J., Yates, G.T. & Wu, T.Y. (1989) -- Experiments and analyses of upstream-advancing solitary
    waves generated by moving disturbances, J. Fluid Mech. 199, 569-593 (the towed bump).
Crespo, A.J.C., Gomez-Gesteira, M. & Dalrymple, R.A. (2007) -- Boundary conditions generated by
    dynamic particles in SPH methods, CMC 5(3), 173-184 (the towed body's particles).
Wu, T.Y. (1987) -- Generation of upstream advancing solitons by moving disturbances, J. Fluid Mech.
    184, 75-99 (the moving pressure, his eq. 18).

----------------------------------------------------------------------
                            Validation status
----------------------------------------------------------------------

tests/testWaveMakers.py checks the piston stroke against the shallow and deep limits of
`waveTheory.pistonTransferFunction`, and the paddle velocity against the derivative of its
displacement. It checks the second-order stroke against the condition it is built to meet: carried
through the transfer function at 2 omega, it radiates a free wave equal and opposite to the one
Madsen's eq. 26 gives a purely sinusoidal paddle, from kd = 0.49 to 2.08, across the change of sign.
The wave the stroke leaves in an SPH tank is measured below. It checks the solitary initial condition against its definition: the particles fill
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
(the exact solitary wave's solver stalls near H/d 0.7).

tests/testPaddle.py checks the solver's paddle against its construction: a piston's particles
stand at their rest places moved by the signal, a flap's turn rigidly about the hinge, and their
velocities match the central difference of their places. Over 1000 steps the device's paddle
matches the host's bit for bit, piston and flap. A paddle at rest at the bed's start runs bit for
bit as the plain wall, and one at rest ahead of the start moves still water no faster than the
plain wall does. A run taken up from the paddle's state at a checkpoint continues bit for bit.

The absorbing paddle is validated against linear theory in a resonant 2D tank with a vertical far
wall, 32 particles per depth, H/d = 0.05 (validation/waveMaker/absorption.py, 2026-12-03). With the
returning wave at full height, the wave leaving a piston stands at 0.978 of its target at kd = 0.5 by
the run without the continuity correction, where theory gives 0.983; a paddle that only follows its
signal sends out 4.1 times the target. With the correction the water overturns after about 11 periods
at kd = 0.5 and disturbs the paddle; the check's reading there is 0.916, inside its 10 percent, and
0.981 over periods 7 to 10. At kd = 1 it reads 0.931 against 0.953.

With a return time of ten periods (`returnTime`), the same tank's leaving wave stays within 0.7
point of the run without one at kd = 0.5 and 1.0 (validation/waveMaker/absorption.py, 2026-12-11).
`absorptionReflection`'s prediction for a return of a quarter period holds at kd = 0.5 (1.9 points)
and fails at kd = 1.0 (12 points against the 2 set), where the resonant tank turns sharply with the
phase of the share sent back; the return's effect on absorption at short times is not validated.
The correction's leak is checked step for step against the leaky integrator, and its settled
amplitude against the integrator's frequency response.

The damping zone is validated against linear theory in the same tank (validation/waveMaker/damping.py,
2026-12-03): 1.5 wavelengths of it reflect 0.18 percent at kd = 0.5 and 0.15 percent at kd = 1.0, where
theory gives 0.01, and the wave's height along the zone follows theory to the wall.
`dampingReflection` is checked against the zone cut into slices of constant damping within 2e-5, and
against the settings Perić and Abdel-Maksoud (2018) ran.

Madsen's stroke is validated against the exact steady wave in an SPH tank (validation/waveMaker/
secondHarmonic.py, 2026-12-04), at kd = 0.5 and H/d = 0.15 over 6 wavelengths: the second harmonic
varies by 9 percent of the exact wave's between 2 and 6 wavelengths from the piston, where a sinusoidal
piston's varies by 142 percent, and the free harmonic falls from 0.0127 to 0.0002 d. The beat length of
the sinusoidal piston's harmonics is 41.8 d, against 46.0 d by linear dispersion and 42.7 d with the
wave's own height in its wavenumber.

The absorbing piston's incident height is validated against Blenkinsopp and Chaplin's (2008) flume
(validation/waveMaker/reefTrain.py, 2026-12-05): 0.6 Hz waves of 75.5 mm in deep water, in 0.700 m of
water ahead of a 1:10 reef face that sends back about a sixth of each wave (kd = 1.21). Aimed at 68.9 mm
by linear shoaling, the piston makes 68.5 mm at 128 particles per depth and 68.4 mm at 256 over the last
four of 12 periods, against the flume's 68.4 mm (bound 5 percent). The same check's waves break 30 to 37
percent higher than the flume's breaker indices; the README records that failure with the breaking model.

tests/testTowedBody.py checks the towed body against its construction: the tow's displacement against
its velocity by central difference within 1e-7, continuous at the ramp's end; the circular-arc bump's
lattice points under its arc, taking exactly the cells the fluid gives up; the body's particles at their
rest places moved by the tow, from the host and on the device, which place them alike over a run.
tests/testPaddleModules.py checks the modules and the snake: `snakeAmplitude` falls to the 2D piston's for
a wave along the channel and for vanishing modules within 1e-12, the modules take every wall particle
once by their y, and each follows its own signal. A damping zone across a 3D channel (`axis` 1) damps
by y, and the device damps as the host does (tests/testPaddle.py).

The paddle modules are validated against linear snake wave maker theory (validation/movingGenerators,
2026-12-17): at 32 particles per depth, kd = 1.5 and H = 0.05 d, four modules in phase make the 2D
transfer function's wave within +0.79 percent (band 5), and sixteen modules as a snake at 30 degrees
make the oblique wave within +0.70 percent of `snakeAmplitude` (band 10) with a mirror wave of 0.02
percent of it (band 10); at 24 particles per depth +1.33 and +1.00 percent.

The towed body fails its validation as set against Lee, Yates and Wu's (1989) towed bump
(validation/movingGenerators, 2026-12-14): at 64 particles per depth the first precursor stands within
2.7 to 17.8 percent of the measured in the three transcritical cases at depth (b), where the bump is
0.1625 h0 high, and 24 to 45 percent low in the three at depth (a), 0.122 h0, against a band of 20
percent; from 64 to 128 particles per depth it moves by 3.3 percent or less.

A towed body is not watertight. The low bumps above took in at most two fluid particles at 64 per depth,
but a foil 0.8 h high towed at 1.49 sqrt(gh) (validation/movingGenerators/surfRanchFoil.py, 2026-12-20)
ends a 45 h tow with water worth about a fifth of its volume inside it, at 16 and at 24 particles per
depth. Its height was calibrated to a 0.6 h crest, and the crest fails its check against a free solitary
wave: 8.4 percent slow, and still growing.

A block of the bed lifted as a `TowedBody` passes its validation as set against Hammack's (1973)
tsunami generator (validation/particleGenerators/risingBed.py, 2026-12-21). At 64 particles per depth the
leading wave's peak over the block at the end wall stands 4.6 percent above his measured for the
impulsive motion and 2.4 percent above for the transitional (band 10). At the block's edge the check is a
cross-check: the peaks stand within 0.2 and 1.1 percent of the boundary element model's (band 5), and
both models miss Hammack's measured there, the particles by -12.6 and +11.2 percent. From 32 to 64
particles per depth the peaks move by 1.1 percent or less, from 64 to 128 by 0.7 percent or less, and at
most one particle of water enters the block. Every run brings the block's speed up over 0.4 sqrt(h/g)
(`rampTime`). tests/testTowedBody.py checks the ramped motion against the plain one half a ramp late, and
the lifted block on the host and the device.

`BlockBedMotion` is checked through the boundary element model's moving bed in
tests/testBemGenerators.py (see `bemSolver`'s validation status): the water it lifts against the
volume it displaces. Its wave in that model is validated against Hammack's (1973) linear theory and
fails as set against his measurements at the block's edge (validation/bemGenerators).

`MovingPressure` is validated through the same model against exact linear theory (the surface within
1.3 percent rms at F = 0.6 to 1.3, the lee wave within 0.1) and the nonlinear hydraulic limit (within
0.8 percent). At the critical speed the cross-check against Wu's forced KdV theory fails as set at
P = 0.1 rho g h, and both departures halve at P = 0.05 (validation/bemGenerators/movingPressure.py).

Not validated: the flap's absorption, absorption and damping in 3D, the wave a paddle makes at kd above
1 apart from that one incident height, irregular second-order generation, the towed body's precursors at
the deeper of the two depths, the wave of a tall body towed faster than sqrt(gh), and in the particle
model a block that falls, one that moves on the half-sine history, and one lifted in 3D.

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
from scipy.optimize import minimize_scalar

# Local imports
from pysurf import constants, waveTheory
from pysurf.bathymetry import Bathymetry, HeightField
from pysurf.errors import InvalidInputError
from pysurf.seaStates import FiringProgram, Sea
from pysurf.sphBoundaries import BedBoundary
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

def madsenStroke(height: float, kd: float, depth: float) -> float:

    '''

    The second-order piston stroke S2, peak to peak [m], that sends out no free second harmonic with a
    wave of `height` [m] (Madsen 1971, eq. 32):

        S2 = S H (3 / (4 sinh^2 kd) - n / 2) / (4 d n),    n = (1 + 2kd / sinh 2kd) / 2,

    S = H / (H/S)_Biesel. Negative past kd = 1.157, where it moves in antiphase. It is the stroke
    DualSPHysics uses, Altomare et al.'s (2017) eq. 9 with n m1 = tanh kd.

    '''

    stroke = height / float(waveTheory.pistonTransferFunction(kd))
    # Past kd = 25 the hyperbolic terms are zero to double precision
    inverseSinhSquared = 1.0 / math.sinh(kd)**2 if kd < 25.0 else 0.0
    groupRatio = 0.5 * (1.0 + 2.0 * kd / math.sinh(2.0 * kd)) if kd < 25.0 else 0.5

    return stroke * height * (0.75 * inverseSinhSquared - 0.5 * groupRatio) / (4.0 * depth * groupRatio)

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
    second-order wave does, a L^2 / d^3 < 4 pi^2 / 3 with a = H / 2 (Madsen's eq. 22), the limit
    H L^2 / d^3 < 8 pi^2 / 3 Altomare et al. (2017) give for the same stroke (their eq. 9).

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
            self._stroke2 = madsenStroke(config.waveHeight, kd, config.waterDepth)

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

def nearField(kd: np.ndarray, kind: str, distance: float = 0.0, modes: int = 200) -> np.ndarray:

    '''

    The surface a paddle holds up beside itself, over its displacement at the still-water level:
    the sum of linear theory's evanescent modes, in phase with the displacement, where the
    travelling wave is in phase with the velocity. Each mode kappa_j solves
    omega^2 = -g kappa_j tan(kappa_j d) and contributes the transfer function continued to
    k = -i kappa_j.

    Parameters:
    -----------
    kd : np.ndarray
        Wavenumber times depth of the travelling wave
    kind : str
        'piston' or 'flap'
    distance : float
        From the paddle's face, over the depth
    modes : int
        Evanescent modes summed; they fall off as 1 / j^3

    Returns:
    --------
    np.ndarray : Surface elevation over displacement

    '''

    kd = np.asarray(kd, dtype = float)[..., None]
    alpha = kd * np.tanh(kd)                                         # omega^2 d / g
    number = np.arange(1, modes + 1) * math.pi
    # q = j pi - atan(alpha / q) contracts by at most 1 / pi a pass
    q = np.broadcast_to(number - 0.25 * math.pi, np.broadcast_shapes(kd.shape, number.shape))
    for _ in range(40):
        q = number - np.arctan(alpha / q)
    size = 2.0 * q + np.sin(2.0 * q)
    match kind:
        case 'piston':
            terms = 4.0 * np.sin(q)**2 / size
        case 'flap':
            terms = 4.0 * np.sin(q) / q * (q * np.sin(q) + np.cos(q) - 1.0) / size
        case _:
            raise InvalidInputError(f'Unknown paddle {kind!r}.', parameterName = 'kind', value = kind,
                                    validRange = "'piston' or 'flap'")

    return np.sum(terms * np.exp(-q * distance), axis = -1)

def absorptionReflection(kd: np.ndarray, kind: str = 'piston', distance: float = 0.0,
                         returnTime: float | None = None, phase: bool = False) -> np.ndarray:

    '''

    The share of an arriving wave's amplitude that an absorbing `Paddle` sends back, by linear
    theory: the paddle moves at -G eta, eta the surface `distance` depths in front of it and G the
    long-wave gain: sqrt(g / d) for a piston (Schäffer and Klopman 2000, eq. 1), and twice that for
    a flap, pySurf's own step, since the paper treats the piston only. Schäffer and Skourup's (1996)
    balance of the arriving wave, its full reflection from the face and the paddle's own waves, with
    the near field, gives it in closed form.

    With a return time tau (`Paddle`'s `returnTime`), the correction X_c obeys dX_c/dt = -G eta -
    X_c / tau, so at frequency omega the paddle moves at -G f eta with f = i omega tau / (1 + i omega
    tau): the balance is the same with the gain G f.

    Parameters:
    -----------
    kd : np.ndarray
        Wavenumber times the depth at the paddle [-]
    kind : str
        'piston' or 'flap'
    distance : float
        Where the surface is read, in depths in front of the face [-]
    returnTime : float | None
        The return time tau over sqrt(d / g) [-]; None for none
    phase : bool
        Return the complex share, the wave sent back over the arriving wave at the face (e^{i omega
        t}), rather than its magnitude

    '''

    kd = np.asarray(kd, dtype = float)
    omega = np.sqrt(kd * np.tanh(kd))                                # over sqrt(g / d)
    gain = (2.0 if kind == 'flap' else 1.0) / omega
    if returnTime is not None:
        # The return's share of the correction at this frequency, e^{i omega t} as the balance takes it
        gain = gain * (1j * omega * returnTime / (1.0 + 1j * omega * returnTime))
    made = transferFunction(kd, kind)
    felt = made * np.exp(-1j * kd * distance) - 1j * nearField(kd, kind, distance)

    share = 1.0 - 2.0 * gain * made * np.cos(kd * distance) / (1.0 + gain * felt)

    return share if phase else np.abs(share)

def dampingReflection(length: float, strength: float, blend: Callable = np.square) -> float:

    '''

    The share of a wave's amplitude a damping zone in front of a wall sends back, by linear theory.

    The zone damps the horizontal velocity at strength omega blend(s), s the share of the zone
    behind the point. The vertical velocity is left alone, so the wave keeps its cosh(k z) profile
    over the whole depth, and the flow rate along the channel, Q, follows exactly

        Q'' + k^2 (1 + i strength blend) Q = 0

    (Perić and Abdel-Maksoud 2018), with Q = 0 at the wall. It depends on the zone's length over
    the wavelength and on strength alone, not on the depth.

    Parameters:
    -----------
    length : float
        The zone's length over the wavelength
    strength : float
        The damping rate at the wall over the wave's angular frequency
    blend : Callable
        The rate along the zone over its value at the wall, as a function of the share of the zone behind

    Returns:
    --------
    float : 1 for no damping

    '''

    reach = 2.0 * math.pi * length                                   # k x over the zone
    # From the wall back to the zone's start, where the flow is an arriving wave and its reflection
    solution = solve_ivp(lambda back, flow: [flow[1], -(1.0 + 1j * strength * blend(1.0 - back / reach)) * flow[0]],
                         (0.0, reach), [0.0 + 0.0j, 1.0 + 0.0j], method = 'DOP853', rtol = 1e-11, atol = 1e-13)
    flow, slope = solution.y[0, -1], -solution.y[1, -1]

    return float(abs((flow - slope / 1j) / (flow + slope / 1j)))

def dampingStrength(length: float) -> float:

    '''

    The strength at which a damping zone of `length` wavelengths reflects least (`dampingReflection`):
    the rate at the wall over the wave's angular frequency.

    '''

    strengths = np.logspace(-1.5, 2.0, 60)
    best = int(np.argmin([dampingReflection(length, strength) for strength in strengths]))
    low, high = strengths[max(best - 1, 0)], strengths[min(best + 1, strengths.size - 1)]
    found = minimize_scalar(lambda log: dampingReflection(length, math.exp(log)), bounds = (math.log(low), math.log(high)),
                            method = 'bounded')

    return math.exp(found.x)

@dataclass(frozen = True)
class DampingZone:

    '''

    A stretch of water whose horizontal velocity is damped, so the waves that reach the wall behind
    it do not come back: dv/dt = -rate v for the velocity's horizontal part, the rate rising as the
    square of the distance into the zone and holding its largest value past the end. The vertical
    velocity is left alone, so the surface settles as it does elsewhere (Perić and Abdel-Maksoud
    2018). The zone runs along the channel, or in 3D across it (`axis` 1), in front of a side wall.
    `WcsphSolver.attachDamping` applies it after each step's move, from the host or on the device.
    `dampingReflection` predicts what it sends back.

    Parameters:
    -----------
    startX : float
        Where the zone begins along its axis [m]
    endX : float
        Where its rate is largest [m]: past startX, or before it for a zone facing the other way
    rate : float
        The damping rate there [1/s]
    axis : int
        0 for a zone along the channel (x), 1 for one across a 3D channel (y)

    '''

    startX: float
    endX: float
    rate: float
    axis: int = 0

    def __post_init__(self) -> None:
        if self.startX == self.endX:
            raise InvalidInputError('A damping zone needs a length.', parameterName = 'endX', value = self.endX,
                                    validRange = 'apart from startX')
        if not self.rate > 0.0:
            raise InvalidInputError('A damping zone needs a rate above zero.', parameterName = 'rate', value = self.rate,
                                    validRange = '> 0')
        if self.axis not in (0, 1):
            raise InvalidInputError('A damping zone runs along x (0) or across in y (1).', parameterName = 'axis',
                                    value = self.axis, validRange = '0 or 1')

    @classmethod
    def forWave(cls, startX: float, endX: float, period: float, depth: float, gravity: float = constants.gravity,
                axis: int = 0) -> DampingZone:

        '''The zone that reflects a wave of `period` [s] over still-water `depth` [m] least, by linear theory.'''

        omega = 2.0 * math.pi / period
        wavelength = 2.0 * math.pi / float(waveTheory.dispersionWavenumber(omega, depth, gravity))

        return cls(startX, endX, dampingStrength(abs(endX - startX) / wavelength) * omega, axis)

    def rates(self, x: np.ndarray) -> np.ndarray:
        '''The damping rate [1/s] at places along the zone's axis [m].'''
        return self.rate * np.clip((np.asarray(x, dtype = float) - self.startX) / (self.endX - self.startX), 0.0, 1.0)**2

    def damp(self, particles: ParticleSystem, timeStep: float) -> None:
        '''Damp the fluid's horizontal velocities over `timeStep` [s], as the device does (`sphGpu.dampHorizontal`).'''
        fluid = particles.isFluid
        particles.velocities[fluid, :-1] *= np.exp(-timeStep * self.rates(particles.positions[fluid, self.axis]))[:, None]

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
        self._transfer = transferFunction(sea.wavenumber * sea.depth, kind)
        self.amplitudes = sea.amplitude / self._transfer
        self._nearField: tuple[float, np.ndarray] | None = None          # (distance, nearField there), kept between calls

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

    def faceElevation(self, t, distance: float = 0.0) -> np.ndarray:

        '''

        The surface [m] this motion makes `distance` [m] in front of the paddle at times t [s], by
        linear theory: each component's travelling wave and its near field. Under the ramp each
        component's wave follows the paddle's velocity as it does at full amplitude.

        '''

        if self._nearField is None or self._nearField[0] != distance:
            kd = self.sea.wavenumber * self.sea.depth
            self._nearField = (distance, nearField(kd, self.kind, distance / self.sea.depth))
        t = np.asarray(t, dtype = float)
        ramp, rate = smoothRamp(t, self.rampTime)
        phase = self.sea.omega * t[..., None] - self.sea.phase
        place = ramp[..., None] * self.amplitudes * np.sin(phase)
        # The velocity over omega, a quarter period ahead of the displacement
        pace = ramp[..., None] * self.amplitudes * np.cos(phase) + rate[..., None] * self.amplitudes * np.sin(phase) / self.sea.omega
        lag = self.sea.wavenumber * distance

        return np.sum(self._transfer * (pace * np.cos(lag) + place * np.sin(lag)) + self._nearField[1] * place, axis = -1)

class RegularPaddleMotion(LinearPaddleMotion):

    '''

    A piston's motion for a regular wave of `height` with Madsen's second-order stroke
    (`madsenStroke`), so the wave leaves without a free second harmonic:

        X(t) = [(S / 2) sin(omega t) + (S2 / 2) sin(2 omega t)] ramp(t)

    Without `secondOrder` it is `LinearPaddleMotion`'s, whose free second harmonic beats with the
    wave's own down the tank.

    Parameters:
    -----------
    height : float
        Wave height, crest to trough [m]
    period : float
        [s]
    depth : float
        Still-water depth at the paddle [m]
    rampTime : float
        Seconds over which the motion ramps from rest
    secondOrder : bool
        Add Madsen's stroke
    gravity : float
        [m/s^2]

    '''

    def __init__(self, height: float, period: float, depth: float, rampTime: float = 0.0, secondOrder: bool = True,
                 gravity: float = constants.gravity) -> None:

        super().__init__(Sea(1.0 / period, 0.5 * height, 0.0, 0.0, depth, gravity), 'piston', rampTime)
        omega, k = float(self.sea.omega[0]), float(self.sea.wavenumber[0])
        kd = k * depth
        self._omega, self._wavenumber = omega, k
        self.secondAmplitude = 0.5 * madsenStroke(height, kd, depth) if secondOrder else 0.0
        # The bound second harmonic of a Stokes wave of this height
        sigma = math.tanh(kd)
        self.boundSecond = 0.25 * k * height**2 * (3.0 - sigma**2) / (4.0 * sigma**3) if secondOrder else 0.0

    def displacement(self, t) -> np.ndarray:
        '''Piston displacement [m] at times t [s].'''
        t = np.asarray(t, dtype = float)
        ramp, _ = smoothRamp(t, self.rampTime)
        return super().displacement(t) + ramp * self.secondAmplitude * np.sin(2.0 * self._omega * t)

    def velocity(self, t) -> np.ndarray:
        '''Piston velocity [m/s] at times t [s], the exact derivative of the displacement.'''
        t = np.asarray(t, dtype = float)
        ramp, rate = smoothRamp(t, self.rampTime)
        phase = 2.0 * self._omega * t
        return super().velocity(t) + self.secondAmplitude * (ramp * 2.0 * self._omega * np.cos(phase) + rate * np.sin(phase))

    def faceElevation(self, t, distance: float = 0.0) -> np.ndarray:

        '''

        The surface [m] this motion makes `distance` [m] in front of the piston at times t [s]: the
        first-order wave with its near field, and the bound second harmonic of a Stokes wave of this
        height, which follows the ramp squared. The free second harmonic `secondOrder` takes out and
        the second-order near field are left out.

        '''

        t = np.asarray(t, dtype = float)
        ramp, _ = smoothRamp(t, self.rampTime)
        second = self.boundSecond * np.cos(2.0 * (self._wavenumber * distance - self._omega * t))

        return super().faceElevation(t, distance) + ramp**2 * second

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

    def faceElevation(self, t, distance: float = 0.0) -> np.ndarray:
        '''The wave's surface [m] `distance` [m] in front of the moving paddle at times t [s].'''
        t = np.asarray(t, dtype = float)
        return self._surface(self.displacement(t) + distance - self.celerity * (t - self.crestTime))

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

    def faceElevation(self, t, distance: float = 0.0) -> np.ndarray:

        '''

        The surface [m] the program makes `distance` [m] in front of the piston at times t [s]: each
        solitary wave's, each packet's by linear theory, and each return stroke's trough as a long
        wave's, U sqrt(d / g).

        '''

        t = np.asarray(t, dtype = float)
        depth, g = self.program.depth, self.program.gravity
        total = np.zeros_like(t)
        for paddle in self._solitary:
            total += paddle.faceElevation(t, distance) - self._returnShape(t, paddle)[1] * math.sqrt(depth / g)
        for wave, omega, amplitude, phaseLag, groupLag in self._packets:
            envelope, rate = self._packetEnvelope(wave, t + groupLag)
            phase = omega * (t + phaseLag - wave.time)
            place = amplitude * envelope * np.sin(phase)
            pace = amplitude * (envelope * np.cos(phase) + rate * np.sin(phase) / omega)
            k = float(waveTheory.dispersionWavenumber(omega, depth, g))
            made = float(waveTheory.pistonTransferFunction(k * depth))
            total += (made * (pace * math.cos(k * distance) + place * math.sin(k * distance))
                      + float(nearField(k * depth, 'piston', distance / depth)) * place)

        return total

#----------------------------------------------------------------------#
# -- Paddle in the Particle Model -- #
#----------------------------------------------------------------------#

class Paddle:

    '''

    A wave maker's paddle in the particle model: the offshore wall of a `BedBoundary`, its
    particles placed from a paddle signal (`LinearPaddleMotion`, `SolitaryPaddleMotion`,
    `ProgramPaddleMotion`, or anything with displacement(t) [m] and velocity(t) [m/s]).

    With `absorbing`, the paddle also takes in the waves that come back to it. Every step compares
    the surface at its face with the surface its signal should make there and moves the paddle by
    the difference, eta_r, at the velocity a long wave of that height has,

        u_c = -sqrt(g / d) eta_r

    for a piston (Schäffer and Klopman 2000, eq. 1; Domínguez et al. 2022, eq. 45). Altomare et al.'s
    (2017) eqs. 12 to 15 print the correction with the opposite sign; the absorption check measured
    this one. For a flap the paddle moves at twice that at the still-water level, since a flap's mean
    velocity is half its velocity there. That gain is pySurf's own step: Schäffer and Klopman treat
    the piston only, and the flap's absorption is not validated. The correction is integrated with no
    pull back toward the rest place by default, as in the validation runs of 12 to 18 periods. With
    `returnTime` tau it is pulled back as Schäffer and Klopman and Altomare et al. pull theirs, so a
    long run cannot walk the paddle away: dX_c/dt = u_c - X_c / tau, a leaky integration that leaves
    a wave of frequency omega the share omega tau / sqrt(1 + omega^2 tau^2) of its correction
    (`absorptionReflection` with its `returnTime`). A tau of 10 periods of the longest wave to absorb
    keeps 99.99 percent of that wave's correction and turns it by 0.9 degrees. The surface is
    read from the mass of the water column in front of the face, through a cubic B-spline window
    eight spacings wide that follows the face: the window's weights over a lattice sum to a
    constant, so the lattice leaves no ripple in the reading, and the still water's column at the
    start is the zero. A narrower window reads the settling of the first columns at the wall as a
    rise of the surface. `absorptionReflection` gives the share of an arriving wave the paddle still
    sends back: for a piston 2 percent at kd = 0.5 and 7 percent at kd = 1, read at the face itself,
    and rising with kd.

    The paddle is the offshore wall's particles above the bed. The wall's columns below the bed stay
    behind the bed's start, so the paddle's lowest row slides over the bed's layers one spacing
    above them, and the corner stays closed whichever way it moves; over a bed that is not flat
    under its travel, that row leaves a gap or cuts into the bed.

    A piston moves the paddle along the channel by the signal's displacement X(t). A flap turns it
    about a hinge where its face meets the bed, through the angle that moves the face X(t) at
    `armLength` above the hinge, theta = atan(X / armLength): Biesel's flap, with the arm the still
    water depth over the hinge. A particle at r from the hinge moves at omega (z', -x'), with
    omega = dtheta/dt = U armLength / (armLength^2 + X^2).

    Each particle is placed from its rest place, never stepped from its last, so the paddle cannot
    drift from its signal over a long run. A solver drives the paddle through
    `WcsphSolver.attachPaddle`: every step places it at the step's end, before the boundary is
    enforced, from the host or, on the GPU, by a device kernel, so the state stays on the device.
    The paddle also sets the boundary's face (`BedBoundary.wallX`, `wallSpeed`, `wallTilt`,
    `wallTurnRate`, `hingeZ`), which the enforcement reads.

    The rest face may lie ahead of the bed's start, at `restX`. A paddle that swings behind the
    bed's start leaves the corner under it without bed particles, so a paddle that retreats should
    rest at least its back stroke ahead of the start.

    Parameters:
    -----------
    boundary : BedBoundary
        The boundary whose offshore wall is the paddle
    particles : ParticleSystem
        The particles the boundary's sit among; the wall's move to the rest face, then to the
        signal's place at `time`
    motion : object
        The signal: displacement(t) [m] and velocity(t) [m/s], for a flap at `armLength` above the hinge
    kind : str
        'piston' or 'flap'
    restX : float | None
        The face's rest place along the channel [m]; the boundary's wall by default
    armLength : float | None
        A flap's height above the hinge at which the signal applies [m]; the still water depth
        over the hinge by default
    time : float
        The time to place the paddle at [s]
    absorbing : bool
        Take in the waves that come back to the paddle. The water must stand still in front of it
        when it is made, and the signal must give the surface it makes, faceElevation(t, distance) [m]
    returnTime : float | None
        The absorbing paddle's return time tau [s]: its correction is pulled back toward the rest
        place over tau; None integrates it freely
    gravity : float
        [m/s^2], for the absorption

    Raises:
    -------
    InvalidInputError : For an unknown kind, a boundary without an offshore wall, a rest face behind
        the bed's start, a flap's arm that is not positive, fluid behind the face at `time`, an
        absorbing paddle without water in front of it or whose signal has no faceElevation, or a
        return time that is not positive or is given to a paddle that does not absorb.

    '''

    columnWidth = 8                                                  # the water column's window [spacings]
    columnBits = 32                                                  # fixed-point bits of its sum

    def __init__(self, boundary: BedBoundary, particles: ParticleSystem, motion, kind: str = 'piston',
                 restX: float | None = None, armLength: float | None = None, time: float = 0.0,
                 absorbing: bool = False, gravity: float = constants.gravity, returnTime: float | None = None) -> None:

        if returnTime is not None and not (absorbing and float(returnTime) > 0.0):
            raise InvalidInputError('A return time must be positive, and only an absorbing paddle takes one.',
                                    parameterName = 'returnTime', value = returnTime, validRange = '> 0, with absorbing')
        if kind not in ('piston', 'flap'):
            raise InvalidInputError(f'Unknown paddle {kind!r}.', parameterName = 'kind', value = kind,
                                    validRange = "'piston' or 'flap'")
        if not isinstance(boundary, BedBoundary) or boundary.wallTop is None:
            raise InvalidInputError('A paddle drives the offshore wall of a BedBoundary; give the boundary a wallTop.',
                                    parameterName = 'boundary', value = type(boundary).__name__,
                                    validRange = 'a BedBoundary with a wallTop')
        bed = boundary.bathymetry
        restX = float(boundary.wallX) if restX is None else float(restX)
        if restX < bed.startX:
            raise InvalidInputError("The paddle's rest face lies behind the bed's start, which leaves its corner open.",
                                    parameterName = 'restX', value = restX, validRange = f'>= {bed.startX}')
        hingeZ = float(bed.elevation(restX))
        armLength = bed.stillWaterLevel - hingeZ if armLength is None else float(armLength)
        if kind == 'flap' and not armLength > 0.0:
            raise InvalidInputError("A flap's arm must be positive.", parameterName = 'armLength', value = armLength,
                                    validRange = '> 0')

        # The wall's particles above the bed, among those `BedBoundary.attachPiston` takes, moved to the rest face
        wall = ((~particles.isFluid) & (particles.positions[:, 0] < bed.startX - 0.25 * boundary.spacing)
                & (particles.positions[:, -1] > float(bed.elevation(bed.startX))))
        self.boundary, self.motion, self.kind = boundary, motion, kind
        self.restX, self.armLength = restX, armLength                    # [m]
        self.hingeX, self.hingeZ = restX, hingeZ                         # [m]
        self.indices = np.flatnonzero(wall)
        self.restPositions = particles.positions[self.indices].copy()
        self.restPositions[:, 0] += restX - boundary.wallX
        self.turning = (self.restPositions[:, -1] > hingeZ) if kind == 'flap' else np.zeros(self.indices.size, dtype = bool)
        self.time = float(time)                                          # [s], when the particles were last placed
        self._startAbsorption(None)

        # No fluid may start behind the face
        face = self.wallState(time)
        fluid = particles.positions[particles.isFluid]
        faceX = face['wallX'] + (fluid[:, -1] - hingeZ) * math.tan(face['tilt'])
        if np.any(fluid[:, 0] < faceX):
            raise InvalidInputError("Fluid lies behind the paddle's face.", parameterName = 'restX', value = restX,
                                    validRange = 'the fluid ahead of the face')
        self.place(particles, time)

        if absorbing:
            if not hasattr(motion, 'faceElevation'):
                raise InvalidInputError('An absorbing paddle needs the surface its signal makes.', parameterName = 'motion',
                                        value = type(motion).__name__, validRange = 'a signal with faceElevation(t, distance)')
            stillDepth = bed.stillWaterLevel - hingeZ
            stillColumn = self.columnMass(particles)
            if stillColumn <= 0.0:
                raise InvalidInputError('An absorbing paddle needs water in front of it.', parameterName = 'restX',
                                        value = restX, validRange = f'the face within {self.columnWidth} spacings of the fluid')
            # Schäffer and Klopman's (2000) eq. 1 at a piston's face: U = -sqrt(g / h) zeta
            gain = math.sqrt(gravity / stillDepth)
            if kind == 'flap':
                # pySurf's own step (the paper gives the piston only): the flap's mean velocity over
                # the depth is its velocity at the signal's height times d / (2 arm)
                gain *= 2.0 * armLength / stillDepth
            self._startAbsorption({'stillDepth': stillDepth, 'stillColumn': stillColumn, 'gain': gain,
                                   'correction': 0.0, 'correctionSpeed': 0.0,
                                   'returnTime': None if returnTime is None else float(returnTime)})

    @classmethod
    def fromState(cls, boundary: BedBoundary, motion, state: dict) -> Paddle:

        '''

        A paddle from its `state`, as a checkpoint holds it, driving `boundary` by `motion`: the
        particles are taken to stand where the state's time puts them, and the boundary's face is
        set to match.

        '''

        paddle = cls.__new__(cls)
        paddle.boundary, paddle.motion, paddle.kind = boundary, motion, state['kind']
        paddle.restX, paddle.armLength = float(state['restX']), float(state['armLength'])
        paddle.hingeX, paddle.hingeZ = float(state['hingeX']), float(state['hingeZ'])
        paddle.indices = np.array(state['indices'], dtype = np.intp)
        paddle.restPositions = np.array(state['restPositions'], dtype = float)
        paddle.turning = np.array(state['turning'], dtype = bool)
        paddle._startAbsorption(state['absorption'])
        paddle.markPlaced(float(state['time']))

        return paddle

    @property
    def state(self) -> dict:
        '''What a checkpoint holds to take the paddle up again (`fromState`): the signal is a setting, not state.'''
        return {'kind': self.kind, 'restX': self.restX, 'armLength': self.armLength, 'hingeX': self.hingeX,
                'hingeZ': self.hingeZ, 'indices': self.indices.copy(), 'restPositions': self.restPositions.copy(),
                'turning': self.turning.copy(), 'time': self.time, 'absorption': dict(self.absorption) if self.absorbing else None}

    @property
    def absorbing(self) -> bool:
        '''Whether the paddle takes in the waves that come back to it.'''
        return self.absorption is not None

    def _startAbsorption(self, absorption: dict | None) -> None:
        '''
        The absorption's state: the still water's depth [m] and column (`columnMass`) at the face,
        the gain [1/s], the paddle's correction to the signal [m] and its speed [m/s], and the
        return time [s] or None. None for a paddle that only follows its signal.
        '''
        self.absorption = dict(absorption) if absorption is not None else None
        self.measured = self.target = 0.0                                # [m], the surface at the face at the last step, and the signal's

    @property
    def gaugeDistance(self) -> float:
        '''How far in front of the face the surface is read [m]: the middle of the window.'''
        return 0.5 * self.columnWidth * self.boundary.spacing

    def columnMass(self, particles: ParticleSystem) -> float:

        '''

        The fluid's mass in the window in front of the face [kg], weighted by the window (a cubic
        B-spline `columnWidth` spacings wide, its edge on the face). The weights are summed in integers of
        2^-`columnBits` of a particle, which the device (`sphGpu.PairSums.columnMass`) can do in
        any order.

        '''

        fluid, boundary = particles.isFluid, self.boundary
        x, z = particles.positions[fluid, 0], particles.positions[fluid, -1]
        lean = math.tan(boundary.wallTilt) if boundary.wallTilt else 0.0
        away = np.abs((x - boundary.wallX - (z - self.hingeZ) * lean) / self.knotSpacing - 2.0)
        near = away < 2.0
        away = away[near]
        weights = np.where(away < 1.0, 2.0 / 3.0 - away * away + 0.5 * away**3, (2.0 - away)**3 / 6.0)
        unit = self.massUnit

        return float(np.sum(np.rint(weights * particles.masses[fluid][near] / unit * 2.0**self.columnBits).astype(np.int64))
                     * unit / 2.0**self.columnBits)

    @property
    def knotSpacing(self) -> float:
        '''A quarter of the water column's window [m].'''
        return 0.25 * self.columnWidth * self.boundary.spacing

    @property
    def massUnit(self) -> float:
        '''A mass near one particle's [kg], the unit of the column's sum.'''
        return constants.freshwaterDensity * self.boundary.spacing**self.restPositions.shape[1]

    def absorb(self, time: float, timeStep: float, columnMass: float) -> None:

        '''

        Set the paddle's correction for the step from `time` to `time + timeStep` [s] from the water
        column in front of the face at `time` (`columnMass` [kg]). The solver calls it once a step.

        '''

        absorption = self.absorption
        self.measured = absorption['stillDepth'] * (columnMass / absorption['stillColumn'] - 1.0)
        self.target = float(self.motion.faceElevation(time, self.gaugeDistance))
        speed = -absorption['gain'] * (self.measured - self.target)
        # Without a return time the correction is integrated freely; with one it leaks back toward
        # the rest place (see the class docstring). A checkpoint written before the option holds none.
        returnTime = absorption.get('returnTime')
        if returnTime is not None:
            speed -= absorption['correction'] / returnTime
        absorption['correctionSpeed'] = speed
        absorption['correction'] += speed * timeStep

    def wallState(self, time: float) -> dict:

        '''

        The face at `time`: where it meets the hinge's height along the channel (wallX [m]), how
        far the particles move along the channel (shift [m]), its speed along the channel (speed
        [m/s]), its tilt from the vertical (tilt [rad]) and its turn rate (turnRate [rad/s]).

        '''

        displacement = float(np.asarray(self.motion.displacement(time)))
        speed = float(np.asarray(self.motion.velocity(time)))
        if self.absorbing:
            displacement += self.absorption['correction']
            speed += self.absorption['correctionSpeed']
        if self.kind == 'piston':
            return {'wallX': self.restX + displacement, 'shift': displacement, 'speed': speed, 'tilt': 0.0,
                    'turnRate': 0.0}
        arm = self.armLength

        return {'wallX': self.restX, 'shift': 0.0, 'speed': 0.0, 'tilt': math.atan2(displacement, arm),
                'turnRate': speed * arm / (arm * arm + displacement * displacement)}

    def place(self, particles: ParticleSystem, time: float) -> None:

        '''Place the paddle's particles, and the boundary's face, where the signal puts them at `time`.'''

        wall = self.wallState(time)
        cosine, sine = math.cos(wall['tilt']), math.sin(wall['tilt'])
        rest, turning = self.restPositions, self.turning
        positions, velocities = rest.copy(), np.zeros_like(rest)
        if turning.any():
            # Turned about the hinge from rest, as the device kernel `sphGpu.placePaddle` does it
            rx, rz = rest[turning, 0] - self.hingeX, rest[turning, -1] - self.hingeZ
            dx = (cosine - 1.0) * rx + sine * rz
            dz = (cosine - 1.0) * rz - sine * rx
            positions[turning, 0] = rest[turning, 0] + dx
            positions[turning, -1] = rest[turning, -1] + dz
            velocities[turning, 0] = wall['turnRate'] * (rz + dz)
            velocities[turning, -1] = -wall['turnRate'] * (rx + dx)
        positions[:, 0] = positions[:, 0] + wall['shift']
        velocities[:, 0] = velocities[:, 0] + wall['speed']
        particles.positions[self.indices] = positions
        particles.velocities[self.indices] = velocities
        self._setFace(wall, time)

    def markPlaced(self, time: float) -> None:
        '''Take the particles to stand where `time` puts them, as the device placed them, and set the face to match.'''
        self._setFace(self.wallState(time), time)

    def _setFace(self, wall: dict, time: float) -> None:
        boundary = self.boundary
        boundary.wallX, boundary.wallSpeed = wall['wallX'], wall['speed']
        boundary.wallTilt, boundary.wallTurnRate, boundary.hingeZ = wall['tilt'], wall['turnRate'], self.hingeZ
        self.time = float(time)

#----------------------------------------------------------------------#
# -- Towed Bodies -- #
#----------------------------------------------------------------------#

class TowMotion:

    '''

    A tow along the channel: from rest to `speed` over `rampTime` by `smoothRamp`, then steady. The
    speed is U r(t), r = (1 - cos(pi t / T)) / 2, so the displacement is

        X(t) = U (t / 2 - T / (2 pi) sin(pi t / T))    for t < T,    U (t - T / 2) after,

    and the body's largest acceleration is U pi / (2 T).

    Parameters:
    -----------
    speed : float
        The steady speed U along the channel [m/s]; negative tows toward -x
    rampTime : float
        T [s]; zero starts the body impulsively

    '''

    def __init__(self, speed: float, rampTime: float = 0.0) -> None:

        if rampTime < 0.0:
            raise InvalidInputError('The ramp time cannot be negative.', parameterName = 'rampTime', value = rampTime,
                                    validRange = '>= 0')
        self.speed, self.rampTime = float(speed), float(rampTime)

    def displacement(self, t) -> np.ndarray:

        '''X(t) along the channel [m].'''

        t = np.maximum(np.asarray(t, dtype = float), 0.0)
        ramp = self.rampTime
        if ramp <= 0.0:
            return self.speed * t
        inside = 0.5 * t - ramp / (2.0 * math.pi) * np.sin(math.pi * np.minimum(t, ramp) / ramp)
        return self.speed * np.where(t < ramp, inside, t - 0.5 * ramp)

    def velocity(self, t) -> np.ndarray:

        '''U r(t) [m/s].'''

        share, _ = smoothRamp(np.maximum(np.asarray(t, dtype = float), 0.0), self.rampTime)
        return self.speed * share

def arcBodyPoints(chord: float, height: float, leadingX: float, bedZ: float, spacing: float) -> np.ndarray:

    '''

    The lattice points of a 2D bump on a flat bed: a circular arc of `chord` and `height` on a flat
    base, from x = `leadingX` to `leadingX` + `chord`, standing on the bed at z = `bedZ`: the
    centers under the arc of the square lattice whose cells start at (`leadingX`, `bedZ`). With
    `leadingX` a whole number of spacings from where the fluid's lattice starts, the body takes the
    cells the fluid gives up (`arcSurface`).

    Parameters:
    -----------
    chord, height : float
        The bump's chord and its height at midchord [m]
    leadingX : float
        Its edge at the smaller x [m]: the rear edge of a body towed toward +x
    bedZ : float
        The bed it stands on [m]
    spacing : float
        Lattice spacing [m]

    Returns:
    --------
    np.ndarray : the points, shape (N, 2) [m]

    '''

    if not (chord > 0.0 and 0.0 < height <= 0.5 * chord):
        raise InvalidInputError('A circular-arc bump needs a positive chord and a height up to half of it.',
                                parameterName = 'height', value = height, validRange = f'(0, {0.5 * chord}]')
    radius = (0.25 * chord**2 + height**2) / (2.0 * height)
    middle = leadingX + 0.5 * chord
    points = latticePoints([leadingX, bedZ], [leadingX + chord, bedZ + height], spacing)

    return points[points[:, 1] < bedZ - (radius - height) + np.sqrt(np.maximum(radius**2 - (points[:, 0] - middle)**2, 0.0))]

def arcSurface(x: np.ndarray, chord: float, height: float, leadingX: float, bedZ: float) -> np.ndarray:

    '''The top of `arcBodyPoints`'s bump over x [m]; the bed elsewhere.'''

    radius = (0.25 * chord**2 + height**2) / (2.0 * height)
    x = np.asarray(x, dtype = float)
    inside = (x > leadingX) & (x < leadingX + chord)
    top = bedZ - (radius - height) + np.sqrt(np.maximum(radius**2 - (x - leadingX - 0.5 * chord)**2, 0.0))

    return np.where(inside, np.maximum(top, bedZ), bedZ)

class TowedBody:

    '''

    A rigid body of boundary particles towed along the channel, or lifted as a block rising in the bed
    (`axis`, `BlockBedMotion`), as a dynamic boundary (Crespo et al. 2007): its particles take part in
    the density sum and carry the wall pressure the solver gives every boundary particle, and each step
    places them at their rest places moved by the tow, with the tow's velocity. They are placed from
    rest, never stepped from their last places, so the body cannot drift from its path. A solver drives the body through `WcsphSolver.attachBody`: from
    the host, or on the GPU by a device kernel (`sphGpu.placeBodies`), so the state stays on the
    device.

    The body moves along one axis. The extrapolated wall pressure the breaking runs use
    (`sphSolver.extrapolatedWallPressure`, Adami et al. 2012, eq. 27) leaves out the wall's own
    acceleration, so while the tow ramps up the body's pressure is short by rho a . r; at steady
    speed the term is zero. Nothing guards the body against fluid driven through its particles, and a
    tall, fast body lets it in (the module's docstring has the figures); a validation run counts the
    fluid inside it.

    Parameters:
    -----------
    particles : ParticleSystem
        The particles the body's sit among
    indices : np.ndarray
        The body's boundary particles, shape (M,)
    motion : object
        The tow: displacement(t) [m] and velocity(t) [m/s] along `axis`, such as `TowMotion`
    time : float
        The time to place the body at [s]
    axis : int
        0 along the channel; the last axis, 1 in 2D and 2 in 3D, is the vertical

    Raises:
    -------
    InvalidInputError : If an index is out of range or names a fluid particle, or the particles have no such axis.

    '''

    def __init__(self, particles: ParticleSystem, indices: np.ndarray, motion, time: float = 0.0, axis: int = 0) -> None:

        indices = np.asarray(indices, dtype = int)
        if indices.size == 0 or indices.min() < 0 or indices.max() >= particles.positions.shape[0]:
            raise InvalidInputError("The body's indices must name particles.", parameterName = 'indices',
                                    value = indices.size, validRange = f'0 to {particles.positions.shape[0] - 1}')
        if np.any(particles.isFluid[indices]):
            raise InvalidInputError('A towed body is made of boundary particles, not fluid.', parameterName = 'indices',
                                    value = int(np.count_nonzero(particles.isFluid[indices])), validRange = 'boundary particles')
        if not 0 <= axis < particles.positions.shape[1]:
            raise InvalidInputError('A body moves along one of the particles\' axes.', parameterName = 'axis', value = axis,
                                    validRange = f'0 to {particles.positions.shape[1] - 1}')
        self.indices, self.motion, self.axis = indices, motion, int(axis)
        # The rest places are where the particles stand when the tow's displacement is zero
        self.restPositions = particles.positions[indices].copy()
        self.restPositions[:, self.axis] -= float(motion.displacement(time))
        self.time = float(time)
        self.place(particles, time)

    def state(self, time: float) -> tuple[float, float]:

        '''The tow's displacement [m] and speed [m/s] along the body's axis at `time`.'''

        return float(self.motion.displacement(time)), float(self.motion.velocity(time))

    def place(self, particles: ParticleSystem, time: float) -> None:

        '''Place the body's particles where the tow puts them at `time`, with its velocity.'''

        shift, speed = self.state(time)
        positions = self.restPositions.copy()
        positions[:, self.axis] += shift
        velocities = np.zeros_like(positions)
        velocities[:, self.axis] = speed
        particles.positions[self.indices] = positions
        particles.velocities[self.indices] = velocities
        self.time = float(time)

    def markPlaced(self, time: float) -> None:
        '''Take the particles to stand where `time` puts them, as the device placed them.'''
        self.time = float(time)

class PaddleModules:

    '''

    A piston split across a 3D channel's offshore wall into modules of equal width, each driven by
    its own signal: the modular wave makers of surf pools and multidirectional basins. Module j holds
    the wall's particles with j b <= y < (j + 1) b, b = width / count, and is a `TowedBody` whose tow
    is its signal (displacement(t) [m] and velocity(t) [m/s], such as `LinearPaddleMotion`), so the
    solver places every module each step, from the host or on the GPU, through `attach`.

    The modules are the offshore wall's particles above the bed, as `Paddle` takes them, moved to
    `restX` ahead of the bed's start; the wall's columns below the bed stay behind the start, so each
    module's lowest row slides over the bed's layers one spacing above them. The boundary's offshore
    face stays at the bed's start, behind every module's travel when `restX` lies at least the
    largest back stroke ahead of it, so the enforcement's fallback never meets a module; as for any
    towed body, nothing guards a module against fluid driven through it.

    Parameters:
    -----------
    boundary : BedBoundary
        A 3D boundary with an offshore wall (`wallTop`) and a width
    particles : ParticleSystem
        The particles the boundary's sit among
    motions : list
        One signal per module, in order of y
    restX : float
        The modules' rest face along the channel [m]
    time : float
        The time to place the modules at [s]

    Raises:
    -------
    InvalidInputError : For a boundary that is not a 3D bed with an offshore wall, no signals, a rest
        face behind the bed's start, or fluid behind the rest face.

    '''

    def __init__(self, boundary: BedBoundary, particles: ParticleSystem, motions: list, restX: float,
                 time: float = 0.0) -> None:

        if not isinstance(boundary, BedBoundary) or boundary.wallTop is None or boundary.width is None:
            raise InvalidInputError('Paddle modules drive the offshore wall of a 3D BedBoundary; give it a wallTop and a width.',
                                    parameterName = 'boundary', value = type(boundary).__name__,
                                    validRange = 'a 3D BedBoundary with a wallTop')
        if not motions:
            raise InvalidInputError('Paddle modules need a signal each.', parameterName = 'motions', value = 0, validRange = '>= 1')
        bed = boundary.bathymetry
        if restX < bed.startX:
            raise InvalidInputError("The modules' rest face lies behind the bed's start.", parameterName = 'restX', value = restX,
                                    validRange = f'>= {bed.startX}')
        fluid = particles.positions[particles.isFluid]
        if np.any(fluid[:, 0] < restX):
            raise InvalidInputError("Fluid lies behind the modules' rest face.", parameterName = 'restX', value = restX,
                                    validRange = 'the fluid ahead of the face')

        # The wall's particles above the bed, among those `Paddle` takes, moved to the rest face
        positions = particles.positions
        wall = ((~particles.isFluid) & (positions[:, 0] < bed.startX - 0.25 * boundary.spacing)
                & (positions[:, -1] > float(bed.elevation(bed.startX))))
        indices = np.flatnonzero(wall)
        positions[indices, 0] += restX - boundary.wallX
        self.boundary, self.restX, self.count = boundary, float(restX), len(motions)
        self.moduleWidth = boundary.width / self.count                         # [m]
        module = np.clip(np.floor(positions[indices, 1] / self.moduleWidth).astype(int), 0, self.count - 1)
        self.bodies = [TowedBody(particles, indices[module == j], motion, time) for j, motion in enumerate(motions)]

    def attach(self, solver) -> None:

        '''Attach every module to the solver (`WcsphSolver.attachBody`).'''

        for body in self.bodies:
            solver.attachBody(body)

def snakeMotions(height: float, period: float, depth: float, angle: float, width: float, count: int,
                 rampTime: float = 0.0, gravity: float = constants.gravity) -> list:

    '''

    The piston signals of `count` modules across a channel `width` wide that make an oblique regular
    wave of `height` travelling at `angle` from +x: a snake, module j moving as

        X_j(t) = (S / 2) sin(omega t - k_y y_j),    y_j = (j + 1/2) b,    k_y = k sin(angle),

    with the stroke S that `snakeAmplitude` gives the height. In a channel periodic across `width`
    the oblique wave fits only if k_y width is a whole multiple of 2 pi.

    Parameters:
    -----------
    height : float
        H of the oblique wave [m]
    period : float
        [s]
    depth : float
        [m]
    angle : float
        The wave's direction from +x [rad]
    width : float
        The channel's width [m]
    count : int
        Modules across it
    rampTime : float
        Seconds over which the modules ramp from rest

    Returns:
    --------
    list : `LinearPaddleMotion`s, one per module

    '''

    omega = 2.0 * math.pi / period
    kd = float(waveTheory.dispersionWavenumber(omega, depth, gravity)) * depth
    moduleWidth = width / count
    stroke = height / (2.0 * snakeAmplitude(1.0, kd, angle, moduleWidth / depth))
    # LinearPaddleMotion moves a/TF: the sea's amplitude a = (S / 2) TF gives the half stroke S / 2
    amplitude = 0.5 * stroke * float(transferFunction(kd, 'piston'))
    wavenumber = kd / depth

    return [LinearPaddleMotion(Sea(1.0 / period, amplitude, wavenumber * math.sin(angle) * (j + 0.5) * moduleWidth, 0.0,
                                   depth, gravity), 'piston', rampTime = rampTime) for j in range(count)]

def snakeAmplitude(stroke: float, kd: float, angle: float, moduleWidth: float) -> float:

    '''

    The amplitude of the oblique wave a snake of pistons makes, by linear theory (Dean and Dalrymple
    1991, ch. 6; Dalrymple 1989):

        a = (S / 2) TF(kd) sinc(k_y b / 2) / cos(angle),    k_y = k sin(angle),

    TF the 2D piston's H/S. The wave's potential matches the face's velocity in its progressive mode;
    the mode's flux through the face runs as k_x = k cos(angle), so a wave at an angle needs less
    stroke for its height, and modules of width b hold the snake's displacement constant over each,
    which keeps sinc(k_y b / 2) of its sinusoid.

    Parameters:
    -----------
    stroke : float
        S, the module's full stroke [m]
    kd : float
        The wave's kd
    angle : float
        Its direction from +x [rad]
    moduleWidth : float
        b over the depth, b / d

    Returns:
    --------
    float : a [m], in the stroke's units

    '''

    half = 0.5 * kd * math.sin(angle) * moduleWidth
    sinc = math.sin(half) / half if half != 0.0 else 1.0

    return 0.5 * stroke * float(transferFunction(kd, 'piston')) * sinc / math.cos(angle)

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

#----------------------------------------------------------------------#
# -- Boundary Element Generators -- #
#----------------------------------------------------------------------#

class BlockBedMotion:

    '''

    A block of the bed, from the left wall to `halfWidth` beyond it, moving vertically as one piece:
    Hammack's (1973) tsunami generator, whose block stood against the tank's end wall, the plane of
    symmetry of a block twice as wide. Two time histories, his eqs. 18 and 19:

        exponential     zeta(t) = zeta_0 (1 - exp(-alpha t)),    alpha = 1.11 / t_c
        halfSine        zeta(t) = zeta_0 (1 - cos(pi t / t_c)) / 2 until t_c, zeta_0 after

    t_c is his characteristic time: where the exponential motion has covered two thirds of zeta_0,
    and the whole length of the half-sine one.

    The exponential motion starts at its full speed. Water as compressible as the particle model's takes
    that as a blow of rho c v, so `rampTime` can bring the speed up linearly over a first stretch: the
    motion runs on s(t) = t^2 / (2 rampTime) up to t = rampTime and on t - rampTime / 2 after it, the same
    motion half a ramp late. A ramp of 4 h / c, the period of the depth's lowest sound mode, leaves that
    mode at rest.

    `bemSolver.BemSolver.moveBed` calls it with the bed's nodes at rest and a time; it returns the
    bed's nodes and velocities then. The block's top stands zeta above its rest and moves at
    zeta'; once it stands out of the bed, its edge is a vertical face from the top's corner to the
    bed beyond, cut at about the bed's spacing there. The face slides along itself and carries no
    flux, and its foot stays still with the bed beyond it. A falling block opens the face below
    the bed.

    Parameters:
    -----------
    halfWidth : float
        b, the block's width from the left wall [m]
    rise : float
        zeta_0, its total displacement, positive up [m]
    characteristicTime : float
        t_c [s]
    history : str
        'exponential' or 'halfSine'
    rampTime : float
        The stretch over which the speed comes up [s]; zero for none

    Raises:
    -------
    InvalidInputError : For a width or characteristic time that is not positive, a negative ramp, or
        another history.

    '''

    def __init__(self, halfWidth: float, rise: float, characteristicTime: float, history: str = 'exponential',
                 rampTime: float = 0.0) -> None:

        if halfWidth <= 0.0:
            raise InvalidInputError("The block's width must be positive.", parameterName = 'halfWidth', value = halfWidth,
                                    validRange = '> 0')
        if characteristicTime <= 0.0:
            raise InvalidInputError('The characteristic time must be positive.', parameterName = 'characteristicTime',
                                    value = characteristicTime, validRange = '> 0')
        if history not in ('exponential', 'halfSine'):
            raise InvalidInputError('The block moves on an exponential or a half-sine history.', parameterName = 'history',
                                    value = history, validRange = "'exponential' or 'halfSine'")
        if rampTime < 0.0:
            raise InvalidInputError('The ramp cannot be negative.', parameterName = 'rampTime', value = rampTime, validRange = '>= 0')
        self.halfWidth, self.rise = float(halfWidth), float(rise)             # [m]
        self.rampTime = float(rampTime)                                       # [s]
        self.characteristicTime, self.history = float(characteristicTime), history  # [s]

    def _ramped(self, t: float) -> tuple[float, float]:
        '''s(t), the time the ramped motion runs on [s], and its rate.'''
        if self.rampTime == 0.0 or t <= 0.0:
            return t, 1.0
        if t < self.rampTime:
            return 0.5 * t**2 / self.rampTime, t / self.rampTime
        return t - 0.5 * self.rampTime, 1.0

    def displacement(self, t: float) -> float:
        '''zeta(t), the block's rise above its rest [m]; zero before the motion starts at t = 0.'''
        if t <= 0.0:
            return 0.0
        t, _ = self._ramped(t)
        if self.history == 'exponential':
            return self.rise * -math.expm1(-1.11 * t / self.characteristicTime)
        return self.rise * (0.5 * (1.0 - math.cos(math.pi * min(t, self.characteristicTime) / self.characteristicTime)))

    def velocity(self, t: float) -> float:
        '''zeta'(t) [m/s]; the exponential history starts at its full speed, as Hammack's eq. 18 does, unless ramped.'''
        if t < 0.0:
            return 0.0
        if self.rampTime > 0.0 and t == 0.0:
            return 0.0
        t, rate = self._ramped(t)
        alpha = 1.11 / self.characteristicTime
        if self.history == 'exponential':
            return rate * self.rise * alpha * math.exp(-alpha * t)
        if t >= self.characteristicTime:
            return 0.0
        return rate * self.rise * 0.5 * math.pi / self.characteristicTime * math.sin(math.pi * t / self.characteristicTime)

    def displacedArea(self, t: float) -> float:
        '''The water the block has pushed up at time t, per unit width: b zeta(t) [m^2].'''
        return self.halfWidth * self.displacement(t)

    def __call__(self, restBed: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray]:

        '''

        The bed's nodes from the left wall to the right and their velocities at time t [s], given its
        nodes at rest.

        Raises:
        -------
        InvalidInputError : If the block reaches the right wall.

        '''

        restBed = np.asarray(restBed, dtype = float)
        edge = restBed[0, 0] + self.halfWidth                                  # [m]
        if edge >= restBed[-1, 0]:
            raise InvalidInputError('The block reaches the right wall.', parameterName = 'halfWidth',
                                    value = self.halfWidth, validRange = f'< {restBed[-1, 0] - restBed[0, 0]}')
        zeta, speed = self.displacement(t), self.velocity(t)
        tolerance = 1e-9 * (restBed[-1, 0] - restBed[0, 0])
        edgeZ = float(np.interp(edge, restBed[:, 0], restBed[:, 1]))
        inside, beyond = restBed[restBed[:, 0] < edge - tolerance], restBed[restBed[:, 0] > edge + tolerance]
        top = np.vstack([inside, [[edge, edgeZ]]])
        top[:, 1] += zeta
        spacing = float(min(edge - inside[-1, 0], beyond[0, 0] - edge))

        # The edge's face, from the top's corner to its foot on the bed beyond, at about the bed's
        # spacing; until the block stands out of the bed the foot is a second node on the corner, so
        # the flux jumps there (`bemSolver.solveBoundary` joins the pair)
        if abs(zeta) <= 1e-6 * spacing:
            nodes = np.vstack([top, top[-1:], beyond])
            velocity = np.zeros_like(nodes)
            velocity[:len(top), 1] = speed
            return nodes, velocity
        count = max(1, int(math.ceil(abs(zeta) / spacing)))
        faceZ = edgeZ + zeta * (1.0 - np.arange(1, count + 1) / count)
        face = np.column_stack([np.full(count, edge), faceZ])
        nodes = np.vstack([top, face, beyond])
        velocity = np.zeros_like(nodes)
        velocity[:len(top), 1] = speed

        return nodes, velocity

class MovingPressure:

    '''

    A patch of pressure that appears on the surface at t = 0 and moves at a steady speed from then
    on, Wu's (1987) eq. 18 about its center:

        p(x, t) = (P / 2) (1 + cos(2 pi s / L)),    s = x - x_0 - U t,    |s| <= L / 2,

    and zero outside it and before t = 0. `bemSolver.BemSolver.applyPressure` takes the object
    itself: called with the surface's nodes and a time, it returns the pressure at each node. Moving
    near sqrt(gh) the patch sheds solitary waves ahead of itself; slower, it trails a lee wave.

    Parameters:
    -----------
    amplitude : float
        P, the pressure at the patch's center, gauge; negative for suction [Pa]
    length : float
        L, the patch's whole length [m]
    speed : float
        U, positive toward +x [m/s]
    startX : float
        x_0, the center's place at t = 0 [m]

    Raises:
    -------
    InvalidInputError : For a length that is not positive.

    '''

    def __init__(self, amplitude: float, length: float, speed: float, startX: float) -> None:

        if length <= 0.0:
            raise InvalidInputError('The patch needs a positive length.', parameterName = 'length', value = length,
                                    validRange = '> 0')
        self.amplitude = float(amplitude)                                      # [Pa]
        self.length, self.startX = float(length), float(startX)                # [m]
        self.speed = float(speed)                                              # [m/s]

    def center(self, t: float) -> float:
        '''Where the patch's center stands at time t [m].'''
        return self.startX + self.speed * max(t, 0.0)

    def pressure(self, x: np.ndarray, t: float) -> np.ndarray:
        '''The pressure at x [m] and time t [s], gauge [Pa].'''
        offset = np.asarray(x, dtype = float) - self.center(t)
        inside = (np.abs(offset) < 0.5 * self.length) & (t >= 0.0)
        return np.where(inside, 0.5 * self.amplitude * (1.0 + np.cos(2.0 * math.pi * offset / self.length)), 0.0)

    def __call__(self, surface: np.ndarray, t: float) -> np.ndarray:
        '''The pressure at the surface's nodes, shape (N, 2) [m], at time t [s]: shape (N,) [Pa].'''
        return self.pressure(np.asarray(surface, dtype = float)[:, 0], t)

    def drag(self, surface: np.ndarray, t: float) -> float:

        '''

        The force the water puts on the patch against +x, per unit width [N/m]: the integral of
        p dz along the surface, positive when the water stands higher ahead of a patch that pushes
        down. The surface is splined in arc length and summed on points a hundredth of the patch
        apart.

        '''

        surface = np.asarray(surface, dtype = float)
        near = np.flatnonzero(np.abs(surface[:, 0] - self.center(t)) < 0.5 * self.length)
        if len(near) == 0:
            return 0.0
        nodes = surface[max(0, near[0] - 4):near[-1] + 5]
        arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(nodes, axis = 0).T))])
        fine = np.linspace(0.0, arc[-1], max(200, int(100.0 * arc[-1] / self.length)) + 1)
        x, z = CubicSpline(arc, nodes[:, 0])(fine), CubicSpline(arc, nodes[:, 1])(fine)
        pressure = self.pressure(x, t)

        return float(np.sum(0.5 * (pressure[1:] + pressure[:-1]) * np.diff(z)))
