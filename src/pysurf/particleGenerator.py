# -- pySurf: Pneumatic Generator in the Particle Model -- #

'''

A pneumatic wave generator's air network (`airNetwork`: fan, plenum, valves, chambers) over water made of
particles (`sphSolver`), which goes on past an overturning surface and sheds the eddies the boundary
element model (`coupledGenerator`) leaves out.

    ChamberTanks         tanks of still water side by side in one solver, each with a chamber behind a lip
    ParticleGenerator    the network over the tanks' chambers, a pressure source for
                         `WcsphSolver.attachSurfacePressure`, with `coupledGenerator`'s energy ledger

----------------------------------------------------------------------
                                The tanks
----------------------------------------------------------------------

Each tank is a two-dimensional slice of the pool, `bemChamber.ChamberGeometry` turned round: the
chamber's back wall on the left, the lip, then the sea. A row of them shares one bed and one solver, so
every chamber's water takes the same steps. The walls are twelve particles thick and the lip at least six, the support of the scheme's kernel, so no water feels another tank's or the other side of its
lip. As in `coupledGenerator`, the slices share the air and exchange no water.

Every face stands on the particles' lattice: the spacing divides the depth, the draft, the lip's
thickness, and the chamber's and the sea's lengths.

----------------------------------------------------------------------
                               The coupling
----------------------------------------------------------------------

The air's volume in a chamber is V = V_0 - W (M - M_0) / rho_0, with M the mass of the water between the
back wall and the line under the lip's center, M_0 that mass at rest and W the chamber's width. The mass
only changes as water crosses the line, so the water's slight compression under the pressure does not
move the air. One step of the water, dt, goes:

    1. the chambers' gauge pressures at the step's start press on their water (`surfacePressure`);
    2. the water takes its step, and its mass in each chamber gives the air's volume at the step's end;
    3. the air's masses are integrated over the step with each volume linear in time between its two
       known ends, and the ledger takes the fan's work, the valves' losses and the work on the water.

The pressure the water feels lags the air's by a step, which is the sound's crossing time of a quarter
of a smoothing length.

Validation status: not validated; no laboratory record of such a chamber with its inputs is at hand.
Against the boundary element model (`coupledGenerator`, validation/particleGenerators, 2026-12-20), a
cross-check, a chamber fired at a tenth of the pool's pressure passes: its level and the sea 3 h out
within 1.7 and 2.4 percent rms of the largest (band 5). At the pool's 6 kPa it fails as set: the wave
stands 12.9 percent low at 60 particles per depth and settles 16.5 percent low at 120 and 240, while the
work on the water and the chamber's peak pressure agree within 4.5 and 0.2 percent. Four chambers at 5 kPa
fail the same way, their eight waves 14 to 21 percent low. The water returning under the lip rolls into
eddies the boundary element model cannot carry, and most of the wave's shortfall comes in that return. The air's
balance closes within 2.5e-10 of the fan's work, and the water's energy never exceeds the work done on it.
tests/testParticleGenerator.py checks the air's balance and the tanks against each other.

Sean Bowman [12/19/2026]

'''

# Standard library imports
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

# Third-party imports
import numpy as np

# Local imports
from pysurf import constants
from pysurf.airNetwork import AirNetwork
from pysurf.bathymetry import Bathymetry
from pysurf.bemChamber import ChamberGeometry
from pysurf.coupledGenerator import CoupledAir
from pysurf.errors import InvalidInputError
from pysurf.sphBoundaries import BedBoundary
from pysurf.sphEnergy import elasticEnergy
from pysurf.sphParticles import ParticleSystem, latticePoints
from pysurf.sphSolver import WcsphSolver

wallLayers = 6                      # of boundary particles: they fill the support, 2h at h = 3 spacings

#----------------------------------------------------------------------#
# -- Tanks -- #
#----------------------------------------------------------------------#

@dataclass
class ChamberTanks:

    '''

    A row of tanks of still water over a flat bed at z = 0, a wall before each and after the last, each
    with a chamber at its left end.

    Parameters:
    -----------
    geometry : ChamberGeometry
        Each tank: depth, sea length and chamber length from the lip's center, and the lip
    spacing : float
        The particles' [m]; it divides every length of the geometry
    count : int
        How many tanks
    wallTop : float
        The walls' and the lips' height over the bed [m]; twice the depth when not given
    density : float
        rho_0 [kg/m^3]

    Attributes:
    -----------
    boundary : BedBoundary
        The bed
    particles : ParticleSystem
        The water, and every wall and lip
    starts : np.ndarray
        The back walls' places, shape (count,) [m]

    Raises:
    -------
    InvalidInputError : For a spacing that does not divide the geometry, or a lip thinner than six spacings.

    '''

    geometry: ChamberGeometry
    spacing: float
    count: int = 1
    wallTop: float = 0.0
    density: float = constants.freshwaterDensity

    def __post_init__(self) -> None:

        g, s = self.geometry, self.spacing
        half = 0.5 * g.lipThickness
        for name, length in (('depth', g.depth), ('lipDraft', g.lipDraft), ('lipThickness', g.lipThickness),
                             ('chamberLength less half the lip', g.chamberLength - half),
                             ('seaLength less half the lip', g.seaLength - half)):
            if abs(length / s - round(length / s)) > 1e-6:
                raise InvalidInputError(f'The spacing does not divide the {name}.', parameterName = 'spacing', value = s,
                                        validRange = f'{length} m over a whole number')
        if g.lipThickness < (wallLayers - 1e-6) * s:
            raise InvalidInputError('The lip is thinner than the support; the water on its two sides would touch.',
                                    parameterName = 'spacing', value = s, validRange = f'<= {g.lipThickness / wallLayers} m')
        self.wallTop = self.wallTop or 2.0 * g.depth
        dividing = 2 * wallLayers * s
        length = g.chamberLength + g.seaLength
        # Every tank stands between two walls of its own kind, so each moves as it would alone
        self.starts = dividing + np.arange(self.count) * (length + dividing)
        bed = Bathymetry([0.0, self.length], [0.0, 0.0], stillWaterLevel = g.depth)
        self.boundary = BedBoundary(bed, s, nLayers = wallLayers)
        water, solid = [], [self.boundary.positions(), latticePoints([0.0, 0.0], [dividing, self.wallTop], s)]
        for start in self.starts:
            back, front = start + g.chamberLength - half, start + g.chamberLength + half
            tip = g.depth - g.lipDraft
            water += [latticePoints([start, 0.0], [back, g.depth], s), latticePoints([back, 0.0], [front, tip], s),
                      latticePoints([front, 0.0], [start + length, g.depth], s)]
            solid += [latticePoints([back, tip], [front, self.wallTop], s),
                      latticePoints([start + length, 0.0], [start + length + dividing, self.wallTop], s)]
        self.particles = ParticleSystem.assemble(np.vstack(water), np.vstack(solid), s, self.density)

    @property
    def length(self) -> float:
        '''The row from the first wall's outer face to the last's [m].'''
        return float(self.starts[-1] + self.geometry.chamberLength + self.geometry.seaLength + 2 * wallLayers * self.spacing)

    @property
    def lips(self) -> np.ndarray:
        '''The lips' centers, shape (count,) [m].'''
        return self.starts + self.geometry.chamberLength

    @property
    def chambers(self) -> np.ndarray:
        '''The channel over each chamber, from inside its back wall to its lip's center, shape (count, 2) [m].'''
        return np.column_stack([self.starts - wallLayers * self.spacing, self.lips])

    def tankOf(self, x: np.ndarray) -> np.ndarray:
        '''The tank each place along the channel lies in.'''
        return np.clip(np.searchsorted(self.starts - wallLayers * self.spacing, x, side = 'right') - 1, 0, self.count - 1)

#----------------------------------------------------------------------#
# -- Generator -- #
#----------------------------------------------------------------------#

class ParticleGenerator(CoupledAir):

    '''

    An air network over the chambers of a row of particle tanks. Attached to the solver that holds the
    tanks' water, it steps with it: `solver.advance` moves both.

    Parameters:
    -----------
    network : AirNetwork
        The plenum, chambers, fans and valves; every volume starts at the atmosphere's state (or on its
        p / rho^n) with one polytropic index
    names : list[str]
        The network's volume over each tank's chamber, in the tanks' order, with water-plane areas
    tanks : ChamberTanks
        The water
    startPressures : dict[str, float], optional
        Absolute pressures some volumes start at [Pa], on the atmosphere's p / rho^n
    relativeTolerance : float
        LSODA's, for the air over each step

    Attributes:
    -----------
    history : dict[str, list]
        At every step's end: 'times' [s], 'pressures', every volume's gauge pressure in the network's
        order [Pa], and 'levels', the chambers' mean levels over still water [m]

    Raises:
    -------
    InvalidInputError : For another count of names than tanks, or a name that is not a volume with a
        water-plane area.

    '''

    def __init__(self, network: AirNetwork, names: list, tanks: ChamberTanks, startPressures: Optional[dict] = None,
                 relativeTolerance: float = 1e-9) -> None:

        super().__init__(network, names, relativeTolerance)
        if len(self.names) != tanks.count:
            raise InvalidInputError('Each tank takes one chamber of the network.', parameterName = 'names',
                                    value = self.names, validRange = f'{tanks.count} names')
        self.tanks = tanks
        self._surfaceLength = tanks.geometry.chamberLength - 0.5 * tanks.geometry.lipThickness
        self.widths = self._planeAreas[self._volumeOf] / self._surfaceLength
        self.stretches = [tuple(chamber) for chamber in tanks.chambers]
        self._volumes = self._restVolumes.copy()
        self._restMasses: Optional[np.ndarray] = None             # the chambers' water at rest [kg/m]
        self._startAir(startPressures)
        self.history: dict[str, list] = {'times': [], 'pressures': [], 'levels': []}

    def _airVolumes(self) -> np.ndarray:
        '''Every volume's air volume now [m^3].'''
        return self._volumes

    def attach(self, solver: WcsphSolver) -> None:
        '''Press on the solver's water from its present state, whose water in the chambers is the rest state.'''
        solver.attachSurfacePressure(self)
        self.time, self._restMasses = solver.time, solver.weighStretches()

    # -- The Solver's Source -- #
    def pressure(self, x: np.ndarray, time: float) -> np.ndarray:
        '''The chambers' gauge pressures over their stretches of the channel, zero over the sea [Pa].'''
        gauge = self.gaugePressures()[self._volumeOf]
        result = np.zeros(np.shape(x))
        for (start, end), value in zip(self.stretches, gauge):
            result[(x >= start) & (x < end)] = value
        return result

    def stepped(self, time: float, timeStep: float, stretchMasses: np.ndarray) -> None:
        '''The air over the step the water has just taken.'''
        before = self._volumes[self._volumeOf]
        after = self._restVolumes[self._volumeOf] - self.widths * (stretchMasses - self._restMasses) / self.tanks.density
        polynomials = [np.array([start, (end - start) / timeStep]) for start, end in zip(before, after)]
        _, state = self._integrateAir(polynomials, timeStep, withMiddle = False)
        self._volumes = self._volumes.copy()
        self._volumes[self._volumeOf] = after
        self._book(state, polynomials, timeStep)
        self.time, self.steps, self.timeStep = time, self.steps + 1, timeStep
        self.history['times'].append(time)
        self.history['pressures'].append(self.gaugePressures())
        self.history['levels'].append(self.chamberLevels())

    # -- Readings -- #
    def chamberLevels(self) -> np.ndarray:
        '''Every chamber's mean water level over still water [m], from the water that has crossed under the lip.'''
        positions = self._volumeOf
        return (self._restVolumes[positions] - self._volumes[positions]) / self._planeAreas[positions]

    def waterEnergies(self, solver: WcsphSolver) -> np.ndarray:

        '''

        Every tank's water's kinetic, potential (from z = 0) and elastic energy, over its chamber's width,
        shape (count, 3) [J].

        '''

        p, config = solver.particles, solver.config
        fluid = p.isFluid
        masses, positions, velocities = p.masses[fluid], p.positions[fluid], p.velocities[fluid]
        gravity = abs(float(np.asarray(config.gravity)[-1]))
        parts = np.column_stack([0.5 * masses * np.sum(velocities**2, axis = 1), masses * gravity * positions[:, -1],
                                 masses * elasticEnergy(p.densities[fluid], config.referenceDensity, solver.speedOfSound,
                                                        config.negativePressure)])
        tank = self.tanks.tankOf(positions[:, 0])
        return self.widths[:, None] * np.column_stack([np.bincount(tank, weights = part, minlength = self.tanks.count)
                                                       for part in parts.T])
