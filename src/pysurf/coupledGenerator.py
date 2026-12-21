# -- pySurf: Coupled Pneumatic Generator -- #

'''

A pneumatic wave generator's air and water stepped together: an air network (`airNetwork`: fan,
plenum, valves, chambers) presses on the water of each chamber (`bemChamber`), and the water's level
sets each chamber's air volume.

    CoupledAir          the network's air over a step of the water, with the energy ledger; what
                        `CoupledGenerator` and `particleGenerator.ParticleGenerator` share
    CoupledGenerator    the network and one slice of water per chamber
    EnergyLedger        where the fan's work has gone

----------------------------------------------------------------------
                                The slices
----------------------------------------------------------------------

Each chamber drives its own two-dimensional slice of water, as wide as the chamber (W, its water-plane
area over its length). The chambers share the plenum and the fan and exchange no water. That is exact
for chambers fired together along a straight wall; for a peel fired down the wall it leaves out the
wave's direction along the wall, so a sequence here shows what the shared air does to each chamber's
wave, not the peeling wave's shape.

----------------------------------------------------------------------
                               The coupling
----------------------------------------------------------------------

A chamber's air volume is V = V_0 - W A, with A the area of its water surface above still water, and
its gauge pressure P = p_c - p_atm presses on that surface. One step of the water, dt, goes:

    1. the boundary solution at the step's start gives each surface's velocity and dV/dt;
    2. the air's masses are integrated over the step by LSODA with each chamber's V following a
       polynomial in time: V, dV/dt and the last step's change of dV/dt on the first pass, and on each
       later pass a cubic through V and dV/dt at the start, dV/dt at the middle and V at the end, as the
       pass before left them;
    3. the water takes its Runge-Kutta stages under that pressure.

P is uniform over a chamber's surface, so its impulse I(t) = int P dt enters the potential exactly:
psi = phi + I / rho obeys the dynamic condition without P, and each stage's phi is psi - I / rho. A
valve that opens faster than the water's step is then integrated by LSODA and not sampled by the
stages. The dV/dt used is the rate of the surface polygon's own area, so the air and the water agree
on the volume.

----------------------------------------------------------------------
                                The ledger
----------------------------------------------------------------------

Every volume's air follows one law p / rho^n from the atmosphere's state, so the air has an available
energy per unit mass e(rho) = int (p - p_a) / rho^2 d rho and a flow function b(rho) = int dp / rho,
both zero at the atmosphere. The masses' equations then give, exactly,

    fan work = change of the stored energy (sum of m e) + valve losses + work on the water
    fan work      int m' (b_out - b_in) dt,  the polytropic compression work
    valve losses  int m' (b_up - b_down) dt, never negative
    work          int P (dV/dt) dt over each chamber

and the water's energy over still water changes by the work, less what its own numerics lose. Where a
step's polynomial volume and the surface's own volume after its step (regridding and smoothing
included) differ, the stored energy moves by P dV and the ledger books it as work on the water; its
size is kept in `volumeMismatch`.

Validation status (2026-12-19): the generator as a whole is not validated; no reference with a full
system's inputs was found. Its parts and limits are checked against criteria set before the build:

    implementation      still water stays still; air mass within 4e-15; the ledger within 3e-9 of the
                        fan's work; the coupled step of order 4.2 to 4.4; chambers fired together
                        equal one on its share within 5e-9. All pass.
    absorbing           Porter's (2025) linear theory at Kh = 1.5 with the air's compressibility: E
                        0.917 against 0.901, the chamber pressure within 0.8 percent. Passes.
    a small firing      linear theory under the run's own chamber pressure: the sea 3 h out within 0.7
                        percent rms and 0.4 percent at the crest, the chamber's level within 0.5
                        percent rms. Passes.
    a pool chamber      the water's energy within 0.06 percent of the work on it; half the spacing
                        moves the wave and the work by under 0.04 percent. Passes.
    four chambers       fails as set at 6 kPa: the balances hold, but on its second firing the first
                        chamber's surface overturns against the slosh its first firing left, and the
                        run stops. At 5 kPa, run afterward, both cycles complete.

The water is inviscid, so nothing damps the slosh inside a chamber between firings. Details:
validation/bemGenerators/README.md, "The coupled generator".

References:
-----------
Porter, R. (2025) -- Hydrodynamic characteristics of an oscillating water column device - revisited,
    University of Bristol, 26 September 2025.
Falcão, A.F. de O. & Justino, P.A.P. (1999) -- OWC wave energy devices with air flow control, Ocean
    Engineering 26, 1275-1295.

Sean Bowman [12/19/2026]

'''

# Standard library imports
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Optional

# Third-party imports
import numpy as np
from scipy.integrate import solve_ivp

# Local imports
from pysurf.airNetwork import AirNetwork, Fan
from pysurf.bemChamber import ChamberSolver, surfaceAreaRate
from pysurf.errors import ConvergenceFailureError, GeometryError, InvalidInputError

#----------------------------------------------------------------------#
# -- Volume Polynomials -- #
#----------------------------------------------------------------------#

def endpointCubic(start: float, startRate: float, middleRate: float, end: float, span: float) -> np.ndarray:

    '''

    Coefficients, lowest power first, of the cubic with a value and a rate at 0, a rate at span / 2 and
    a value at span.

    '''

    excess = end - start - span * middleRate
    cubic = 4.0 * excess / span**3
    return np.array([start, startRate, (middleRate - startRate) / span - 0.75 * cubic * span, cubic])

#----------------------------------------------------------------------#
# -- Energy Ledger -- #
#----------------------------------------------------------------------#

@dataclass
class EnergyLedger:

    '''

    Energies since the start [J], over every chamber's full width.

    '''

    fanWork: float = 0.0                  # int m' (b_out - b_in) dt over the fans
    fanAirEnergy: float = 0.0             # int Q dp dt over the fans, the reading a fan curve gives
    valveLosses: np.ndarray = field(default_factory = lambda: np.zeros(0))    # one per link, zero for fans
    workOnWater: np.ndarray = field(default_factory = lambda: np.zeros(0))    # one per chamber
    volumeMismatch: np.ndarray = field(default_factory = lambda: np.zeros(0)) # the part of it booked from dV, absolute sum
    storedAtStart: float = 0.0            # sum of m e at the start
    stored: float = 0.0                   # sum of m e

    def imbalance(self) -> float:
        '''Fan work less the stored energy's change, the valves' losses and the work on the water [J].'''
        return self.fanWork - (self.stored - self.storedAtStart) - float(np.sum(self.valveLosses)) \
            - float(np.sum(self.workOnWater))

#----------------------------------------------------------------------#
# -- The Air -- #
#----------------------------------------------------------------------#

class CoupledAir:

    '''

    An air network whose chambers stand over water stepped elsewhere: the air over one step with each
    chamber's volume a given polynomial in time, and the energy ledger.

    Parameters:
    -----------
    network : AirNetwork
        The plenum, chambers, fans and valves, with one polytropic index
    names : list[str]
        The volumes over water, each with a water-plane area
    relativeTolerance : float
        LSODA's, for the air over each step

    Raises:
    -------
    InvalidInputError : For no chamber, or a name that is not a volume with a water-plane area.

    '''

    def __init__(self, network: AirNetwork, names: list, relativeTolerance: float = 1e-9) -> None:

        self.network, self.names, self.relativeTolerance = network, list(names), relativeTolerance
        volumeNames = [volume.name for volume in network.volumes]
        if not self.names:
            raise InvalidInputError('A coupled generator needs at least one chamber of water.', parameterName = 'names',
                                    value = self.names)
        for name in self.names:
            if name not in volumeNames or network.volumes[volumeNames.index(name)].waterPlaneArea <= 0.0:
                raise InvalidInputError(f'{name!r} is not a volume of the network with a water-plane area.',
                                        parameterName = 'names', value = name, validRange = str(volumeNames))
        self._volumeOf = np.array([volumeNames.index(name) for name in self.names])
        self._restVolumes = np.array([volume.volume for volume in network.volumes])
        self._planeAreas = np.array([volume.waterPlaneArea for volume in network.volumes])
        self._index = network.commonIndex()
        self.time, self.steps, self.timeStep = 0.0, 0, 0.0

    def _startAir(self, startPressures: Optional[dict]) -> None:
        '''The air's masses and ledger at the start, some volumes at given absolute pressures [Pa].'''
        network, volumes = self.network, self._airVolumes()
        volumeNames = [volume.name for volume in network.volumes]
        self.masses = network.atmosphericDensity * volumes
        for name, pressure in (startPressures or {}).items():
            position = volumeNames.index(name)
            self.masses[position] *= (pressure / network.atmosphericPressure) ** (1.0 / self._index)
        self.atmosphereMass = 0.0                                 # net, sent to the atmosphere [kg]
        stored = float(np.sum(network.availableEnergy(self.masses, volumes)))
        self.ledger = EnergyLedger(valveLosses = np.zeros(len(network.links)), workOnWater = np.zeros(len(self.names)),
                                   volumeMismatch = np.zeros(len(self.names)), storedAtStart = stored, stored = stored)

    def _airVolumes(self) -> np.ndarray:
        '''Every volume's air volume now [m^3].'''
        raise NotImplementedError

    def _levels(self, volumes: np.ndarray) -> dict[str, float]:
        '''The water levels that give the coupled chambers' air volumes, as the network takes them [m].'''
        positions = self._volumeOf
        levels = (self._restVolumes[positions] - volumes[positions]) / self._planeAreas[positions]
        return dict(zip(self.names, levels))

    # -- Air -- #
    def _integrateAir(self, polynomials: list, dt: float, withMiddle: bool = True) -> tuple:

        '''

        The air over one step with each coupled chamber's volume following its polynomial: the state at
        the step's middle and end (masses; mass sent to the atmosphere; impulses P dt per chamber; fan
        work; fan Q dp; valve losses; work on the water per chamber). Without `withMiddle` the step is
        taken whole and the state at its middle is None.

        '''

        network, names, positions = self.network, self.names, self._volumeOf
        volumeCount, chamberCount, linkCount = len(network.volumes), len(names), len(network.links)
        isFan = np.array([isinstance(link, Fan) for link in network.links], dtype = bool)
        atmosphere = network.atmosphericPressure
        rateCoefficients = [np.polynomial.polynomial.polyder(coefficients) for coefficients in polynomials]
        polyval = np.polynomial.polynomial.polyval
        t0 = self.time
        def rates(elapsed: float, state: np.ndarray) -> np.ndarray:
            masses, time = state[:volumeCount], t0 + elapsed
            volumes = self._restVolumes.copy()
            volumes[positions] = [polyval(elapsed, coefficients) for coefficients in polynomials]
            volumeRates = np.array([polyval(elapsed, coefficients) for coefficients in rateCoefficients])
            if np.any(volumes <= 0.0):
                raise GeometryError('The water fills a chamber.', context = {'time': time})
            flows, fanPowers = network.linkFlows(time, masses, self._levels(volumes))
            massRates, toAtmosphere = network.flowBalance(flows)
            pressures, _ = network.state(masses, volumes)
            drops = flows * network.flowFunctionDrops(masses, volumes)
            gauge = pressures[positions] - atmosphere
            return np.concatenate([massRates, [toAtmosphere], gauge, [-np.sum(drops[isFan]), np.sum(fanPowers)],
                                   np.where(isFan, 0.0, drops), gauge * volumeRates])
        # Absolute tolerances from the network's own scales: its mass, the atmosphere's pressure and their product
        totalMass, energyScale = float(np.sum(self.masses)), atmosphere * float(np.sum(self._restVolumes))
        absolute = 1e-12 * np.concatenate([np.full(volumeCount + 1, totalMass), np.full(chamberCount, atmosphere * dt),
                                           np.full(2 + linkCount + chamberCount, energyScale)])
        state = np.concatenate([self.masses, np.zeros(3 + 2 * chamberCount + linkCount)])
        breaks = [time - t0 for time in network.breakTimes() if t0 < time < t0 + dt]
        edges, middle = sorted({0.0, dt, *breaks} | ({0.5 * dt} if withMiddle else set())), None
        for start, end in zip(edges, edges[1:]):
            solution = solve_ivp(rates, (start, end), state, method = 'LSODA', rtol = self.relativeTolerance, atol = absolute)
            if not solution.success:
                raise ConvergenceFailureError(f'LSODA stopped short: {solution.message}', context = {'time': t0 + start})
            state = solution.y[:, -1]
            if withMiddle and end == 0.5 * dt:
                middle = state
        return middle, state

    def _book(self, end: np.ndarray, polynomials: list, dt: float) -> None:
        '''Take the air's state at the step's end into the masses and the ledger.'''
        volumeCount, chamberCount, linkCount = len(self.network.volumes), len(self.names), len(self.network.links)
        self.masses = end[:volumeCount].copy()
        ledger = self.ledger
        self.atmosphereMass += float(end[volumeCount])
        energies = end[volumeCount + 1 + chamberCount:]
        ledger.fanWork += float(energies[0])
        ledger.fanAirEnergy += float(energies[1])
        ledger.valveLosses = ledger.valveLosses + energies[2:2 + linkCount]
        work = energies[2 + linkCount:]
        # The stored energy over the surfaces' own volumes against the polynomials' at the step's end
        volumes = self._airVolumes()
        fitted = volumes.copy()
        fitted[self._volumeOf] = [np.polynomial.polynomial.polyval(dt, coefficients) for coefficients in polynomials]
        energyNow = self.network.availableEnergy(self.masses, volumes)
        mismatch = (self.network.availableEnergy(self.masses, fitted) - energyNow)[self._volumeOf]
        ledger.workOnWater = ledger.workOnWater + work + mismatch
        ledger.volumeMismatch = ledger.volumeMismatch + np.abs(mismatch)
        ledger.stored = float(np.sum(energyNow))

    # -- Readings -- #
    def gaugePressures(self) -> np.ndarray:
        '''Every volume's pressure over the atmosphere's [Pa], in the network's order.'''
        pressures, _ = self.network.state(self.masses, self._airVolumes())
        return pressures - self.network.atmosphericPressure

    def linkFlows(self) -> np.ndarray:
        '''Every link's mass flow now, from its inlet to its outlet [kg/s].'''
        return self.network.linkFlows(self.time, self.masses, self._levels(self._airVolumes()))[0]

    def totalMass(self) -> float:
        '''The volumes' mass and the net mass sent to the atmosphere [kg]; constant.'''
        return float(np.sum(self.masses)) + self.atmosphereMass

#----------------------------------------------------------------------#
# -- Coupled Generator -- #
#----------------------------------------------------------------------#

class CoupledGenerator(CoupledAir):

    '''

    An air network and its chambers' slices of water, stepped together.

    Parameters:
    -----------
    network : AirNetwork
        The plenum, chambers, fans and valves; every volume starts at the atmosphere's state (or on its
        p / rho^n) with one polytropic index, and a coupled chamber has a water-plane area
    slices : dict[str, ChamberSolver]
        The water behind each coupled chamber, by the volume's name, with no pressure or turbine of its
        own attached
    startPressures : dict[str, float], optional
        Absolute pressures some volumes start at [Pa], on the atmosphere's p / rho^n
    couplingPasses : int
        Passes of the air and the water over each step, at least one
    largestStep : float, optional
        The longest step allowed [s]; the water's own limit when not given
    relativeTolerance : float
        LSODA's, for the air over each step
    workers : int
        Threads solving the slices' water at once; the result does not depend on it

    Raises:
    -------
    InvalidInputError : For no slices, a slice whose name is not a volume with a water-plane area, a slice
        with a pressure or turbine attached, volumes off the atmosphere's p / rho^n or with different
        indices, or fewer than one pass.

    '''

    def __init__(self, network: AirNetwork, slices: dict[str, ChamberSolver], startPressures: Optional[dict] = None,
                 couplingPasses: int = 2, largestStep: Optional[float] = None, relativeTolerance: float = 1e-9,
                 workers: int = 1) -> None:

        super().__init__(network, list(slices), relativeTolerance)
        self.slices = list(slices.values())
        self.couplingPasses, self.largestStep = int(couplingPasses), largestStep
        if self.couplingPasses < 1:
            raise InvalidInputError('A coupled generator needs at least one pass.', parameterName = 'couplingPasses',
                                    value = couplingPasses, validRange = '>= 1')
        for name, solver in zip(self.names, self.slices):
            if solver.hasPressure():
                raise InvalidInputError("The network sets a chamber's pressure; its slice has one of its own.",
                                        parameterName = 'slices', value = name)
        self.widths = np.array([network.volumes[position].waterPlaneArea / (solver.backX - solver.lipBack)
                                for position, solver in zip(self._volumeOf, self.slices)])
        self.time = self.slices[0].time
        if any(solver.time != self.time for solver in self.slices):
            raise InvalidInputError("Every slice starts at the same time.", parameterName = 'slices',
                                    value = [solver.time for solver in self.slices])
        self._startAir(startPressures)
        self._lastRates: Optional[np.ndarray] = None              # dV/dt at the last step's start [m^3/s]
        self.lastCorrection = 0.0                                 # the last pass's move of a chamber's level [m]
        self.lastImpulses = np.zeros(len(self.slices))            # int P dt over the last step, per chamber [Pa s]

        self._threads = ThreadPoolExecutor(min(workers, len(self.slices))) if workers > 1 and len(self.slices) > 1 else None

    def _eachSlice(self, task: Callable[[int, ChamberSolver], tuple]) -> list:
        '''`task` on every slice, in order, across the threads when there are any.'''
        numbered = list(enumerate(self.slices))
        if self._threads is None:
            return [task(number, solver) for number, solver in numbered]
        return list(self._threads.map(lambda item: task(*item), numbered))

    # -- Volumes -- #
    def _surfaceVolume(self, number: int, chamber: np.ndarray) -> float:
        '''A chamber's air volume over a surface [m^3].'''
        area = float(np.trapezoid(chamber[:, 1], chamber[:, 0]))
        return self._restVolumes[self._volumeOf[number]] - self.widths[number] * area

    def _airVolumes(self) -> np.ndarray:
        '''Every volume's air volume now [m^3].'''
        volumes = self._restVolumes.copy()
        for number, solver in enumerate(self.slices):
            volumes[self._volumeOf[number]] = self._surfaceVolume(number, solver.chamber)
        return volumes

    # -- Stepping -- #
    def stableTimeStep(self) -> float:
        '''The shortest of the slices' steps and `largestStep` [s].'''
        step = min(solver.stableTimeStep() for solver in self.slices)
        return step if self.largestStep is None else min(step, self.largestStep)

    def step(self, timeStep: Optional[float] = None) -> float:

        '''

        Advance the air and every slice of water by one step.

        Raises:
        -------
        GeometryError : When the water uncovers a lip's tip or fills a chamber.
        ConvergenceFailureError : When the air's integration stops short.

        '''

        dt = self.stableTimeStep() if timeStep is None else float(timeStep)
        chamberCount, volumeCount = len(self.slices), len(self.network.volumes)
        firstStages = self._eachSlice(lambda number, solver: solver.surfaceRates(
            solver.sea, solver.seaPotential, solver.chamber, solver.chamberPotential, self.time))
        startVolumes = [self._surfaceVolume(number, solver.chamber) for number, solver in enumerate(self.slices)]
        startRates = np.array([-self.widths[number] * surfaceAreaRate(solver.chamber, firstStages[number][2])
                               for number, solver in enumerate(self.slices)])
        # First pass: the volume's second derivative from the last step's change of rate
        curvature = np.zeros(chamberCount)
        if self._lastRates is not None and self.timeStep > 0.0:
            curvature = (startRates - self._lastRates) / self.timeStep
        polynomials = [np.array([startVolumes[number], startRates[number], 0.5 * curvature[number]])
                       for number in range(chamberCount)]
        trials, endVolumes = [], np.zeros(chamberCount)
        for coupling in range(self.couplingPasses):
            if coupling:
                previous = endVolumes.copy()
                polynomials = [endpointCubic(startVolumes[number], startRates[number],
                                             -self.widths[number] * trials[number][1], endVolumes[number], dt)
                               for number in range(chamberCount)]
            middle, end = self._integrateAir(polynomials, dt)
            impulses = slice(volumeCount + 1, volumeCount + 1 + chamberCount)
            middleImpulses, endImpulses = middle[impulses], end[impulses]
            trials = self._eachSlice(lambda number, solver: solver.impulseStep(
                firstStages[number], dt, float(middleImpulses[number]), float(endImpulses[number])))
            endVolumes = np.array([self._surfaceVolume(number, trial[0][2]) for number, trial in enumerate(trials)])
            if coupling:
                self.lastCorrection = float(np.max(np.abs(endVolumes - previous) / self._planeAreas[self._volumeOf]))

        # Pressures at the step's start, for the slices' records
        gauge = self.gaugePressures()
        for number, solver in enumerate(self.slices):
            solver.chamberPressure, solver.chamberFlux = float(gauge[self._volumeOf[number]]), firstStages[number][4]
            solver.acceptStep(trials[number][0], dt)
        self._lastRates, self.lastImpulses = startRates, endImpulses.copy()
        self._book(end, polynomials, dt)
        self.time, self.steps, self.timeStep = self.time + dt, self.steps + 1, dt
        return dt

    # -- Readings -- #
    def chamberLevels(self) -> np.ndarray:
        '''Every chamber's mean water level over still water [m].'''
        return np.array([solver.chamberLevel() for solver in self.slices])

    def waterEnergies(self) -> np.ndarray:
        '''Every slice's kinetic and potential energy over still water, over its chamber's width [J].'''
        return np.array([width * sum(solver.energy()) for width, solver in zip(self.widths, self.slices)])
