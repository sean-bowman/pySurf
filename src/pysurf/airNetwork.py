# -- pySurf: Air Network -- #

'''

The air side of a pneumatic wave generator: a fan charges a plenum, inlet valves admit the plenum's
air to chambers over water columns, and exhaust valves vent the chambers to the atmosphere. Driving
a chamber's water down and releasing it sends a wave out under its curtain wall; firing the chambers
one after another along the wall makes the wave peel.

    AirVolume       a plenum or a chamber; a chamber's air volume shrinks as its water rises,
                    V = V_0 - A_c eta_c
    Fan             a fan curve: pressure rise against volume flow at the inlet's density
    Valve           a compressible orifice of discharge area C_d A, scaled by an opening program
    OpeningProgram  a valve's opening between 0 and 1 over time, with cosine ramps
    firingSequence  inlet and exhaust programs for chambers fired one after another
    AirNetwork      the volumes and links together: pressures, flows and mass rates, and a
                    standalone run with the chambers' water levels prescribed

----------------------------------------------------------------------
                               The volumes
----------------------------------------------------------------------

The air in each volume follows the polytropic chamber relation of oscillating water column theory
(Falcão and Justino 1999, with the index n in place of gamma):

    dp/dt = (n p / V) (m_net' / rho - dV/dt)

with m_net' the net mass flow in, 1 <= n <= gamma: 1 for air held at the walls' temperature, gamma =
1.4 for air with no time to exchange heat. The relation is p / rho^n held constant for the air in the
volume, so the state integrated is each volume's mass m, and the pressure follows from rho = m / V:

    p = p_0 (rho / rho_0)^n,    T = p / (rho R)

with (p_0, rho_0) the volume's starting state. A link takes from one volume what it gives to the
other, so the network keeps its mass to round-off.

The relation takes the air flowing in at the volume's own state. Its linear limit is the chamber
compressibility V_0 / (gamma p_0) of linear theory (Porter 2025). An adiabatic volume filled with air
at another temperature differs from it by the enthalpy that air brings, a few percent of the inflow
term at the few kPa a pool's chambers run at.

----------------------------------------------------------------------
                                The links
----------------------------------------------------------------------

A valve passes the mass flow of an isentropic nozzle of discharge area C_d A (Shapiro 1953), from the
upstream volume's state (p_u, rho_u) to the downstream pressure p_d, in whichever direction the
pressures drive it:

    m' = C_d A (2 gamma / (gamma - 1) p_u rho_u (r^(2/gamma) - r^((gamma+1)/gamma)))^(1/2),    r = p_d / p_u

with r held at the critical ratio (2 / (gamma + 1))^(gamma / (gamma - 1)) = 0.528 once the flow
chokes, where the flow is C_d A Gamma (gamma p_u rho_u)^(1/2), Gamma = (2 / (gamma + 1))^((gamma + 1)
/ (2 (gamma - 1))). Toward zero pressure difference the law tends to C_d A (2 rho dp)^(1/2), whose slope
grows without bound; below `linearBelow` [Pa] the flow is linear in the difference, matched to the law
there, so the network stays integrable as a chamber settles to the atmosphere.

A fan passes the volume flow Q(dp) its curve gives for the pressure rise dp across it, at the density
of the air it takes in. It passes nothing at and above its shutoff pressure and holds its curve's
largest flow below the curve's lowest pressure. Its air power is Q dp.

----------------------------------------------------------------------
                               Integration
----------------------------------------------------------------------

`AirNetwork.run` integrates the masses with SciPy's LSODA, which switches to a stiff method when a
valve's flow near zero difference calls for one. It restarts at every ramp's start and end, so no
step crosses a kink in an opening. `coupledGenerator` integrates the same masses step by step with the
boundary element model's water under each chamber, and uses `availableEnergy` and `flowFunctionDrops`
for its energy balance.

Validation status (2026-12-18): the network is checked against closed forms and quadratures of its
own equations (validation/bemGenerators/airNetworkChecks.py, tests/testAirNetwork.py); all five
checks pass, against bounds set before the build:

    choked blowdown     a rigid volume from 5 p_atm through an orifice against the closed form
                        p / p_0 = (1 + (n - 1) t / (2 tau))^(-2n / (n - 1)) (exp(-t / tau) at n = 1):
                        within 3.0e-11 (n = 1) and 6.3e-11 (n = 1.4) relative while choked (bound 1e-6)
    subsonic blowdown   from 1.1 p_atm against a quadrature of the same law: within 4.3e-11 of the
                        starting difference (bound 1e-6); the law 5.4e-5 under C_d A (2 rho dp)^(1/2)
                        at dp / p = 1e-4 (bound 1e-4; the next term of its series gives 5.4e-5), and
                        its subsonic form equal to the choked flow at the critical ratio within 2.2e-16
    fan charge          a rigid plenum on a linear fan curve: within 6.1e-11 of the shutoff pressure of
                        dp_s (1 - e^(-t / tau)) at n = 1, and 1.7e-10 of a quadrature at n = 1.4
                        (bound 1e-6)
    water column        a shut chamber over a column rising as a sin(omega t): within 4.4e-16 of
                        p_0 (V_0 / V)^n (bound 1e-9)
    mass                over four chambers fired in sequence, twice each, the volumes' mass and the
                        net mass sent to the atmosphere constant within 1.4e-14 of the total (bound
                        1e-9)

These check the implementation, not the physics. Fan curves and valve discharge areas are inputs
and are not validated, and no public data from a pool's air system was found, so the network is not
validated against hardware.

References:
-----------
Falcão, A.F. de O. & Justino, P.A.P. (1999) -- OWC wave energy devices with air flow control, Ocean
    Engineering 26, 1275-1295.
Porter, R. (2025) -- An extended linear model for the oscillating water column wave energy device,
    revisiting Evans and Porter (1995).
Shapiro, A.H. (1953) -- The Dynamics and Thermodynamics of Compressible Fluid Flow, vol. 1, Ronald
    Press, ch. 4.

Sean Bowman [12/18/2026]

'''

# Standard library imports
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence, Union

# Third-party imports
import numpy as np
from scipy.integrate import solve_ivp

# Local imports
from pysurf import constants
from pysurf.errors import ConvergenceFailureError, GeometryError, InvalidInputError

# The name a link uses for the atmosphere, a volume at fixed pressure and temperature
atmosphereName = 'atmosphere'

#----------------------------------------------------------------------#
# -- Orifice Flow -- #
#----------------------------------------------------------------------#

def criticalPressureRatio(heatRatio: float = constants.airHeatRatio) -> float:
    '''The downstream-to-upstream pressure ratio at which an isentropic nozzle chokes, (2 / (gamma + 1))^(gamma / (gamma - 1)).'''
    return (2.0 / (heatRatio + 1.0)) ** (heatRatio / (heatRatio - 1.0))

def chokedFlowFactor(heatRatio: float = constants.airHeatRatio) -> float:
    '''Gamma = (2 / (gamma + 1))^((gamma + 1) / (2 (gamma - 1))): the choked mass flux over (gamma p_u rho_u)^(1/2).'''
    return (2.0 / (heatRatio + 1.0)) ** ((heatRatio + 1.0) / (2.0 * (heatRatio - 1.0)))

def orificeMassFlux(upstreamPressure: float, upstreamDensity: float, pressureDrop: float,
                    heatRatio: float = constants.airHeatRatio) -> float:

    '''

    The mass flux of an isentropic nozzle [kg/(m^2 s)] from an upstream state to a pressure
    `pressureDrop` below it, choked past the critical ratio.

    The factor r^(2/gamma) - r^((gamma+1)/gamma) is formed from log1p and expm1, so it keeps its
    precision as r tends to 1.

    Parameters:
    -----------
    upstreamPressure : float
        p_u [Pa]
    upstreamDensity : float
        rho_u [kg/m^3]
    pressureDrop : float
        p_u - p_d, at least zero [Pa]
    heatRatio : float
        gamma of the gas expanding through the nozzle

    Returns:
    --------
    float : The mass flux through the nozzle's discharge area [kg/(m^2 s)]

    '''

    if pressureDrop <= 0.0:
        return 0.0
    logRatio = max(math.log1p(-pressureDrop / upstreamPressure), math.log(criticalPressureRatio(heatRatio)))
    factor = math.expm1(2.0 / heatRatio * logRatio) - math.expm1((heatRatio + 1.0) / heatRatio * logRatio)
    return math.sqrt(max(2.0 * heatRatio / (heatRatio - 1.0) * upstreamPressure * upstreamDensity * factor, 0.0))

def orificeMassFlow(pressureA: float, densityA: float, pressureB: float, densityB: float, dischargeArea: float,
                    heatRatio: float = constants.airHeatRatio, linearBelow: float = 0.0) -> float:

    '''

    The mass flow [kg/s] through an orifice from side A to side B, negative when it runs from B to A.
    The upstream side is the one at the higher pressure. Below a pressure difference of
    `linearBelow` the flow is linear in the difference, equal to the nozzle's flow at `linearBelow`.

    Parameters:
    -----------
    pressureA, pressureB : float
        The pressures on the two sides [Pa]
    densityA, densityB : float
        The air densities on the two sides [kg/m^3]
    dischargeArea : float
        C_d A [m^2]
    heatRatio : float
        gamma
    linearBelow : float
        The pressure difference below which the flow is linear [Pa]; zero keeps the nozzle's law

    Returns:
    --------
    float : The mass flow from A to B [kg/s]

    '''

    if pressureA >= pressureB:
        sign, upstreamPressure, upstreamDensity, drop = 1.0, pressureA, densityA, pressureA - pressureB
    else:
        sign, upstreamPressure, upstreamDensity, drop = -1.0, pressureB, densityB, pressureB - pressureA
    if drop >= linearBelow:
        return sign * dischargeArea * orificeMassFlux(upstreamPressure, upstreamDensity, drop, heatRatio)
    # The linear stretch: the flow at linearBelow scaled down with the difference
    edgeFlux = orificeMassFlux(upstreamPressure, upstreamDensity, linearBelow, heatRatio)
    return sign * dischargeArea * edgeFlux * drop / linearBelow

#----------------------------------------------------------------------#
# -- Opening Programs -- #
#----------------------------------------------------------------------#

@dataclass
class OpeningProgram:

    '''

    A valve's opening over time, between 0 (shut) and 1 (fully open). Each transition starts at its
    time and reaches its opening a ramp time later along (1 - cos(pi s)) / 2, s the ramp's fraction.

    Parameters:
    -----------
    transitions : Sequence[tuple[float, float]]
        (start time [s], opening reached), in time order, at least one ramp time apart
    rampTime : float
        The time a transition takes [s]
    initial : float
        The opening before the first transition

    Raises:
    -------
    InvalidInputError : For a ramp time that is not positive, an opening outside 0 to 1, or
        transitions out of order or closer than a ramp time.

    '''

    transitions: Sequence[tuple[float, float]]
    rampTime: float
    initial: float = 0.0

    def __post_init__(self) -> None:

        if not self.rampTime > 0.0:
            raise InvalidInputError('A ramp time must be positive.', parameterName = 'rampTime', value = self.rampTime,
                                    validRange = '> 0')
        self.transitions = [(float(start), float(target)) for start, target in self.transitions]
        openings = [self.initial] + [target for _, target in self.transitions]
        if any(not 0.0 <= opening <= 1.0 for opening in openings):
            raise InvalidInputError('An opening lies between 0 and 1.', parameterName = 'transitions', value = openings,
                                    validRange = '0 to 1')
        starts = [start for start, _ in self.transitions]
        if any(later - earlier < self.rampTime for earlier, later in zip(starts, starts[1:])):
            raise InvalidInputError('Transitions run in time order, at least one ramp time apart.',
                                    parameterName = 'transitions', value = starts,
                                    validRange = f'spacing >= {self.rampTime} s')

    def __call__(self, time: float) -> float:
        '''The opening at `time` [s].'''
        opening = self.initial
        for start, target in self.transitions:
            if time <= start:
                return opening
            if time < start + self.rampTime:
                fraction = 0.5 * (1.0 - math.cos(math.pi * (time - start) / self.rampTime))
                return opening + (target - opening) * fraction
            opening = target
        return opening

    def breakTimes(self) -> list[float]:
        '''The times where the opening's rate jumps: each ramp's start and end [s].'''
        return [time for start, _ in self.transitions for time in (start, start + self.rampTime)]

def firingSequence(chamberCount: int, firstFiring: float, interval: float, driveTime: float, rampTime: float,
                   cycles: int = 1, period: Optional[float] = None) -> list[tuple[OpeningProgram, OpeningProgram]]:

    '''

    Inlet and exhaust programs for chambers fired one after another. Chamber j fires at t_j =
    firstFiring + j interval (and a period later each further cycle): its exhaust starts shutting a
    ramp time before t_j, its inlet opens from t_j and starts shutting a drive time later, and its
    exhaust reopens once the inlet has shut. The exhaust is open between firings.

    Parameters:
    -----------
    chamberCount : int
        The number of chambers
    firstFiring : float
        t_0, at least one ramp time [s]
    interval : float
        The time between neighboring chambers' firings [s]
    driveTime : float
        From the inlet starting to open to its starting to shut, at least one ramp time [s]
    rampTime : float
        The time a valve takes to open or shut [s]
    cycles : int
        Firings per chamber
    period : float, optional
        The time between a chamber's firings, needed for more than one cycle [s]

    Returns:
    --------
    list[tuple[OpeningProgram, OpeningProgram]] : (inlet, exhaust) for each chamber

    Raises:
    -------
    InvalidInputError : For a first firing or drive time under a ramp time, a negative interval,
        or several cycles without a period long enough to reopen the exhaust between them.

    '''

    if chamberCount < 1 or cycles < 1:
        raise InvalidInputError('A sequence fires at least one chamber once.', parameterName = 'chamberCount',
                                value = (chamberCount, cycles), validRange = '>= 1')
    if firstFiring < rampTime or driveTime < rampTime:
        raise InvalidInputError("The exhaust shuts within a ramp time before the first firing, and the inlet's "
                                'drive time spans at least its ramp.', parameterName = 'firstFiring',
                                value = (firstFiring, driveTime), validRange = f'>= {rampTime} s')
    if interval < 0.0:
        raise InvalidInputError('The interval between firings cannot be negative.', parameterName = 'interval',
                                value = interval, validRange = '>= 0')
    if cycles > 1 and (period is None or period < driveTime + 3.0 * rampTime):
        raise InvalidInputError('Repeated firings need a period that leaves the exhaust a full ramp open between them.',
                                parameterName = 'period', value = period,
                                validRange = f'>= {driveTime + 3.0 * rampTime} s')
    programs = []
    for chamber in range(chamberCount):
        firings = [firstFiring + chamber * interval + cycle * (period or 0.0) for cycle in range(cycles)]
        inlet = OpeningProgram([event for t in firings for event in ((t, 1.0), (t + driveTime, 0.0))], rampTime)
        exhaust = OpeningProgram([event for t in firings for event in ((t - rampTime, 0.0), (t + driveTime + rampTime, 1.0))],
                                 rampTime, initial = 1.0)
        programs.append((inlet, exhaust))
    return programs

#----------------------------------------------------------------------#
# -- Volumes and Links -- #
#----------------------------------------------------------------------#

@dataclass
class AirVolume:

    '''

    A plenum or a chamber: air of polytropic index n in a volume V_0, less the water that rises into
    it, A_c eta_c.

    Parameters:
    -----------
    name : str
        The name links use for it; not 'atmosphere'
    volume : float
        V_0, the air volume with the water at eta_c = 0 [m^3]
    polytropicIndex : float
        n, from 1 (isothermal) to gamma (adiabatic)
    waterPlaneArea : float
        A_c, the chamber's free-surface area [m^2]; zero for a plenum
    waterLevel : Callable[[float], float], optional
        eta_c(t), the water level in the chamber above its rest [m], for a standalone run
    pressure : float
        The starting pressure [Pa]
    temperature : float
        The starting temperature [K]

    Raises:
    -------
    InvalidInputError : For the reserved name, a volume, pressure or temperature that is not
        positive, a negative water-plane area, or an index outside 1 to gamma.

    '''

    name: str
    volume: float
    polytropicIndex: float = constants.airHeatRatio
    waterPlaneArea: float = 0.0
    waterLevel: Optional[Callable[[float], float]] = None
    pressure: float = constants.atmosphericPressure
    temperature: float = constants.atmosphericTemperature

    def __post_init__(self) -> None:

        if self.name == atmosphereName:
            raise InvalidInputError(f'{atmosphereName!r} names the atmosphere.', parameterName = 'name', value = self.name)
        for label, value in (('volume', self.volume), ('pressure', self.pressure), ('temperature', self.temperature)):
            if not value > 0.0:
                raise InvalidInputError(f'A volume\'s {label} must be positive.', parameterName = label, value = value,
                                        validRange = '> 0')
        if self.waterPlaneArea < 0.0:
            raise InvalidInputError('A water-plane area cannot be negative.', parameterName = 'waterPlaneArea',
                                    value = self.waterPlaneArea, validRange = '>= 0')
        if not 1.0 <= self.polytropicIndex <= constants.airHeatRatio:
            raise InvalidInputError('A polytropic index lies between 1 (isothermal) and gamma (adiabatic).',
                                    parameterName = 'polytropicIndex', value = self.polytropicIndex,
                                    validRange = f'1 to {constants.airHeatRatio}')

@dataclass
class Fan:

    '''

    A fan between two volumes (its inlet usually the atmosphere): the volume flow its curve gives for
    the pressure rise across it, at its inlet's density. The curve starts at its shutoff (zero flow)
    and falls with flow; the flow is zero at and above the shutoff pressure and holds the curve's
    largest below its lowest pressure.

    Parameters:
    -----------
    inlet, outlet : str
        The volumes it takes air from and sends it to
    flows : Sequence[float]
        Q, increasing from zero [m^3/s]
    pressureRises : Sequence[float]
        dp at those flows, decreasing [Pa]
    name : str
        A label for records

    Raises:
    -------
    InvalidInputError : For a curve that does not start at zero flow, flows that do not increase,
        or pressure rises that do not fall.

    '''

    inlet: str
    outlet: str
    flows: Sequence[float]
    pressureRises: Sequence[float]
    name: str = 'fan'

    def __post_init__(self) -> None:

        self.flows = np.asarray(self.flows, dtype = float)
        self.pressureRises = np.asarray(self.pressureRises, dtype = float)
        if self.flows.ndim != 1 or self.flows.shape != self.pressureRises.shape or self.flows.size < 2:
            raise InvalidInputError('A fan curve needs at least two points, flows and pressure rises alike.',
                                    parameterName = 'flows', value = (self.flows.shape, self.pressureRises.shape))
        if self.flows[0] != 0.0 or np.any(np.diff(self.flows) <= 0.0):
            raise InvalidInputError('A fan curve starts at zero flow, its shutoff, and its flows increase.',
                                    parameterName = 'flows', value = self.flows.tolist())
        if np.any(np.diff(self.pressureRises) >= 0.0):
            raise InvalidInputError("A fan curve's pressure rise falls as its flow grows.", parameterName = 'pressureRises',
                                    value = self.pressureRises.tolist())

    @classmethod
    def linear(cls, inlet: str, outlet: str, shutoffPressure: float, freeFlow: float, name: str = 'fan') -> Fan:
        '''A straight fan curve from dp_s at zero flow to zero pressure rise at Q_free [Pa], [m^3/s].'''
        return cls(inlet, outlet, (0.0, freeFlow), (shutoffPressure, 0.0), name)

    def volumeFlow(self, pressureRise: float) -> float:
        '''Q [m^3/s] at the pressure rise across the fan [Pa].'''
        if pressureRise >= self.pressureRises[0]:
            return 0.0
        if pressureRise <= self.pressureRises[-1]:
            return float(self.flows[-1])
        return float(np.interp(pressureRise, self.pressureRises[::-1], self.flows[::-1]))

@dataclass
class Valve:

    '''

    An orifice between two volumes, or a volume and the atmosphere, of discharge area C_d A fully
    open, scaled by its opening. Air flows from the higher pressure to the lower, positive from
    inlet to outlet.

    Parameters:
    -----------
    inlet, outlet : str
        The volumes on its two sides
    dischargeArea : float
        C_d A fully open [m^2]
    opening : Callable[[float], float], optional
        Its opening, 0 to 1, against time; fully open when not given
    linearBelow : float
        The pressure difference below which its flow is linear [Pa]
    name : str
        A label for records

    Raises:
    -------
    InvalidInputError : For a negative discharge area or linear stretch.

    '''

    inlet: str
    outlet: str
    dischargeArea: float
    opening: Optional[Callable[[float], float]] = None
    linearBelow: float = 1.0
    name: str = 'valve'

    def __post_init__(self) -> None:

        if self.dischargeArea < 0.0 or self.linearBelow < 0.0:
            raise InvalidInputError("A valve's discharge area and linear stretch cannot be negative.",
                                    parameterName = 'dischargeArea', value = (self.dischargeArea, self.linearBelow),
                                    validRange = '>= 0')

    def openingAt(self, time: float) -> float:
        '''The opening at `time`, 0 to 1.'''
        return 1.0 if self.opening is None else float(self.opening(time))

Link = Union[Fan, Valve]

#----------------------------------------------------------------------#
# -- Air Network -- #
#----------------------------------------------------------------------#

@dataclass
class AirNetworkRun:

    '''

    A standalone run's record at its output times. Arrays are (time, volume) or (time, link), in the
    network's order.

    '''

    times: np.ndarray             # [s]
    volumeNames: list[str]
    linkNames: list[str]
    masses: np.ndarray            # [kg]
    volumes: np.ndarray           # air volumes [m^3]
    pressures: np.ndarray         # [Pa]
    temperatures: np.ndarray      # [K]
    flows: np.ndarray             # mass flow from each link's inlet to its outlet [kg/s]
    fanPowers: np.ndarray         # Q dp, zero for valves [W]
    atmosphereMass: np.ndarray    # the net mass sent to the atmosphere since the start [kg]
    openings: np.ndarray = field(default_factory = lambda: np.zeros(0))  # valves' openings, one for fans

    def pressure(self, name: str) -> np.ndarray:
        '''A volume's pressure over the run [Pa].'''
        return self.pressures[:, self.volumeNames.index(name)]

    def flow(self, name: str) -> np.ndarray:
        '''A link's mass flow over the run [kg/s].'''
        return self.flows[:, self.linkNames.index(name)]

class AirNetwork:

    '''

    Air volumes joined to each other and to the atmosphere by fans and valves.

    Parameters:
    -----------
    volumes : Sequence[AirVolume]
        The plenums and chambers
    links : Sequence[Fan | Valve]
        The fans and valves between them; 'atmosphere' names the atmosphere
    atmosphericPressure : float
        [Pa]
    atmosphericTemperature : float
        [K]
    heatRatio : float
        gamma, for the flow through the valves
    gasConstant : float
        R [J/(kg K)]

    Raises:
    -------
    InvalidInputError : For volumes sharing a name, a link to a volume the network does not hold,
        or a link from a volume to itself.

    '''

    def __init__(self, volumes: Sequence[AirVolume], links: Sequence[Link],
                 atmosphericPressure: float = constants.atmosphericPressure,
                 atmosphericTemperature: float = constants.atmosphericTemperature,
                 heatRatio: float = constants.airHeatRatio, gasConstant: float = constants.airGasConstant) -> None:

        self.volumes, self.links = list(volumes), list(links)
        names = [volume.name for volume in self.volumes]
        if len(set(names)) != len(names):
            raise InvalidInputError('Each volume needs its own name.', parameterName = 'volumes', value = names)
        self._index = {name: position for position, name in enumerate(names)}
        for link in self.links:
            for end in (link.inlet, link.outlet):
                if end != atmosphereName and end not in self._index:
                    raise InvalidInputError(f'A link names {end!r}, which is not in the network.', parameterName = 'links',
                                            value = end, validRange = str(names + [atmosphereName]))
            if link.inlet == link.outlet:
                raise InvalidInputError('A link joins two different volumes.', parameterName = 'links', value = link.inlet)
        self.atmosphericPressure, self.atmosphericTemperature = float(atmosphericPressure), float(atmosphericTemperature)
        self.heatRatio, self.gasConstant = float(heatRatio), float(gasConstant)
        self.atmosphericDensity = self.atmosphericPressure / (self.gasConstant * self.atmosphericTemperature)
        # Each volume's starting state is its reference for p / rho^n
        self._referencePressure = np.array([volume.pressure for volume in self.volumes], dtype = float)
        self._referenceDensity = np.array([volume.pressure / (self.gasConstant * volume.temperature)
                                           for volume in self.volumes], dtype = float)
        self._polytropicIndex = np.array([volume.polytropicIndex for volume in self.volumes], dtype = float)
        self._restVolume = np.array([volume.volume for volume in self.volumes], dtype = float)
        self._waterPlaneArea = np.array([volume.waterPlaneArea for volume in self.volumes], dtype = float)
        # Endpoints as indices, -1 for the atmosphere
        self._ends = [(self._index.get(link.inlet, -1), self._index.get(link.outlet, -1)) for link in self.links]

    def airVolumes(self, time: float, waterLevels: Optional[dict[str, float]] = None) -> np.ndarray:

        '''

        The volumes' air volumes at `time` [m^3]: V_0 - A_c eta_c, each level from `waterLevels`
        when it names the volume, else from the volume's own `waterLevel`, else zero.

        Raises:
        -------
        GeometryError : When the water fills a volume.

        '''

        levels = np.zeros(len(self.volumes))
        for position, volume in enumerate(self.volumes):
            if waterLevels is not None and volume.name in waterLevels:
                levels[position] = waterLevels[volume.name]
            elif volume.waterLevel is not None:
                levels[position] = volume.waterLevel(time)
        airVolume = self._restVolume - self._waterPlaneArea * levels
        if np.any(airVolume <= 0.0):
            full = int(np.argmin(airVolume))
            raise GeometryError('The water fills a chamber.', context = {'volume': self.volumes[full].name, 'time': time,
                                                                       'waterLevel': levels[full]})
        return airVolume

    def initialMasses(self, waterLevels: Optional[dict[str, float]] = None, time: float = 0.0) -> np.ndarray:
        '''Each volume's air mass at its starting state and its air volume at `time` [kg].'''
        return self._referenceDensity * self.airVolumes(time, waterLevels)

    def state(self, masses: np.ndarray, airVolumes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        '''Pressures [Pa] and densities [kg/m^3] from the masses and air volumes, p = p_0 (rho / rho_0)^n.'''
        densities = np.asarray(masses, dtype = float) / airVolumes
        return self._referencePressure * (densities / self._referenceDensity) ** self._polytropicIndex, densities

    def linkFlows(self, time: float, masses: np.ndarray, waterLevels: Optional[dict[str, float]] = None
                  ) -> tuple[np.ndarray, np.ndarray]:

        '''

        Each link's mass flow from its inlet to its outlet [kg/s] and each fan's air power Q dp [W]
        (zero for valves), at `time` with the volumes holding `masses`.

        '''

        pressures, densities = self.state(masses, self.airVolumes(time, waterLevels))
        def endState(position: int) -> tuple[float, float]:
            if position < 0:
                return self.atmosphericPressure, self.atmosphericDensity
            return float(pressures[position]), float(densities[position])
        flows, powers = np.zeros(len(self.links)), np.zeros(len(self.links))
        for number, (link, (inlet, outlet)) in enumerate(zip(self.links, self._ends)):
            inletPressure, inletDensity = endState(inlet)
            outletPressure, outletDensity = endState(outlet)
            if isinstance(link, Fan):
                rise = outletPressure - inletPressure
                volumeFlow = link.volumeFlow(rise)
                flows[number], powers[number] = inletDensity * volumeFlow, volumeFlow * rise
            else:
                area = link.dischargeArea * link.openingAt(time)
                if area > 0.0:
                    flows[number] = orificeMassFlow(inletPressure, inletDensity, outletPressure, outletDensity, area,
                                                    self.heatRatio, link.linearBelow)
        return flows, powers

    def massRates(self, time: float, masses: np.ndarray, waterLevels: Optional[dict[str, float]] = None
                  ) -> tuple[np.ndarray, float]:
        '''Each volume's rate of mass gain [kg/s], and the net rate of mass sent to the atmosphere [kg/s].'''
        return self.flowBalance(self.linkFlows(time, masses, waterLevels)[0])

    def flowBalance(self, flows: np.ndarray) -> tuple[np.ndarray, float]:
        '''Each volume's rate of mass gain [kg/s] and the net rate sent to the atmosphere [kg/s], from the links' flows.'''
        rates, toAtmosphere = np.zeros(len(self.volumes)), 0.0
        for flow, (inlet, outlet) in zip(flows, self._ends):
            if inlet >= 0:
                rates[inlet] -= flow
            else:
                toAtmosphere -= flow
            if outlet >= 0:
                rates[outlet] += flow
            else:
                toAtmosphere += flow
        return rates, toAtmosphere

    # -- Available Energy -- #
    def commonIndex(self) -> float:

        '''

        The one polytropic index n of a network whose volumes all start on the atmosphere's p / rho^n,
        which the available energy needs.

        Raises:
        -------
        InvalidInputError : For volumes of different indices, or one that starts off the atmosphere's
            p / rho^n.

        '''

        index = float(self._polytropicIndex[0])
        if np.any(self._polytropicIndex != index):
            raise InvalidInputError('The available energy needs one polytropic index for every volume.',
                                    parameterName = 'polytropicIndex', value = self._polytropicIndex.tolist())
        onLaw = self.atmosphericPressure * (self._referenceDensity / self.atmosphericDensity) ** index
        if np.any(np.abs(self._referencePressure / onLaw - 1.0) > 1e-9):
            raise InvalidInputError("The available energy needs every volume to start on the atmosphere's p / rho^n.",
                                    parameterName = 'volumes', value = self._referencePressure.tolist())
        return index

    def availableEnergy(self, masses: np.ndarray, airVolumes: np.ndarray) -> np.ndarray:

        '''

        The work each volume's air can do on its way to the atmosphere's density along p / rho^n, m e
        with e = int (p - p_a) / rho^2 d rho from rho_a [J]. See `commonIndex` for what it needs.

        '''

        index, ratios = self.commonIndex(), np.asarray(masses, dtype = float) / airVolumes / self.atmosphericDensity
        logRatio = np.log(ratios)
        compression = logRatio if index == 1.0 else np.expm1((index - 1.0) * logRatio) / (index - 1.0)
        return np.asarray(masses) * self.atmosphericPressure / self.atmosphericDensity * (compression + np.expm1(-logRatio))

    def flowFunctionDrops(self, masses: np.ndarray, airVolumes: np.ndarray) -> np.ndarray:

        '''

        The fall of the flow function b = int dp / rho, zero at the atmosphere, from each link's inlet to
        its outlet [J/kg]. A valve's mass flow times it is the energy the valve loses, a fan's the work it
        puts in, negative.

        '''

        index, ratios = self.commonIndex(), np.asarray(masses, dtype = float) / airVolumes / self.atmosphericDensity
        logRatio = np.log(ratios)
        compression = logRatio if index == 1.0 else index / (index - 1.0) * np.expm1((index - 1.0) * logRatio)
        # The atmosphere's zero sits last, where index -1 finds it
        functions = np.append(self.atmosphericPressure / self.atmosphericDensity * compression, 0.0)
        return np.array([functions[inlet] - functions[outlet] for inlet, outlet in self._ends])

    def breakTimes(self) -> list[float]:
        '''Every time a valve's opening changes its rate (its programs' ramp starts and ends) [s].'''
        times = set()
        for link in self.links:
            if isinstance(link, Valve) and hasattr(link.opening, 'breakTimes'):
                times.update(link.opening.breakTimes())
        return sorted(times)

    def run(self, outputTimes: Sequence[float], initialMasses: Optional[np.ndarray] = None,
            relativeTolerance: float = 1e-10) -> AirNetworkRun:

        '''

        Integrate the masses over `outputTimes` (increasing, the first the start) with the chambers'
        water levels prescribed, restarting at every valve ramp's start and end inside the run.

        Parameters:
        -----------
        outputTimes : Sequence[float]
            The times to record, the first the start [s]
        initialMasses : np.ndarray, optional
            The masses at the start [kg]; each volume's starting state when not given
        relativeTolerance : float
            LSODA's relative tolerance; the absolute tolerance is 1e-12 of the network's mass

        Returns:
        --------
        AirNetworkRun : The record

        Raises:
        -------
        InvalidInputError : For output times that do not increase.
        ConvergenceFailureError : When LSODA stops short.

        '''

        times = np.asarray(outputTimes, dtype = float)
        if times.ndim != 1 or times.size < 2 or np.any(np.diff(times) <= 0.0):
            raise InvalidInputError('Output times increase, the first the start.', parameterName = 'outputTimes',
                                    value = times.size)
        start, end = float(times[0]), float(times[-1])
        masses = self.initialMasses(time = start) if initialMasses is None else np.asarray(initialMasses, dtype = float)
        totalMass = float(np.sum(masses))
        def rates(time: float, values: np.ndarray) -> np.ndarray:
            volumeRates, toAtmosphere = self.massRates(time, values[:-1])
            return np.append(volumeRates, toAtmosphere)
        edges = [start] + [time for time in self.breakTimes() if start < time < end] + [end]
        current, record = np.append(masses, 0.0), []
        for segmentStart, segmentEnd in zip(edges, edges[1:]):
            last = segmentEnd == end
            inside = times[(times >= segmentStart) & ((times <= segmentEnd) if last else (times < segmentEnd))]
            evaluate = np.unique(np.append(inside, segmentEnd))
            solution = solve_ivp(rates, (segmentStart, segmentEnd), current, method = 'LSODA', t_eval = evaluate,
                                 rtol = relativeTolerance, atol = 1e-12 * max(totalMass, 1e-300))
            if not solution.success:
                raise ConvergenceFailureError(f'LSODA stopped short: {solution.message}',
                                              context = {'segment': (segmentStart, segmentEnd)})
            keep = np.isin(solution.t, inside)
            record.append(solution.y[:, keep])
            current = solution.y[:, -1]
        values = np.concatenate(record, axis = 1).T
        return self._record(times, values)

    def _record(self, times: np.ndarray, values: np.ndarray) -> AirNetworkRun:
        '''The run's record from the integrated masses and atmosphere mass at each output time.'''
        count = len(times)
        airVolumes = np.array([self.airVolumes(time) for time in times])
        masses = values[:, :-1]
        pressures, densities = self.state(masses, airVolumes)
        flows, powers = np.zeros((count, len(self.links))), np.zeros((count, len(self.links)))
        openings = np.ones((count, len(self.links)))
        for row, time in enumerate(times):
            flows[row], powers[row] = self.linkFlows(time, masses[row])
            openings[row] = [link.openingAt(time) if isinstance(link, Valve) else 1.0 for link in self.links]
        return AirNetworkRun(times = times, volumeNames = [volume.name for volume in self.volumes],
                             linkNames = [link.name for link in self.links], masses = masses, volumes = airVolumes,
                             pressures = pressures, temperatures = pressures / (densities * self.gasConstant),
                             flows = flows, fanPowers = powers, atmosphereMass = values[:, -1], openings = openings)
