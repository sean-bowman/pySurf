# -- pySurf: Boundary Element Chamber -- #

'''

A pneumatic chamber in the boundary element model: a lip piercing the free surface splits the water
into the sea and a chamber closed by the tank's right wall, and the chamber's air presses on its
surface. It is the two-dimensional oscillating water column of `chamberTheory`, run fully
nonlinear.

    solveClosedBoundary     Laplace's equation on one closed boundary made of polylines, each a free
                            surface (phi given) or a solid (normal flux given)
    ChamberGeometry         the tank: depth, the sea's length, the chamber's length, the lip's draft
                            and thickness
    ChamberConfig           node spacing and time stepping
    ChamberSolver           the sea's and the chamber's surfaces stepped together, the chamber's
                            pressure imposed or set by a linear turbine, the left wall still or a
                            piston

The boundary runs counterclockwise: the bed from the left wall to the back wall, up the back wall, the
chamber's surface from right to left, down the lip's back face, across its tip, up its front face, the
sea's surface from right to left, and down the left wall. The lip is a rectangle of thickness t and
draft b centered on x = 0, its nodes graded toward the tip, where the flow turns two right-angled
corners; both surfaces keep a uniform spacing. Where two solids meet, the corner's two entries share
one potential; where a solid meets a surface, the solid's end takes the surface's potential and the
surface's node keeps its own unknown flux, as at the walls of `bemSolver.solveBoundary`, which this
reproduces on a tank without a lip.

Both surfaces move with the water and take the dynamic condition

    D phi / D t = -g z + |grad(phi)|^2 / 2 - P / rho

with P the chamber's gauge pressure on the chamber's surface and zero on the sea's (z from still
water). Their nodes at the walls and the lip slide on them. The chamber's water flux, Q = int dphi/dn
ds over its surface, is the rate its air is pushed out. The pressure is imposed, P(t), or set by a
linear turbine (Porter 2025, eq. 8):

    Q = lambda_1 P + lambda_2 dP/dt,    lambda_2 = V_0 / (rho_a c_a^2)

P = Q / lambda_1 when lambda_2 is zero; otherwise P is integrated with the surfaces, the step held to
half the turbine's time constant lambda_2 / lambda_1. The power the water gives the air, P Q, is
integrated with the step's Runge-Kutta weights. The surfaces are stepped by fourth-order Runge-Kutta
and each is regridded to its spacing and smoothed (Longuet-Higgins and Cokelet's five points) at the
configured intervals.

An air model outside this module can press on the chamber instead (`coupledGenerator`): `surfaceRates`
gives both surfaces' rates without a pressure, `impulseStep` takes one Runge-Kutta step under a given
pressure impulse, and `acceptStep` moves the solver to the step's end.

Validation status: against Porter's (2025) linear theory (`chamberTheory`, itself checked against his
table 1 and figures 2, 4 and 5) at a/h = 0.696, b/h = 0.25, lip thickness t/h = 0.01, surfaces at
h/25. Scattering passes at Kh = 0.8, 1.5 and 2.5 and with the air's compressibility: E within 0.023
of theory (band 0.03), |p_i| within 2.0 percent (band 5). Radiation passes at Kh = 0.8 and 1.5 (the
radiated amplitude and |q^R| within 1.1 percent, the phase of q^R within 2.4 degrees) and fails as set
at Kh = 2.5 (amplitude -4.9 percent, |q^R| -3.7 percent, band 3); there the error falls in proportion
to the lip's thickness, which the theory leaves out (-2.5 and -2.0 percent at t/h = 0.005). Halving
the surface spacing moves the radiated amplitude and |q^R| by under 0.1 percent. The water's energy
exceeds the pressure's work by 1.6e-4 to 7.7e-4 of the energy over the radiation runs (bound 1e-4,
failed as set), an error at the lip's corners that does not fall with the spacing. Details:
validation/bemGenerators/README.md, "Chamber in the boundary element model".

References:
-----------
Porter, R. (2025) -- Hydrodynamic characteristics of an oscillating water column device - revisited,
    University of Bristol, 26 September 2025.
Longuet-Higgins, M.S. & Cokelet, E.D. (1976) -- The deformation of steep surface waves on water I.
    A numerical method of computation, Proc. R. Soc. Lond. A 350, 1-26.

Sean Bowman [12/18/2026]

'''

# Standard library imports
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

# Third-party imports
import numpy as np

# Local imports
from pysurf import constants
from pysurf.bemSolver import boundaryFlux, elementIntegrals, flowEnergy, regridSurface, smoothSurface, surfaceVelocity
from pysurf.errors import GeometryError, InvalidInputError

#----------------------------------------------------------------------#
# -- Closed Boundary -- #
#----------------------------------------------------------------------#

@dataclass
class ClosedSolution:

    '''

    The boundary solution on a closed boundary of polylines.

    Parameters:
    -----------
    potentials : list[np.ndarray]
        phi at each polyline's nodes, in its own order [m^2/s]
    surfaceFluxes : dict[int, np.ndarray]
        dphi/dn at each surface polyline's nodes, outward normal, in its own order [m/s]

    '''

    potentials: list
    surfaceFluxes: dict

def solveClosedBoundary(polylines: Sequence[np.ndarray], surfaces: dict, velocities: Optional[dict] = None
                        ) -> ClosedSolution:

    '''

    Solve Laplace's equation inside one closed boundary made of polylines in counterclockwise order,
    each joined end to start to the next, the last to the first. A surface polyline carries a given
    potential and an unknown normal flux at each node; a solid carries a given flux, its own normal
    velocity (zero where it stands still), and an unknown potential. Two solids meeting at a corner
    share one potential there; a solid's end on a surface takes the surface's potential. Collocation
    is at every node with an unknown, as in `bemSolver.solveBoundary`.

    Parameters:
    -----------
    polylines : Sequence[np.ndarray]
        Nodes of each polyline, shape (N_i, 2) [m], counterclockwise around the water
    surfaces : dict[int, np.ndarray]
        phi at the nodes of each surface polyline, by its index [m^2/s]
    velocities : dict[int, np.ndarray], optional
        Velocity of the nodes of each moving solid polyline, by its index, shape (N_i, 2) [m/s]

    Returns:
    --------
    ClosedSolution : phi on every polyline and dphi/dn on the surfaces

    Raises:
    -------
    InvalidInputError : For polylines that do not meet end to start, or two surfaces meeting.

    '''

    count = len(polylines)
    polylines = [np.asarray(line, dtype = float) for line in polylines]
    sizes = [len(line) for line in polylines]
    offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
    nodes = np.vstack(polylines)
    span = float(np.ptp(nodes[:, 0]) + np.ptp(nodes[:, 1]))
    for index in range(count):
        following = (index + 1) % count
        if np.hypot(*(polylines[index][-1] - polylines[following][0])) > 1e-9 * span:
            raise InvalidInputError('Each polyline ends where the next one starts.', parameterName = 'polylines',
                                    value = index)
        if index in surfaces and following in surfaces:
            raise InvalidInputError('Two free surfaces cannot meet without a solid between them.',
                                    parameterName = 'surfaces', value = (index, following))
    total = int(offsets[-1])
    elementA = np.concatenate([np.arange(offsets[i], offsets[i + 1] - 1) for i in range(count)])
    elementB = elementA + 1

    # Unknown potentials: every interior solid node, and one per corner between two solids
    phiColumn = np.full(total, -1)
    knownPhi = np.zeros(total)
    onSurface = np.zeros(total, dtype = bool)
    for index, potential in surfaces.items():
        knownPhi[offsets[index]:offsets[index + 1]] = potential
        onSurface[offsets[index]:offsets[index + 1]] = True
    columns = 0
    for index in range(count):
        if index not in surfaces:
            interior = np.arange(offsets[index] + 1, offsets[index + 1] - 1)
            phiColumn[interior] = columns + np.arange(interior.size)
            columns += interior.size
    for index in range(count):
        following = (index + 1) % count
        last, first = offsets[index + 1] - 1, offsets[following]
        if index not in surfaces and following not in surfaces:
            phiColumn[last] = phiColumn[first] = columns
            columns += 1
        elif index in surfaces:
            knownPhi[first] = surfaces[index][-1]
        else:
            knownPhi[last] = surfaces[following][0]

    # Collocation at one entry of each unknown potential and at every surface node
    unknownEntries = np.flatnonzero(phiColumn >= 0)
    representative = np.full(columns, -1)
    for entry in unknownEntries[::-1]:
        representative[phiColumn[entry]] = entry
    surfaceEntries = np.flatnonzero(onSurface)
    collocation = np.concatenate([representative, surfaceEntries])
    points = nodes[collocation]

    Ga, Gb, Ha, Hb = elementIntegrals(points, nodes[elementA], nodes[elementB])
    G = np.zeros((len(points), total))
    H = np.zeros((len(points), total))
    G[:, elementA] += Ga
    G[:, elementB] += Gb
    H[:, elementA] += Ha
    H[:, elementB] += Hb
    # Rigid mode: a constant phi carries no flux, which fixes the free term at every point
    freeTerm = -H.sum(axis = 1)

    phiIsKnown = phiColumn < 0
    A = np.zeros((len(points), columns + surfaceEntries.size))
    rightHandSide = -H[:, phiIsKnown] @ knownPhi[phiIsKnown]
    np.add.at(A.T, phiColumn[unknownEntries], H.T[unknownEntries])
    A[:, columns:] = -G[:, surfaceEntries]
    rows = np.arange(len(points))
    ownColumn = phiColumn[collocation]
    onUnknown = ownColumn >= 0
    A[rows[onUnknown], ownColumn[onUnknown]] += freeTerm[onUnknown]
    rightHandSide[~onUnknown] -= freeTerm[~onUnknown] * knownPhi[collocation[~onUnknown]]

    # The given flux of moving solids, element by element: G q moves to the right-hand side
    if velocities:
        velocity = np.zeros((total, 2))
        for index, values in velocities.items():
            velocity[offsets[index]:offsets[index + 1]] = values
        fluxStart, fluxEnd = boundaryFlux(nodes, elementA, elementB, velocity)
        surfaceElement = onSurface[elementA] & onSurface[elementB]
        fluxStart[surfaceElement], fluxEnd[surfaceElement] = 0.0, 0.0
        rightHandSide += Ga @ fluxStart + Gb @ fluxEnd

    # NumPy's LAPACK, as `solveBoundary`
    solution = np.linalg.solve(A, rightHandSide)
    potentialAll = knownPhi.copy()
    potentialAll[unknownEntries] = solution[phiColumn[unknownEntries]]
    fluxAll = np.zeros(total)
    fluxAll[surfaceEntries] = solution[columns:]
    potentials = [potentialAll[offsets[i]:offsets[i + 1]] for i in range(count)]
    surfaceFluxes = {index: fluxAll[offsets[index]:offsets[index + 1]] for index in surfaces}

    return ClosedSolution(potentials = potentials, surfaceFluxes = surfaceFluxes)

#----------------------------------------------------------------------#
# -- Chamber -- #
#----------------------------------------------------------------------#

@dataclass
class ChamberGeometry:

    '''

    The tank: still water of depth h over a flat bed, the lip centered on x = 0, the left wall (or
    a piston's face at rest) at x = -seaLength and the back wall at x = chamberLength.

    Parameters:
    -----------
    depth : float
        h [m]
    seaLength : float
        From the lip's center to the left wall [m]
    chamberLength : float
        a, from the lip's center to the back wall [m]
    lipDraft : float
        b, the lip's depth below still water [m]
    lipThickness : float
        t [m]

    Raises:
    -------
    InvalidInputError : For a draft outside 0 to h, a thickness that is not positive, or a sea or
        chamber shorter than half the lip.

    '''

    depth: float
    seaLength: float
    chamberLength: float
    lipDraft: float
    lipThickness: float

    def __post_init__(self) -> None:

        if not 0.0 < self.lipDraft < self.depth:
            raise InvalidInputError("The lip's draft lies between the surface and the bed.", parameterName = 'lipDraft',
                                    value = self.lipDraft, validRange = f'0 to {self.depth}')
        if self.lipThickness <= 0.0:
            raise InvalidInputError("The lip's thickness must be positive.", parameterName = 'lipThickness',
                                    value = self.lipThickness, validRange = '> 0')
        if min(self.seaLength, self.chamberLength) <= self.lipThickness:
            raise InvalidInputError('The sea and the chamber must each be longer than the lip is thick.',
                                    parameterName = 'chamberLength', value = (self.seaLength, self.chamberLength))

@dataclass
class ChamberConfig:

    '''

    Discretization and time stepping of a chamber run. SI units.

    Parameters:
    -----------
    surfaceSpacing : float
        Node spacing on both free surfaces, the walls and the lip's faces near the surface [m]
    bedSpacing : float
        Node spacing on the bed [m]
    tipSpacing : float
        Node spacing at the lip's tip, the faces' nodes growing from it by `tipGrowth` up to the
        surface spacing [m]; 0 takes a quarter of the lip's thickness
    tipGrowth : float
        Ratio of neighboring spacings on the lip's faces, from the tip up to the surface spacing
    courantNumber : float
        Time step as a share of sqrt(spacing / g) on the shortest surface element
    regridInterval, smoothingInterval : int
        Steps between regriddings and five-point smoothings of each surface; 0 for none
    gravity : float
        [m/s^2]

    '''

    surfaceSpacing: float
    bedSpacing: float
    tipSpacing: float = 0.0
    tipGrowth: float = 1.05
    courantNumber: float = 0.5
    regridInterval: int = 10
    smoothingInterval: int = 10
    gravity: float = constants.gravity

def gradedDistances(length: float, smallest: float, largest: float, growth: float) -> np.ndarray:

    '''Distances from one end of a segment, spacing `smallest` there and growing by `growth` up to `largest`.'''

    if length <= smallest:
        return np.array([0.0, length])
    distances, spacing = [0.0], smallest
    while distances[-1] + spacing < length:
        distances.append(distances[-1] + spacing)
        spacing = min(spacing * growth, largest)
    # The last gap would be short; spread the leftover over the last step
    if length - distances[-1] < 0.5 * spacing and len(distances) > 1:
        distances[-1] = length
    else:
        distances.append(length)
    return np.array(distances)

def twoEndedDistances(length: float, startSpacing: float, endSpacing: float, largest: float, growth: float) -> np.ndarray:

    '''

    Distances along a segment from its start, the spacing `startSpacing` at the start and `endSpacing`
    at the end, each growing by `growth` toward `largest`; the two gradings meet where their spacings
    agree.

    '''

    fromStart = gradedDistances(length, startSpacing, largest, growth)
    fromEnd = length - gradedDistances(length, endSpacing, largest, growth)[::-1]
    # Each grading's spacing at a distance; keep the finer of the two at every point
    def localSpacing(distances: np.ndarray, at: np.ndarray) -> np.ndarray:
        gaps = np.diff(distances)
        return np.interp(at, 0.5 * (distances[1:] + distances[:-1]), gaps)
    fine = np.linspace(0.0, length, 2001)
    spacing = np.minimum(localSpacing(fromStart, fine), localSpacing(fromEnd, fine))
    density = np.concatenate([[0.0], np.cumsum(0.5 * (1.0 / spacing[1:] + 1.0 / spacing[:-1]) * np.diff(fine))])
    count = max(1, int(round(density[-1])))
    return np.interp(np.linspace(0.0, density[-1], count + 1), density, fine)

def surfaceAreaRate(surface: np.ndarray, velocity: np.ndarray) -> float:

    '''

    The rate of the area under a surface polygon, int eta dx by the trapezoidal rule, as its nodes
    move [m^2/s].

    Parameters:
    -----------
    surface : np.ndarray
        Nodes (x, eta) from left to right, shape (N, 2) [m]
    velocity : np.ndarray
        The nodes' velocities, shape (N, 2) [m/s]

    '''

    width, height = np.diff(surface[:, 0]), surface[1:, 1] + surface[:-1, 1]
    return float(0.5 * np.sum((velocity[1:, 1] + velocity[:-1, 1]) * width + height * np.diff(velocity[:, 0])))

class ChamberSolver:

    '''

    Time stepping of the sea's and the chamber's free surfaces, split by a lip.

    Parameters:
    -----------
    geometry : ChamberGeometry
        The tank
    config : ChamberConfig
        Spacing and time stepping
    density : float
        Water density [kg/m^3]

    '''

    def __init__(self, geometry: ChamberGeometry, config: ChamberConfig,
                 density: float = constants.freshwaterDensity) -> None:

        self.geometry, self.config, self.density = geometry, config, float(density)
        self.tipSpacing = config.tipSpacing or 0.25 * geometry.lipThickness
        half = 0.5 * geometry.lipThickness
        self.leftX0, self.lipFront, self.lipBack, self.backX = -geometry.seaLength, -half, half, geometry.chamberLength
        seaX = np.linspace(self.leftX0, self.lipFront, max(4, int(round((self.lipFront - self.leftX0)
                                                                         / config.surfaceSpacing))) + 1)
        chamberX = np.linspace(self.lipBack, self.backX, max(4, int(round((self.backX - self.lipBack)
                                                                          / config.surfaceSpacing))) + 1)
        self.sea = np.column_stack([seaX, np.zeros_like(seaX)])
        self.chamber = np.column_stack([chamberX, np.zeros_like(chamberX)])
        self.seaPotential, self.chamberPotential = np.zeros(len(seaX)), np.zeros(len(chamberX))
        bedCount = max(4, int(math.ceil((self.backX - self.leftX0) / config.bedSpacing)))
        bedX = np.linspace(self.leftX0, self.backX, bedCount + 1)
        self._restBed = np.column_stack([bedX, np.full_like(bedX, -geometry.depth)])
        self.time, self.steps, self.timeStep = 0.0, 0, 0.0
        self.pressureState = 0.0                                 # P, when the turbine compresses the air [Pa]
        self._imposed: Optional[Callable[[float], float]] = None
        self.flowCoefficient, self.compressibility = 0.0, 0.0    # lambda_1 [m^2/(s Pa)], lambda_2 [m^2/Pa]
        self.piston = None
        self.chamberFlux, self.chamberPressure = 0.0, 0.0        # at the last step's start [m^2/s], [Pa]
        self.turbineEnergy = 0.0                                 # int P Q dt, taken from the water [J/m]

    # -- Setup -- #
    def imposePressure(self, pressure: Callable[[float], float]) -> None:
        '''Impose the chamber's gauge pressure P(t) [Pa] from here on.'''
        self._imposed, self.flowCoefficient, self.compressibility = pressure, 0.0, 0.0

    def attachTurbine(self, flowCoefficient: float, compressibility: float = 0.0) -> None:

        '''

        Set the chamber's pressure by a linear turbine from here on, Q = lambda_1 P + lambda_2 dP/dt.

        Parameters:
        -----------
        flowCoefficient : float
            lambda_1 [m^2/(s Pa)]: the volume flow per unit width per unit pressure
        compressibility : float
            lambda_2 = V_0 / (rho_a c_a^2) [m^2/Pa], zero for incompressible air

        Raises:
        -------
        InvalidInputError : For a flow coefficient that is not positive or a negative compressibility.

        '''

        if flowCoefficient <= 0.0 or compressibility < 0.0:
            raise InvalidInputError('A turbine needs a positive flow coefficient and a compressibility of zero or more.',
                                    parameterName = 'flowCoefficient', value = (flowCoefficient, compressibility))
        self._imposed, self.flowCoefficient, self.compressibility = None, float(flowCoefficient), float(compressibility)

    def hasPressure(self) -> bool:
        '''Whether the chamber's pressure is imposed or set by a turbine here.'''
        return self._imposed is not None or self.flowCoefficient > 0.0

    def attachPiston(self, motion) -> None:
        '''Move the left wall as a piston from here on: displacement(t) [m] and velocity(t) [m/s], positive into the water.'''
        self.piston = motion

    # -- Geometry -- #
    def _leftX(self, time: float) -> float:
        return self.leftX0 + (float(self.piston.displacement(time)) if self.piston is not None else 0.0)

    def _wall(self, x: float, bottom: float, top: float) -> np.ndarray:
        '''A vertical wall from `bottom` to `top` at the surface spacing.'''
        count = max(2, int(math.ceil(abs(top - bottom) / self.config.surfaceSpacing)))
        return np.column_stack([np.full(count + 1, x), np.linspace(bottom, top, count + 1)])

    def _lip(self, chamberTop: float, seaTop: float) -> np.ndarray:
        '''The lip from the chamber's surface down its back face, across its tip and up its front face.'''
        config, draft = self.config, self.geometry.lipDraft
        # Distances from the tip up each face: fine at the tip, the surface spacing at the surface
        back = twoEndedDistances(draft + chamberTop, self.tipSpacing, config.surfaceSpacing, config.surfaceSpacing,
                                 config.tipGrowth)
        back = draft + chamberTop - back[::-1]
        front = twoEndedDistances(draft + seaTop, self.tipSpacing, config.surfaceSpacing, config.surfaceSpacing,
                                  config.tipGrowth)
        across = np.linspace(self.lipBack, self.lipFront, max(2, int(math.ceil(self.geometry.lipThickness
                                                                                / self.tipSpacing))) + 1)
        return np.vstack([np.column_stack([np.full(back.size, self.lipBack), chamberTop - back]),
                          np.column_stack([across[1:-1], np.full(across.size - 2, -draft)]),
                          np.column_stack([np.full(front.size, self.lipFront), -draft + front])])

    def _boundary(self, sea: np.ndarray, seaPotential: np.ndarray, chamber: np.ndarray, chamberPotential: np.ndarray,
                  time: float) -> tuple:
        '''The closed boundary's polylines, its surfaces' potentials, its moving solids' velocities, and the piston's speed.'''
        depth = self.geometry.depth
        leftX = self._leftX(time)
        speed = float(self.piston.velocity(time)) if self.piston is not None else 0.0
        ahead = self._restBed[:, 0] > leftX + 1e-9 * (self.backX - self.leftX0)
        bed = np.vstack([[[leftX, -depth]], self._restBed[ahead]])
        backWall = self._wall(self.backX, -depth, chamber[-1, 1])
        leftWall = self._wall(leftX, -depth, sea[0, 1])[::-1]
        polylines = [bed, backWall, chamber[::-1], self._lip(chamber[0, 1], sea[-1, 1]), sea[::-1], leftWall]
        surfaces = {2: chamberPotential[::-1], 4: seaPotential[::-1]}
        velocities = None
        if self.piston is not None:
            bedVelocity = np.zeros_like(bed)
            bedVelocity[0, 0] = speed
            velocities = {0: bedVelocity, 5: np.column_stack([np.full(len(leftWall), speed), np.zeros(len(leftWall))])}
        return polylines, surfaces, velocities, speed

    # -- Rates -- #
    def _pressure(self, flux: float, state: float, time: float) -> tuple[float, float]:
        '''The chamber's gauge pressure [Pa] and its rate [Pa/s] when integrated.'''
        if self._imposed is not None:
            return float(self._imposed(time)), 0.0
        if self.flowCoefficient > 0.0 and self.compressibility == 0.0:
            return flux / self.flowCoefficient, 0.0
        if self.flowCoefficient > 0.0:
            return state, (flux - self.flowCoefficient * state) / self.compressibility
        return 0.0, 0.0

    def _rates(self, sea: np.ndarray, seaPotential: np.ndarray, chamber: np.ndarray, chamberPotential: np.ndarray,
               state: float, time: float) -> tuple:
        '''Node velocities and potential rates on both surfaces, the pressure's rate, and P and Q.'''
        sea, chamber = sea.copy(), chamber.copy()
        sea[0, 0], sea[-1, 0], chamber[0, 0], chamber[-1, 0] = self._leftX(time), self.lipFront, self.lipBack, self.backX
        polylines, surfaces, velocities, speed = self._boundary(sea, seaPotential, chamber, chamberPotential, time)
        solution = solveClosedBoundary(polylines, surfaces, velocities)
        seaFlux, chamberFlux = solution.surfaceFluxes[4][::-1], solution.surfaceFluxes[2][::-1]
        seaVelocity = surfaceVelocity(sea, seaPotential, seaFlux)
        seaVelocity[0, 0] = speed
        chamberVelocity = surfaceVelocity(chamber, chamberPotential, chamberFlux)
        segment = np.hypot(*np.diff(chamber, axis = 0).T)
        flux = float(np.sum(0.5 * (chamberFlux[1:] + chamberFlux[:-1]) * segment))
        pressure, pressureRate = self._pressure(flux, state, time)
        gravity = self.config.gravity
        seaRate = -gravity * sea[:, 1] + 0.5 * np.sum(seaVelocity**2, axis = 1)
        chamberRate = -gravity * chamber[:, 1] + 0.5 * np.sum(chamberVelocity**2, axis = 1) - pressure / self.density
        return seaVelocity, seaRate, chamberVelocity, chamberRate, pressureRate, pressure, flux

    def surfaceRates(self, sea: np.ndarray, seaPotential: np.ndarray, chamber: np.ndarray, chamberPotential: np.ndarray,
                     time: float) -> tuple:

        '''

        Both surfaces' rates with no pressure of this solver's own attached: the sea's velocities and
        potential rate, the chamber's velocities and potential rate, and the chamber's flux Q [m^2/s].

        '''

        seaVelocity, seaRate, chamberVelocity, chamberRate, _, _, flux = self._rates(sea, seaPotential, chamber,
                                                                                     chamberPotential, 0.0, time)
        return seaVelocity, seaRate, chamberVelocity, chamberRate, flux

    # -- Stepping -- #
    def stableTimeStep(self) -> float:
        '''A share of sqrt(spacing / g) on the shortest surface element, and half the turbine's time constant [s].'''
        shortest = min(float(np.min(np.hypot(*np.diff(self.sea, axis = 0).T))),
                       float(np.min(np.hypot(*np.diff(self.chamber, axis = 0).T))))
        timeStep = self.config.courantNumber * math.sqrt(shortest / self.config.gravity)
        if self.compressibility > 0.0 and self._imposed is None:
            timeStep = min(timeStep, 0.5 * self.compressibility / self.flowCoefficient)
        return timeStep

    def impulseStep(self, first: tuple, timeStep: float, middleImpulse: float, endImpulse: float) -> tuple:

        '''

        One fourth-order Runge-Kutta step under a chamber pressure given by its impulse, I(t) = int P dt
        from the step's start, without keeping it. P is uniform over the chamber's surface, so psi = phi
        + I / rho follows the dynamic condition with no pressure in it, and each stage takes phi = psi -
        I / rho: the pressure's effect is exact however fast it changes within the step.

        Parameters:
        -----------
        first : tuple
            `surfaceRates` at the step's start
        timeStep : float
            [s]
        middleImpulse, endImpulse : float
            I at the step's middle and end [Pa s]

        Returns:
        --------
        tuple : (sea, seaPotential, chamber, chamberPotential) at the step's end, and the rate of the
            area under the chamber's surface at the step's middle, the mean of the two middle stages'
            [m^2/s]

        '''

        start = (self.sea, self.seaPotential, self.chamber, self.chamberPotential)
        stages, middleRates = [first], []
        for share, impulse in ((0.5, middleImpulse), (0.5, middleImpulse), (1.0, endImpulse)):
            stage = [value + share * timeStep * rate for value, rate in zip(start, stages[-1])]
            stage[3] = stage[3] - impulse / self.density
            stages.append(self.surfaceRates(*stage, self.time + share * timeStep))
            if share == 0.5:
                middleRates.append(surfaceAreaRate(stage[2], stages[-1][2]))
        end = [value + timeStep * sum(weight * stage[part] for weight, stage in zip((1.0, 2.0, 2.0, 1.0), stages)) / 6.0
               for part, value in enumerate(start)]
        end[3] = end[3] - endImpulse / self.density
        return tuple(end), 0.5 * (middleRates[0] + middleRates[1])

    def acceptStep(self, surfaces: tuple, timeStep: float) -> None:

        '''

        Keep the surfaces (sea, seaPotential, chamber, chamberPotential) a step ended on: set the clock,
        hold the wall and lip nodes on their solids, and regrid and smooth at the configured intervals.

        Raises:
        -------
        GeometryError : When a surface reaches the lip's tip or the bed.

        '''

        self.sea, self.seaPotential, self.chamber, self.chamberPotential = surfaces
        self.time, self.steps, self.timeStep = self.time + timeStep, self.steps + 1, timeStep
        self.sea[0, 0], self.sea[-1, 0] = self._leftX(self.time), self.lipFront
        self.chamber[0, 0], self.chamber[-1, 0] = self.lipBack, self.backX
        if min(self.sea[-1, 1], self.chamber[0, 1]) <= -self.geometry.lipDraft + self.tipSpacing:
            raise GeometryError("The water has fallen to the lip's tip.", context = {'time': self.time})
        config = self.config
        if config.smoothingInterval and self.steps % config.smoothingInterval == 0:
            self.sea, self.seaPotential = smoothSurface(self.sea, self.seaPotential)
            self.chamber, self.chamberPotential = smoothSurface(self.chamber, self.chamberPotential)
        if config.regridInterval and self.steps % config.regridInterval == 0:
            spacing = lambda arc: np.full_like(np.asarray(arc, dtype = float), config.surfaceSpacing)
            self.sea, self.seaPotential = regridSurface(self.sea, self.seaPotential, spacing)
            self.chamber, self.chamberPotential = regridSurface(self.chamber, self.chamberPotential, spacing)

    def step(self, timeStep: Optional[float] = None) -> float:

        '''

        Advance one fourth-order Runge-Kutta step; regrid and smooth each surface at the configured
        intervals.

        Raises:
        -------
        GeometryError : When a surface reaches the lip's tip or the bed.

        '''

        dt = self.stableTimeStep() if timeStep is None else float(timeStep)
        t0 = self.time
        state0 = (self.sea, self.seaPotential, self.chamber, self.chamberPotential, self.pressureState)
        stages, weights = [], (1.0, 2.0, 2.0, 1.0)
        current = state0
        for share, offset in ((0.0, 0.0), (0.5, 0.5), (0.5, 0.5), (1.0, 1.0)):
            if stages:
                rates = stages[-1]
                current = (state0[0] + share * dt * rates[0], state0[1] + share * dt * rates[1],
                           state0[2] + share * dt * rates[2], state0[3] + share * dt * rates[3],
                           state0[4] + share * dt * rates[4])
            stages.append(self._rates(*current, t0 + offset * dt))
        combined = [sum(weight * stage[part] for weight, stage in zip(weights, stages)) / 6.0 for part in range(5)]
        self.pressureState = state0[4] + dt * combined[4]
        self.turbineEnergy += dt * sum(weight * stage[5] * stage[6] for weight, stage in zip(weights, stages)) / 6.0
        self.chamberPressure, self.chamberFlux = stages[0][5], stages[0][6]
        self.acceptStep(tuple(state0[part] + dt * combined[part] for part in range(4)), dt)
        return dt

    # -- Readings -- #
    def seaElevation(self, x: np.ndarray) -> np.ndarray:
        '''The sea's surface at x [m], interpolated between its nodes.'''
        return np.interp(x, self.sea[:, 0], self.sea[:, 1])

    def chamberLevel(self) -> float:
        '''The chamber's mean surface level over its length [m].'''
        return float(np.trapezoid(self.chamber[:, 1], self.chamber[:, 0]) / (self.backX - self.lipBack))

    def volume(self) -> float:
        '''Water above still water per unit width, over both surfaces [m^2].'''
        return float(np.trapezoid(self.sea[:, 1], self.sea[:, 0]) + np.trapezoid(self.chamber[:, 1], self.chamber[:, 0]))

    def energy(self) -> tuple[float, float]:

        '''

        Kinetic and potential energy over still water per unit width [J/m], over both surfaces (the
        bed, walls and lip carry no flux).

        Raises:
        -------
        InvalidInputError : With a piston, whose flux and displaced water these sums leave out.

        '''

        if self.piston is not None:
            raise InvalidInputError('The energy sums take the walls at rest; a piston moves the left one.',
                                    parameterName = 'piston', value = 'attached')
        polylines, surfaces, velocities, _ = self._boundary(self.sea, self.seaPotential, self.chamber, self.chamberPotential,
                                                            self.time)
        solution = solveClosedBoundary(polylines, surfaces, velocities)
        seaKinetic, seaPotential = flowEnergy(self.sea, self.seaPotential, solution.surfaceFluxes[4][::-1], 0.0,
                                              self.config.gravity, self.density)
        chamberKinetic, chamberPotential = flowEnergy(self.chamber, self.chamberPotential, solution.surfaceFluxes[2][::-1], 0.0,
                                                      self.config.gravity, self.density)
        return seaKinetic + chamberKinetic, seaPotential + chamberPotential
