# -- pySurf: SPH Semi-Analytical Walls -- #

'''

The geometry of semi-analytical walls in 2D (Ferrand et al. 2013): the share of each particle's
kernel that lies inside the fluid, gamma, and the wall integrals of the kernel that make its
gradient.

    gamma_a = integral over the fluid of w(|r_a - r|) dA
    grad gamma_a = sum over wall segments s of grad gamma_as,   grad gamma_as = n_s * integral over s of w ds

n_s is the segment's normal into the fluid. The walls are straight segments that close around the
solid, so the fluid is the region outside the closed polygon they form; each segment runs with the
fluid on its left. A segment far from every particle, such as the part of the polygon that closes
the solid well below a bed, costs nothing: only segments inside a particle's support enter its
sums.

gamma comes from the same segments through the divergence theorem. The field
F(r) = (r - r_a) f(|r - r_a|), f(rho) = rho^-2 * integral from 0 to rho of w(t) t dt, has divergence
w away from r_a, so the solid's share of the kernel is the flux of F out through the solid's
boundary. Beyond the support f = 1 / (2 pi rho^2), whose flux through a closed polygon seen from
outside it is zero; so the flux of F equals the flux of F - (r - r_a) / (2 pi rho^2), which vanishes
beyond the support, and only the parts of segments inside the support enter. On a straight segment
(r - r_a) . n is constant, so each segment's share is one integral along it, its 1 / rho^2 part in
closed form. The integrals along a segment run by Gauss-Legendre quadrature, split at the foot of
the perpendicular from the particle and at the kernel's breakpoints, which is exact to rounding for
the polynomial kernels pySurf uses away from the split points and converges fast across them.

The walls' terms in the continuity and momentum equations are the solver's (`SimulationConfig.wallModel`,
`wallGradient`).

References:
-----------
Ferrand, M., Laurence, D.R., Rogers, B.D., Violeau, D. & Kassiotis, C. (2013) -- Unified
    semi-analytical wall boundary conditions for inviscid, laminar or turbulent flows in the
    meshless SPH method, Int. J. Numer. Methods Fluids 71, 446-472.
Mayrhofer, A., Rogers, B.D., Violeau, D. & Ferrand, M. (2013) -- Investigation of wall bounded
    flows using SPH and the unified semi-analytical wall boundary conditions, Comput. Phys.
    Commun. 184, 2515-2527.

----------------------------------------------------------------------
                            Validation status
----------------------------------------------------------------------

The geometry is verified. tests/testSphWalls.py checks gamma against an independent quadrature of
the kernel over the solid, built from the circle's crossings with the walls, within 1e-7 beside a
straight wall, in a right-angled corner, at a sloped bed's kink and near a wall's top, for both
kernels; gamma's limits (1 beyond the support, 1/2 on a straight wall, 1/4 in a right-angled
corner) within 1e-10; and grad gamma against a central difference of gamma within 1e-7.

The walls in the solver are not validated, and fail. In the gate's still tank at 30 particles per
depth (validation/gpuSph/stillTank.py --walls semiAnalytical) each of the solver's three pressure
gradients fails, where six layers of boundary particles hold the rms speed to 1.1e-3 sqrt(g d):
Ferrand et al.'s symmetric form circulates from the walls, the rms growing to 6.6e-3 by 40 sqrt(d/g);
the difference form blows up within 0.1 sqrt(d/g) at the free surface beside the side walls; the
two blended by the discrete sum's departure from grad gamma circulate about the blend's band under
the surface, rms 8.3e-3 at 5 sqrt(d/g). Beside a wall the discrete sum of the kernel gradient over
the fluid and the vertices departs from grad gamma by about 0.01 / h, which the symmetric form turns
into a force of about 2 (d / h) 0.01 g at depth d; the forms exact for uniform pressure lose the
free surface's support wherever the surface meets a wall.

Sean Bowman [11/29/2026]

'''

# Standard library imports
from __future__ import annotations

from dataclasses import dataclass

# Third-party imports
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

# Local imports
from pysurf.sphKernels import CubicSplineKernel

gaussOrder: int = 16                # Gauss-Legendre nodes on each piece of a segment
radialTableSize: int = 2001         # samples of f's kernel-shaped part over q in [0, 2]

@dataclass
class WallSegments:

    '''

    Straight wall segments in 2D, each running from `starts` to `ends` with the fluid on its left.
    Together they close around the solid.

    Attributes:
    -----------
    starts, ends : np.ndarray
        Segment end points, shape (S, 2) [m]
    vertexBacked : np.ndarray
        True for segments that carry the wall's values between two vertex particles; False for
        segments that only close the solid, far from the water, shape (S,)

    '''

    starts: np.ndarray
    ends: np.ndarray
    vertexBacked: np.ndarray

    @property
    def lengths(self) -> np.ndarray:
        '''Segment lengths, shape (S,) [m].'''
        return np.linalg.norm(self.ends - self.starts, axis = 1)

    @property
    def tangents(self) -> np.ndarray:
        '''Unit vectors from start to end, shape (S, 2).'''
        return (self.ends - self.starts) / self.lengths[:, None]

    @property
    def normals(self) -> np.ndarray:
        '''Unit normals into the fluid, the tangents turned a quarter turn to the left, shape (S, 2).'''
        tangents = self.tangents
        return np.column_stack([-tangents[:, 1], tangents[:, 0]])

    @property
    def count(self) -> int:
        '''The number of segments.'''
        return len(self.starts)

def polylineSegments(points: np.ndarray, spacing: float | None) -> tuple[np.ndarray, np.ndarray]:

    '''

    The segments along a polyline, each piece cut into equal segments no longer than `spacing`
    (None leaves each piece whole).

    Parameters:
    -----------
    points : np.ndarray
        The polyline's corners in order, shape (P, 2) [m]
    spacing : float | None
        Largest segment length [m]

    Returns:
    --------
    tuple[np.ndarray, np.ndarray] : the segments' starts and ends, each shape (S, 2) [m]

    '''

    starts, ends = [], []
    for first, second in zip(points[:-1], points[1:]):
        length = float(np.linalg.norm(second - first))
        pieces = 1 if spacing is None else max(1, int(np.ceil(length / spacing - 1e-9)))
        fractions = np.linspace(0.0, 1.0, pieces + 1)[:, None]
        nodes = first + fractions * (second - first)
        starts.append(nodes[:-1])
        ends.append(nodes[1:])
    return np.vstack(starts), np.vstack(ends)

def closedWalls(wall: np.ndarray, spacing: float, margin: float) -> WallSegments:

    '''

    Wall segments along `wall`, a polyline with the fluid on its left, closed around the solid on
    its right by a frame `margin` outside the wall's extent. The wall's pieces are cut at
    `spacing`; the frame's stay whole.

    Parameters:
    -----------
    wall : np.ndarray
        The wall's corners in order, the fluid on the left, shape (P, 2) [m]
    spacing : float
        Segment length along the wall [m]
    margin : float
        How far the frame stands outside the wall's bounding box; at least the kernel's support
        beyond any particle [m]

    Returns:
    --------
    WallSegments : the wall's segments, vertex-backed, then the frame's

    '''

    wall = np.asarray(wall, dtype = float)
    first, last = wall[0], wall[-1]
    low = wall.min(axis = 0) - margin
    high = wall.max(axis = 0) + margin
    # Out from the wall's last point to the frame, round the solid's side and back to its first
    # point; the solid lies on the right, so the frame turns clockwise
    frame = _frameAround(first, last, low, high)
    wallStarts, wallEnds = polylineSegments(wall, spacing)
    frameStarts, frameEnds = polylineSegments(frame, None)
    return WallSegments(np.vstack([wallStarts, frameStarts]), np.vstack([wallEnds, frameEnds]),
                        np.concatenate([np.ones(len(wallStarts), dtype = bool), np.zeros(len(frameStarts), dtype = bool)]))

def _frameAround(first: np.ndarray, last: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:

    '''

    The frame's corners from the wall's last point back to its first, going clockwise round the
    solid on the wall's right: straight out sideways from each end, then round the bottom.

    '''

    # Leave each end horizontally, away from the wall's interior, then go down and round the bottom
    lastSide = high[0] if last[0] >= first[0] else low[0]
    firstSide = low[0] if lastSide == high[0] else high[0]
    return np.array([last, [lastSide, last[1]], [lastSide, low[1]], [firstSide, low[1]], [firstSide, first[1]], first])

def openTankWalls(width: float, height: float, spacing: float, margin: float) -> WallSegments:

    '''

    The walls of an open-topped tank, x in [0, width], bed at y = 0, side walls to `height`.

    Parameters:
    -----------
    width, height : float
        The tank's inside width and its walls' height [m]
    spacing : float
        Segment length along the walls [m]
    margin : float
        The closing frame's distance outside the walls [m]

    Returns:
    --------
    WallSegments : the side walls and bed, the fluid inside, and the frame closing the solid

    '''

    wall = np.array([[0.0, height], [0.0, 0.0], [width, 0.0], [width, height]])
    return closedWalls(wall, spacing, margin)

def wallPairs(points: np.ndarray, walls: WallSegments, reach: float) -> tuple[np.ndarray, np.ndarray]:

    '''

    Every particle and segment closer than `reach`, as index arrays (particle, segment).

    '''

    tree = cKDTree(points)
    particles, segments = [], []
    for index, (start, end, length) in enumerate(zip(walls.starts, walls.ends, walls.lengths)):
        # Sample the segment every reach or closer, each sample covering its share of the segment
        pieces = max(1, int(np.ceil(length / reach)))
        samples = start + (np.arange(pieces) + 0.5)[:, None] / pieces * (end - start)
        found = tree.query_ball_point(samples, r = reach + 0.5 * length / pieces)
        candidates = np.unique(np.concatenate([np.asarray(group, dtype = int) for group in found])) if len(found) else np.empty(0, int)
        if candidates.size:
            close = _segmentDistance(points[candidates], start, end) < reach
            particles.append(candidates[close])
            segments.append(np.full(int(close.sum()), index))
    if not particles:
        return np.empty(0, dtype = int), np.empty(0, dtype = int)
    return np.concatenate(particles), np.concatenate(segments)

def _segmentDistance(points: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:

    '''The distance from each point to the segment, shape (N,) [m].'''

    along = end - start
    fraction = np.clip((points - start) @ along / float(along @ along), 0.0, 1.0)
    return np.linalg.norm(points - (start + fraction[:, None] * along), axis = 1)

class WallGeometry:

    '''

    gamma and its gradient for particles beside a set of closed wall segments, with one kernel
    and smoothing length.

    Parameters:
    -----------
    walls : WallSegments
        The walls, closing around the solid
    kernel : SphKernel
        A 2D kernel with support 2h
    smoothingLength : float
        h [m]

    '''

    def __init__(self, walls: WallSegments, kernel, smoothingLength: float) -> None:

        if kernel.dimensions != 2:
            raise ValueError('The semi-analytical wall geometry is built for 2D kernels only.')
        self.walls = walls
        self.kernel = kernel
        self.smoothingLength = float(smoothingLength)        # [m]
        # Breakpoints of the kernel's polynomial pieces in q = r/h, besides 0 and 2
        self._breakpoints = (1.0,) if isinstance(kernel, CubicSplineKernel) else ()
        self._radialShape = _radialShapeTable(kernel, self._breakpoints)
        nodes, weights = np.polynomial.legendre.leggauss(gaussOrder)
        self._nodes, self._weights = nodes, weights

    def evaluate(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:

        '''

        gamma, grad gamma, and each segment's share of grad gamma, for each point.

        Parameters:
        -----------
        points : np.ndarray
            Particle positions on the fluid side of the walls, shape (N, 2) [m]

        Returns:
        --------
        tuple : gamma, shape (N,); grad gamma, shape (N, 2) [1/m]; and the pairs (particle index,
            segment index, grad gamma_as of shape (P, 2) [1/m]) of every particle and segment
            within the kernel's support

        '''

        points = np.asarray(points, dtype = float)
        h = self.smoothingLength
        support = 2.0 * h
        walls = self.walls
        particle, segment = wallPairs(points, walls, support)
        gamma = np.ones(len(points))
        gradient = np.zeros((len(points), 2))
        if particle.size == 0:
            return gamma, gradient, (particle, segment, np.zeros((0, 2)))

        tangents, normals = walls.tangents[segment], walls.normals[segment]
        # Each end measured from the particle along the segment, u = 0 at the foot of the
        # perpendicular; taken from its own end point, so a particle near a vertex keeps its digits
        toStart = walls.starts[segment] - points[particle]
        toEnd = walls.ends[segment] - points[particle]
        offset = np.sum(toStart * normals, axis = 1)          # (r - r_a) . n on the segment's line, negative in the fluid [m]
        # The segment clipped to the support |u| < sqrt(4h^2 - c^2)
        reachAlong = np.sqrt(np.maximum(support**2 - offset**2, 0.0))
        low = np.clip(np.sum(toStart * tangents, axis = 1), -reachAlong, reachAlong)
        high = np.clip(np.sum(toEnd * tangents, axis = 1), -reachAlong, reachAlong)
        # Pieces split at the foot and at the kernel's breakpoints, each clipped into [low, high]
        splits = [low, np.zeros_like(low)]
        for breakpoint in self._breakpoints:
            inner = np.sqrt(np.maximum((breakpoint * h)**2 - offset**2, 0.0))
            splits += [-inner, inner]
        splits.append(high)
        edges = np.sort(np.clip(np.column_stack(splits), low[:, None], high[:, None]), axis = 1)
        wallIntegral = np.zeros(len(particle))
        shapeIntegral = np.zeros(len(particle))
        for piece in range(edges.shape[1] - 1):
            left, right = edges[:, piece], edges[:, piece + 1]
            halfWidth = 0.5 * (right - left)
            u = 0.5 * (right + left)[:, None] + halfWidth[:, None] * self._nodes[None, :]
            rho = np.sqrt(offset[:, None]**2 + u**2)
            weights = halfWidth[:, None] * self._weights[None, :]
            wallIntegral += np.sum(weights * self.kernel.evaluateBatch(rho, h), axis = 1)
            shapeIntegral += np.sum(weights * self._radialShape(rho / h), axis = 1) / h**2
        # The 1/rho^2 part of f in closed form: integral of c / (c^2 + u^2) over [low, high]
        span = np.arctan2(high, np.abs(offset)) - np.arctan2(low, np.abs(offset))
        angle = np.where(offset > 0.0, span, -span)
        solidShare = offset * shapeIntegral - angle / (2.0 * np.pi)
        np.subtract.at(gamma, particle, solidShare)
        pairGradients = normals * wallIntegral[:, None]
        np.add.at(gradient, particle, pairGradients)
        return gamma, gradient, (particle, segment, pairGradients)

class SemiAnalyticalTank:

    '''

    An open-topped tank, x in [0, width], bed at y = 0, with Ferrand et al.'s (2013) walls: vertex
    particles on the walls at the lattice spacing, the segments between them, and the solid closed
    around outside. Each vertex carries the volume theta / (2 pi) of a fluid particle's, theta the
    fluid's angle at it: half on a straight wall, a quarter in a corner. The fluid lattice starts one
    spacing from each wall, so the vertices' half cells and the fluid's cells tile the water.

    The solver takes the vertices as its boundary particles and the segments' integrals from
    `geometry` (`SimulationConfig.wallModel = 'semiAnalytical'`).

    Parameters:
    -----------
    width, height : float
        The tank's inside width and its walls' height, whole multiples of `spacing` [m]
    spacing : float
        The lattice spacing [m]
    kernel : SphKernel
        The solver's 2D kernel
    smoothingLength : float
        h [m]

    '''

    def __init__(self, width: float, height: float, spacing: float, kernel, smoothingLength: float) -> None:

        for name, length in (('width', width), ('height', height)):
            if abs(length / spacing - round(length / spacing)) > 1e-9:
                raise ValueError(f'The tank {name} {length} m is not a whole number of spacings {spacing} m.')
        self.width, self.height, self.spacing = float(width), float(height), float(spacing)       # [m]
        self.walls = openTankWalls(width, height, spacing, 4.0 * smoothingLength)
        backed = np.nonzero(self.walls.vertexBacked)[0]
        # The wall's segments run end to end, so segment k joins vertices k and k + 1
        self.vertices = np.vstack([self.walls.starts[backed], self.walls.ends[backed[-1:]]])
        self.segmentVertices = np.full((self.walls.count, 2), -1, dtype = int)
        self.segmentVertices[backed] = np.column_stack([np.arange(len(backed)), np.arange(len(backed)) + 1])
        # The fluid's angle at each vertex: pi less the wall's left turn there; pi at the wall's ends
        tangents = self.walls.tangents[backed]
        turn = np.zeros(len(self.vertices))
        cross = tangents[:-1, 0] * tangents[1:, 1] - tangents[:-1, 1] * tangents[1:, 0]
        dot = np.sum(tangents[:-1] * tangents[1:], axis = 1)
        turn[1:-1] = np.arctan2(cross, dot)
        self.fluidAngles = np.pi - turn
        self.geometry = WallGeometry(self.walls, kernel, smoothingLength)

    def positions(self) -> np.ndarray:
        '''The vertex particles' positions, shape (V, 2) [m].'''
        return self.vertices.copy()

    def volumes(self) -> np.ndarray:
        '''Each vertex particle's volume per unit depth, theta / (2 pi) of a fluid particle's, shape (V,) [m^2].'''
        return self.fluidAngles / (2.0 * np.pi) * self.spacing**2

    def fluidLattice(self, rows: int) -> np.ndarray:

        '''The fluid's square lattice, one spacing from each wall, `rows` rows deep, shape (N, 2) [m].'''

        columns = int(round(self.width / self.spacing)) - 1
        x = (np.arange(columns) + 1.0) * self.spacing
        y = (np.arange(rows) + 1.0) * self.spacing
        grid = np.meshgrid(x, y, indexing = 'ij')
        return np.column_stack([grid[0].ravel(), grid[1].ravel()])

    def enforce(self, particles) -> None:

        '''Return fluid that has crossed a wall a quarter spacing clear of it, with no velocity into the wall.'''

        fluid = np.nonzero(particles.isFluid)[0]
        positions, velocities = particles.positions, particles.velocities
        clearance = 0.25 * self.spacing
        for axis, bound, side in ((0, clearance, 'low'), (0, self.width - clearance, 'high'), (1, clearance, 'low')):
            values = positions[fluid, axis]
            outside = fluid[values < bound] if side == 'low' else fluid[values > bound]
            positions[outside, axis] = bound
            if side == 'low':
                velocities[outside, axis] = np.maximum(velocities[outside, axis], 0.0)
            else:
                velocities[outside, axis] = np.minimum(velocities[outside, axis], 0.0)

def _radialShapeTable(kernel, breakpoints: tuple):

    '''

    g(q) = I(q) / q^2 with I(q) = integral from 0 to q of w_1(s) s ds, w_1 the kernel at h = 1,
    tabulated on [0, 2] by exact Gauss-Legendre sums and interpolated by a cubic spline; beyond
    q = 2 it is I(2) / q^2. f(rho) = g(rho / h) / h^2.

    '''

    nodes, weights = np.polynomial.legendre.leggauss(gaussOrder)
    q = np.linspace(0.0, 2.0, radialTableSize)
    edges = sorted({0.0, 2.0, *breakpoints})
    integral = np.zeros_like(q)
    for left, right in zip(edges[:-1], edges[1:]):
        # The part of [left, right] below each q
        top = np.clip(q, left, right)
        halfWidth = 0.5 * (top - left)
        s = 0.5 * (top + left)[:, None] + halfWidth[:, None] * nodes[None, :]
        integral += np.sum(halfWidth[:, None] * weights[None, :] * kernel.evaluateBatch(s, 1.0) * s, axis = 1)
    shape = np.empty_like(q)
    shape[1:] = integral[1:] / q[1:]**2
    shape[0] = 0.5 * float(kernel.evaluateBatch(np.zeros(1), 1.0)[0])
    spline = CubicSpline(q, shape)
    total = float(integral[-1])

    def radialShape(scaled: np.ndarray) -> np.ndarray:
        inside = scaled < 2.0
        result = np.empty_like(scaled)
        result[inside] = spline(scaled[inside])
        result[~inside] = total / scaled[~inside]**2
        return result

    return radialShape
