
# -- pySurf: Surfboard Fins -- #

'''

Fins for the parametric board: each fin's shape in its own frame (a template), where it sits on
the board (a placement), the layouts a fin setup names, and the closed mesh of a placed fin.

The board frame is Surfboard's: x from the tail toward the nose, y toward the right rail, z up.
Lengths here are in inches; Surfboard converts.

    template    the fin seen side-on, in its own frame: the chord s along the board from the
                base's trailing edge, the depth d below the board's bottom, and a table over the
                depth fraction zeta = d / D of the leading and trailing edges (fractions of the
                base chord) and the largest thickness. Across the chord the thickness is elliptic,
                2 t_max sqrt(xi (1 - xi)) at chord fraction xi from the leading edge, shared
                between the outer face (toward the rail) and the inner face by `faceShare`.
    placement   the base's trailing edge in inches from the tail and, for a side fin, its centre
                line in from the rail at the base's midpoint; toe, the leading edge turned toward
                the stringer; cant, the tip leaned toward the rail.
    fit         every fin point at depth d lies d along the fin's depth axis from a base point,
                and every base point lies on the board's bottom at its own (x, y). The base follows
                the bottom, so fin and board meet without gap or overlap, within the facets.

The mesh is closed and wound outward: rings of the elliptic section at depths from the base to
near the tip, a fan over the base (the cap that lies on the bottom) and a fan to the tip.

Validation:
    Not validated. The template is a calibration to the reference thruster STL
    (assets/referenceMaterial/referenceThruster.stl), whose three fins are one rigid fin: its two
    side fins measured as depth below the local bottom at a 6 ft board and averaged
    (validation/board/referenceFins.py). The thruster's placement and toe are that STL's; its fins
    lean 1.1 to 1.7 degrees about the board's axis, the centre fin with them, which is read as a
    modeling artifact, so the cant is 0. Because the STL sets one rigid fin at one height in every
    box, its centre fin stands 4.43 in below the bottom where the template's stands 4.69. The
    twin, quad and single layouts follow shaper practice reported on the Swaylocks forum and are
    not calibrated. tests/testFins.py checks the meshes, their fit to the bottom and the
    calibration.

References:
-----------
Swaylocks forum, thruster fin placement (https://forum.swaylocks.com/t/thruster-fin-placement/33791)
    and quad fin placement (https://forum.swaylocks.com/t/quad-fin-placement/28579): side fins
    about 11 in from the tail and 1 to 2 in off the rail, centre fins 3 to 5 in from the tail, quad
    rears about 5.5 to 6 in from the tail and further off the rail, with little or no toe.
Surf Research, A. G. Fin history (https://www.surfresearch.com.au/agf.html): single fins set 5 to
    6 in from the tail by 1969.

Sean Bowman [11/30/2026]

'''

from __future__ import annotations

# Standard library imports
from dataclasses import dataclass, replace
from typing import Callable

# Third-party imports
import numpy as np
from scipy.interpolate import PchipInterpolator

# Local imports
from pysurf.errors import GeometryError, InvalidInputError

#----------------------------------------------------------------------#
# -- Template -- #
#----------------------------------------------------------------------#

@dataclass(frozen = True)
class FinTemplate:

    '''

    A fin's shape in its own frame.

    Parameters:
    -----------
    depth : float
        Base to tip, below the board's bottom [in]
    baseChord : float
        Chord where the fin leaves the bottom [in]
    stations : tuple
        Depth fractions zeta, rising from 0 at the base to 1 at the tip
    leadingEdge, trailingEdge : tuple
        Each edge's position along the chord at each station, as a fraction of the base chord from
        the base's trailing edge (toward the nose positive); the two meet at the tip
    thickness : tuple
        Largest thickness at each station, as a fraction of the base chord
    faceShare : float
        Share of the thickness on the outer face, toward the rail: 0.5 symmetric, 1 flat inside

    '''

    depth: float
    baseChord: float
    stations: tuple
    leadingEdge: tuple
    trailingEdge: tuple
    thickness: tuple
    faceShare: float = 0.5

    def __post_init__(self) -> None:
        stations = np.asarray(self.stations, dtype = float)
        if stations[0] != 0.0 or stations[-1] != 1.0 or np.any(np.diff(stations) <= 0.0):
            raise InvalidInputError('Fin template stations must rise from 0 at the base to 1 at the tip.',
                                    parameterName = 'stations', value = list(stations), validRange = 'increasing, 0 to 1')
        for name in ('leadingEdge', 'trailingEdge', 'thickness'):
            if len(getattr(self, name)) != len(stations):
                raise InvalidInputError(f'Fin template {name} needs one value per station.', parameterName = name,
                                        value = len(getattr(self, name)), validRange = f'{len(stations)} values')
        if self.depth <= 0.0 or self.baseChord <= 0.0:
            raise InvalidInputError('A fin needs a positive depth and base chord.', parameterName = 'depth',
                                    value = (self.depth, self.baseChord), validRange = '> 0')
        if not 0.0 <= self.faceShare <= 1.0:
            raise InvalidInputError('The outer face takes a share of the thickness from 0 to 1.', parameterName = 'faceShare',
                                    value = self.faceShare, validRange = '0 to 1')
        chord = np.asarray(self.leadingEdge) - np.asarray(self.trailingEdge)
        if np.any(chord[:-1] <= 0.0) or abs(chord[-1]) > 1e-12:
            raise InvalidInputError('The leading edge must lie ahead of the trailing edge, the two meeting at the tip.',
                                    parameterName = 'leadingEdge', value = list(chord), validRange = '> 0, 0 at the tip')

    def scaled(self, factor: float) -> FinTemplate:
        '''The same shape `factor` times larger in every direction.'''
        return replace(self, depth = factor * self.depth, baseChord = factor * self.baseChord)

    def section(self, zeta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

        '''

        The leading edge, trailing edge and largest thickness at depth fractions `zeta` [in], the
        edges measured along the chord from the base's trailing edge. Monotone cubics through the
        table keep the outline from overshooting between stations.

        '''

        zeta = np.clip(np.asarray(zeta, dtype = float), 0.0, 1.0)
        stations = np.asarray(self.stations, dtype = float)
        values = [PchipInterpolator(stations, np.asarray(table, dtype = float))(zeta) * self.baseChord
                  for table in (self.leadingEdge, self.trailingEdge, self.thickness)]

        return values[0], values[1], np.maximum(values[2], 0.0)

    def volume(self, samples: int = 4001) -> float:

        '''

        The template's volume [in^3]: an elliptic section of chord c and largest thickness t holds
        (pi / 4) c t, integrated over the depth by Simpson's rule on the monotone-cubic outline.

        '''

        zeta = np.linspace(0.0, 1.0, samples if samples % 2 else samples + 1)
        lead, trail, thickness = self.section(zeta)
        area = 0.25 * np.pi * (lead - trail) * thickness
        weights = np.ones_like(zeta)
        weights[1:-1:2], weights[2:-1:2] = 4.0, 2.0

        return float(self.depth * (zeta[1] - zeta[0]) / 3.0 * np.dot(weights, area))

def referenceFin() -> FinTemplate:

    '''

    The reference thruster's fin below the board's bottom, the mean of its two side fins at a 6 ft
    board: a symmetric foil 4.69 in deep on a 3.88 in base, 0.43 in thick. A calibration to that STL.

    '''

    return FinTemplate(depth = referenceTable['depth'], baseChord = referenceTable['baseChord'],
                       stations = tuple(referenceTable['stations']), leadingEdge = tuple(referenceTable['leadingEdge']),
                       trailingEdge = tuple(referenceTable['trailingEdge']), thickness = tuple(referenceTable['thickness']))

# The reference thruster STL's two side fins, measured as depth below the local bottom and averaged
# (validation/board/referenceFins.py, results/referenceFins.json): edges as fractions of the base
# chord from the base's trailing edge, thickness as a fraction of the base chord
referenceTable = {
    'depth': 4.6863,
    'baseChord': 3.8829,
    'stations': [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.93, 0.96, 0.98, 0.99, 1.0],
    'leadingEdge': [1.0, 0.9696, 0.9339, 0.8973, 0.8601, 0.82, 0.7776, 0.7322, 0.6838, 0.6334, 0.5794, 0.5253, 0.469, 0.4089, 0.3442, 0.2727, 0.19, 0.0947, -0.0129, -0.0867, -0.1718, -0.2426, -0.2874, -0.4217],
    'trailingEdge': [0.0, -0.0125, -0.0107, -0.0096, -0.0105, -0.0141, -0.0221, -0.0379, -0.0617, -0.0939, -0.129, -0.1714, -0.2236, -0.287, -0.368, -0.4621, -0.5531, -0.6177, -0.6386, -0.6322, -0.6023, -0.5639, -0.5387, -0.4217],
    'thickness': [0.1099, 0.1106, 0.1105, 0.1101, 0.1093, 0.1078, 0.1055, 0.1024, 0.099, 0.0952, 0.0917, 0.0886, 0.0859, 0.0832, 0.0802, 0.0766, 0.0722, 0.0665, 0.0585, 0.0517, 0.0422, 0.0329, 0.0258, 0.0],
}

#----------------------------------------------------------------------#
# -- Placement and Layouts -- #
#----------------------------------------------------------------------#

@dataclass(frozen = True)
class FinPlacement:

    '''

    Where one fin sits on the board.

    Parameters:
    -----------
    template : FinTemplate
        The fin's shape
    fromTail : float
        The base's trailing edge, from the tail [in]
    side : int
        +1 for a fin toward the right rail, -1 toward the left, 0 on the stringer
    fromRail : float
        A side fin's base centre line in from the rail, at the base's midpoint [in]
    toe : float
        The leading edge turned toward the stringer [deg]
    cant : float
        The tip leaned toward the rail [deg]; a fin on the stringer leans toward +y

    '''

    template: FinTemplate
    fromTail: float
    side: int = 0
    fromRail: float = 0.0
    toe: float = 0.0
    cant: float = 0.0

# The reference thruster's placement at a 6 ft board (validation/board/results/referenceFins.json)
referencePlacement = {'sideFromTail': 11.17, 'sideFromRail': 1.67, 'sideToe': 2.05, 'centreFromTail': 3.49}

def finLayout(setup: str) -> list[FinPlacement]:

    '''

    The fins a fin setup names, from the tail forward.

    The thruster is the reference STL's, a calibration to that board. The twin keeps the thruster's
    side pair; the quad adds a rear pair 5.75 in from the tail, 0.625 in further off the rail and
    without toe; the single is the template scaled to 7 in deep, 5.5 in from the tail. Those three
    follow shaper practice and are not calibrated.

    Parameters:
    -----------
    setup : str
        'thruster', 'twin', 'quad' or 'single'

    Returns:
    --------
    list[FinPlacement]

    '''

    fin = referenceFin()
    tail, rail, toe = referencePlacement['sideFromTail'], referencePlacement['sideFromRail'], referencePlacement['sideToe']
    sides = [FinPlacement(fin, tail, side, rail, toe) for side in (-1, 1)]
    match setup:
        case 'thruster':
            return [FinPlacement(fin, referencePlacement['centreFromTail'])] + sides
        case 'twin':
            return sides
        case 'quad':
            return [FinPlacement(fin, 5.75, side, rail + 0.625) for side in (-1, 1)] + sides
        case 'single':
            return [FinPlacement(fin.scaled(7.0 / fin.depth), 5.5)]
        case _:
            raise InvalidInputError(f'No fin layout for setup {setup!r}.', parameterName = 'finConfig', value = setup,
                                    validRange = "'thruster', 'twin', 'quad' or 'single'")

#----------------------------------------------------------------------#
# -- Mesh -- #
#----------------------------------------------------------------------#

def finFrame(placement: FinPlacement, halfWidth: Callable) -> dict:

    '''

    The fin's frame on the board: the base's trailing edge in plan (2,), the chord direction (2,),
    the outer direction (2,), toward the rail or +y on the stringer, and the depth axis (3,), all in
    inches.

    '''

    template, side = placement.template, placement.side
    toe, cant = np.radians(placement.toe), np.radians(placement.cant)
    if side == 0:
        chord, outer = np.array([np.cos(toe), np.sin(toe)]), np.array([-np.sin(toe), np.cos(toe)])
        centreY = 0.0
    else:
        # Toe turns the leading edge toward the stringer, so on the right rail the chord runs to -y
        chord = np.array([np.cos(toe), -side * np.sin(toe)])
        outer = np.array([np.sin(toe), side * np.cos(toe)])                    # square to the chord, toward the rail
        middleX = placement.fromTail + 0.5 * template.baseChord * chord[0]
        centreY = side * (float(halfWidth(middleX)) - placement.fromRail)
    # The trailing edge lies half a chord behind the base's midpoint, along the toed chord
    trailingEdge = np.array([placement.fromTail, centreY - (0.0 if side == 0 else 0.5 * template.baseChord * chord[1])])
    depthAxis = np.array([np.sin(cant) * outer[0], np.sin(cant) * outer[1], -np.cos(cant)])

    return {'trailingEdge': trailingEdge, 'chord': chord, 'outer': outer, 'depthAxis': depthAxis}

def finMesh(placement: FinPlacement, bottomHeight: Callable, halfWidth: Callable, depthLevels: int = 48,
            chordPoints: int = 33) -> dict:

    '''

    The closed, outward mesh of a placed fin [in].

    Rings of the elliptic section at depth fractions clustered toward the base and the tip, the
    leading and trailing edges shared by both faces; a fan over the base whose every vertex lies on
    the board's bottom; a fan from the last ring to the tip.

    Parameters:
    -----------
    placement : FinPlacement
        The fin and where it sits
    bottomHeight : callable
        z of the board's bottom at plan positions (x, y) [in]
    halfWidth : callable
        The planform's half-width at x [in]
    depthLevels : int
        Rings from the base to the tip, the tip a point
    chordPoints : int
        Points along each face of a ring, the leading and trailing edges included

    Returns:
    --------
    dict : 'vertices' (N, 3) [in], 'faces' (M, 3), 'baseFaces' (M,) bool for the cap on the bottom,
        'baseOutline' (K, 2) the cap's outline in plan [in]

    Raises:
    -------
    GeometryError : If the fin's base falls outside the planform.

    '''

    template = placement.template
    frame = finFrame(placement, halfWidth)
    # Clustered toward the base, where the fin meets the board, and toward the rounded tip
    zeta = 0.5 * (1.0 - np.cos(np.pi * np.arange(depthLevels) / depthLevels))
    lead, trail, thickness = template.section(zeta)
    tipLead, _, _ = template.section(np.array([1.0]))
    xi = 0.5 * (1.0 - np.cos(np.pi * np.arange(chordPoints) / (chordPoints - 1)))     # 0 at the leading edge

    # One ring per level: out along the outer face from the trailing edge to the leading edge, back along the inner
    ringXi = np.concatenate([xi[::-1], xi[1:-1]])
    ringFace = np.concatenate([np.full(chordPoints, template.faceShare), np.full(chordPoints - 2, template.faceShare - 1.0)])
    chordPos = lead[:, None] - ringXi[None, :] * (lead - trail)[:, None]                 # along the chord [in]
    across = 2.0 * thickness[:, None] * np.sqrt(ringXi * (1.0 - ringXi))[None, :] * ringFace[None, :]
    depth = (zeta * template.depth)[:, None] * np.ones_like(ringXi)[None, :]

    def place(s: np.ndarray, n: np.ndarray, d: np.ndarray) -> np.ndarray:
        '''Board positions of fin points (chord, across, depth): base point on the bottom, then down the depth axis.'''
        plan = frame['trailingEdge'] + s[..., None] * frame['chord'] + n[..., None] * frame['outer']
        base = np.concatenate([plan, bottomHeight(plan[..., 0], plan[..., 1])[..., None]], axis = -1)
        return base + d[..., None] * frame['depthAxis']

    rings = place(chordPos, across, depth).reshape(-1, 3)
    count = ringXi.size
    baseOutline = (frame['trailingEdge'] + chordPos[0, :, None] * frame['chord'] + across[0, :, None] * frame['outer'])
    x, y = baseOutline[:, 0], baseOutline[:, 1]
    if np.any(np.abs(y) > halfWidth(x) - 0.25):
        raise GeometryError('A fin\'s base reaches within a quarter inch of the rail or past it.')
    baseCentre = place(np.array([0.5 * (lead[0] + trail[0])]), np.array([0.0]), np.array([0.0]))
    tip = place(tipLead, np.array([0.0]), np.array([template.depth]))
    vertices = np.vstack([rings, baseCentre, tip])
    centreIndex, tipIndex = len(rings), len(rings) + 1

    # Quads between neighbouring rings, then the two fans
    k, j = np.meshgrid(np.arange(depthLevels - 1), np.arange(count), indexing = 'ij')
    here, ahead = k * count + j, k * count + (j + 1) % count
    sides = np.vstack([np.stack([here, here + count, ahead + count], -1).reshape(-1, 3),
                       np.stack([here, ahead + count, ahead], -1).reshape(-1, 3)])
    # Each fan runs its ring the other way from the band beside it, so every edge is used once each way
    ring0 = np.arange(count)
    cap = np.stack([np.full(count, centreIndex), ring0, np.roll(ring0, -1)], -1)
    last = (depthLevels - 1) * count + np.arange(count)
    tipFan = np.stack([np.roll(last, -1), last, np.full(count, tipIndex)], -1)
    faces = np.vstack([sides, cap, tipFan])
    baseFaces = np.zeros(len(faces), dtype = bool)
    baseFaces[len(sides):len(sides) + count] = True

    # Wind every face outward: the enclosed volume must come out positive
    a, b, c = (vertices[faces[:, n]] - vertices.mean(axis = 0) for n in range(3))
    if np.einsum('ij,ij->i', a, np.cross(b, c)).sum() < 0.0:
        faces = faces[:, ::-1]

    return {'vertices': vertices, 'faces': faces, 'baseFaces': baseFaces, 'baseOutline': baseOutline}
