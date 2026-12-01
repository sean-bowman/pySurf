
# -- pySurf: Surfboard Fins and the Board as a Body -- #

'''

Roadmap item 11a's checks, set before the fins were built: the fins (pysurf.fins) and the board's
outputs for a coupling to the water (Surfboard.bottomHeight, massProperties, surfacePoints,
signedDistance).

    combinations    every nose, tail and fin setup with the rocker preset that builds a board:
                    board and fins closed and wound outward; fin bases on the analytic bottom
                    within 1e-9 ft and on the board mesh within 0.005 in; every other fin vertex
                    below the bottom; bases at least 0.25 in inside the rail; no fin vertex inside
                    another fin. The 'flat' and 'medium' rocker presets put the deck below the
                    bottom at the nose and build no board, with or without fins
    mass            the board's mass properties against trimesh's (two implementations, a
                    cross-check); the board and fins together against the sum of their parts
    fin volume      on a flat bottom, the mesh against the template's integral within 1 percent
    calibration     the default thruster's side fins against the reference STL's
                    (validation/board/results/referenceFins.json): base chord and tip depth within
                    2 percent, toe within 0.1 deg, volume within 3 percent, centroid depth below the
                    bottom within 0.1 in. The template is the mean of those two fins, so this is a
                    calibration; the centre fin is printed, not held to it
    surface points  no two closer than 0.8 of the spacing; every point of a dense sample of the
                    outside within one spacing of one; none on a fin's base cap or under it
    signed distance points offset 1 mm either way along the normals of the board's surface,
                    between 0.1 and 0.9 of its length where it is thicker than the offset, read
                    +-1 mm within 1 percent

Sean Bowman [11/30/2026]

'''

import functools
import itertools
import json
from pathlib import Path

import numpy as np
import pytest

trimesh = pytest.importorskip('trimesh')
pytest.importorskip('rtree')

from matplotlib.path import Path as PlanPath
from scipy.spatial import cKDTree

from pysurf import fins
from pysurf.errors import GeometryError
from pysurf.geometryTools import meshMassProperties
from pysurf.Surfboard import Surfboard

recordPath = Path(__file__).resolve().parents[1] / 'validation' / 'board' / 'results' / 'referenceFins.json'
inchesPerFoot = 12.0

def smallBoard(**settings) -> Surfboard:
    '''A board at the export test's reduced resolution, its geometry and fins generated.'''
    board = Surfboard(**settings)
    board.resolution = 200
    board.numCrossSectionPoints = 25
    board.generateGeometry()
    return board

@functools.lru_cache(maxsize = None)
def defaultBoard() -> Surfboard:
    board = Surfboard()
    board.generateGeometry()
    return board

def closedAndOutward(vertices: np.ndarray, faces: np.ndarray) -> bool:
    '''Closed by its own indices, no points merged, and wound outward.'''
    mesh = trimesh.Trimesh(vertices, faces, process = False, validate = False)
    return bool(mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0.0)

def baseVertices(fin: dict) -> np.ndarray:
    return np.unique(fin['faces'][fin['baseFaces']])

#----------------------------------------------------------------------#
# -- Every Combination -- #
#----------------------------------------------------------------------#

@pytest.mark.parametrize('finConfig', ['thruster', 'twin', 'quad', 'single'])
def testEveryBoardAndFinIsClosedAndTheFinsSitOnTheBottom(finConfig):

    for nose, tail in itertools.product(('point', 'round', 'fish'), ('squash', 'round', 'pin', 'fish')):
        board = smallBoard(noseShape = nose, tailShape = tail, rockerProfile = 'aggressive', finConfig = finConfig)
        label = f'{nose} nose, {tail} tail, {finConfig}'
        bodies = board.bodyMeshes(units = 'in')
        boardMesh = trimesh.Trimesh(bodies[0]['vertices'], bodies[0]['faces'], process = False, validate = False)
        assert closedAndOutward(bodies[0]['vertices'], bodies[0]['faces']), label
        finMeshes = []
        for fin, body in zip(board.fins, bodies[1:]):
            assert closedAndOutward(body['vertices'], body['faces']), label
            base = baseVertices(fin)
            x, y, z = fin['vertices'].T
            bottom = board.bottomHeight(x, y)
            # On the analytic bottom, and on the faceted board mesh by an upward ray at each base vertex
            assert np.abs(bottom[base] - z[base]).max() < 1e-9, label
            origins = np.column_stack([x[base], y[base], np.full(len(base), -1.0)]) * inchesPerFoot
            hits, rays, _ = boardMesh.ray.intersects_location(origins, np.tile([0.0, 0.0, 1.0], (len(base), 1)))
            meshBottom = np.full(len(base), np.nan)
            for ray in np.unique(rays):
                meshBottom[ray] = hits[rays == ray, 2].min()
            assert np.nanmax(np.abs(meshBottom - inchesPerFoot * z[base])) < 0.005 and not np.isnan(meshBottom).any(), label
            others = np.setdiff1d(np.arange(len(z)), base)
            assert np.all(z[others] < bottom[others]), label
            outline = fin['baseOutline'] * inchesPerFoot
            half = inchesPerFoot * np.interp(outline[:, 0] / inchesPerFoot, board.geometryData['xBoardOutline'],
                                             board.geometryData['rBoardOutline'])
            assert np.all(np.abs(outline[:, 1]) <= half - 0.25), label
            finMeshes.append(trimesh.Trimesh(body['vertices'], body['faces'], process = False, validate = False))
        for first, second in itertools.permutations(range(len(finMeshes)), 2):
            assert not finMeshes[second].contains(finMeshes[first].vertices).any(), label

@pytest.mark.xfail(raises = GeometryError, strict = True,
                   reason = 'the preset puts the deck below the bottom at the nose; the presets need new values')
@pytest.mark.parametrize('rocker', ['flat', 'medium'])
def testTheFlatAndMediumRockerPresetsBuildABoard(rocker):

    '''A known defect of the presets, before any fin: their deck rocker falls below the bottom rocker at the nose.'''

    smallBoard(rockerProfile = rocker)

@pytest.mark.parametrize('tailShape', ['round', 'squash'])
def testTheFullResolutionFileLoadsAsClosedBodies(tailShape, tmp_path):

    '''A reader that merges the file's float32 points must find the board and three fins, each closed.'''

    board = Surfboard(tailShape = tailShape)
    board.generateGeometry()
    mesh = trimesh.load(board.exportGeometry(str(tmp_path / 'board'), includeFins = True))
    bodies = mesh.split(only_watertight = False)

    assert len(bodies) == 4
    assert mesh.is_watertight and mesh.is_winding_consistent

#----------------------------------------------------------------------#
# -- Mass Properties -- #
#----------------------------------------------------------------------#

def testTheBoardsMassPropertiesMatchTrimeshs():

    '''Two implementations of the same integrals: a cross-check, not a validation.'''

    board = smallBoard()
    body = board.bodyMeshes(units = 'm')[0]
    ours = meshMassProperties(body['vertices'], body['faces'], 120.0)
    mesh = trimesh.Trimesh(body['vertices'], body['faces'], process = False)
    mesh.density = 120.0
    theirs = mesh.mass_properties

    assert ours['volume'] == pytest.approx(theirs['volume'], rel = 1e-6)
    assert ours['centreOfMass'] == pytest.approx(theirs['center_mass'], rel = 1e-6, abs = 1e-9)
    assert ours['inertia'] == pytest.approx(theirs['inertia'], rel = 1e-6, abs = 1e-9 * np.abs(theirs['inertia']).max())

def testTheBoardWithItsFinsIsTheSumOfItsParts():

    # With one density the bodies, which only touch, hold the same integrals as one mesh of all their faces
    board = smallBoard()
    together = board.massProperties(boardDensity = 1000.0, finDensity = 1000.0)['total']
    bodies = board.bodyMeshes(units = 'm')
    offsets = np.cumsum([0] + [len(body['vertices']) for body in bodies[:-1]])
    vertices = np.vstack([body['vertices'] for body in bodies])
    faces = np.vstack([body['faces'] + offset for body, offset in zip(bodies, offsets)])
    union = meshMassProperties(vertices, faces, 1000.0)

    assert together['mass'] == pytest.approx(union['mass'], rel = 1e-9)
    assert together['centreOfMass'] == pytest.approx(union['centreOfMass'], rel = 1e-9, abs = 1e-12)
    assert together['inertia'] == pytest.approx(union['inertia'], rel = 1e-9, abs = 1e-12 * np.abs(union['inertia']).max())

def testDensitiesMustBeGivenAndPositive():

    with pytest.raises(ValueError):
        smallBoard().massProperties(boardDensity = 0.0, finDensity = 1600.0)

#----------------------------------------------------------------------#
# -- Template -- #
#----------------------------------------------------------------------#

def testAFinOnAFlatBottomHoldsTheTemplatesVolume():

    template = fins.referenceFin()
    mesh = fins.finMesh(fins.FinPlacement(template, 0.0), lambda x, y: 0.0 * np.asarray(x),
                        lambda x: 100.0 + 0.0 * np.asarray(x))

    assert closedAndOutward(mesh['vertices'], mesh['faces'])
    assert meshMassProperties(mesh['vertices'], mesh['faces'])['volume'] == pytest.approx(template.volume(), rel = 0.01)

def testAnEllipticThicknessGivesAQuarterPiOfChordTimesThickness():

    # A rectangle of a fin, 2 in chord, 0.2 in thick, 3 in deep: pi / 4 * 2 * 0.2 * 3
    template = fins.FinTemplate(depth = 3.0, baseChord = 2.0, stations = (0.0, 0.999, 1.0), leadingEdge = (1.0, 1.0, 0.5),
                                trailingEdge = (0.0, 0.0, 0.5), thickness = (0.1, 0.1, 0.0))

    assert template.volume() == pytest.approx(0.25 * np.pi * 2.0 * 0.2 * 3.0, rel = 2e-3)

@pytest.mark.parametrize('field, value', [('stations', (0.0, 0.5)), ('faceShare', 1.5), ('depth', -1.0)])
def testABadTemplateIsRefused(field, value):

    settings = dict(depth = 4.0, baseChord = 4.0, stations = (0.0, 0.5, 1.0), leadingEdge = (1.0, 0.6, 0.2),
                    trailingEdge = (0.0, -0.1, 0.2), thickness = (0.1, 0.08, 0.0))
    settings[field] = value

    with pytest.raises(ValueError):
        fins.FinTemplate(**settings)

def testTheTemplateIsTheMeasuredOne():

    record = json.loads(recordPath.read_text(encoding = 'utf-8'))
    table, placement = record['template'], record['placement']

    for key in ('depth', 'baseChord'):
        assert fins.referenceTable[key] == pytest.approx(table[key], abs = 1e-9)
    for key in ('stations', 'leadingEdge', 'trailingEdge', 'thickness'):
        assert fins.referenceTable[key] == pytest.approx(table[key], abs = 1e-9), key
    assert fins.referencePlacement == pytest.approx(placement, abs = 1e-9)

#----------------------------------------------------------------------#
# -- Calibration Against the Reference STL -- #
#----------------------------------------------------------------------#

def finReadings(board: Surfboard, fin: dict) -> dict:

    '''A placed fin's base chord, tip depth below the local bottom, volume and centroid depth [in, in^3].'''

    placement = fin['placement']
    vertices = fin['vertices'] * inchesPerFoot
    depth = inchesPerFoot * board.bottomHeight(fin['vertices'][:, 0], fin['vertices'][:, 1]) - vertices[:, 2]
    frame = fins.finFrame(placement, lambda x: inchesPerFoot * np.interp(np.asarray(x) / inchesPerFoot,
                                                                         board.geometryData['xBoardOutline'],
                                                                         board.geometryData['rBoardOutline']))
    along = fin['baseOutline'] * inchesPerFoot @ frame['chord']
    properties = meshMassProperties(vertices, fin['faces'])
    centre = properties['centreOfMass']

    return {'baseChord': float(np.ptp(along)), 'tipDepth': float(depth.max()), 'volume': properties['volume'],
            'centroidDepth': float(inchesPerFoot * board.bottomHeight(centre[0] / inchesPerFoot, centre[1] / inchesPerFoot)
                                   - centre[2]), 'toe': placement.toe}

def testTheThrusterSideFinsReproduceTheReferences():

    '''A calibration: the template is the mean of the reference's two side fins.'''

    record = json.loads(recordPath.read_text(encoding = 'utf-8'))
    board = defaultBoard()
    side = record['sideMean']
    for fin in board.fins:
        reading = finReadings(board, fin)
        reference = record['fins']['centre'] if fin['placement'].side == 0 else side
        print(f"side {fin['placement'].side:+d}: base chord {reading['baseChord']:.3f} (reference {reference['baseChord']:.3f}), "
              f"tip depth {reading['tipDepth']:.3f} ({reference['tipDepth']:.3f}), volume {reading['volume']:.3f} "
              f"({reference['exposedVolume']:.3f}), centroid depth {reading['centroidDepth']:.3f} "
              f"({reference['exposedCentroidDepth']:.3f})")
        if fin['placement'].side == 0:
            continue
        assert reading['baseChord'] == pytest.approx(side['baseChord'], rel = 0.02)
        assert reading['tipDepth'] == pytest.approx(side['tipDepth'], rel = 0.02)
        assert reading['toe'] == pytest.approx(side['toe'], abs = 0.1)
        assert reading['volume'] == pytest.approx(side['exposedVolume'], rel = 0.03)
        assert reading['centroidDepth'] == pytest.approx(side['exposedCentroidDepth'], abs = 0.1)

#----------------------------------------------------------------------#
# -- Bottom, Surface Points and Signed Distance -- #
#----------------------------------------------------------------------#

def testTheBottomHeightIsTheSectionsBottom():

    # A section of no width (a round tail's tip) stacks its contour on one vertical line, where the bottom is the rocker
    board = smallBoard()
    data = board.geometryData
    wide = data['bottomY'][:, -1] > 0.0

    assert board.bottomHeight(data['bottomX'][wide], data['bottomY'][wide]) == pytest.approx(data['bottomZ'][wide], abs = 1e-12)
    assert board.bottomHeight(data['bottomX'][wide], -data['bottomY'][wide]) == pytest.approx(data['bottomZ'][wide], abs = 1e-12)

def testSurfacePointsKeepTheirSpacingCoverTheOutsideAndMissTheFinBases():

    board = defaultBoard()
    spacing = 0.02                                                            # [m]
    points, normals, owners = board.surfacePoints(spacing, seed = 2)
    gaps, _ = cKDTree(points).query(points, k = 2)

    # A dense sample of the outside: the board's surface off the fins' bases, the fins' surfaces off their caps
    bodies = board.bodyMeshes(units = 'm')
    dense = []
    for index, body in enumerate(bodies):
        mesh = trimesh.Trimesh(body['vertices'], body['faces'][~body['baseFaces']], process = False, validate = False)
        sample, _ = trimesh.sample.sample_surface(mesh, 40000 if index == 0 else 2000, seed = index)
        dense.append(sample)
    dense = np.vstack(dense)
    reach, _ = cKDTree(points).query(dense)

    # No board point inside a fin's base outline on the bottom
    metresPerFoot = 0.3048
    boardPoints = points[owners == 0]
    boardNormals = normals[owners == 0]
    for fin in board.fins:
        inside = PlanPath(fin['baseOutline'] * metresPerFoot).contains_points(boardPoints[:, :2]) & (boardNormals[:, 2] < 0.0)
        assert not inside.any()

    assert gaps[:, 1].min() >= 0.8 * spacing - 1e-12
    assert reach.max() <= spacing, reach.max() / spacing

def testTheSignedDistanceReadsAnOffsetAlongTheNormals():

    board = defaultBoard()
    points, normals, owners = board.surfacePoints(0.03, seed = 1)
    keep = owners == 0
    points, normals = points[keep], normals[keep]
    length = board.totalLength * 0.3048
    # Between 0.1 and 0.9 of the length, where the board is thicker than twice the offset
    middle = (points[:, 0] > 0.1 * length) & (points[:, 0] < 0.9 * length)
    points, normals = points[middle], normals[middle]
    offset = 0.001                                                            # [m]
    outside = board.signedDistance(points + offset * normals)
    inside = board.signedDistance(points - offset * normals)

    assert outside == pytest.approx(np.full(len(points), offset), rel = 0.01)
    assert inside == pytest.approx(np.full(len(points), -offset), rel = 0.01)
