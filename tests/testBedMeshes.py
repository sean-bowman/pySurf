# -- pySurf: Beds from Triangle Meshes -- #

'''

Checks of the mesh readers in pysurf.bathymetry: `HeightField.fromMesh`, `Bathymetry.fromMesh` and
`meshTopElevation`. STL stores float32, so every bound is 1e-6 of the bed's extent.

A plane bed reads back exactly off its mesh's vertices, and any bed's mesh reads as the
interpolant of its own triangles, computed here cell by cell. A ridge and a reef written from one
grid as STL and as a text grid read the same through `fromMesh` and `fromGridFile`, at the nodes
and inside the bounds. An extruded reef's profile keeps every vertex, and a vertical face becomes a
step of 1e-6 of the profile's length. A y-up OBJ in millimeters reads as the STL in meters. A mesh
that leaves the bounds or the line uncovered is refused.

Sean Bowman [12/11/2026]

'''

import numpy as np
import pytest
import trimesh

from pysurf.bathymetry import Bathymetry, HeightField, loadMesh, meshTopElevation
from pysurf.errors import InvalidInputError
from pysurf.exports import py2cad

def gridMesh(path, x: np.ndarray, y: np.ndarray, z: np.ndarray):

    '''A bed's grid written as STL by `exports.py2cad`: each cell two triangles across its (i, j) to (i + 1, j + 1) diagonal.'''

    gridX, gridY = np.meshgrid(x, y)
    py2cad(str(path), gridX, gridY, z)

    return path

def cellInterpolant(x: np.ndarray, y: np.ndarray, z: np.ndarray, qx: np.ndarray, qy: np.ndarray) -> np.ndarray:

    '''

    The surface `gridMesh` writes, at (qx, qy) pairs: in cell (i, j), with u and v its local
    coordinates, the triangle u >= v through z00, z10 and z11, or the triangle v >= u through z00,
    z01 and z11 (first index along x).

    '''

    dx, dy = x[1] - x[0], y[1] - y[0]
    j = np.clip(((qx - x[0]) // dx).astype(int), 0, x.size - 2)
    i = np.clip(((qy - y[0]) // dy).astype(int), 0, y.size - 2)
    u, v = (qx - x[j]) / dx, (qy - y[i]) / dy
    z00, z10, z01, z11 = z[i, j], z[i, j + 1], z[i + 1, j], z[i + 1, j + 1]

    return np.where(u >= v, z00 + u * (z10 - z00) + v * (z11 - z10), z00 + v * (z01 - z00) + u * (z11 - z01))

#----------------------------------------------------------------------#
# -- Height Fields from Meshes -- #
#----------------------------------------------------------------------#

def testAPlaneBedReadsBackOffItsVertices(tmp_path):

    x, y = np.linspace(0.0, 10.0, 41), np.linspace(-3.0, 3.0, 25)
    plane = lambda px, py: 0.1 * px - 0.05 * py + 0.3
    path = gridMesh(tmp_path / 'plane.stl', x, y, plane(*np.meshgrid(x, y)))
    # 0.07 m does not divide the cells of 0.25 m, so the nodes fall between the vertices
    field = HeightField.fromMesh(path, 0.07, stillWaterLevel = 1.0)
    gridX, gridY = np.meshgrid(field.x, field.y)
    inside = (gridX >= 0.0) & (gridX <= 10.0) & (gridY >= -3.0) & (gridY <= 3.0)

    assert field.bounds == pytest.approx((0.0, 10.0, -3.0, 3.0))
    assert np.max(np.abs(field.z - plane(gridX, gridY))[inside]) < 1e-6 * 10.0
    # The padding beyond the mesh repeats the nearest node inside the bounds
    assert field.z[0, 0] == field.z[2, 2]
    assert np.array_equal(field.z[:, -1], field.z[:, -3])

def testAMeshReadsAsTheInterpolantOfItsOwnTriangles(tmp_path):

    x, y = np.linspace(0.0, 19.0, 77), np.linspace(-4.0, 4.0, 33)
    ridge = HeightField.ridge(0.25).elevation
    z = ridge(*np.meshgrid(x, y)).astype(np.float32).astype(float)
    path = gridMesh(tmp_path / 'ridge.stl', x, y, z)
    vertices, faces = loadMesh(path)
    rng = np.random.default_rng(5)
    qx, qy = np.sort(rng.uniform(0.0, 19.0, 300)), np.sort(rng.uniform(-4.0, 4.0, 200))
    top = meshTopElevation(vertices, faces, qx, qy)
    gridX, gridY = np.meshgrid(qx, qy)

    assert np.max(np.abs(top - cellInterpolant(x, y, z, gridX, gridY))) < 1e-6 * 19.0

def testTwoOverlappingSurfacesReadTheTopOne():

    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1]], dtype = float)
    faces = np.array([[0, 1, 2], [3, 4, 5]])
    top = meshTopElevation(vertices, faces, np.array([0.2, 0.9]), np.array([0.2]))

    assert top[0, 0] == pytest.approx(1.0)
    assert np.isnan(top[0, 1])

def reefElevation(x: np.ndarray, y: np.ndarray) -> np.ndarray:

    '''A reef across the tank: Oregon State's 1:12 face to a flat, its crest bending with y.'''

    profile = Bathymetry.reefBreak(depth = 2.66, toeX = 5.0, faceSlope = 1.0 / 12.0, reefDepth = 0.3, reefLength = 20.0)

    return profile.elevation(x - 0.4 * np.cos(0.5 * y))

@pytest.mark.parametrize('bed', ['ridge', 'reef'])
def testTheMeshAndTheTextGridReadTheSameBed(tmp_path, bed):

    if bed == 'ridge':
        field = HeightField.ridge(0.25, gridSpacing = 1.0 / 16.0)
    else:
        field = HeightField.fromFunction(reefElevation, (0.0, 40.0, -3.0, 3.0), 0.1, stillWaterLevel = 2.66)
    path = gridMesh(tmp_path / f'{bed}.stl', field.x, field.y, field.z)
    gridX, gridY = np.meshgrid(field.x, field.y)
    rows = np.column_stack([gridX.ravel(), gridY.ravel(), field.z.ravel()])
    np.savetxt(tmp_path / f'{bed}.txt', rows, fmt = '%.17g')
    fromMesh = HeightField.fromMesh(path, field.spacingX, field.stillWaterLevel, bounds = field.bounds)
    fromText = HeightField.fromGridFile(tmp_path / f'{bed}.txt', field.stillWaterLevel, bounds = field.bounds)
    extent = max(float(np.ptp(field.x)), float(np.ptp(field.z)))
    rng = np.random.default_rng(7)
    startX, endX, startY, endY = field.bounds
    px, py = rng.uniform(startX, endX, 10_000), rng.uniform(startY, endY, 10_000)

    assert fromMesh.x == pytest.approx(fromText.x, abs = 1e-9) and fromMesh.y == pytest.approx(fromText.y, abs = 1e-9)
    assert np.max(np.abs(fromMesh.z - fromText.z)) < 1e-6 * extent
    assert np.max(np.abs(fromMesh.elevation(px, py) - fromText.elevation(px, py))) < 1e-6 * extent

def testAYUpObjInMillimetersReadsAsTheStlInMeters(tmp_path):

    field = HeightField.fromFunction(reefElevation, (0.0, 40.0, -3.0, 3.0), 0.25, stillWaterLevel = 2.66)
    stl = HeightField.fromMesh(gridMesh(tmp_path / 'reef.stl', field.x, field.y, field.z), 0.2, 2.66, bounds = field.bounds)
    vertices, faces = loadMesh(tmp_path / 'reef.stl')
    # A y-up file in millimeters holds (x, z, -y) in 1000ths of a meter
    yUp = 1000.0 * np.column_stack([vertices[:, 0], vertices[:, 2], -vertices[:, 1]])
    trimesh.Trimesh(yUp, faces, process = False).export(tmp_path / 'reef.obj')
    obj = HeightField.fromMesh(tmp_path / 'reef.obj', 0.2, 2.66, bounds = field.bounds, scale = 0.001, upAxis = 'y')

    assert np.max(np.abs(obj.z - stl.z)) < 1e-6 * 40.0

def testAMeshThatLeavesTheBoundsUncoveredIsRefused(tmp_path):

    x, y = np.linspace(0.0, 10.0, 11), np.linspace(0.0, 2.0, 5)
    path = gridMesh(tmp_path / 'small.stl', x, y, np.zeros((5, 11)))

    with pytest.raises(InvalidInputError):
        HeightField.fromMesh(path, 0.5, 1.0, bounds = (0.0, 12.0, 0.0, 2.0))
    with pytest.raises(InvalidInputError):
        loadMesh(path, upAxis = 'x')
    with pytest.raises(InvalidInputError):
        loadMesh(path, scale = 0.0)
    with pytest.raises(InvalidInputError):
        loadMesh((np.zeros((3, 3)), np.array([[0, 1, 3]])))

#----------------------------------------------------------------------#
# -- Profiles from Meshes -- #
#----------------------------------------------------------------------#

def testTheProfileOfAnExtrudedReefIsExact(tmp_path):

    reef = Bathymetry.reefBreak(depth = 10.0, toeX = 50.0, faceSlope = 0.2, reefDepth = 2.5, reefLength = 40.0,
                                lagoonDepth = 4.0, lagoonLength = 6.0, beachSlope = 0.05, beachHeight = 1.0)
    path = gridMesh(tmp_path / 'reef.stl', reef.x, np.array([-1.0, 0.5, 1.0]), np.tile(reef.z, (3, 1)))
    profile = Bathymetry.fromMesh(path, stillWaterLevel = 10.0, y = 0.2)
    query = np.linspace(reef.startX, reef.endX, 1000)
    extent = float(reef.endX - reef.startX)

    assert profile.startX == pytest.approx(reef.startX) and profile.endX == pytest.approx(reef.endX)
    assert np.min(np.abs(profile.x[:, None] - reef.x[None, :]), axis = 0).max() < 1e-6 * extent
    assert np.max(np.abs(profile.elevation(query) - reef.elevation(query))) < 1e-6 * extent
    assert np.max(np.abs(profile.elevation(reef.x) - reef.z)) < 1e-6 * extent

def testAVerticalFaceBecomesAStepOfItsWidth():

    # A bed at z = 0 to x = 5, a vertical face, then z = 1 to x = 10, across -1 <= y <= 1
    vertices = np.array([[0, -1, 0], [5, -1, 0], [5, 1, 0], [0, 1, 0], [5, -1, 1], [10, -1, 1], [10, 1, 1], [5, 1, 1]],
                        dtype = float)
    faces = np.array([[0, 1, 2], [0, 2, 3], [1, 4, 7], [1, 7, 2], [4, 5, 6], [4, 6, 7]])
    profile = Bathymetry.fromMesh((vertices, faces), stillWaterLevel = 2.0, y = 0.3)
    width = 1e-6 * 10.0

    assert profile.elevation(np.array([0.0, 2.0, 5.0])) == pytest.approx([0.0, 0.0, 0.0])
    assert profile.elevation(np.array([5.0 + width, 7.0, 10.0])) == pytest.approx([1.0, 1.0, 1.0])
    assert np.count_nonzero((profile.x > 5.0) & (profile.x < 5.0 + 1.5 * width)) == 1

def testAProfileOffTheMeshOrThroughAGapIsRefused():

    vertices = np.array([[0, 0, 0], [4, 0, 0], [4, 2, 0], [0, 2, 0], [6, 0, 0], [10, 0, 0], [10, 2, 0], [6, 2, 0]],
                        dtype = float)
    faces = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]])

    with pytest.raises(InvalidInputError):
        Bathymetry.fromMesh((vertices, faces), 1.0, y = 3.0)
    with pytest.raises(InvalidInputError):
        Bathymetry.fromMesh((vertices, faces), 1.0, y = 1.0)
    with pytest.raises(InvalidInputError):
        Bathymetry.fromMesh((vertices[:4], faces[:2]), 1.0, y = 1.0, endX = 5.0)
    assert Bathymetry.fromMesh((vertices[:4], faces[:2]), 1.0, y = 1.0).endX == pytest.approx(4.0)
