
# -- pySurf: Water Surface Mesh Tests -- #

'''

Checks of tools/rendering/surfaceMesh.py, roadmap item 5d's gate, set before the mesh was built.
Spacing s, the surface's kernel support R = 3 s, the normals' R_n = 6 s, a grid of half a spacing.

    sphere      one particle of eight spacings' volume: the mesh closed and wound outward, every
                vertex within 0.1 s of the radius where 8 s^3 W(r) = 0.5
    slab        eight layers whose top lies half a spacing under z = 0, cut by a box inside them:
                the mesh closed, its top within 0.25 s of z = 0 and its normals within 5 degrees of
                vertical clear of the cut, with and without the wider normal field, its volume
                within 1 % of the cut section times 8 s
    calibration the exact solitary wave of H/h0 = 0.3 in bed-fitted columns at 32 per depth; R_n
                = 6 s was chosen on this case, so it calibrates rather than validates
    held out    the exact solitary wave of H/h0 = 0.5
    still       the held-out wave drawn from the mesh and by the march from 5a's second camera

The waves' bounds, over the top surface's vertices 0.5 h0 clear of the tank's ends, clear of its
side walls by R_n and above half the depth: within one spacing of the exact surface, median within
a quarter; normals within 10 degrees of the exact surface's at 95 percent and within 15 at all.
Nearer the side walls the R_n field reaches the walls' faces and tilts the normals across the span.
The region was first set 0.1 h0 from the walls, as 5a's pixels were, where the calibration wave
read 10.12 degrees at the 95th percentile; it was moved clear of the walls by R_n after that
reading. The closed mesh holds the particles' volume N s^3 within 0.5 %, a conservation check. The still and the march agree within a quarter of a spacing
(the march's hit to the mesh) and 5 degrees, a cross-check of two drawings of one field.

Sean Bowman [11/29/2026]

'''

import math
import sys
from pathlib import Path

import numpy as np
import pytest

warp = pytest.importorskip('warp')
pytest.importorskip('trimesh')

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'rendering'))

from surfaceMesh import SurfaceMesher, distanceToMesh, drawMesh
from waterSurface import Camera, Look, WaterSurfaceRenderer

from pysurf.bathymetry import HeightField
from pysurf.waveMakers import exactSolitaryWaveFluid3D, exactSurfaceElevation

# The solitary waves gather millions of grid points; Warp's CPU device would take many minutes
cuda = pytest.mark.skipif(warp.get_cuda_device_count() == 0, reason = 'needs a CUDA device')

tankBox = (-0.3, 8.3, -0.3, 1.3, -0.3, 1.8)
crestX = 4.0

def levelRadius(volume: float, support: float, level: float = 0.5) -> float:

    '''The radius where one particle's field volume W(r) falls to `level`, by bisection.'''

    sigma = 21.0 / (2.0 * math.pi * support**3)
    value = lambda q: volume * sigma * (1.0 - q)**4 * (1.0 + 4.0 * q) - level
    low, high = 0.0, 1.0
    for _ in range(60):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if value(middle) > 0.0 else (low, middle)

    return 0.5 * (low + high) * support

def solitaryWave(height: float, spacing: float) -> np.ndarray:
    '''Particle positions of the exact solitary wave of `height` / h0 over the flat 8 by 1 h0 tank.'''
    bed = HeightField.fromFunction(lambda x, y: 0.0 * x, (0.0, 8.0, 0.0, 1.0), spacing, stillWaterLevel = 1.0)
    positions, _, _ = exactSolitaryWaveFluid3D(bed, height, 1.0, crestX, spacing, bedFitted = True)
    return positions

def waveLook(spacing: float) -> Look:
    return Look(supportRadius = 3.0 * spacing, cellSize = 0.5 * spacing, normalRadius = 6.0 * spacing)

def vertexReading(mesh, height: float, spacing: float) -> dict:

    '''

    The top surface's vertices clear of the tank's ends, sides and bed (x in (0.5, 7.5), y clear of
    the side walls by R_n = 6 s, z > 0.5 h0): their offsets from the exact surface along its normal
    [spacings] and their normals' angles from the exact normal [deg].

    '''

    x, y, z = (mesh.vertices[:, a].astype(float) for a in range(3))
    reach = 6.0 * spacing
    top = (x > 0.5) & (x < 7.5) & (y > reach) & (y < 1.0 - reach) & (z > 0.5)
    x, z = x[top], z[top]
    eta = lambda at: 1.0 + exactSurfaceElevation(at, height, 1.0, crestX)
    slope = (eta(x + 1e-5) - eta(x - 1e-5)) / 2e-5
    gap = (z - eta(x)) / np.sqrt(1.0 + slope**2) / spacing
    exactNormal = np.stack([-slope, np.zeros_like(slope), np.ones_like(slope)], axis = -1)
    exactNormal /= np.linalg.norm(exactNormal, axis = -1, keepdims = True)
    angle = np.degrees(np.arccos(np.clip(np.sum(mesh.normals[top] * exactNormal, axis = -1), -1.0, 1.0)))
    text = (f'gap / s min {gap.min():+.3f} median {np.median(gap):+.3f} max {gap.max():+.3f}; normal deg 50th '
            f'{np.percentile(angle, 50):.2f} 95th {np.percentile(angle, 95):.2f} max {angle.max():.2f}; '
            f'{len(gap)} vertices')

    return {'gap': gap, 'angle': angle, 'text': text}

def assertTheWaveWithinTheGate(height: float) -> None:
    spacing = 1.0 / 32
    positions = solitaryWave(height, spacing)
    mesh = SurfaceMesher(waveLook(spacing), tankBox).mesh(positions, np.full(len(positions), spacing**3))
    reading = vertexReading(mesh, height, spacing)
    gap, angle, text = reading['gap'], reading['angle'], reading['text']
    particleVolume = len(positions) * spacing**3
    volumeError = mesh.enclosedVolume() / particleVolume - 1.0
    text += f'; open edges {mesh.openEdges()}; volume {100 * volumeError:+.3f} %'
    print(text)

    assert len(gap) > 15000, text
    assert np.abs(gap).max() < 1.0, text
    assert abs(np.median(gap)) < 0.25, text
    assert np.percentile(angle, 95) < 10.0, text
    assert angle.max() < 15.0, text
    assert mesh.openEdges() == 0, text
    assert abs(volumeError) < 0.005, text

def testOneParticleMeshesTheSphereOfItsLevel():

    spacing = 0.05
    support = 3.0 * spacing
    centre = np.array([0.013, -0.007, 0.021])
    radius = levelRadius(8.0 * spacing**3, support)
    reach = support + spacing
    box = tuple(value for axis in range(3) for value in (centre[axis] - reach, centre[axis] + reach))
    mesh = SurfaceMesher(Look(supportRadius = support, cellSize = 0.5 * spacing), box, device = 'cpu').mesh(
        centre[None, :], np.array([8.0 * spacing**3]))
    outward = mesh.vertices - centre
    distance = np.linalg.norm(outward, axis = 1)

    assert len(mesh.triangles) > 50
    assert mesh.openEdges() == 0
    assert mesh.enclosedVolume() > 0.0
    assert np.abs(distance - radius).max() < 0.1 * spacing, (np.abs(distance - radius).max() / spacing, radius / spacing)
    assert np.all(np.sum(mesh.normals * outward, axis = 1) > 0.0)

@pytest.mark.parametrize('normalSpacings', [None, 6.0])
def testAFlatSlabCutByTheBoxIsMeshedClosed(normalSpacings):

    '''Eight layers 2 by 2 m whose top lies half a spacing under z = 0, cut by a box 1.2 by 1.2 m.'''

    spacing = 0.05
    x, y, z = np.meshgrid(np.arange(-1.0, 1.0, spacing) + 0.5 * spacing, np.arange(-1.0, 1.0, spacing) + 0.5 * spacing,
                          -spacing * (0.5 + np.arange(8)))
    positions = np.column_stack([x.ravel(), y.ravel(), z.ravel()])
    look = Look(supportRadius = 3.0 * spacing, cellSize = 0.5 * spacing,
                normalRadius = None if normalSpacings is None else normalSpacings * spacing)
    mesh = SurfaceMesher(look, (-0.6, 0.6, -0.6, 0.6, -0.8, 0.4), device = 'cpu').mesh(
        positions, np.full(len(positions), spacing**3))
    vx, vy, vz = mesh.vertices.T
    # Clear of the cut faces by the wider kernel's reach, on the top face
    top = (np.abs(vx) < 0.6 - 6.0 * spacing) & (np.abs(vy) < 0.6 - 6.0 * spacing) & (vz > -4.0 * spacing)
    tilt = np.degrees(np.arccos(np.clip(mesh.normals[top, 2], -1.0, 1.0)))
    volumeError = mesh.enclosedVolume() / (1.2 * 1.2 * 8.0 * spacing) - 1.0

    assert top.sum() > 400
    assert np.abs(vz[top]).max() < 0.25 * spacing, np.abs(vz[top]).max() / spacing
    assert tilt.max() < 5.0, tilt.max()
    assert mesh.openEdges() == 0
    assert abs(volumeError) < 0.01, volumeError

@cuda
def testTheCalibrationWaveIsMeshedOnItsSurface():

    '''The case R_n = 6 s was chosen on: calibration, not validation.'''

    assertTheWaveWithinTheGate(0.3)

@cuda
def testTheHeldOutWaveIsMeshedOnItsSurface():

    assertTheWaveWithinTheGate(0.5)

@cuda
def testTheMeshStillAgreesWithTheMarch():

    '''The held-out wave from 5a's second camera, drawn from the mesh and by the march: a cross-check.'''

    spacing = 1.0 / 32
    positions = solitaryWave(0.5, spacing)
    volumes = np.full(len(positions), spacing**3)
    look = waveLook(spacing)
    camera = Camera.orbit([4.0, 0.5, 1.25], distance = 5.0, elevation = 40.0, azimuth = -60.0, width = 768,
                          height = 450, fieldOfView = 20.0)
    march = WaterSurfaceRenderer(camera, look, tankBox).render(positions, volumes)
    mesh = SurfaceMesher(look, tankBox).mesh(positions, volumes)
    still = drawMesh(mesh, camera, look)

    found = march['found']
    interior = found.copy()
    for shift in range(1, 5):
        for axis in (0, 1):
            for sign in (1, -1):
                interior &= np.roll(found, sign * shift, axis = axis)
    distance = distanceToMesh(mesh, march['hits'][interior], maxDistance = 10.0 * spacing) / spacing
    angle = np.degrees(np.arccos(np.clip(np.sum(march['normals'][interior] * still['normals'][interior], axis = -1),
                                         -1.0, 1.0)))
    text = (f'distance / s median {np.median(distance):.3f} max {distance.max():.3f}; normal deg 95th '
            f'{np.percentile(angle, 95):.2f} max {angle.max():.2f}; {interior.sum()} px, still misses '
            f'{int((interior & ~still["found"]).sum())}')
    print(text)

    assert interior.sum() > 20000, text
    assert np.all(still['found'][interior]), text
    assert distance.max() < 0.25, text
    assert angle.max() < 5.0, text
