# -- pySurf: Particle Splat and Crossfade Tests -- #

'''

Checks of tools/rendering/particleSplat.py, the camera track of renderSurfaceFrames.py and the
blend of crossfadeFrames.py against closed forms.

    alignment   one particle's disc is centered where the water surface's camera ray for that pixel
                passes through the particle, within a third of a pixel, and its radius is the
                projected f rho / z within half a pixel, so the two renditions of a frame line up
    nearest     of two particles on one line of sight the nearer owns the pixels they share
    split       a split daughter's disc is splitScale (0.75) of a whole particle's across
    track       the camera's target runs straight between keyframes and holds outside them
    blend       the crossfade weight is 0 before the fade, 1 after it, and the smoothstep between

Sean Bowman [12/09/2026]

'''

import math
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('warp')

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'rendering'))

from crossfadeFrames import frameTime, smoothstep
from particleSplat import ParticleSplatRenderer
from renderSurfaceFrames import trackedTarget
from waterSurface import Camera, Look, speedTint

spacing = 0.4
box = (-50.0, 50.0, -50.0, 50.0, -50.0, 50.0)

def flatRenderer(camera: Camera) -> ParticleSplatRenderer:

    '''Discs in their bare speed color: no surface shading and no bead, so colors can be compared exactly.'''

    look = Look(supportRadius = 3.0 * spacing, cellSize = 0.5 * spacing, speedScale = 1.0)
    return ParticleSplatRenderer(camera, look, box, spacing, shading = 0.0, bead = 0.0)

def camera() -> Camera:
    return Camera(eye = (0.0, 0.0, 0.0), target = (10.0, 0.0, 0.0), width = 200, height = 100, fieldOfView = 40.0)

def drawn(image: np.ndarray, look: Look) -> np.ndarray:

    '''Pixels whose color is not the background's.'''

    return np.any(np.abs(image - np.array(look.background)) > 1e-9, axis = -1)

def testTheDiscSitsWhereTheSurfaceCameraRayMeetsTheParticle():
    view = camera()
    renderer = flatRenderer(view)
    point = np.array([5.0, 0.3, 0.2])
    image = renderer.render(point[None, :], np.array([spacing**3]), np.array([0.5]))
    mask = drawn(image, renderer.look)
    rows, cols = np.nonzero(mask)

    # The surface renderer's ray for pixel (row, col) runs along forward + a right - b up, with
    # a = (col + 0.5 - cx) / f and b = (row + 0.5 - cy) / f; it meets the particle where
    d = point - view.eye
    z = d @ view.forward
    expectedCol = view.centre[0] + view.focal * (d @ view.right) / z
    expectedRow = view.centre[1] - view.focal * (d @ view.upward) / z
    assert abs(np.mean(cols + 0.5) - expectedCol) < 1.0 / 3.0
    assert abs(np.mean(rows + 0.5) - expectedRow) < 1.0 / 3.0

    radius = view.focal * 0.5 * renderer.discScale * spacing / z
    assert abs(math.sqrt(mask.sum() / math.pi) - radius) < 0.5

def testTheNearerParticleOwnsTheSharedPixels():
    view = camera()
    renderer = flatRenderer(view)
    near, far = np.array([4.0, 0.0, 0.0]), np.array([6.0, 0.0, 0.0])
    image = renderer.render(np.vstack([far, near]), np.full(2, spacing**3), np.array([1.0, 0.0]))
    middle = image[int(view.centre[1]), int(view.centre[0])]
    np.testing.assert_allclose(middle, speedTint(renderer.look, np.array(0.0)), atol = 1e-6)

def testASplitDaughterDrawsTheSmallerDisc():
    view = camera()
    renderer = flatRenderer(view)
    point = np.array([[5.0, 0.0, 0.0]])
    whole = drawn(renderer.render(point, np.array([spacing**3]), np.array([0.5])), renderer.look).sum()
    split = drawn(renderer.render(point, np.array([spacing**3 / 8.0]), np.array([0.5])), renderer.look).sum()
    assert abs(math.sqrt(split / whole) - renderer.splitScale) < 0.06

def testTheTrackRunsStraightBetweenKeyframesAndHoldsOutside():
    keyframes = np.array([[22.0, 43.0, 0.0, 1.0], [26.0, 47.0, 4.0, 1.4]])
    np.testing.assert_allclose(trackedTarget(keyframes, 24.0), [45.0, 2.0, 1.2])
    np.testing.assert_allclose(trackedTarget(keyframes, 20.0), [43.0, 0.0, 1.0])
    np.testing.assert_allclose(trackedTarget(keyframes, 30.0), [47.0, 4.0, 1.4])

def testTheBlendStartsAndEndsAtRest():
    assert smoothstep(-0.5) == 0.0 and smoothstep(1.5) == 1.0
    assert smoothstep(0.5) == pytest.approx(0.5)
    assert smoothstep(0.25) == pytest.approx(0.15625)
    assert frameTime(Path('frame_023.725.png')) == pytest.approx(23.725)
