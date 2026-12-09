# -- pySurf: Particle Splats -- #

'''

Saved SPH frames drawn as the particles themselves, from the water surface's pinhole camera
(`waterSurface.Camera`), so the two drawings of a frame line up pixel for pixel and can be blended.

Each particle inside the box is a disc facing the camera, `discScale` spacings across, a split
daughter `splitScale` of that, as the particle animations in examples/breakingWave3D draw them. A
depth pass keeps the nearest disc on each pixel (Warp's atomic minimum on the depth along the view),
and an owner pass records which particle that is and how far out on its disc the pixel lies. Each
pixel takes its owner's speed color (`waterSurface.speedTint`, the surface's stops), darkened
toward the disc's rim as a sphere's face is (`bead`), so the particles stand apart, and shaded by
Lambert's law from a surface normal: the
pixels' nearest points, smoothed by a Gaussian about a disc and a half wide, differenced across and
up the screen and turned toward the camera, lit from above and over the camera's shoulder. Where
the smoothed points run out, or a difference jumps a silhouette onto water behind it (a step over
eight times what its pixels span at that depth), the shade takes the flat value 0.75.

The drawing shows where the particles are and how fast they move; it reconstructs no surface.

'''

from __future__ import annotations

import math

import numpy as np
import warp as wp
from scipy.ndimage import gaussian_filter

from waterSurface import Camera, Look, speedTint

#----------------------------------------------------------------------#
# -- Kernels -- #
#----------------------------------------------------------------------#

@wp.kernel
def nearestDepth(points: wp.array(dtype = wp.vec3), radii: wp.array(dtype = float), eye: wp.vec3, right: wp.vec3,
                 up: wp.vec3, forward: wp.vec3, focal: float, cx: float, cy: float, near: float, largest: float,
                 depth: wp.array2d(dtype = float)):

    '''Each disc's depth along the view into every pixel it covers, keeping the least.'''

    i = wp.tid()
    d = points[i] - eye
    z = wp.dot(d, forward)
    if z < near:
        return
    u = cx + focal * wp.dot(d, right) / z
    v = cy - focal * wp.dot(d, up) / z
    r = wp.min(focal * radii[i] / z, largest)
    c0 = wp.max(int(wp.floor(u - r)), 0)
    c1 = wp.min(int(wp.ceil(u + r)), depth.shape[1] - 1)
    r0 = wp.max(int(wp.floor(v - r)), 0)
    r1 = wp.min(int(wp.ceil(v + r)), depth.shape[0] - 1)
    for row in range(r0, r1 + 1):
        for col in range(c0, c1 + 1):
            du = float(col) + 0.5 - u
            dv = float(row) + 0.5 - v
            if du * du + dv * dv <= r * r:
                wp.atomic_min(depth, row, col, z)

@wp.kernel
def nearestOwner(points: wp.array(dtype = wp.vec3), radii: wp.array(dtype = float), eye: wp.vec3, right: wp.vec3,
                 up: wp.vec3, forward: wp.vec3, focal: float, cx: float, cy: float, near: float, largest: float,
                 depth: wp.array2d(dtype = float), owner: wp.array2d(dtype = int), rim: wp.array2d(dtype = float)):

    '''

    The particle whose disc set each pixel's depth, and how far out on that disc the pixel lies
    (0 at its center, 1 at its rim); the same arithmetic as `nearestDepth`, so the match is exact.

    '''

    i = wp.tid()
    d = points[i] - eye
    z = wp.dot(d, forward)
    if z < near:
        return
    u = cx + focal * wp.dot(d, right) / z
    v = cy - focal * wp.dot(d, up) / z
    r = wp.min(focal * radii[i] / z, largest)
    c0 = wp.max(int(wp.floor(u - r)), 0)
    c1 = wp.min(int(wp.ceil(u + r)), depth.shape[1] - 1)
    r0 = wp.max(int(wp.floor(v - r)), 0)
    r1 = wp.min(int(wp.ceil(v + r)), depth.shape[0] - 1)
    for row in range(r0, r1 + 1):
        for col in range(c0, c1 + 1):
            du = float(col) + 0.5 - u
            dv = float(row) + 0.5 - v
            if du * du + dv * dv <= r * r and depth[row, col] == z:
                owner[row, col] = i
                rim[row, col] = wp.sqrt(du * du + dv * dv) / wp.max(r, 1.0e-6)

#----------------------------------------------------------------------#
# -- Renderer -- #
#----------------------------------------------------------------------#

class ParticleSplatRenderer:

    '''

    Draws particles inside a box as shaded discs from one camera.

    Parameters:
    -----------
    camera : Camera
        The camera; replace `camera` between frames to move it (the image size stays fixed)
    look : Look
        Colors: `speedColours`, `speedScale` and `background`
    box : tuple
        (x0, x1, y0, y1, z0, z1) [m]: only particles inside are drawn
    spacing : float
        Particle spacing [m]
    discScale : float
        Disc diameter in spacings
    splitScale : float
        A split daughter's disc as a share of a whole particle's
    shading : float
        Share of the color the surface's Lambert shading scales; 0 draws flat color
    bead : float
        Share of the color the disc's own sphere shading scales: 1 runs to black at each rim, 0
        draws flat discs
    device : str | None
        Warp device; the GPU when there is one

    '''

    def __init__(self, camera: Camera, look: Look, box: tuple, spacing: float, discScale: float = 1.3,
                 splitScale: float = 0.75, shading: float = 0.6, bead: float = 0.5, device: str | None = None) -> None:
        self.camera, self.look, self.box, self.spacing = camera, look, tuple(box), spacing
        self.discScale, self.splitScale, self.shading, self.bead = discScale, splitScale, shading, bead
        self.device = device or ('cuda' if wp.is_cuda_available() else 'cpu')

    def render(self, positions: np.ndarray, volumes: np.ndarray, speeds: np.ndarray) -> np.ndarray:

        '''

        One frame's image (H, W, 3) in 0 to 1.

        Parameters:
        -----------
        positions : np.ndarray
            Particle positions (N, 3) [m]
        volumes : np.ndarray
            Particle volumes (N,) [m^3]; a split daughter holds an eighth of a spacing cubed
        speeds : np.ndarray
            Particle speeds (N,) [m/s]

        '''

        camera, look, device = self.camera, self.look, self.device
        x0, x1, y0, y1, z0, z1 = self.box
        inside = ((positions[:, 0] >= x0) & (positions[:, 0] <= x1) & (positions[:, 1] >= y0) & (positions[:, 1] <= y1)
                  & (positions[:, 2] >= z0) & (positions[:, 2] <= z1))
        split = volumes[inside] < 0.5 * self.spacing**3
        radii = 0.5 * self.discScale * self.spacing * np.where(split, self.splitScale, 1.0)
        points = wp.array(positions[inside].astype(np.float32), dtype = wp.vec3, device = device)
        sizes = wp.array(radii.astype(np.float32), dtype = float, device = device)

        shape = (camera.height, camera.width)
        depth = wp.full(shape, value = math.inf, dtype = float, device = device)
        owner = wp.full(shape, value = -1, dtype = int, device = device)
        rim = wp.zeros(shape, dtype = float, device = device)
        # A disc nearer than a spacing, or wider than an eighth of the image, is a particle at the lens
        near, largest = self.spacing, 0.125 * camera.height
        vec = lambda v: wp.vec3(*(float(c) for c in v))
        common = [points, sizes, vec(camera.eye), vec(camera.right), vec(camera.upward), vec(camera.forward),
                  float(camera.focal), float(camera.centre[0]), float(camera.centre[1]), float(near), float(largest), depth]
        wp.launch(nearestDepth, dim = int(inside.sum()), inputs = common, device = device)
        wp.launch(nearestOwner, dim = int(inside.sum()), inputs = common + [owner, rim], device = device)
        depth, owner, rim = depth.numpy(), owner.numpy(), rim.numpy()

        hit = owner >= 0
        image = np.empty(shape + (3,))
        image[:] = look.background
        if not hit.any():
            return image
        color = speedTint(look, speeds[inside][owner[hit]])
        # Each disc darkens toward its rim as a sphere's face does, so neighboring particles stand apart
        bead = (1.0 - self.bead) + self.bead * np.sqrt(np.clip(1.0 - rim[hit]**2, 0.0, 1.0))
        image[hit] = color * ((1.0 - self.shading + self.shading * self._shade(depth, hit)[hit]) * bead)[:, None]

        return image

    def _shade(self, depth: np.ndarray, hit: np.ndarray) -> np.ndarray:

        '''Lambert shade (H, W) of the smoothed nearest points, 0.75 where they run out.'''

        camera = self.camera
        rows, cols = np.mgrid[0:camera.height, 0:camera.width]
        a = (cols + 0.5 - camera.centre[0]) / camera.focal
        b = (rows + 0.5 - camera.centre[1]) / camera.focal
        z = np.where(hit, depth, 0.0)
        points = (camera.eye + z[..., None] * (camera.forward + a[..., None] * camera.right - b[..., None] * camera.upward))

        # A disc's width on screen at the camera's target sets the smoothing and the difference reach [px]
        disc = camera.focal * 0.5 * self.discScale * self.spacing / np.linalg.norm(camera.target - camera.eye)
        sigma, reach = max(1.0, 1.5 * disc), max(1, int(round(2.0 * disc)))
        weight = gaussian_filter(hit.astype(float), sigma)
        with np.errstate(invalid = 'ignore', divide = 'ignore'):
            smooth = np.stack([gaussian_filter(np.where(hit, points[..., k], 0.0), sigma) for k in range(3)], axis = -1)
            smooth /= weight[..., None]
        smooth[weight < 0.2] = np.nan
        across = np.roll(smooth, -reach, axis = 1) - np.roll(smooth, reach, axis = 1)
        upward = np.roll(smooth, reach, axis = 0) - np.roll(smooth, -reach, axis = 0)
        normal = np.cross(across, upward)
        length = np.linalg.norm(normal, axis = -1)
        spread = np.maximum(np.linalg.norm(across, axis = -1), np.linalg.norm(upward, axis = -1))
        # A step far wider than the pixels it spans at that depth (z / focal each) jumps a silhouette onto water behind
        # it; 8 allows water seen at a grazing angle
        expected = 2.0 * reach * np.where(hit, depth, np.inf) / camera.focal
        good = np.isfinite(length) & (length > 0.0) & (spread < 8.0 * expected)
        toCamera = -camera.forward
        side = np.cross([0.0, 0.0, 1.0], toCamera)
        light = toCamera + np.array([0.0, 0.0, 1.0]) + 0.6 * side / np.linalg.norm(side)
        light /= np.linalg.norm(light)
        shade = np.full(depth.shape, 0.75)
        unit = normal[good] / length[good, None]
        unit *= np.sign(unit @ toCamera)[:, None]
        shade[good] = np.clip(unit @ light, 0.0, 1.0)

        return shade
