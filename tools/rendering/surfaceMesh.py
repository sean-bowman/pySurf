# -- pySurf: Water Surface Mesh -- #

'''

A saved SPH frame's water surface as a triangle mesh: the 0.5 level of the renderer's field
(`waterSurface`), extracted by marching cubes on the GPU (Warp), written through trimesh to .glb,
.ply, .obj or .stl, and drawn as a still by casting rays at it.

    fields      the particles' volumes spread by the Wendland C2 kernel at R = 3 spacings, the
                same volumes at R_n = 6 spacings for the normals and the speed under the R kernel,
                on a grid of half a spacing over the box and one node beyond each face. The outer
                nodes are held at zero, so the mesh closes where the box cuts the water.
    mesh        marching cubes at the 0.5 level (Lorensen and Cline 1987; Warp's
                IsoSurfaceMarchingCubes), every edge shared by two triangles, wound so each
                triangle's normal points out of the water. A vertex beyond the box lies on the cap
                the zero nodes make; it moves onto the box's face and takes the face's normal. Every
                other vertex takes its normal from the R_n field's gradient and its colour from the
                speed, as the renderer colours.
    still       each pixel's ray cast at the mesh through Warp's BVH: the normal and speed
                interpolated across the triangle it meets, the thickness the sum of its segments
                inside the closed mesh, shaded as the renderer shades.

A .glb is written with +y up, as glTF requires: pySurf's (x, y, z) becomes (x, z, -y). The other
formats keep pySurf's axes, z up. An .stl carries neither the normals nor the colours.

Checks (tests/testSurfaceMesh.py, 2026-11-29), spacing s, R = 3 s, R_n = 6 s, cell s / 2:

    one particle        closed, wound outward, vertices within 0.005 s of its level sphere
    slab cut by box     closed; top within 0.0014 s of its surface, normals vertical; volume
                        -0.02 % of the cut section
    H/h0 = 0.3          offset -0.44 to +0.45 s, median +0.03 s; normals 9.85 deg at the 95th
      (calibration)     percentile, 12.9 max; closed; volume -0.22 % of the particles'
    H/h0 = 0.5          offset -0.41 to +0.45 s, median +0.03 s; normals 8.00 deg at the 95th
      (held out)        percentile, 12.1 max; closed; volume -0.21 %
    still and march     within 0.025 s and 0.25 deg of each other on the held-out wave

The waves are exact solitary waves in bed-fitted columns at 32 per depth, read over the top
surface's vertices clear of the tank's side walls by R_n, against bounds of 1 s, 0.25 s median,
10 deg at the 95th percentile and 15 deg at all. R_n was chosen on H/h0 = 0.3, so that case
calibrates. Within R_n of a side wall the wider field reaches the wall's face and tilts the normals
across the span by up to 3.2 deg; read from 0.1 h0, as the region was first set, the calibration
wave gives 10.12 deg at the 95th percentile, and the region was moved clear of the walls after that
reading. The volume reading is a conservation check and the still against the march a cross-check
of two drawings of one field. The mesh draws; it does not measure, and a meshed run keeps its own
validation label.

    python surfaceMesh.py <frames folder> <output.glb | .ply | .obj | .stl> --box x0 x1 y0 y1 z0 z1
        --time t' [--ppd n] [--depth h0] [--white m/s] [--cell spacings]
        [--still output.png --target x y z --distance d --elevation deg --azimuth deg [--fov deg]
         [--size W H] [--caption text]]

The Surf Ranch shoal run's tube, its mesh and a still from shoreward:

    python tools/rendering/surfaceMesh.py D:/pySurfRuns/surfRanch32 surfRanchTube.glb
        --box 38 47 0 4 0.4 2.6 --time 22 --white 7.92 --still surfRanchTube.png
        --target 41.9 1.4 1.2 --distance 5.5 --elevation 10 --azimuth 62 --fov 34

References:
-----------
Lorensen, W.E. & Cline, H.E. (1987) -- Marching cubes: a high resolution 3D surface construction
    algorithm, Computer Graphics (SIGGRAPH '87) 21(4), 163-169.
Zhu, Y. & Bridson, R. (2005) -- Animating sand as a fluid, ACM Transactions on Graphics 24(3),
    965-972 (the particle field and its level set).

Sean Bowman [11/29/2026]

'''

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
import warp as wp
from PIL import Image
from warp.geometry import IsoSurfaceMarchingCubes

sys.path.insert(0, str(Path(__file__).resolve().parent))

from renderSurfaceFrames import caption, frameTimes, gravity, loadFrame
from waterSurface import Camera, Look, ParticleFields, gridNodes, sampleField, shadeSurface, speedTint

#----------------------------------------------------------------------#
# -- Kernels -- #
#----------------------------------------------------------------------#

@wp.kernel
def zeroBorder(values: wp.array3d(dtype = float)):
    i, j, k = wp.tid()
    if (i == 0 or j == 0 or k == 0 or i == values.shape[0] - 1 or j == values.shape[1] - 1
            or k == values.shape[2] - 1):
        values[i, j, k] = 0.0

@wp.func
def axisVector(axis: int, sign: float):
    if axis == 0:
        return wp.vec3(sign, 0.0, 0.0)
    if axis == 1:
        return wp.vec3(0.0, sign, 0.0)
    return wp.vec3(0.0, 0.0, sign)

@wp.kernel
def vertexAttributes(points: wp.array(dtype = wp.vec3), normalField: wp.array3d(dtype = float),
                     speedField: wp.array3d(dtype = float), origin: wp.vec3, cell: float, boxLow: wp.vec3,
                     boxHigh: wp.vec3, tolerance: float, normals: wp.array(dtype = wp.vec3),
                     speeds: wp.array(dtype = float)):

    n = wp.tid()
    p = points[n]
    # A vertex beyond the box lies on the cap between the zero nodes and the box's face
    overshoot = float(0.0)
    axis = int(-1)
    sign = float(0.0)
    for a in range(3):
        below = boxLow[a] - p[a]
        above = p[a] - boxHigh[a]
        if below > tolerance and below > overshoot:
            overshoot = below
            axis = a
            sign = -1.0
        if above > tolerance and above > overshoot:
            overshoot = above
            axis = a
            sign = 1.0
    q = wp.vec3(wp.clamp(p[0], boxLow[0], boxHigh[0]), wp.clamp(p[1], boxLow[1], boxHigh[1]),
                wp.clamp(p[2], boxLow[2], boxHigh[2]))
    if axis >= 0:
        normals[n] = axisVector(axis, sign)
    else:
        gradient = wp.vec3(
            sampleField(normalField, origin, cell, q + wp.vec3(cell, 0.0, 0.0))
            - sampleField(normalField, origin, cell, q - wp.vec3(cell, 0.0, 0.0)),
            sampleField(normalField, origin, cell, q + wp.vec3(0.0, cell, 0.0))
            - sampleField(normalField, origin, cell, q - wp.vec3(0.0, cell, 0.0)),
            sampleField(normalField, origin, cell, q + wp.vec3(0.0, 0.0, cell))
            - sampleField(normalField, origin, cell, q - wp.vec3(0.0, 0.0, cell)))
        normals[n] = -wp.normalize(gradient)
    points[n] = q
    speeds[n] = sampleField(speedField, origin, cell, q)

@wp.func
def barycentric(h: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3):
    '''Weights (on a, b, c) of point h in the plane of triangle a b c.'''
    v0 = b - a
    v1 = c - a
    v2 = h - a
    d00 = wp.dot(v0, v0)
    d01 = wp.dot(v0, v1)
    d11 = wp.dot(v1, v1)
    d20 = wp.dot(v2, v0)
    d21 = wp.dot(v2, v1)
    denominator = d00 * d11 - d01 * d01
    if denominator <= 0.0:
        return wp.vec3(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    v = (d11 * d20 - d01 * d21) / denominator
    w = (d00 * d21 - d01 * d20) / denominator
    return wp.vec3(1.0 - v - w, v, w)

@wp.kernel
def castRays(mesh: wp.uint64, points: wp.array(dtype = wp.vec3), indices: wp.array(dtype = int),
             vertexNormals: wp.array(dtype = wp.vec3), vertexSpeeds: wp.array(dtype = float), eye: wp.vec3,
             right: wp.vec3, up: wp.vec3, forward: wp.vec3, focal: float, cx: float, cy: float, nudge: float,
             maxCrossings: int, hits: wp.array2d(dtype = wp.vec3), normals: wp.array2d(dtype = wp.vec3),
             thickness: wp.array2d(dtype = float), speed: wp.array2d(dtype = float), found: wp.array2d(dtype = int)):

    py, px = wp.tid()
    found[py, px] = 0
    thickness[py, px] = 0.0
    direction = wp.normalize(forward + right * ((float(px) + 0.5 - cx) / focal) - up * ((float(py) + 0.5 - cy) / focal))
    travelled = float(0.0)
    entry = float(0.0)
    inside = int(0)
    path = float(0.0)
    crossings = int(0)
    while crossings < maxCrossings:
        query = wp.mesh_query_ray(mesh, eye + direction * travelled, direction, 1.0e9)
        if not query.result:
            break
        t = travelled + query.t
        a = points[indices[3 * query.face]]
        b = points[indices[3 * query.face + 1]]
        c = points[indices[3 * query.face + 2]]
        # Triangles are wound outward, so a ray entering the water meets a face turned toward it
        entering = wp.dot(wp.cross(b - a, c - a), direction) < 0.0
        if crossings == 0:
            hit = eye + direction * t
            weights = barycentric(hit, a, b, c)
            i = indices[3 * query.face]
            j = indices[3 * query.face + 1]
            k = indices[3 * query.face + 2]
            hits[py, px] = hit
            normals[py, px] = wp.normalize(vertexNormals[i] * weights[0] + vertexNormals[j] * weights[1]
                                           + vertexNormals[k] * weights[2])
            speed[py, px] = vertexSpeeds[i] * weights[0] + vertexSpeeds[j] * weights[1] + vertexSpeeds[k] * weights[2]
            found[py, px] = 1
        if entering:
            entry = t
            inside = 1
        elif inside == 1:
            path += t - entry
            inside = 0
        travelled = t + nudge
        crossings += 1
    thickness[py, px] = path

@wp.kernel
def closestPoints(mesh: wp.uint64, queries: wp.array(dtype = wp.vec3), maxDistance: float,
                  distances: wp.array(dtype = float)):
    n = wp.tid()
    query = wp.mesh_query_point_no_sign(mesh, queries[n], maxDistance)
    if query.result:
        distances[n] = wp.length(queries[n] - wp.mesh_eval_position(mesh, query.face, query.u, query.v))
    else:
        distances[n] = maxDistance

#----------------------------------------------------------------------#
# -- Mesh -- #
#----------------------------------------------------------------------#

@dataclass
class SurfaceMesh:

    '''

    A closed triangle mesh of the water surface.

    Parameters:
    -----------
    vertices : np.ndarray
        Vertex positions (N, 3) [m]
    triangles : np.ndarray
        Vertex indices (M, 3), wound so each triangle's normal points out of the water
    normals : np.ndarray
        Unit vertex normals (N, 3), out of the water
    speeds : np.ndarray
        Water speed at each vertex (N,) [m/s]

    '''

    vertices: np.ndarray
    triangles: np.ndarray
    normals: np.ndarray
    speeds: np.ndarray

    def enclosedVolume(self) -> float:

        '''The volume the mesh encloses, by the divergence theorem [m^3]; positive when wound outward.'''

        if len(self.triangles) == 0:
            return 0.0
        a, b, c = (self.vertices[self.triangles[:, n]].astype(float) for n in range(3))
        # Measured from the mesh's centre, which keeps the sum's rounding small far from the origin
        centre = self.vertices.mean(axis = 0)
        a, b, c = a - centre, b - centre, c - centre

        return float(np.einsum('ij,ij->i', a, np.cross(b, c)).sum() / 6.0)

    def openEdges(self) -> int:

        '''The number of edges not shared by exactly two triangles: zero for a closed mesh.'''

        if len(self.triangles) == 0:
            return 0
        t = self.triangles.astype(np.int64)
        edges = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis = 1)
        keys = edges[:, 0] * (int(t.max()) + 1) + edges[:, 1]
        _, counts = np.unique(keys, return_counts = True)

        return int(np.sum(counts != 2))

    def colours(self, look: Look) -> np.ndarray:
        '''The renderer's speed colour at each vertex (N, 3) in 0 to 1.'''
        return speedTint(look, self.speeds)

    def write(self, path: Path, look: Look) -> None:

        '''

        Write the mesh through trimesh, its format from the suffix. A .glb is turned to +y up as
        glTF requires; .ply, .obj and .stl keep pySurf's z up.

        '''

        path = Path(path)
        vertices, normals = self.vertices.astype(float), self.normals.astype(float)
        if path.suffix.lower() in ('.glb', '.gltf'):
            # (x, y, z) -> (x, z, -y), a proper rotation, so the winding stays outward
            turn = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
            vertices, normals = vertices @ turn, normals @ turn
        rgba = np.column_stack([np.round(255 * self.colours(look)), np.full(len(vertices), 255)]).astype(np.uint8)
        mesh = trimesh.Trimesh(vertices = vertices, faces = self.triangles, vertex_normals = normals,
                               vertex_colors = rgba, process = False, validate = False)
        mesh.export(path)

class SurfaceMesher:

    '''

    Meshes particles inside a box as a closed water surface.

    Parameters:
    -----------
    look : Look
        Field settings: the kernels' supports, the cell and the level
    box : tuple
        (x0, x1, y0, y1, z0, z1) [m]; particles within the kernels' reach of it count, and the mesh
        closes on its faces where it cuts the water
    device : str | None
        Warp device; the GPU when there is one

    '''

    def __init__(self, look: Look, box: tuple, device: str | None = None) -> None:
        wp.init()
        self.look = look
        self.device = device or ('cuda' if wp.get_cuda_device_count() > 0 else 'cpu')
        cell = look.cellSize
        self.low = np.array(box[0::2], dtype = float)
        high = np.array(box[1::2], dtype = float)
        inner = gridNodes(self.low, high, cell)
        self.high = self.low + (inner - 1) * cell
        # One node beyond each face, held at zero, closes the mesh on the box
        self.fields = ParticleFields(look, self.low - cell, tuple(inner + 2), self.device)
        self.levelField = wp.zeros(self.fields.shape, dtype = float, device = self.device)

    def mesh(self, positions: np.ndarray, volumes: np.ndarray, speeds: np.ndarray | None = None) -> SurfaceMesh:

        '''The closed mesh of the particles' surface inside the box.'''

        look, device, fields = self.look, self.device, self.fields
        vec = lambda values: wp.vec3(*[float(v) for v in values])
        fields.gather(positions, volumes, speeds)
        wp.copy(self.levelField, fields.volume)
        wp.launch(zeroBorder, dim = fields.shape, inputs = [self.levelField], device = device)
        points, indices = IsoSurfaceMarchingCubes.extract(self.levelField, look.level, lower = vec(fields.origin),
                                                          upper = vec(fields.high))
        count = points.shape[0]
        if count == 0:
            return SurfaceMesh(np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32), np.zeros((0, 3), np.float32),
                               np.zeros(0, np.float32))
        normals = wp.zeros(count, dtype = wp.vec3, device = device)
        speedsOut = wp.zeros(count, dtype = float, device = device)
        wp.launch(vertexAttributes, dim = count,
                  inputs = [points, fields.normal, fields.speed, vec(fields.origin), look.cellSize, vec(self.low),
                            vec(self.high), 1.0e-3 * look.cellSize, normals, speedsOut], device = device)
        # Warp winds its triangles toward the higher values, into the water; one swap turns them out
        triangles = indices.numpy().reshape(-1, 3)[:, [0, 2, 1]].copy()

        return SurfaceMesh(points.numpy(), triangles, normals.numpy(), speedsOut.numpy())

#----------------------------------------------------------------------#
# -- Drawing and distance -- #
#----------------------------------------------------------------------#

def warpMesh(mesh: SurfaceMesh, device: str) -> tuple:
    '''The mesh's Warp BVH and the arrays it holds.'''
    points = wp.array(mesh.vertices.astype(np.float32), dtype = wp.vec3, device = device)
    indices = wp.array(mesh.triangles.astype(np.int32).ravel(), dtype = int, device = device)
    return wp.Mesh(points = points, indices = indices), points, indices

def drawMesh(mesh: SurfaceMesh, camera: Camera, look: Look, device: str | None = None, maxCrossings: int = 32) -> dict:

    '''

    The mesh seen by `camera`: per pixel 'found', the surface 'hits' [m], 'normals', the
    'thickness' of water the ray crosses beyond the surface [m] and the 'speed' [m/s], and the
    shaded 'image' (H, W, 3) in 0 to 1.

    '''

    wp.init()
    device = device or ('cuda' if wp.get_cuda_device_count() > 0 else 'cpu')
    image = (camera.height, camera.width)
    hits = wp.zeros(image, dtype = wp.vec3, device = device)
    normals = wp.zeros(image, dtype = wp.vec3, device = device)
    thickness = wp.zeros(image, dtype = float, device = device)
    speed = wp.zeros(image, dtype = float, device = device)
    found = wp.zeros(image, dtype = int, device = device)
    if len(mesh.triangles) > 0:
        bvh, points, indices = warpMesh(mesh, device)
        vertexNormals = wp.array(mesh.normals.astype(np.float32), dtype = wp.vec3, device = device)
        vertexSpeeds = wp.array(mesh.speeds.astype(np.float32), dtype = float, device = device)
        vec = lambda values: wp.vec3(*[float(v) for v in values])
        # Past each crossing by a hundredth of a cell, well above float32's rounding at tens of metres
        wp.launch(castRays, dim = image,
                  inputs = [bvh.id, points, indices, vertexNormals, vertexSpeeds, vec(camera.eye), vec(camera.right),
                            vec(camera.upward), vec(camera.forward), camera.focal, camera.centre[0], camera.centre[1],
                            0.01 * look.cellSize, maxCrossings, hits, normals, thickness, speed, found], device = device)
    surface = {'found': found.numpy().astype(bool), 'hits': hits.numpy(), 'normals': normals.numpy(),
               'thickness': thickness.numpy(), 'speed': speed.numpy()}
    surface['hits'][~surface['found']] = np.nan
    surface['image'] = shadeSurface(camera, look, surface)

    return surface

def distanceToMesh(mesh: SurfaceMesh, queries: np.ndarray, maxDistance: float, device: str | None = None) -> np.ndarray:

    '''Each query point's distance to the nearest point on the mesh [m], `maxDistance` where none is nearer.'''

    wp.init()
    device = device or ('cuda' if wp.get_cuda_device_count() > 0 else 'cpu')
    bvh, _, _ = warpMesh(mesh, device)
    points = wp.array(np.asarray(queries, dtype = np.float32), dtype = wp.vec3, device = device)
    distances = wp.zeros(len(queries), dtype = float, device = device)
    wp.launch(closestPoints, dim = len(queries), inputs = [bvh.id, points, float(maxDistance), distances], device = device)

    return distances.numpy()

#----------------------------------------------------------------------#
# -- Command line -- #
#----------------------------------------------------------------------#

def main(arguments: list | None = None) -> None:
    parser = argparse.ArgumentParser(description = 'Mesh one saved SPH frame\'s water surface.')
    parser.add_argument('frames', type = Path)
    parser.add_argument('output', type = Path)
    parser.add_argument('--box', type = float, nargs = 6, required = True)
    parser.add_argument('--time', type = float, required = True)
    parser.add_argument('--ppd', type = int, default = 32)
    parser.add_argument('--depth', type = float, default = 1.0)
    parser.add_argument('--white', type = float, default = None)
    parser.add_argument('--cell', type = float, default = 0.5)
    parser.add_argument('--still', type = Path, default = None)
    parser.add_argument('--target', type = float, nargs = 3, default = None)
    parser.add_argument('--distance', type = float, default = None)
    parser.add_argument('--elevation', type = float, default = None)
    parser.add_argument('--azimuth', type = float, default = None)
    parser.add_argument('--fov', type = float, default = 30.0)
    parser.add_argument('--size', type = int, nargs = 2, default = (1280, 640))
    parser.add_argument('--caption', default = None)
    options = parser.parse_args(arguments)
    if options.still is not None and None in (options.target, options.distance, options.elevation, options.azimuth):
        parser.error('--still needs --target, --distance, --elevation and --azimuth')

    depth = options.depth
    spacing = depth / options.ppd                                                     # [m]
    timeScale = math.sqrt(depth / gravity)                                            # [s]
    white = options.white if options.white is not None else 2.0 * math.sqrt(gravity * depth)
    look = Look(supportRadius = 3.0 * spacing, cellSize = options.cell * spacing, normalRadius = 6.0 * spacing,
                speedScale = white)
    t, path = min(frameTimes(options.frames), key = lambda item: abs(item[0] / timeScale - options.time))
    frame = loadFrame(path, spacing)

    began = time.perf_counter()
    mesh = SurfaceMesher(look, tuple(options.box)).mesh(frame['positions'], frame['volumes'],
                                                        np.linalg.norm(frame['velocities'], axis = 1))
    meshed = time.perf_counter() - began
    mesh.write(options.output, look)
    print(f"t' {t / timeScale:.3f} ({path.name}): {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles, "
          f'{mesh.openEdges()} open edges, encloses {mesh.enclosedVolume():.3f} m^3; meshed in {meshed:.1f} s; '
          f'written {options.output} ({options.output.stat().st_size / 1e6:.1f} MB)', flush = True)

    if options.still is not None:
        width, height = (value + value % 2 for value in options.size)
        camera = Camera.orbit(options.target, options.distance, options.elevation, options.azimuth, width, height,
                              options.fov)
        surface = drawMesh(mesh, camera, look)
        description = options.caption or (f'3D SPH at {options.ppd} particles per depth; the surface meshed from the '
                                          'particles, coloured by speed')
        lines = [description + '.  Not validated.', f"t' = {t / timeScale:.3f}  ({t:.3f} s)"]
        Image.fromarray(caption(surface['image'], lines)).save(options.still)
        print(f'written {options.still}', flush = True)

if __name__ == '__main__':
    main()
