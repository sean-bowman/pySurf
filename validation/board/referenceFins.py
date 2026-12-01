# -- The reference thruster's fins: the template and placement pySurf's fins are calibrated to -- #

'''

Measures the three fins of the reference thruster STL (assets/referenceMaterial/referenceThruster.stl)
in the board's frame at a 6 ft board: x from the tail, y toward the right rail, z up, inches. The
STL runs along +z from the tail with its width along x and its deck toward +y; its eight closed
bodies are the board, three fins, three fin boxes and a leash plug, the fins one rigid fin copied.

For each fin:

    plane       the fin's thinnest principal axis, by area-weighted surface moments; toe is the
                plane's turn about the vertical
    template    depth below the local bottom, d = z_bottom(x, y) - z, at 200,000 points sampled
                over the fin's surface; in bands of 1.2 percent of the tip depth, the leading and
                trailing edges along the chord from the exposed base's trailing edge, and the
                thickness across the middle tenth of the chord
    placement   the exposed base's trailing edge and midpoint in board x and y, and the midpoint's
                distance in from the rail at that station
    exposed     volume and volume-weighted depth of the fin below the bottom, from a grid of points
                0.035 in apart inside the fin

The bottom comes from the board mesh's own downward-facing vertices, interpolated linearly. The
template pySurf takes (pysurf.fins.referenceTable) is the mean of the two side fins, in inches, as
fractions of their mean base chord: a calibration to this board.

    python referenceFins.py

Writes results/referenceFins.json.

Sean Bowman [11/30/2026]

'''

import json
import time
from pathlib import Path

import numpy as np
import trimesh
from scipy.interpolate import LinearNDInterpolator

repoRoot = Path(__file__).resolve().parents[2]
stlPath = repoRoot / 'assets' / 'referenceMaterial' / 'referenceThruster.stl'
boardLength = 72.0                                    # [in], the reference's 6 ft

def boardFrame(body: trimesh.Trimesh, tail: float, scale: float) -> trimesh.Trimesh:
    '''A body turned into the board's frame in inches.'''
    copy = body.copy()
    v = copy.vertices
    copy.vertices = np.column_stack([(v[:, 2] - tail) * scale, v[:, 0] * scale, v[:, 1] * scale])
    return copy

def main() -> None:
    began = time.perf_counter()
    mesh = trimesh.load(str(stlPath))
    scale = boardLength / (mesh.bounds[1, 2] - mesh.bounds[0, 2])
    tail = mesh.bounds[0, 2]
    bodies = sorted(mesh.split(only_watertight = False), key = lambda body: -body.volume)
    board = boardFrame(bodies[0], tail, scale)

    # The bottom: downward-facing vertices of the board mesh, interpolated over the tail third
    normals = board.vertex_normals
    down = (normals[:, 2] < -0.3) & (board.vertices[:, 0] < 24.0)
    bottomZ = LinearNDInterpolator(board.vertices[down, :2], board.vertices[down, 2])

    def halfWidth(x: float) -> tuple[float, float]:
        loop = max(board.section(plane_origin = [x, 0, 0], plane_normal = [1, 0, 0]).discrete, key = len)
        return 0.5 * float(np.ptp(loop[:, 1])), 0.5 * float(loop[:, 1].max() + loop[:, 1].min())

    fins = {}
    for name, body in (('rightSide', bodies[2]), ('leftSide', bodies[1]), ('centre', bodies[3])):
        fin = boardFrame(body, tail, scale)
        centres = fin.triangles.mean(axis = 1)
        weights = fin.area_faces
        mean = (centres * weights[:, None]).sum(axis = 0) / weights.sum()
        moments = ((centres - mean).T * weights) @ (centres - mean) / weights.sum()
        normal = np.linalg.eigh(moments)[1][:, 0]
        normal *= np.sign(normal[1])
        toe = float(np.arctan2(-normal[0], normal[1]))
        chord = np.array([np.cos(toe), np.sin(toe), 0.0])
        across = np.array([-np.sin(toe), np.cos(toe), 0.0])

        points, _ = trimesh.sample.sample_surface(fin, 200000, seed = 7)
        depth = bottomZ(points[:, :2]) - points[:, 2]
        keep = depth > 0.0
        points, depth = points[keep], depth[keep]
        s, t = points @ chord, points @ across
        tip = float(depth.max())
        base = depth < 0.01 * tip
        baseTrail, baseLead = s[base].min(), s[base].max()
        baseChord = float(baseLead - baseTrail)
        stations = np.concatenate([np.linspace(0.0, 0.9, 19), [0.93, 0.96, 0.98, 0.99]])
        lead, trail, thick = [], [], []
        for zeta in stations:
            band = base if zeta == 0.0 else np.abs(depth - zeta * tip) < 0.006 * tip
            front, back = s[band].max(), s[band].min()
            middle = band & (np.abs(s - 0.5 * (front + back)) < 0.05 * (front - back))
            lead.append(float(front - baseTrail))
            trail.append(float(back - baseTrail))
            thick.append(float(np.ptp(t[middle])))
        deepest = float(s[depth > 0.995 * tip].mean() - baseTrail)
        stations = np.append(stations, 1.0)
        lead.append(deepest)
        trail.append(deepest)
        thick.append(0.0)
        trail[0] = 0.0

        # Placement: the exposed base's trailing edge and midpoint in board x and y
        basePoints = points[base]
        trailingEdge, leadingEdge = basePoints[np.argmin(basePoints[:, 0])], basePoints[np.argmax(basePoints[:, 0])]
        middle = 0.5 * (trailingEdge + leadingEdge)
        half, centreY = halfWidth(float(middle[0]))

        # Exposed volume and depth from a grid inside the fin
        low, high = fin.bounds
        step = 0.035
        axes = [np.arange(low[a] + 0.5 * step, high[a], step) for a in range(3)]
        grid = np.stack(np.meshgrid(*axes, indexing = 'ij'), axis = -1).reshape(-1, 3)
        inside = np.concatenate([fin.contains(chunk) for chunk in np.array_split(grid, max(1, len(grid) // 4000))])
        grid = grid[inside]
        gridDepth = bottomZ(grid[:, :2]) - grid[:, 2]
        exposed = gridDepth > 0.0

        fins[name] = {
            'toe': float(np.degrees(toe)), 'tipDepth': tip, 'baseChord': baseChord, 'stations': stations.round(4).tolist(),
            'leadingEdge': lead, 'trailingEdge': trail, 'thickness': thick,
            'baseTrailingEdgeX': float(trailingEdge[0]), 'baseMiddle': middle[:2].tolist(), 'boardCentreY': centreY,
            'fromRail': float(half - abs(middle[1] - centreY)),
            'volume': float(fin.volume), 'exposedVolume': float(exposed.sum() * step**3),
            'exposedCentroidDepth': float(gridDepth[exposed].mean()),
        }
        print(f"{name}: toe {fins[name]['toe']:+.3f} deg, tip depth {tip:.3f}, base chord {baseChord:.3f}, trailing edge x "
              f"{trailingEdge[0]:.3f}, from rail {fins[name]['fromRail']:.3f}, exposed volume {fins[name]['exposedVolume']:.3f} "
              f"of {fin.volume:.3f}, exposed centroid depth {fins[name]['exposedCentroidDepth']:.3f} in", flush = True)

    # The template: the side fins' mean, in inches, as fractions of the mean base chord
    right, left = fins['rightSide'], fins['leftSide']
    chordMean = 0.5 * (right['baseChord'] + left['baseChord'])
    table = {'depth': round(0.5 * (right['tipDepth'] + left['tipDepth']), 4), 'baseChord': round(chordMean, 4),
             'stations': right['stations']}
    for key in ('leadingEdge', 'trailingEdge', 'thickness'):
        table[key] = (0.5 * (np.array(right[key]) + np.array(left[key])) / chordMean).round(4).tolist()
    side = {key: 0.5 * (right[key] + left[key]) for key in ('tipDepth', 'baseChord', 'baseTrailingEdgeX', 'fromRail',
                                                           'exposedVolume', 'exposedCentroidDepth')}
    side['toe'] = 0.5 * (abs(right['toe']) + abs(left['toe']))
    record = {'source': 'assets/referenceMaterial/referenceThruster.stl at a 72 in board, board frame, inches',
              'fins': fins, 'sideMean': side, 'template': table,
              'placement': {'sideFromTail': round(side['baseTrailingEdgeX'], 2), 'sideFromRail': round(side['fromRail'], 2),
                            'sideToe': round(side['toe'], 2), 'centreFromTail': round(fins['centre']['baseTrailingEdgeX'], 2)}}
    out = repoRoot / 'validation' / 'board' / 'results' / 'referenceFins.json'
    out.parent.mkdir(parents = True, exist_ok = True)
    out.write_text(json.dumps(record, indent = 1) + '\n', encoding = 'utf-8', newline = '\n')
    print(f'written {out.relative_to(repoRoot)} in {time.perf_counter() - began:.0f} s', flush = True)

if __name__ == '__main__':
    main()
