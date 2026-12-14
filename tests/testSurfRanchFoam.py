# -- pySurf: Reading a Volume-of-Fluid Overturn -- #

'''

Checks of the reading `validation/openFoam/surfRanchOverturn.py` makes of an interFoam run (roadmap
item 23), on the boundary element model's own surfaces of the Surf Ranch overturn
(tests/data/surfRanchBemFrames.npz: three frames 0.085, 0.052 and 0 sqrt(h0/g) before its impact,
cropped to x = 35 to 47 h0, still water at z = 0).

Each surface is rastered into a volume fraction on square cells (each cell's share under the
surface, from 4 x 4 sub-points) and read back as an interFoam field is read: its alpha = 0.5 contour
(`waveBreaking.gridSurface`), the DNS's vertical gap under the jet and the five overturn measures
(`BreakingWave.touchdownJet`). Tolerances, set before the first run: at h0/160 the read matches the
surface's own measures within a fifth of each DNS band (impact x 0.1 h0, H_I 1 percent, A_O / H_I^2
3, A_J / H_I^2 4, theta_O 1 degree) and its gap within one cell. The impact frame is the first with
the gap at or under 0.015 h0, or the frame before a pocket closes under the jet. The OpenFOAM reader
takes scalar, vector and uniform fields, plain or gzipped.

Sean Bowman [12/11/2026]

'''

import gzip
import sys
from pathlib import Path

import numpy as np
import pytest
from matplotlib.path import Path as PolygonPath

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'validation' / 'openFoam'))

import surfRanchOverturn as reading
from pysurf.waveBreaking import ParticleSurface, gridSurface

frames = np.load(Path(__file__).resolve().parent / 'data' / 'surfRanchBemFrames.npz')
measuredKeys = ('impactX', 'impactHeightOverDepth', 'overturnAreaOverImpactHeightSquared',
                'jetAreaOverImpactHeightSquared', 'overturnAngle')

def raster(surface: np.ndarray, size: float, lower: tuple = (35.5, -0.3), upper: tuple = (46.5, 1.0),
           sub: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

    '''A surface's water as a volume fraction on square cells of `size`: cell centers in x and z, and the fraction.'''

    x = np.arange(lower[0] + 0.5 * size, upper[0], size)
    z = np.arange(lower[1] + 0.5 * size, upper[1], size)
    water = PolygonPath(np.vstack([surface, [surface[-1, 0], -1.0], [surface[0, 0], -1.0]]))
    centerX, centerZ = np.meshgrid(x, z)
    fraction = np.zeros(centerX.shape)
    for offsetX in (np.arange(sub) + 0.5) / sub - 0.5:
        for offsetZ in (np.arange(sub) + 0.5) / sub - 0.5:
            points = np.column_stack([(centerX + offsetX * size).ravel(), (centerZ + offsetZ * size).ravel()])
            fraction += water.contains_points(points).reshape(centerX.shape)
    return x, z, fraction / sub**2

def readBack(surface: np.ndarray, size: float) -> ParticleSurface:

    '''A surface rastered at `size` and read back as its alpha = 0.5 contour.'''

    return gridSurface(*raster(surface, size))

def testTheReadMatchesTheSurfacesOwnMeasuresAtTheFinestGrid():

    surface, size = frames['t19_675'], 1.0 / 160.0
    exact = reading.overturnMeasures(surface, size)
    read = reading.overturnMeasures(readBack(surface, size).surface, size)
    limits = {'impactX': 0.1, 'impactHeightOverDepth': 1.0, 'overturnAreaOverImpactHeightSquared': 3.0,
              'jetAreaOverImpactHeightSquared': 4.0, 'overturnAngle': 1.0}

    assert read is not None and exact is not None
    for key in measuredKeys:
        if key in ('impactX', 'overturnAngle'):
            assert abs(read[key] - exact[key]) <= limits[key], key
        else:
            assert abs(100.0 * (read[key] / exact[key] - 1.0)) <= limits[key], key

@pytest.mark.parametrize('size', [1.0 / 40.0, 1.0 / 80.0, 1.0 / 160.0])
def testTheVerticalGapReadsWithinACell(size):

    surface = frames['t19_675']
    exact = reading.verticalJetGap(surface)
    read = reading.verticalJetGap(readBack(surface, size).surface)

    # 0.09 h0 open: 3.6 cells at h0/40
    assert exact[0] == pytest.approx(0.0903, abs = 1e-3)
    assert read is not None and abs(read[0] - exact[0]) <= size
    assert abs(read[1] - exact[1]) <= 0.1

def testTheGapAtTheBoundaryElementImpactIsUnderTheDnsThreshold():

    # The boundary element model stops when its jet touches down; by the DNS's rule that is impact
    gap, x = reading.verticalJetGap(frames['t19_760'])

    assert gap <= reading.impactGap
    assert x == pytest.approx(reading.overturnMeasures(frames['t19_760'], 1.0 / 160.0)['impactX'], abs = 0.02)

def testImpactIsTheFirstFrameWithTheGapClosedOrTheFrameBeforeAPocket():

    size = 1.0 / 160.0
    open1, open2, touching = (ParticleSurface(frames[name], [], []) for name in ('t19_675', 't19_708', 't19_760'))

    # The gap reaches the threshold in the third frame
    found = reading.findImpact([(19.675, open1), (19.708, open2), (19.760, touching)], size)
    assert found['index'] == 2 and 'gap' in found['reason']

    # A pocket closing where the frame before held air, with the gap still open above the threshold:
    # the impact is the frame before
    tube = reading.touchdownJet(frames['t19_708'], size, 1.0).boundary
    closed = ParticleSurface(frames['t19_708'], [np.vstack([tube, tube[:1]])], [])
    found = reading.findImpact([(19.675, open1), (19.708, open2), (19.760, closed)], size)
    assert found['index'] == 1 and 'pocket' in found['reason']

    # A small bubble is not the tube closing
    bubble = 0.5 * size * np.column_stack([np.cos(np.linspace(0, 2 * np.pi, 20)), np.sin(np.linspace(0, 2 * np.pi, 20))])
    bubbly = ParticleSurface(frames['t19_708'], [bubble + tube.mean(axis = 0)], [])
    with pytest.raises(ValueError):
        reading.findImpact([(19.675, open1), (19.708, bubbly)], size)

def testTheFieldReaderTakesScalarsVectorsAndUniformFields(tmp_path):

    scalar = 'FoamFile\n{\n}\ninternalField   nonuniform List<scalar>\n3\n(\n0\n0.5\n1\n)\n;\nboundaryField\n{\n}\n'
    vector = 'internalField   nonuniform List<vector>\n2\n(\n(1 2 3)\n(4 5 6)\n)\n;\n'
    (tmp_path / 'alpha.water').write_text(scalar)
    with gzip.open(tmp_path / 'C.gz', 'wt') as handle:
        handle.write(vector)
    (tmp_path / 'p_rgh').write_text('internalField   uniform 0;\n')
    (tmp_path / 'U').write_text('internalField   uniform (1 0 0);\n')

    assert np.allclose(reading.readInternalField(tmp_path / 'alpha.water'), [0.0, 0.5, 1.0])
    assert np.allclose(reading.readInternalField(tmp_path / 'C'), [[1, 2, 3], [4, 5, 6]])
    assert np.allclose(reading.readInternalField(tmp_path / 'p_rgh', 4), np.zeros(4))
    assert reading.readInternalField(tmp_path / 'U', 2).shape == (2, 3)

def testTheBandGridMapsCellsToAGridInAnyOrder():

    rng = np.random.default_rng(3)
    x, z = np.meshgrid(np.arange(4.0125, 48.0, 0.025), np.arange(-0.2875, 1.0, 0.025))
    inside = np.column_stack([x.ravel(), np.zeros(x.size), z.ravel()])
    outside = np.array([[2.0, 0.0, -0.5], [50.0, 0.0, 0.5], [10.0, 0.0, 3.0]])
    centers = np.vstack([inside, outside])[rng.permutation(len(inside) + 3)]
    grid = reading.BandGrid(centers)

    assert grid.size == pytest.approx(0.025)
    assert grid.grid(centers[:, 2]) == pytest.approx(np.repeat(grid.z[:, None], grid.x.size, axis = 1))
