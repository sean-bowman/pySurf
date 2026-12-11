# -- pySurf: Fields on a Grid Tests -- #

'''

Checks of pysurf.fieldGrids against closed forms, and of its files against an independent reader.

Still water on a lattice, in 2D and 3D, with nodes on and off the lattice's symmetry points, reads
its hydrostatic pressure at the nodes more than 2h from the bed, the surface and the ends within
1 percent of rho g d, zero velocity, and a water fraction within 2 percent of 1. The exact solitary
wave of H/d = 0.3 at 32 particles per depth, its particles carrying the wave's own velocity and
pressure, reads its flow at the same interior nodes within 1 percent of the crest's fluid speed and
of rho g d. Nodes above the water read NaN. A .npz reads back exactly; a .vti read by the VTK
library returns every array to float32 with its extent, origin and spacing, in 2D and 3D. A frame
on disk and a particle state read as the particles they hold, a refined particle with 2^-D of the
volume.

Sean Bowman [12/11/2026]

'''

from types import SimpleNamespace

import numpy as np
import pytest

from pysurf import constants, waveTheory
from pysurf.bathymetry import Bathymetry
from pysurf.errors import InvalidInputError
from pysurf.fieldGrids import fieldsFromFrame, fieldsFromParticles, gridFields, readNpz, writeNpz, writeVti
from pysurf.waveMakers import exactSolitaryWaveFluid

rho, g = constants.freshwaterDensity, constants.gravity

def stillWater(dimensions: int, spacing: float, length: float = 2.0, width: float = 0.5, depth: float = 1.0) -> tuple:

    '''Particles on a lattice at rest in a box `depth` deep, with their hydrostatic pressures.'''

    axes = [(np.arange(int(round(extent / spacing))) + 0.5) * spacing
            for extent in ((length, depth) if dimensions == 2 else (length, width, depth))]
    positions = np.array(np.meshgrid(*axes, indexing = 'ij')).reshape(dimensions, -1).T

    return positions, np.zeros_like(positions), np.full(len(positions), spacing**dimensions), rho * g * (depth - positions[:, -1])

@pytest.mark.parametrize('dimensions', [2, 3])
@pytest.mark.parametrize('cellShare', [1.0, 0.7])
def testStillWaterReadsItsHydrostaticPressure(dimensions, cellShare):

    spacing = 1.0 / (32 if dimensions == 2 else 16)
    h = 1.3 * spacing
    positions, velocities, volumes, pressures = stillWater(dimensions, spacing)
    box = (0.0, 2.0, 0.0, 1.0) if dimensions == 2 else (0.0, 2.0, 0.0, 0.5, 0.0, 1.0)
    fields = gridFields(positions, velocities, volumes, box, cellShare * spacing, h, pressures = pressures)
    x, y, z = fields.axes
    clear = lambda axis, high: (axis > 2.0 * h) & (axis < high - 2.0 * h)
    inner = clear(z, 1.0)[:, None, None] & clear(x, 2.0)[None, None, :]
    if dimensions == 3:
        inner = inner & clear(y, 0.5)[None, :, None]
    inner = np.broadcast_to(inner, fields.shape)
    hydrostatic = np.broadcast_to(rho * g * (1.0 - z)[:, None, None], fields.shape)

    assert np.count_nonzero(inner) > 100
    assert np.max(np.abs(fields.pressure - hydrostatic)[inner]) < 0.01 * rho * g
    assert np.max(np.abs(fields.velocity[inner])) < 1e-12
    assert np.max(np.abs(fields.fraction[inner] - 1.0)) < 0.02

def testTheExactSolitaryWaveReadsItsFlow():

    height, depth, crestX, spacing = 0.3, 1.0, 15.0, 1.0 / 32.0
    h = 1.3 * spacing
    bed = Bathymetry([0.0, 30.0], [0.0, 0.0], depth)
    positions, velocities, pressures = exactSolitaryWaveFluid(bed, height, crestX, spacing)
    fields = gridFields(positions, velocities, np.full(len(positions), spacing**2), (10.0, 20.0, 0.0, 1.4), spacing, h,
                        pressures = rho * pressures)
    x, _, z = fields.axes
    gridX, gridZ = np.meshgrid(x, z)
    flow, pressure, surface = waveTheory.exactSolitaryFlow(np.column_stack([gridX.ravel(), gridZ.ravel()]), height,
                                                           depth, crestX, depth)
    inner = (gridZ > 2.0 * h) & (gridZ < depth + surface.reshape(gridX.shape) - 2.0 * h)
    crestSpeed = float(np.max(np.linalg.norm(velocities, axis = 1)))
    velocityError = np.linalg.norm(fields.velocity[:, 0, :, :][..., [0, 2]] - flow.reshape(gridX.shape + (2,)), axis = -1)

    assert np.count_nonzero(inner) > 1000
    assert np.max(velocityError[inner]) < 0.01 * crestSpeed
    assert np.max(np.abs(fields.pressure[:, 0, :] - rho * pressure.reshape(gridX.shape))[inner]) < 0.01 * rho * g * depth
    # Above the water the grid holds no flow
    above = gridZ > depth + surface.reshape(gridX.shape) + 2.0 * h
    assert np.all(np.isnan(fields.speed[:, 0, :][above])) and np.all(fields.fraction[:, 0, :][above] < 0.5)

@pytest.fixture
def waterFields() -> tuple:

    '''A small still tank's fields in 2D and 3D.'''

    grids = []
    for dimensions, box in ((2, (0.0, 2.0, 0.0, 1.2)), (3, (0.0, 2.0, 0.0, 0.5, 0.0, 1.2))):
        spacing = 1.0 / 16.0
        positions, velocities, volumes, pressures = stillWater(dimensions, spacing)
        velocities[:, 0] = 0.1 * positions[:, -1]
        grids.append(gridFields(positions, velocities, volumes, box, spacing, 1.3 * spacing, pressures = pressures,
                                time = 1.5))

    return tuple(grids)

def testTheNpzRoundTripIsExact(tmp_path, waterFields):

    for k, fields in enumerate(waterFields):
        back = readNpz(writeNpz(tmp_path / f'fields{k}', fields))

        assert back.time == 1.5
        for name in ('origin', 'cell', 'fraction', 'velocity', 'speed', 'pressure'):
            assert np.array_equal(getattr(back, name), getattr(fields, name), equal_nan = True)

def testTheVtkLibraryReadsTheVtiBack(tmp_path, waterFields):

    vtk = pytest.importorskip('vtk')
    from vtk.util.numpy_support import vtk_to_numpy

    for k, fields in enumerate(waterFields):
        reader = vtk.vtkXMLImageDataReader()
        reader.SetFileName(str(writeVti(tmp_path / f'fields{k}', fields)))
        reader.Update()
        image = reader.GetOutput()
        nz, ny, nx = fields.shape

        assert image.GetDimensions() == (nx, ny, nz)
        assert image.GetOrigin() == tuple(fields.origin)
        assert image.GetSpacing() == tuple(fields.cell)
        data = image.GetPointData()
        for name, values in (('velocity', fields.velocity), ('speed', fields.speed), ('pressure', fields.pressure),
                             ('fraction', fields.fraction)):
            read = vtk_to_numpy(data.GetArray(name)).reshape(values.shape)
            assert np.array_equal(read, values.astype(np.float32), equal_nan = True)

def testAFrameOnDiskReadsAsItsParticles(tmp_path):

    spacing = 1.0 / 16.0
    positions, velocities, volumes, _ = stillWater(3, spacing)
    velocities[:, 2] = 0.05
    split = (positions[:, 0] > 1.0).astype(np.uint8)
    np.savez(tmp_path / 'frame.npz', time = np.float64(2.0), positions = positions.astype(np.float32),
             velocities = velocities.astype(np.float16), split = split)
    box = (0.0, 2.0, 0.0, 0.5, 0.0, 1.0)
    fromFrame = fieldsFromFrame(tmp_path / 'frame.npz', spacing, box)
    expected = gridFields(positions.astype(np.float32), velocities.astype(np.float16),
                          np.where(split == 1, volumes / 8.0, volumes), box, spacing, 1.3 * spacing)

    assert fromFrame.time == 2.0 and fromFrame.pressure is None
    assert np.array_equal(fromFrame.fraction, expected.fraction)
    assert np.array_equal(fromFrame.velocity, expected.velocity, equal_nan = True)

def testAParticleStateReadsWithItsVolumesAndPressures():

    spacing = 1.0 / 16.0
    positions, velocities, volumes, pressures = stillWater(2, spacing)
    # Two boundary particles stay out; the fluid's density sits 1 percent above the reference
    boundary = np.array([[1.0, -0.03], [1.5, -0.03]])
    state = SimpleNamespace(positions = np.vstack([positions, boundary]), velocities = np.vstack([velocities, 5.0 + boundary]),
                            masses = np.full(len(positions) + 2, 1.01 * rho * spacing**2),
                            densities = np.full(len(positions) + 2, 1.01 * rho), pressures = np.append(pressures, [9e9, 9e9]),
                            isFluid = np.append(np.ones(len(positions), bool), [False, False]))
    fields = fieldsFromParticles(state, (0.0, 2.0, 0.0, 1.0), time = 0.5)
    expected = gridFields(positions, velocities, volumes, (0.0, 2.0, 0.0, 1.0), spacing, 1.3 * spacing, pressures = pressures)

    assert fields.time == 0.5
    assert fields.cell == pytest.approx(np.full(3, spacing))
    assert np.allclose(fields.pressure, expected.pressure, equal_nan = True, rtol = 1e-12)
    assert np.allclose(fields.fraction, expected.fraction, rtol = 1e-12)

def testBadInputsAreRefused():

    positions = np.zeros((4, 2))
    with pytest.raises(InvalidInputError):
        gridFields(positions, np.zeros((4, 3)), np.ones(4), (0.0, 1.0, 0.0, 1.0), 0.1, 0.13)
    with pytest.raises(InvalidInputError):
        gridFields(positions, positions, np.ones(4), (0.0, 1.0, 0.0, 1.0, 0.0, 1.0), 0.1, 0.13)
    with pytest.raises(InvalidInputError):
        gridFields(positions, positions, np.ones(4), (0.0, 1.0, 0.0, 1.0), 0.0, 0.13)
    with pytest.raises(InvalidInputError):
        gridFields(positions, positions, np.ones(4), (1.0, 0.0, 0.0, 1.0), 0.1, 0.13)
