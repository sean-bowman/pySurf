# -- pySurf: Fields on a Grid -- #

'''

The particle model's flow at the nodes of a regular grid, for tools that read fields rather than
particles: ParaView and VisIt, and structural or CFD codes taking loads or a start.

    gridFields          the velocity, speed and pressure at the nodes of a box, from particles, by
                        the Wendland C2 kernel, with the water fraction that marks where the water is
    fieldsFromParticles a `ParticleSystem`'s fluid, live or restored from a checkpoint: each
                        particle's volume m / rho, and its pressure
    fieldsFromFrame     a frame saved to disk (positions, velocities and, for a refined run, the
                        split flag): volumes from the particle spacing; pressure only if the frame
                        holds one
    writeNpz, readNpz   a grid and its fields as one .npz
    writeVti            the same as VTK XML image data (.vti), which ParaView and VisIt read

At a node x the water fraction is F = sum_j V_j W(|x - x_j|, h), near 1 inside the water and 0 in
air. Each field is the Shepard average f = sum_j V_j f_j W / F (Shepard 1968, as SPH codes read a
field at a point), at the nodes where F >= 0.5, and NaN elsewhere, so the grid shows no flow
outside the water. A particle reaches the nodes within 2h of it; its contributions are summed by
offset, each offset over every particle at once.

A grid is three-dimensional, its arrays shaped (nz, ny, nx), x varying fastest as VTK stores it.
A 2D run's (x, z) plane gives a grid one node across, at y = 0, with velocity (u, 0, w). The
pressure is the model's, from its equation of state: zero at the reference density, so at still
water it is the hydrostatic gauge pressure.

References:
-----------
Shepard, D. (1968) -- A two-dimensional interpolation function for irregularly-spaced data, Proc.
    23rd ACM National Conference, 517-524.
Wendland, H. (1995) -- Piecewise polynomial, positive definite and compactly supported radial
    functions of minimal degree, Adv. Comput. Math. 4, 389-396.
Kitware -- VTK File Formats, the XML image data format (vtk.org documentation).

----------------------------------------------------------------------
                            Validation status
----------------------------------------------------------------------

tests/testFieldGrids.py checks the grid against closed forms and the files against an independent
reader. Still water on a lattice, in 2D and 3D, reads its hydrostatic pressure at the nodes more
than 2h from the bed and the surface within 1 percent of rho g d, zero velocity, and a water
fraction within 2 percent of 1. The exact solitary wave of H/d = 0.3 at 32 particles per depth,
its particles carrying the wave's own velocity and pressure, reads at the same interior nodes
within 1 percent of the crest's fluid speed and of rho g d of the flow at each node
(`waveTheory.exactSolitaryFlow`). A .npz reads back exactly, and a .vti read by the VTK library
returns every array to float32 with its extent, origin and spacing, in 2D and 3D. The grid
interpolates the model; it does not validate it, and a field keeps its run's validation label.

Sean Bowman [12/11/2026]

'''

# Standard library imports
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

# Third-party imports
import numpy as np

# Local imports
from pysurf.errors import InvalidInputError
from pysurf.sphKernels import WendlandC2Kernel

# The fraction below which a node lies outside the water
waterFraction = 0.5

@dataclass
class GridFields:

    '''

    Fields at the nodes of a regular grid.

    Parameters:
    -----------
    origin : np.ndarray
        Position of the first node (x, y, z) [m]
    cell : np.ndarray
        Node steps along x, y and z [m]
    fraction : np.ndarray
        Water fraction F, shape (nz, ny, nx) [-]
    velocity : np.ndarray
        Velocity (u, v, w), shape (nz, ny, nx, 3) [m/s]; NaN outside the water
    speed : np.ndarray
        Speed |u|, shape (nz, ny, nx) [m/s]; NaN outside the water
    pressure : np.ndarray | None
        Pressure, shape (nz, ny, nx) [Pa]; NaN outside the water; None if the source held none
    time : float | None
        Simulated time of the source [s]

    '''

    origin: np.ndarray
    cell: np.ndarray
    fraction: np.ndarray
    velocity: np.ndarray
    speed: np.ndarray
    pressure: np.ndarray | None = None
    time: float | None = None

    @property
    def shape(self) -> tuple:
        '''Nodes along z, y and x.'''
        return self.fraction.shape

    @property
    def axes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        '''Node positions along x, y and z [m].'''
        nz, ny, nx = self.shape
        return tuple(self.origin[k] + self.cell[k] * np.arange(n) for k, n in enumerate((nx, ny, nz)))

def gridFields(positions: np.ndarray, velocities: np.ndarray, volumes: np.ndarray, box: tuple, cell: float,
               smoothingLength: float, pressures: np.ndarray | None = None, time: float | None = None) -> GridFields:

    '''

    Velocity, speed and pressure at the nodes of a box, from particles (see the module docstring).

    Parameters:
    -----------
    positions : np.ndarray
        Particle positions, (N, 2) as (x, z) or (N, 3) [m]
    velocities : np.ndarray
        Particle velocities, shaped as the positions [m/s]
    volumes : np.ndarray
        Particle volumes, shape (N,) [m^2 in 2D, m^3 in 3D]
    box : tuple
        (x0, x1, z0, z1) in 2D or (x0, x1, y0, y1, z0, z1) in 3D [m]: the nodes run from each
        lower bound in steps of `cell` to the last within the upper one
    cell : float
        Node step [m]
    smoothingLength : float
        Kernel smoothing length h [m]; a particle reaches 2h
    pressures : np.ndarray | None
        Particle pressures, shape (N,) [Pa]; None for none
    time : float | None
        Simulated time, kept with the fields [s]

    Raises:
    -------
    InvalidInputError : If the shapes disagree, the box is empty, or the cell or smoothing length
        is not positive.

    '''

    positions = np.asarray(positions, dtype = float)
    velocities = np.asarray(velocities, dtype = float)
    volumes = np.asarray(volumes, dtype = float)
    dimensions = positions.shape[1] if positions.ndim == 2 else 0
    if dimensions not in (2, 3) or velocities.shape != positions.shape or volumes.shape != (len(positions),):
        raise InvalidInputError('Positions and velocities must be shaped (N, 2) or (N, 3), and volumes (N,).',
                                parameterName = 'positions', value = (positions.shape, velocities.shape, volumes.shape))
    if pressures is not None:
        pressures = np.asarray(pressures, dtype = float)
        if pressures.shape != volumes.shape:
            raise InvalidInputError('Pressures must be shaped (N,).', parameterName = 'pressures', value = pressures.shape)
    if len(box) != 2 * dimensions:
        raise InvalidInputError(f'A {dimensions}D box takes {2 * dimensions} bounds.', parameterName = 'box', value = box)
    if not (cell > 0.0 and smoothingLength > 0.0):
        raise InvalidInputError('The cell and the smoothing length must be positive.', parameterName = 'cell',
                                value = (cell, smoothingLength))
    lower = np.array(box[0::2], dtype = float)
    upper = np.array(box[1::2], dtype = float)
    if np.any(upper < lower):
        raise InvalidInputError('Each upper bound of the box must lie at or above its lower one.', parameterName = 'box',
                                value = box)
    counts = (np.floor((upper - lower) / cell + 1e-9) + 1).astype(int)

    # Only particles within reach of the box take part
    reach = 2.0 * smoothingLength
    near = np.all((positions >= lower - reach) & (positions <= upper + reach), axis = 1)
    positions, velocities, volumes = positions[near], velocities[near], volumes[near]
    if pressures is not None:
        pressures = pressures[near]
    values = [velocities[:, k] for k in range(dimensions)] + ([pressures] if pressures is not None else [])

    kernel = WendlandC2Kernel(dimensions)
    total = int(np.prod(counts))
    fraction = np.zeros(total)
    sums = [np.zeros(total) for _ in values]
    base = np.floor((positions - lower) / cell).astype(np.intp)
    span = int(math.ceil(reach / cell))
    offsets = np.arange(-span, span + 1)
    strides = np.cumprod(np.concatenate([[1], counts[:-1]]))           # x fastest
    for offset in np.array(np.meshgrid(*([offsets] * dimensions), indexing = 'ij')).reshape(dimensions, -1).T:
        index = base + offset
        distance = np.linalg.norm(positions - (lower + cell * index), axis = 1)
        keep = (distance < reach) & np.all((index >= 0) & (index < counts), axis = 1)
        if not np.any(keep):
            continue
        flat = index[keep] @ strides
        weight = volumes[keep] * kernel.evaluateBatch(distance[keep], smoothingLength)
        fraction += np.bincount(flat, weight, total)
        for target, value in zip(sums, values):
            target += np.bincount(flat, weight * value[keep], total)

    inWater = fraction >= waterFraction
    averages = [np.where(inWater, target / np.where(inWater, fraction, 1.0), np.nan) for target in sums]
    # Arrays (nz, ny, nx), x fastest; a 2D plane is one node across, at y = 0
    nx, ny, nz = (counts[0], 1, counts[1]) if dimensions == 2 else tuple(counts)
    shape = (nz, ny, nx)
    if dimensions == 2:
        velocity = np.stack([averages[0], np.where(inWater, 0.0, np.nan), averages[1]], axis = -1)
        origin = np.array([lower[0], 0.0, lower[1]])
    else:
        velocity = np.stack(averages[:3], axis = -1)
        origin = lower
    velocity = velocity.reshape(shape + (3,))

    return GridFields(origin = origin, cell = np.full(3, float(cell)), fraction = fraction.reshape(shape),
                      velocity = velocity, speed = np.linalg.norm(velocity, axis = -1),
                      pressure = averages[-1].reshape(shape) if pressures is not None else None,
                      time = None if time is None else float(time))

def fieldsFromParticles(particles, box: tuple, cell: float | None = None, smoothingLength: float | None = None,
                        time: float | None = None) -> GridFields:

    '''

    The fields of a `ParticleSystem`'s fluid: each particle's volume m / rho, and its pressure.

    Parameters:
    -----------
    particles : ParticleSystem
        The state, live or restored from a checkpoint
    box : tuple
        As `gridFields` takes it
    cell, smoothingLength : float | None
        Node step and kernel smoothing length [m]; None for one particle spacing and 1.3 spacings,
        the spacing (V^(1/D) of the median fluid volume) the particles' own
    time : float | None
        Simulated time [s]

    '''

    fluid = particles.isFluid
    positions = particles.positions[fluid]
    volumes = particles.masses[fluid] / particles.densities[fluid]
    spacing = float(np.median(volumes))**(1.0 / positions.shape[1])

    return gridFields(positions, particles.velocities[fluid], volumes, box,
                      spacing if cell is None else cell, 1.3 * spacing if smoothingLength is None else smoothingLength,
                      pressures = particles.pressures[fluid], time = time)

def fieldsFromFrame(frame, spacing: float, box: tuple, cell: float | None = None,
                    smoothingLength: float | None = None) -> GridFields:

    '''

    The fields of a frame saved to disk.

    A frame is an .npz (or its arrays as a dict) holding 'positions' and 'velocities', and may hold
    'time', 'split' (1 for a particle refined to half the spacing, which holds 2^-D of the volume)
    and 'pressures' [Pa].

    Parameters:
    -----------
    frame : str | Path | dict
        The frame file or its arrays
    spacing : float
        The run's particle spacing [m]
    box, cell, smoothingLength
        As `fieldsFromParticles` takes them, the defaults from `spacing`

    '''

    if isinstance(frame, (str, Path)):
        with np.load(frame, allow_pickle = False) as data:
            frame = {name: data[name] for name in data.files}
    positions = np.asarray(frame['positions'], dtype = float)
    dimensions = positions.shape[1]
    volumes = np.full(len(positions), float(spacing)**dimensions)
    if 'split' in frame:
        volumes = np.where(np.asarray(frame['split']).astype(bool), volumes / 2**dimensions, volumes)
    time = float(frame['time']) if 'time' in frame else None

    return gridFields(positions, frame['velocities'], volumes, box, spacing if cell is None else cell,
                      1.3 * spacing if smoothingLength is None else smoothingLength,
                      pressures = frame.get('pressures'), time = time)

def writeNpz(path: str | Path, fields: GridFields) -> Path:

    '''Write the grid and its fields to one .npz; `readNpz` reads it back.'''

    path = Path(path).with_suffix('.npz')
    arrays = {'origin': fields.origin, 'cell': fields.cell, 'fraction': fields.fraction, 'velocity': fields.velocity,
              'speed': fields.speed}
    if fields.pressure is not None:
        arrays['pressure'] = fields.pressure
    if fields.time is not None:
        arrays['time'] = np.float64(fields.time)
    np.savez(path, **arrays)

    return path

def readNpz(path: str | Path) -> GridFields:

    '''A grid and its fields written by `writeNpz`.'''

    with np.load(path, allow_pickle = False) as data:
        return GridFields(origin = data['origin'], cell = data['cell'], fraction = data['fraction'],
                          velocity = data['velocity'], speed = data['speed'],
                          pressure = data['pressure'] if 'pressure' in data.files else None,
                          time = float(data['time']) if 'time' in data.files else None)

def writeVti(path: str | Path, fields: GridFields) -> Path:

    '''

    Write the grid and its fields as VTK XML image data (.vti): point data on the nodes, in float32,
    appended raw and little-endian after the XML, each array behind its byte count as a UInt64.
    NaN marks the nodes outside the water.

    '''

    path = Path(path).with_suffix('.vti')
    nz, ny, nx = fields.shape
    arrays = [('velocity', 3, fields.velocity), ('speed', 1, fields.speed)]
    if fields.pressure is not None:
        arrays.append(('pressure', 1, fields.pressure))
    arrays.append(('fraction', 1, fields.fraction))
    blocks, entries, offset = [], [], 0
    for name, components, values in arrays:
        data = np.ascontiguousarray(values, dtype = '<f4').tobytes()
        blocks.append(np.uint64(len(data)).astype('<u8').tobytes() + data)
        entries.append(f'        <DataArray type="Float32" Name="{name}" NumberOfComponents="{components}" '
                       f'format="appended" offset="{offset}"/>')
        offset += len(blocks[-1])
    extent = f'0 {nx - 1} 0 {ny - 1} 0 {nz - 1}'
    origin = ' '.join(repr(float(value)) for value in fields.origin)
    spacing = ' '.join(repr(float(value)) for value in fields.cell)
    header = '\n'.join([
        '<?xml version="1.0"?>',
        '<VTKFile type="ImageData" version="1.0" byte_order="LittleEndian" header_type="UInt64">',
        f'  <ImageData WholeExtent="{extent}" Origin="{origin}" Spacing="{spacing}">',
        f'    <Piece Extent="{extent}">',
        '      <PointData Scalars="speed" Vectors="velocity">',
        *entries,
        '      </PointData>',
        '      <CellData>',
        '      </CellData>',
        '    </Piece>',
        '  </ImageData>',
        '  <AppendedData encoding="raw">',
        '   _'])
    with open(path, 'wb') as handle:
        handle.write(header.encode('ascii'))
        for block in blocks:
            handle.write(block)
        handle.write(b'\n  </AppendedData>\n</VTKFile>\n')

    return path
