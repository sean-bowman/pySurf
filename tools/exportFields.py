# -- pySurf: Export a Run's Fields -- #

'''

A particle run's velocity, speed and pressure on a regular grid, written as VTK image data (.vti)
for ParaView or VisIt, or as .npz (`pysurf.fieldGrids`).

    frames      the run folder's frame_*.npz nearest the time: positions, velocities (float16)
                and the split flag, as the field runs save them; no pressure
    checkpoint  the run folder's checkpoint.pkl, the whole particle state at the time it was
                written, pressure included. It is a pickle `BreakingWave3D.saveCheckpoint` wrote:
                load only checkpoints this code wrote, since unpickling runs code

The grid's nodes run over the box in steps of `--cell` particle spacings (default 1), the kernel's
smoothing length 1.3 spacings, both from the run's depth and particles per depth. Times and lengths
on the command line are in the run's units: t' = t sqrt(g / d), and meters.

    python tools/exportFields.py <run folder> <output.vti | .npz> --box x0 x1 y0 y1 z0 z1
        (--time t' | --checkpoint) [--ppd n] [--depth h0] [--cell spacings]

The Surf Ranch shoal run's tube, its speed at t' = 22 and its pressure at the run's end:

    python tools/exportFields.py D:/pySurfRuns/surfRanch32 surfRanchTube.vti --box 38 47 0 4 0.4 2.6 --time 22
    python tools/exportFields.py D:/pySurfRuns/surfRanch32 surfRanchEnd.vti --box 38 47 0 4 0.4 2.6 --checkpoint

Validation status: the gridding and the files are checked in tests/testFieldGrids.py; a field
keeps its run's validation label.

Sean Bowman [12/11/2026]

'''

from __future__ import annotations

import argparse
import math
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from pysurf import constants
from pysurf.fieldGrids import GridFields, fieldsFromFrame, fieldsFromParticles, writeNpz, writeVti

def nearestFrame(folder: Path, time: float) -> Path:

    '''The frame_*.npz in `folder` whose time [s] lies nearest `time`.'''

    paths = sorted(folder.glob('frame_*.npz'))
    if not paths:
        raise FileNotFoundError(f'No frame_*.npz in {folder}.')
    times = [float(np.load(path)['time']) for path in paths]

    return paths[int(np.argmin(np.abs(np.array(times) - time)))]

def checkpointFields(path: Path, box: tuple, cell: float, smoothingLength: float) -> GridFields:

    '''The fields of a `BreakingWave3D` checkpoint's particle state.'''

    with open(path, 'rb') as handle:
        state = pickle.load(handle)
    if not isinstance(state, dict) or 'particles' not in state:
        raise ValueError(f'{path} is not a BreakingWave3D checkpoint.')

    return fieldsFromParticles(SimpleNamespace(**state['particles']), box, cell, smoothingLength,
                               time = state['clock']['time'])

def main(arguments: list | None = None) -> GridFields:
    parser = argparse.ArgumentParser(description = "Write a particle run's fields on a grid as .vti or .npz.")
    parser.add_argument('run', type = Path)
    parser.add_argument('output', type = Path)
    parser.add_argument('--box', type = float, nargs = 6, required = True)
    source = parser.add_mutually_exclusive_group(required = True)
    source.add_argument('--time', type = float)
    source.add_argument('--checkpoint', action = 'store_true')
    parser.add_argument('--ppd', type = int, default = 32)
    parser.add_argument('--depth', type = float, default = 1.0)
    parser.add_argument('--cell', type = float, default = 1.0)
    options = parser.parse_args(arguments)

    spacing = options.depth / options.ppd                                       # [m]
    timeScale = math.sqrt(options.depth / constants.gravity)                    # [s]
    box = tuple(options.box)
    if options.checkpoint:
        fields = checkpointFields(options.run / 'checkpoint.pkl', box, options.cell * spacing, 1.3 * spacing)
    else:
        frame = nearestFrame(options.run, options.time * timeScale)
        fields = fieldsFromFrame(frame, spacing, box, options.cell * spacing)
    path = (writeNpz if options.output.suffix == '.npz' else writeVti)(options.output, fields)
    nz, ny, nx = fields.shape
    inWater = int(np.count_nonzero(fields.fraction >= 0.5))
    print(f"{path}: {nx} x {ny} x {nz} nodes, {inWater} in the water, t' {fields.time / timeScale:.3f}"
          + ('' if fields.pressure is None else f', pressure {np.nanmin(fields.pressure):.0f} to {np.nanmax(fields.pressure):.0f} Pa'))

    return fields

if __name__ == '__main__':
    main()
