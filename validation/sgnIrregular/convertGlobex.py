# -- Item 19: GLOBEX gauge records to npz -- #

'''

Convert one GLOBEX condition's wave gauge record (WG_<case>.txt inside <case>.zip from the Zenodo
record, one column per gauge, sampled at 128 Hz) to the compact npz `globex.py` reads: the surface
at 32 Hz as the mean of each four samples, the gauge positions (xWG_<case>.txt), and a count of the
non-finite samples per gauge. Needs pandas, which pySurf does not otherwise depend on.

    python -I convertGlobex.py <case.zip> <store>/converted

Sean Bowman [12/05/2026]

'''

import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

source, out = Path(sys.argv[1]), Path(sys.argv[2])
case = source.stem
out.mkdir(parents = True, exist_ok = True)
archive = zipfile.ZipFile(source)
positions = np.loadtxt(archive.open(f'xWG_{case}.txt'))
blocks, missing, rows = [], np.zeros(positions.size, dtype = np.int64), 0
leftover = None
with archive.open(f'WG_{case}.txt') as handle:
    for chunk in pd.read_csv(handle, sep = r'\s+', header = None, dtype = np.float64, chunksize = 128 * 120,
                             na_values = ['NaN', 'nan']):
        values = chunk.to_numpy()
        if values.shape[1] != positions.size:
            raise SystemExit(f'{values.shape[1]} columns against {positions.size} positions')
        rows += values.shape[0]
        missing += np.sum(~np.isfinite(values), axis = 0)
        if leftover is not None:
            values = np.vstack([leftover, values])
        usable = values.shape[0] // 4 * 4
        leftover = values[usable:] if usable < values.shape[0] else None
        # The mean of each four samples, NaN where all four are missing
        quads = values[:usable].reshape(-1, 4, positions.size)
        with np.errstate(invalid = 'ignore'):
            blocks.append(np.nanmean(quads, axis = 1).astype(np.float32))
surface = np.vstack(blocks)
np.savez_compressed(out / f'globex_{case}.npz', surface = surface, x = positions, sampleRate = 32.0,
                    sourceRate = 128.0, sourceRows = rows, missingSamples = missing)
print(f'{case}: {rows} rows at 128 Hz ({rows / 128.0 / 60.0:.1f} min), {positions.size} gauges, x {positions.min():.2f} '
      f'to {positions.max():.2f} m; gauges with missing samples {int(np.sum(missing > 0))}; -> {out / f"globex_{case}.npz"}')
