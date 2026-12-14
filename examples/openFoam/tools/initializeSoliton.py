# -- OpenFOAM Case Initializer: the Green-Naghdi Soliton -- #

'''

Writes the starting alpha.water, U and p_rgh of a case made by `makeSurfRanch2D.py`: the soliton
Feddersen et al. (2024) start their DNS from, their eq. 2.4,

    eta(x) = a0 sech^2(k (x - x0)),    k = sqrt(3 a0 / (4 h0^3 (1 + a0 / h0))),

with the depth-uniform velocity u = C eta / (h0 + eta), C = sqrt(g (h0 + a0)), and the vertical
velocity continuity gives, w = -(z + h0) du/dx = -(z + h0) C h0 eta_x / (h0 + eta)^2.

Each cell of the band of square cells takes its area fraction under eta from eight sub-columns;
every other cell lies wholly in the water or the air, since the block faces at z = 0 and z = -0.3 h0
run under the surface everywhere and the soliton's tail at the band's ends is under 1e-4 h0. Cells
holding water take the soliton's velocity, the air is still, and p_rgh = rho_w g eta under the
surface (hydrostatic) is the solver's first guess.

Run in the case folder after `postProcess -func writeCellCentres -time 0`; NumPy only, so it runs
with the system Python of the machine that runs OpenFOAM:

    python3 scripts/initializeSoliton.py <case>

Sean Bowman [12/11/2026]

'''

# Standard library imports
import gzip
import json
import math
import re
import sys
from pathlib import Path

# Third-party imports
import numpy as np

def readText(path: Path) -> str:

    '''A field file's text, from the file or its gzipped copy.'''

    if path.exists():
        return path.read_text()
    return gzip.open(str(path) + '.gz', 'rt').read()

def cellCenters(case: Path) -> np.ndarray:

    '''The cell centers written by writeCellCentres, shape (N, 3) [m].'''

    text = readText(case / '0' / 'C')
    match = re.search(r'internalField\s+nonuniform\s+List<vector>\s*(\d+)\s*\(', text)
    count = int(match.group(1))
    body = text[match.end():text.index(')\n)', match.end()) + 1]
    values = np.array(body.replace('(', ' ').replace(')', ' ').split(), dtype = float)
    if values.size != 3 * count:
        raise ValueError(f'Read {values.size} numbers for {count} cell centers.')
    return values.reshape(count, 3)

def soliton(x: np.ndarray, settings: dict) -> tuple[np.ndarray, np.ndarray]:

    '''The surface elevation eta(x) [m] and its slope eta_x.'''

    a0, h0, x0 = settings['amplitude'], settings['depth'], settings['startX']
    k = math.sqrt(3.0 * a0 / (4.0 * h0**3 * (1.0 + a0 / h0)))
    phase = k * (x - x0)
    sech2 = 1.0 / np.cosh(phase)**2
    return a0 * sech2, -2.0 * a0 * k * sech2 * np.tanh(phase)

def startingFields(centers: np.ndarray, settings: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

    '''alpha.water, U [m/s] and p_rgh [Pa] at the cell centers.'''

    h0, g, size = settings['depth'], settings['gravity'], settings['size']
    x, z = centers[:, 0], centers[:, 2]
    (bandX0, bandX1), (bandZ0, bandZ1) = settings['band']['x'], settings['band']['z']
    band = (x > bandX0) & (x < bandX1) & (z > bandZ0) & (z < bandZ1)

    # Area fraction under eta: water below z = 0 outside the band, eight sub-columns inside it
    alpha = (z < 0.0).astype(float)
    bottom = z[band] - 0.5 * size
    fraction = np.zeros(int(band.sum()))
    for share in (np.arange(8) + 0.5) / 8.0:
        eta, _ = soliton(x[band] + (share - 0.5) * size, settings)
        fraction += np.clip((eta - bottom) / size, 0.0, 1.0)
    alpha[band] = fraction / 8.0

    # The soliton's velocity where the cell holds water; the air at rest
    eta, slope = soliton(x, settings)
    speed = math.sqrt(g * (h0 + settings['amplitude']))
    velocity = np.zeros_like(centers)
    wet = alpha > 0.0
    velocity[wet, 0] = speed * eta[wet] / (h0 + eta[wet])
    velocity[wet, 2] = -(z[wet] + h0) * speed * h0 * slope[wet] / (h0 + eta[wet])**2
    pressure = np.where(wet, settings['waterDensity'] * g * eta, 0.0)

    return alpha, velocity, pressure

def writeInternal(path: Path, placeholder: str, values: np.ndarray) -> None:

    '''Replace a field file's uniform internal value with `values`, one per cell.'''

    text = path.read_text()
    if placeholder not in text:
        raise ValueError(f'{path} has no "{placeholder}".')
    if values.ndim == 1:
        rows = '\n'.join(f'{value:.10g}' for value in values)
        listed = f'internalField   nonuniform List<scalar>\n{values.size}\n(\n{rows}\n)\n;'
    else:
        rows = '\n'.join(f'({a:.10g} {b:.10g} {c:.10g})' for a, b, c in values)
        listed = f'internalField   nonuniform List<vector>\n{len(values)}\n(\n{rows}\n)\n;'
    path.write_text(text.replace(placeholder, listed))

if __name__ == '__main__':
    case = Path(sys.argv[1])
    settings = json.loads((case / 'scripts' / 'soliton.json').read_text())
    centers = cellCenters(case)
    alpha, velocity, pressure = startingFields(centers, settings)
    writeInternal(case / '0' / 'alpha.water', 'internalField   uniform 0;', alpha)
    writeInternal(case / '0' / 'U', 'internalField   uniform (0 0 0);', velocity)
    writeInternal(case / '0' / 'p_rgh', 'internalField   uniform 0;', pressure)
    # The water above still level per unit width against the soliton's 2 a0 / k, a check on the
    # fractions: every cell above z = 0 that holds water lies in the band, where cells are square
    above = centers[:, 2] > 0.0
    excess = float(alpha[above].sum()) * settings['size']**2
    a0, h0 = settings['amplitude'], settings['depth']
    exact = 2.0 * a0 / math.sqrt(3.0 * a0 / (4.0 * h0**3 * (1.0 + a0 / h0)))
    print(f'{len(centers)} cells; water above still level {excess:.6f} m^2 against the soliton\'s {exact:.6f} '
          f'({100.0 * (excess / exact - 1.0):+.4f} percent); peak speed {velocity[:, 0].max():.4f} m/s')
