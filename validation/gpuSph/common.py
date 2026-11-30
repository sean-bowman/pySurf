# -- Shared paths and helpers for the GPU SPH validation runs -- #

'''

Every case in this folder runs pySurf's δ-SPH scheme ('deltaSph', the GPU backend) with depth
h0 = 1 m, so lengths are in h0 and the time unit sqrt(h0/g) is `timeScale` seconds. Each script
writes its record to results/<name>.json and prints its verdicts against the criteria in its own
docstring, which were set before the runs. The environment variable PYSURF_VALIDATION_RESULTS
sends the records to another folder, for trial runs at low resolution.

Sean Bowman [11/19/2026]

'''

import json
import math
import os
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
repoRoot = here.parents[1]
sys.path.insert(0, str(repoRoot / 'src'))

from pysurf import constants
from pysurf.sphSolver import antiClumpingWeight

resultsDir = Path(os.environ.get('PYSURF_VALIDATION_RESULTS', here / 'results'))
referenceDir = here / 'reference'
timeScale = math.sqrt(1.0 / constants.gravity)          # [s], sqrt(h0 / g) with h0 = 1 m

def percent(value: float, reference: float) -> float:

    '''The relative difference of value from reference, in percent.'''

    return 100.0 * (value / reference - 1.0)

def verdict(passes: bool) -> str:

    '''The word a printed result line ends with.'''

    return 'passes' if passes else 'fails'

diffusionTerms = ('hydrostatic', 'antuono')

def addDiffusionArgument(parser) -> None:

    '''The --densityDiffusion option of the gate scripts: the scheme's term, or Antuono et al.'s (roadmap item 7).'''

    parser.add_argument('--densityDiffusion', choices = diffusionTerms, default = 'hydrostatic',
                        help = "the continuity equation's diffusive term: the scheme's 'hydrostatic' or 'antuono'")

def diffusionSuffix(term: str) -> str:

    '''The ending a record's name takes for a diffusive term other than the scheme's.'''

    return '' if term == 'hydrostatic' else f'_{term}'

# The viscosity a case runs with, as BreakingWave's solver options and alpha (None keeps the scheme's):
# the scheme's limited artificial viscosity; none at all; the delta-LES-SPH closure alone, Meringolo
# et al.'s (2019) model; or the closure with the scheme's limited viscosity, a hybrid that is not the
# published model (roadmap item 8)
viscosityForms = {'scheme': ({}, None),
                  'none': ({'viscosityLimiter': False}, 0.0),
                  'closure': ({'viscosityLimiter': False, 'turbulenceClosure': 'deltaLes'}, 0.0),
                  'hybrid': ({'turbulenceClosure': 'deltaLes'}, None)}

def addViscosityArgument(parser) -> None:

    '''The --viscosity option of the gate scripts (`viscosityForms`).'''

    parser.add_argument('--viscosity', choices = tuple(viscosityForms), default = 'scheme',
                        help = "the scheme's limited artificial viscosity, 'none', the delta-LES-SPH 'closure' alone, "
                               "or the 'hybrid' of the two")

def viscositySettings(form: str) -> tuple[dict, float | None]:

    '''The solver options and the alpha (None for the scheme's) a viscosity form runs with.'''

    options, alpha = viscosityForms[form]
    return dict(options), alpha

def viscositySuffix(form: str) -> str:

    '''The ending a record's name takes for a viscosity other than the scheme's.'''

    return '' if form == 'scheme' else f'_{form}'

def addCorrectionArgument(parser) -> None:

    '''The --noContinuityCorrection option of the gate scripts: the scheme without its kernel gradient correction.'''

    parser.add_argument('--noContinuityCorrection', action = 'store_true',
                        help = "run without the continuity equation's kernel gradient correction (roadmap item 9)")

def correctionSuffix(off: bool) -> str:

    '''The ending a record's name takes for a run without the continuity correction.'''

    return '_noCorrection' if off else ''

schemeSmoothingLengthRatio = 3.0        # [-] the scheme's h in particle spacings

def addSmoothingArgument(parser) -> None:

    '''The --smoothingLengthRatio option of the gate scripts: h in particle spacings (roadmap item 10).'''

    parser.add_argument('--smoothingLengthRatio', type = float, default = schemeSmoothingLengthRatio,
                        help = "the kernel's smoothing length in particle spacings; the scheme's is 3")

def smoothingSuffix(ratio: float) -> str:

    '''The ending a record's name takes for a smoothing length other than the scheme's.'''

    return '' if ratio == schemeSmoothingLengthRatio else f'_h{ratio:g}'

def addMomentumArgument(parser) -> None:

    '''The --momentumCorrection option of the gate scripts: the kernel gradient correction in the momentum equation (roadmap item 10).'''

    parser.add_argument('--momentumCorrection', choices = ('none', 'pairAverage', 'reverse'), default = 'none',
                        help = "the momentum equation's kernel gradient correction: 'none' (the scheme's), "
                               "Zago et al.'s 'pairAverage' or Zhang et al.'s 'reverse' form")
    parser.add_argument('--momentumWalls', choices = ('corrected', 'uncorrected'), default = 'corrected',
                        help = 'whether the fluid particles with a boundary particle in their support take the '
                               "momentum correction; 'uncorrected' as Schulze et al. (2025)")

def momentumSuffix(form: str, walls: str = 'corrected') -> str:

    '''The ending a record's name takes for a momentum correction.'''

    if form == 'none':
        return ''
    return f'_{form}' + ('' if walls == 'corrected' else '_wallsUncorrected')

def addShiftingArgument(parser) -> None:

    '''The --shifting option of the gate scripts: particle shifting and what sets its size (roadmap item 10).'''

    parser.add_argument('--shifting', choices = ('none', 'reference', 'local'), default = 'none',
                        help = "particle shifting: 'none' (the scheme's), 'reference' (Sun et al.'s size, CFL Ma (2h)^2) "
                               "or 'local' (Skillen et al.'s, A h |v| dt)")
    parser.add_argument('--antiClumping', type = float, default = antiClumpingWeight,
                        help = "the shift's anti-clumping weight R: Sun et al.'s 0.2 (the default), or 0 for Lind et al.'s shift")

def shiftingSettings(size: str, antiClumping: float = antiClumpingWeight) -> dict:

    '''The SimulationConfig fields for a --shifting choice and its anti-clumping weight.'''

    return {'particleShifting': size != 'none', 'shiftingSpeed': 'reference' if size == 'none' else size,
            'shiftingAntiClumping': antiClumping}

def shiftingSuffix(size: str, antiClumping: float = antiClumpingWeight) -> str:

    '''The ending a record's name takes for particle shifting, with R when it is not Sun et al.'s.'''

    if size == 'none':
        return ''
    return f'_shift{size.capitalize()}' + ('' if antiClumping == antiClumpingWeight else f'_R{antiClumping:g}')

def addWallArgument(parser) -> None:

    '''The --walls option of the still tank: boundary particles or semi-analytical walls (roadmap item 4).'''

    parser.add_argument('--walls', choices = ('particles', 'semiAnalytical'), default = 'particles',
                        help = "the walls: six layers of boundary particles (the scheme's), or Ferrand et al.'s "
                               'semi-analytical walls on the numpy backend')
    parser.add_argument('--wallGradient', choices = ('symmetric', 'difference', 'blended'), default = 'symmetric',
                        help = "the pressure gradient beside semi-analytical walls: Ferrand et al.'s 'symmetric', "
                               "the 'difference' form, or the two 'blended'")

def wallSuffix(walls: str, gradient: str = 'symmetric') -> str:

    '''The ending a record's name takes for semi-analytical walls.'''

    if walls == 'particles':
        return ''
    return '_semiAnalytical' + ('' if gradient == 'symmetric' else f'_{gradient}')

def writeResult(name: str, record: dict) -> Path:

    '''Write a run's record to results/<name>.json and return the path.'''

    resultsDir.mkdir(parents = True, exist_ok = True)
    path = resultsDir / f'{name}.json'
    path.write_text(json.dumps(record, indent = 1, default = _jsonDefault), encoding = 'utf-8', newline = '\n')
    print(f'wrote {path}', flush = True)
    return path

def readReference(name: str) -> dict:

    '''A reference data file from reference/.'''

    return json.loads((referenceDir / name).read_text(encoding = 'utf-8'))

def _jsonDefault(value):

    '''numpy scalars and arrays as plain JSON values.'''

    if hasattr(value, 'tolist'):
        return value.tolist()
    return str(value)
