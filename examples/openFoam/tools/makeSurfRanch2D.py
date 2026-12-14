# -- OpenFOAM Case Writer: the Surf Ranch Soliton's Overturn in 2D -- #

'''

Writes an interFoam case of the no-wind run of Feddersen et al. (2024): their two-phase DNS of the
Surf Ranch soliton shoaling and overturning, at one of three grids.

The case is the DNS's own problem, at h0 = 1 m and g = 9.81 m/s^2:

    fluids      Re_w = sqrt(g h0^3) / nu_w = 4e4, Bo = (rho_w - rho_a) g h0^2 / sigma = 4000,
                rho_a / rho_w = 0.001, mu_a / mu_w = 0.018; laminar
    wave        the Green-Naghdi soliton a0 = 0.6 h0 centered at x0 = 15 h0 (their eq. 2.4), its
                depth-uniform velocity u = C eta / (h0 + eta) and w = -(z + h0) du/dx from continuity,
                C = sqrt(g (h0 + a0)); still air
    bed         flat at z = -h0 to x = 30 h0, a 0.0693 face to a shelf 0.371 h0 deep from 39.08 h0,
                the shelf to x = 60 h0; no slip
    ends        no-slip walls from the bed to still water at x = 0 and 60 h0, open air above them
                (total pressure zero); a free-slip ceiling at z = 10 h0

The mesh is structured, one cell across in y (front and back empty), in four layers of blocks: a
bed-fitted layer from the bed to z = -0.3 h0, two layers of square cells of side D from -0.3 to 0
and 0 to 1.0 h0, and an air layer graded from D at z = 1.0 h0 to the ceiling. Across x the cells
are D from x = 4 to 48 h0, the band the wave crosses from its start to the splash-up, and grow
geometrically from D toward the two ends. From one grid to the next every count doubles, so each
cell of the band halves in both directions.

The starting fields are written by `initializeSoliton.py` (copied into the case's scripts folder)
from the cell centers, after blockMesh: each band cell's area fraction under eta from eight
sub-columns, the soliton's velocity in cells holding water, and the hydrostatic p_rgh = rho_w g eta
under the surface as the solver's first guess.

Outputs: alpha.water alone every 0.01 sqrt(h0/g) from t~ = 18.8 to the end (the DNS's output
interval, around its impact at t~ = 19.96), every field each 1 sqrt(h0/g) and the water volume every
20 steps. Files are compressed ASCII. (ESI's interfaceHeight gauges cost about seven times the
solver's own step on this mesh, so the crest over the flat is read from the fields instead.)

    python makeSurfRanch2D.py 160 ~/foam/surfRanch2D-160 [--processors 4] [--endTime 21]

`Allrun` builds and runs the case. To pause a run, set `stopAt writeNow;` in system/controlDict (the
solver reads it while running, writes every field and stops); `Allrun.resume` restarts it from the
latest time that holds every field. OpenFOAM counts its output schedule from the start time, so
after a restart the frames fall 0.01 sqrt(h0/g) apart from the restart time. `run.sh` runs either
script with OpenFOAM's environment and ends run.log with a RUN-END line, for a launch from Windows:

    wsl.exe -d Ubuntu-24.04 --exec bash <case>/run.sh [./Allrun.resume]

Sean Bowman [12/11/2026]

'''

# Standard library imports
import argparse
import json
import math
import shutil
from pathlib import Path

here = Path(__file__).resolve().parent

#----------------------------------------------------------------------#
# -- The DNS's problem -- #
#----------------------------------------------------------------------#

depth = 1.0                 # [m] h0
gravity = 9.81              # [m/s^2]
waveReynolds = 4.0e4        # sqrt(g h0^3) / nu_w
bondNumber = 4000.0         # (rho_w - rho_a) g h0^2 / sigma
waterDensity, airDensity = 1000.0, 1.0     # [kg/m^3], ratio 0.001
viscosityRatio = 0.018      # mu_a / mu_w
amplitude, startX = 0.6, 15.0              # [m] a0 and x0
toeX, faceSlope, shelfDepth, endX = 30.0, 0.0693, 0.371, 60.0
ceiling = 10.0              # [m]
timeScale = math.sqrt(depth / gravity)     # [s] sqrt(h0 / g)

waterViscosity = math.sqrt(gravity * depth**3) / waveReynolds                       # [m^2/s]
airViscosity = viscosityRatio * waterDensity * waterViscosity / airDensity            # [m^2/s]
surfaceTension = (waterDensity - airDensity) * gravity * depth**2 / bondNumber        # [N/m]
shelfX = toeX + (depth - shelfDepth) / faceSlope                                      # [m] 39.08

# Block stations across x and the layer tops in z
bandStart, bandEnd = 4.0, 48.0
stationsX = [0.0, bandStart, toeX, shelfX, bandEnd, endX]
layerTops = [-0.3, 0.0, 1.0, ceiling]

def bedZ(x: float) -> float:

    '''The bed's elevation at x [m].'''

    return -depth + faceSlope * min(max(x - toeX, 0.0), shelfX - toeX)

#----------------------------------------------------------------------#
# -- Grid -- #
#----------------------------------------------------------------------#

def geometricRatio(length: float, cells: int, smallest: float) -> float:

    '''The growth from cell to cell that fits `cells` cells, the first `smallest` long, into `length`.'''

    if cells * smallest >= length:
        raise ValueError(f'{cells} cells of {smallest} m already fill {length} m.')
    low, high = 1.0 + 1e-12, 2.0
    while high - low > 1e-13:
        middle = 0.5 * (low + high)
        if smallest * (middle**cells - 1.0) / (middle - 1.0) > length:
            high = middle
        else:
            low = middle
    return 0.5 * (low + high)

def gridPlan(cellsPerDepth: int) -> dict:

    '''

    Cell counts and gradings of every block row and column for a band cell of side h0 / cellsPerDepth.
    The counts are those of h0/40 times cellsPerDepth / 40, so each grid halves the one before.

    '''

    if cellsPerDepth % 40 != 0:
        raise ValueError('cellsPerDepth must be 40 times a power of two (40, 80, 160, ...).')
    factor = cellsPerDepth // 40
    size = depth / cellsPerDepth

    # Across x: graded ends, square cells in the band (the face and shelf counts rounded at h0/40)
    endCells = [24 * factor, 32 * factor]
    columns = [{'cells': endCells[0], 'grading': 1.0 / geometricRatio(bandStart, endCells[0], size) ** (endCells[0] - 1)}]
    for first, second in zip(stationsX[1:-2], stationsX[2:-1]):
        columns.append({'cells': round((second - first) * 40.0) * factor, 'grading': 1.0})
    columns.append({'cells': endCells[1], 'grading': geometricRatio(endX - bandEnd, endCells[1], size) ** (endCells[1] - 1)})

    # Up z: the bed-fitted layer finer toward its top, two layers of square cells, the air graded up
    airCells = 24 * factor
    rows = [{'cells': 8 * factor, 'grading': 0.4},
            {'cells': round(0.3 * cellsPerDepth), 'grading': 1.0},
            {'cells': round(1.0 * cellsPerDepth), 'grading': 1.0},
            {'cells': airCells, 'grading': geometricRatio(ceiling - layerTops[2], airCells, size) ** (airCells - 1)}]

    total = sum(column['cells'] for column in columns) * sum(row['cells'] for row in rows)
    return {'cellsPerDepth': cellsPerDepth, 'size': size, 'columns': columns, 'rows': rows, 'cells': total}

#----------------------------------------------------------------------#
# -- Dictionaries -- #
#----------------------------------------------------------------------#

banner = '''/*--------------------------------*- C++ -*----------------------------------*\\
  =========                 |
  \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\\\    /   O peration     |
    \\\\  /    A nd           | www.openfoam.com
     \\\\/     M anipulation  |
\\*---------------------------------------------------------------------------*/
'''

def foamFile(className: str, objectName: str, body: str, location: str | None = None) -> str:

    '''An OpenFOAM dictionary file: the banner, its FoamFile header and `body`.'''

    where = f'    location    "{location}";\n' if location else ''
    return (banner + 'FoamFile\n{\n    version     2.0;\n    format      ascii;\n'
            f'    class       {className};\n{where}    object      {objectName};\n}}\n'
            '// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //\n\n'
            + body.rstrip() + '\n\n// ************************************************************************* //\n')

def blockMeshDict(plan: dict) -> str:

    '''The block mesh: 5 columns of blocks across x and 4 layers up z, one cell across y.'''

    size = plan['size']
    levels = [lambda x: bedZ(x)] + [lambda x, top = top: top for top in layerTops]
    columns, rows = len(stationsX), len(levels)

    def index(i: int, j: int, k: int) -> int:
        return (k * rows + j) * columns + i

    vertices = []
    for k, y in enumerate((0.0, size)):
        for j, level in enumerate(levels):
            for i, x in enumerate(stationsX):
                vertices.append(f'    ({x:.10g} {y:.10g} {level(x):.10g})  // {index(i, j, k)}')

    blocks = []
    for j, row in enumerate(plan['rows']):
        for i, column in enumerate(plan['columns']):
            corners = [index(i, j, 0), index(i + 1, j, 0), index(i + 1, j, 1), index(i, j, 1),
                       index(i, j + 1, 0), index(i + 1, j + 1, 0), index(i + 1, j + 1, 1), index(i, j + 1, 1)]
            blocks.append(f'    hex ({" ".join(map(str, corners))}) ({column["cells"]} 1 {row["cells"]}) '
                          f'simpleGrading ({column["grading"]:.12g} 1 {row["grading"]:.12g})')

    def xFace(i: int, j: int) -> str:
        return f'            ({index(i, j, 0)} {index(i, j, 1)} {index(i, j + 1, 1)} {index(i, j + 1, 0)})'

    def zFace(i: int, j: int) -> str:
        return f'            ({index(i, j, 0)} {index(i + 1, j, 0)} {index(i + 1, j, 1)} {index(i, j, 1)})'

    def yFaces(k: int) -> list:
        return [f'            ({index(i, j, k)} {index(i + 1, j, k)} {index(i + 1, j + 1, k)} {index(i, j + 1, k)})'
                for j in range(rows - 1) for i in range(columns - 1)]

    last = columns - 1
    patches = {
        'bed': ('wall', [zFace(i, 0) for i in range(columns - 1)]),
        'leftWall': ('wall', [xFace(0, 0), xFace(0, 1)]),
        'rightWall': ('wall', [xFace(last, 0), xFace(last, 1)]),
        'leftAir': ('patch', [xFace(0, 2), xFace(0, 3)]),
        'rightAir': ('patch', [xFace(last, 2), xFace(last, 3)]),
        'ceiling': ('wall', [zFace(i, rows - 1) for i in range(columns - 1)]),
        'frontAndBack': ('empty', yFaces(0) + yFaces(1)),
    }
    boundary = []
    for name, (kind, faces) in patches.items():
        boundary.append(f'    {name}\n    {{\n        type {kind};\n        faces\n        (\n' + '\n'.join(faces)
                        + '\n        );\n    }')

    body = (f'// Band cells h0/{plan["cellsPerDepth"]}; {plan["cells"]} cells\n\nscale 1;\n\nvertices\n(\n'
            + '\n'.join(vertices) + '\n);\n\nblocks\n(\n' + '\n'.join(blocks) + '\n);\n\nedges\n(\n);\n\nboundary\n(\n'
            + '\n'.join(boundary) + '\n);\n\nmergePatchPairs\n(\n);')
    return foamFile('dictionary', 'blockMeshDict', body, 'system')

def controlDict(plan: dict, endTime: float) -> str:

    '''Run control: adaptive time steps, the output schedule and the function objects.'''

    body = f'''application     interFoam;

startFrom       latestTime;
startTime       0;
stopAt          endTime;
endTime         {endTime * timeScale:.10g};    // t~ = {endTime:g}, sqrt(h0/g) = {timeScale:.10g} s

deltaT          1e-05;
adjustTimeStep  yes;
maxCo           0.3;
maxAlphaCo      0.3;
maxDeltaT       0.01;

writeControl    adjustable;
writeInterval   {timeScale:.10g};    // every field each sqrt(h0/g)
purgeWrite      0;
writeFormat     ascii;
writePrecision  8;
writeCompression on;
timeFormat      general;
timePrecision   10;
runTimeModifiable yes;

functions
{{
    // The water volume, for the conservation check
    waterVolume
    {{
        type            volFieldValue;
        libs            (fieldFunctionObjects);
        fields          (alpha.water);
        operation       volIntegrate;
        regionType      all;
        writeControl    timeStep;
        writeInterval   20;
        writeFields     false;
        log             false;
    }}

    // alpha.water alone every 0.01 sqrt(h0/g) around the impact, the DNS's output interval
    alphaFrames
    {{
        type            writeObjects;
        libs            (utilityFunctionObjects);
        objects         (alpha.water);
        writeOption     anyWrite;
        timeStart       {18.8 * timeScale:.10g};    // t~ = 18.8
        writeControl    adjustableRunTime;
        writeInterval   {0.01 * timeScale:.10g};
    }}
}}'''
    return foamFile('dictionary', 'controlDict', body, 'system')

fvSchemes = '''ddtSchemes
{
    default         Euler;
}

gradSchemes
{
    default         Gauss linear;
}

divSchemes
{
    div(rhoPhi,U)   Gauss linearUpwind grad(U);
    div(phi,alpha)  Gauss vanLeer;
    div(phirb,alpha) Gauss linear;
    div(((rho*nuEff)*dev2(T(grad(U))))) Gauss linear;
}

laplacianSchemes
{
    default         Gauss linear corrected;
}

interpolationSchemes
{
    default         linear;
}

snGradSchemes
{
    default         corrected;
}'''

fvSolution = '''solvers
{
    // MULES with the semi-implicit correction, as the guide's breaking cases
    "alpha.water.*"
    {
        nAlphaCorr      2;
        nAlphaSubCycles 1;
        cAlpha          1;
        MULESCorr       yes;
        nLimiterIter    5;
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-8;
        relTol          0;
    }

    "pcorr.*"
    {
        solver          PCG;
        preconditioner  DIC;
        tolerance       1e-5;
        relTol          0;
    }

    p_rgh
    {
        solver          GAMG;
        smoother        DIC;
        tolerance       1e-7;
        relTol          0.05;
    }

    p_rghFinal
    {
        $p_rgh;
        relTol          0;
    }

    "(U|UFinal)"
    {
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-7;
        relTol          0;
    }
}

PIMPLE
{
    momentumPredictor   no;
    nOuterCorrectors    1;
    nCorrectors         3;
    nNonOrthogonalCorrectors 0;
}

relaxationFactors
{
    equations
    {
        ".*"            1;
    }
}'''

def fields() -> dict:

    '''The starting fields' boundary conditions; the initializer fills their internal values.'''

    wall = lambda kind, value: f'type {kind};' + (f' value {value};' if value else '')
    alpha = {'bed': 'type zeroGradient;', 'leftWall': 'type zeroGradient;', 'rightWall': 'type zeroGradient;',
             'ceiling': 'type zeroGradient;', 'leftAir': 'type inletOutlet; inletValue uniform 0; value uniform 0;',
             'rightAir': 'type inletOutlet; inletValue uniform 0; value uniform 0;', 'frontAndBack': 'type empty;'}
    velocity = {'bed': 'type noSlip;', 'leftWall': 'type noSlip;', 'rightWall': 'type noSlip;', 'ceiling': 'type slip;',
                'leftAir': 'type pressureInletOutletVelocity; value uniform (0 0 0);',
                'rightAir': 'type pressureInletOutletVelocity; value uniform (0 0 0);', 'frontAndBack': 'type empty;'}
    pressure = {name: wall('fixedFluxPressure', 'uniform 0') for name in ('bed', 'leftWall', 'rightWall', 'ceiling')}
    pressure.update({'leftAir': 'type totalPressure; p0 uniform 0; value uniform 0;',
                     'rightAir': 'type totalPressure; p0 uniform 0; value uniform 0;', 'frontAndBack': 'type empty;'})

    def body(dimensions: str, internal: str, patches: dict) -> str:
        entries = '\n'.join(f'    {name}\n    {{\n        {entry}\n    }}' for name, entry in patches.items())
        return f'dimensions      {dimensions};\n\ninternalField   {internal};\n\nboundaryField\n{{\n{entries}\n}}'

    return {'alpha.water': foamFile('volScalarField', 'alpha.water', body('[0 0 0 0 0 0 0]', 'uniform 0', alpha), '0'),
            'U': foamFile('volVectorField', 'U', body('[0 1 -1 0 0 0 0]', 'uniform (0 0 0)', velocity), '0'),
            'p_rgh': foamFile('volScalarField', 'p_rgh', body('[1 -1 -2 0 0 0 0]', 'uniform 0', pressure), '0')}

def constantFiles() -> dict:

    '''Gravity, the two fluids and the laminar flow model.'''

    transport = f'''phases          (water air);

water
{{
    transportModel  Newtonian;
    nu              {waterViscosity:.12g};    // Re_w = sqrt(g h0^3) / nu_w = {waveReynolds:g}
    rho             {waterDensity:g};
}}

air
{{
    transportModel  Newtonian;
    nu              {airViscosity:.12g};    // mu_a / mu_w = {viscosityRatio:g}
    rho             {airDensity:g};
}}

sigma           {surfaceTension:.12g};    // Bo = (rho_w - rho_a) g h0^2 / sigma = {bondNumber:g}'''
    return {'g': foamFile('uniformDimensionedVectorField', 'g', f'dimensions      [0 1 -2 0 0 0 0];\nvalue           (0 0 {-gravity:g});', 'constant'),
            'transportProperties': foamFile('dictionary', 'transportProperties', transport, 'constant'),
            'turbulenceProperties': foamFile('dictionary', 'turbulenceProperties', 'simulationType  laminar;', 'constant')}

def decomposeParDict(processors: int) -> str:

    '''Domain decomposition by scotch.'''

    return foamFile('dictionary', 'decomposeParDict', f'numberOfSubdomains {processors};\n\nmethod          scotch;', 'system')

allrun = '''#!/bin/sh
cd "${0%/*}" || exit                                # Run from this directory
. ${WM_PROJECT_DIR:?}/bin/tools/RunFunctions        # Tutorial run functions
#------------------------------------------------------------------------------

restore0Dir
runApplication blockMesh || exit 1
runApplication checkMesh || exit 1
runApplication postProcess -func writeCellCentres -time 0 || exit 1
runApplication -s initialize python3 scripts/initializeSoliton.py . || exit 1
runApplication decomposePar || exit 1
runParallel $(getApplication) || exit 1
runApplication reconstructPar || exit 1

#------------------------------------------------------------------------------
'''

allrunResume = '''#!/bin/sh
cd "${0%/*}" || exit                                # Run from this directory
. ${WM_PROJECT_DIR:?}/bin/tools/RunFunctions        # Tutorial run functions
#------------------------------------------------------------------------------

# Restart from the latest time every processor holds U for; the alpha-only frames written after it,
# by a run that stopped without writing, are removed and written again as the run passes them
latest=$(python3 scripts/resumeTime.py .) || exit 1
echo "Resuming from t = $latest s"
# sed, not foamDictionary, which rewrites the time at six digits and misses the folder's name
sed -i "s/^startFrom .*/startFrom       startTime;/; s/^startTime .*/startTime       $latest;/; s/^stopAt .*/stopAt          endTime;/" system/controlDict
runParallel -a $(getApplication) || exit 1
runApplication -a reconstructPar || exit 1

#------------------------------------------------------------------------------
'''

allclean = '''#!/bin/sh
cd "${0%/*}" || exit                                # Run from this directory
. ${WM_PROJECT_DIR:?}/bin/tools/CleanFunctions      # Tutorial clean functions
#------------------------------------------------------------------------------

cleanCase0

#------------------------------------------------------------------------------
'''

resumeTime = """'''
The latest time directory in which every processor holds U, where a paused or stopped run restarts.
Time directories after it on any processor are removed: alpha-only frames of a run that stopped
without writing every field, which the restarted run writes again.
'''

import shutil
import sys
from pathlib import Path

def timeFolders(processor: Path) -> dict:
    folders = {}
    for folder in processor.iterdir():
        try:
            folders[folder.name] = float(folder.name)
        except ValueError:
            continue
    return folders

case = Path(sys.argv[1])
processors = sorted(case.glob('processor*'))
complete = None
for processor in processors:
    held = {name for name in timeFolders(processor) if (processor / name / 'U').exists() or (processor / name / 'U.gz').exists()}
    complete = held if complete is None else complete & held
if not complete:
    sys.exit('No time holds U on every processor.')
latest = max(complete, key = float)
for processor in processors:
    for name, value in timeFolders(processor).items():
        if value > float(latest):
            shutil.rmtree(processor / name)
print(latest)
"""

runScript = """#!/bin/bash
# Runs ./Allrun, or the script named, with OpenFOAM's environment and a RUN-END line in run.log, for
# a launch from outside a login shell:  wsl.exe -d Ubuntu-24.04 --exec bash <case>/run.sh [./Allrun.resume]
source /usr/lib/openfoam/openfoam2606/etc/bashrc
cd "$(dirname "$0")" || exit 1
# A case written from Windows through \\\\wsl.localhost carries no executable bits
chmod +x Allrun Allrun.resume Allclean
script=${1:-./Allrun}
if $script > run.log 2>&1; then echo "RUN-END ok" >> run.log; else echo "RUN-END fail" >> run.log; fi
"""

#----------------------------------------------------------------------#
# -- Writing the case -- #
#----------------------------------------------------------------------#

def writeCase(cellsPerDepth: int, output: Path, processors: int = 4, endTime: float = 21.0) -> dict:

    '''

    Write the case for band cells of h0 / `cellsPerDepth` into `output`.

    Parameters:
    -----------
    cellsPerDepth : int
        Band cells per depth: 40, 80, 160, ...
    output : Path
        The case folder; created, and refused if it already holds a case
    processors : int
        Ranks for the parallel run
    endTime : float
        Where the run stops, in sqrt(h0/g)

    Returns:
    --------
    dict : the grid plan

    '''

    if (output / 'system').exists():
        raise FileExistsError(f'{output} already holds a case.')
    plan = gridPlan(cellsPerDepth)
    files = {'system/blockMeshDict': blockMeshDict(plan), 'system/controlDict': controlDict(plan, endTime),
             'system/fvSchemes': foamFile('dictionary', 'fvSchemes', fvSchemes, 'system'),
             'system/fvSolution': foamFile('dictionary', 'fvSolution', fvSolution, 'system'),
             'system/decomposeParDict': decomposeParDict(processors),
             'Allrun': allrun, 'Allrun.resume': allrunResume, 'Allclean': allclean, 'run.sh': runScript,
             'scripts/resumeTime.py': resumeTime}
    files.update({f'0.orig/{name}': text for name, text in fields().items()})
    files.update({f'constant/{name}': text for name, text in constantFiles().items()})
    for name, text in files.items():
        path = output / name
        path.parent.mkdir(parents = True, exist_ok = True)
        # LF endings: the scripts run in Linux
        path.write_bytes(text.encode('utf-8'))
    for name in ('Allrun', 'Allrun.resume', 'Allclean', 'run.sh'):
        (output / name).chmod(0o755)
    shutil.copyfile(here / 'initializeSoliton.py', output / 'scripts' / 'initializeSoliton.py')
    settings = {'cellsPerDepth': cellsPerDepth, 'size': plan['size'], 'depth': depth, 'gravity': gravity,
                'amplitude': amplitude, 'startX': startX, 'waterDensity': waterDensity,
                'band': {'x': [bandStart, bandEnd], 'z': [layerTops[0], layerTops[2]]}}
    (output / 'scripts' / 'soliton.json').write_bytes(json.dumps(settings, indent = 2).encode('utf-8'))

    return plan

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'Write the 2D interFoam case of the Surf Ranch soliton.')
    parser.add_argument('cellsPerDepth', type = int, help = 'band cells per depth: 40, 80, 160, ...')
    parser.add_argument('output', type = Path, help = 'case folder to write')
    parser.add_argument('--processors', type = int, default = 4)
    parser.add_argument('--endTime', type = float, default = 21.0, help = 'end time in sqrt(h0/g)')
    arguments = parser.parse_args()
    written = writeCase(arguments.cellsPerDepth, arguments.output, arguments.processors, arguments.endTime)
    print(f'{arguments.output}: band cells h0/{arguments.cellsPerDepth}, {written["cells"]} cells')
