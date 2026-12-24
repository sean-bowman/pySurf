# -- Where a rolled tank's wave energy goes, SPHERIC test 10 -- #

'''

One of test 10's cases with the scheme's energy budget on (`WcsphSolver.trackEnergy`): every 10 ms the
fluid's kinetic, potential and elastic energy, each term's running work, the roll, the center of mass and
the run-up on the end walls.

    python rollEnergy.py run <case> [--cells 242] [--soundSpeed 95] [--alpha 0.01] [--delta d]
                                    [--diffusion hydrostatic] [--until s] [--tag <tag>]
    python rollEnergy.py compare

The wave's energy per unit width [J/m] is A = K + P(theta) - P_level(theta) + E_C: P is the water's
potential under the turned gravity, P_level that of the same water lying level in the ground's axes and
E_C the elastic energy, so A is what the sloshing holds. The losses are the scheme's own terms, grouped
in `lossGroups`; the roll's input is A's change less them. P_level holds while the level surface meets
neither the floor nor the roof, as at the test's 4 degrees.

`compare` reads each record's input, loss, shares by group and the loss after two roll periods, once the
water has first struck the roof. These are readings of the model, with no reference to judge them: the
budget's own check is its closure, the sum of its terms less the energy's change.

Sean Bowman [12/24/2026]

'''

import argparse
import json
import math

import numpy as np

import common
import test10
from common import closedTank, latticeDepth, readRecord, tankLength, tankScheme, tankSpacing, writeRecord
from pysurf.rollingTank import RollMotion
from pysurf.sphSolver import WcsphSolver

interval = 0.01                                                                 # [s] between readings
tail = 0.1                                                                      # [s] run past the fourth impact
stateColumns = ['time', 'kinetic', 'potential', 'elastic', 'angle', 'rate', 'acceleration', 'centerX', 'centerY',
                'leftLevel', 'rightLevel']
# The budget's terms by the part of the scheme they belong to
lossGroups = {'density diffusion': ('diffusion',), 'viscosity': ('viscosityFluid', 'viscosityWall'),
              'walls': ('pressureWall', 'continuityWall', 'standoffWork'), 'gradient correction': ('correction',),
              'position limit': ('clamp',), 'density floor': ('floor',),
              'time stepping': ('pressureFluid', 'continuityFluid', 'gravityWork', 'drift')}

def run(case: str, cells: int, soundSpeed: float, alpha: float = 0.01, diffusion: str = 'hydrostatic',
        delta: float | None = None, until: float = 0.0) -> dict:

    '''Roll one case with the budget on and keep the energies and the terms' running work every 10 ms.'''

    spec = test10.reference['cases'][case]
    fluid = test10.reference['fluids'][spec['fluid']]
    roll = test10.loadRecord(case)
    motion = RollMotion.fromRecord(roll['times'], roll['angles'], roll['rates'], roll['accelerations'])
    spacing = tankSpacing(cells)
    boundary, particles = closedTank(spacing, spec['fill'], fluid['density'])
    config = tankScheme(spacing, spec['fill'], fluid['density'], soundSpeed, alphaViscosity = alpha,
                        kinematicViscosity = fluid['kinematicViscosity'], densityDiffusion = diffusion,
                        **({} if delta is None else {'diffusionDelta': delta}))
    solver = WcsphSolver(config, boundary = boundary)
    solver.initialize(particles)
    solver.attachRoll(motion, np.zeros(2))
    solver.trackEnergy()
    water = particles.isFluid
    halfLength = 0.5 * tankLength

    def level(y: np.ndarray, near: np.ndarray) -> float:
        # The mean of the three highest particles beside the wall, so one droplet does not set it
        return float(np.sort(y[near])[-3:].mean()) if near.sum() > 3 else 0.0

    end = until or spec['impactTimes'][3] + tail
    rows = []
    for index in range(round(end / interval) + 1):
        if index:
            solver.advance(index * interval)
        state = solver.currentState
        if not math.isfinite(solver.time + state.kineticEnergy):
            raise RuntimeError(f'{case} at L / {cells} broke down before {index * interval:.2f} s.')
        x, y = particles.positions[water].T
        rows.append([solver.time, state.kineticEnergy, state.potentialEnergy, solver.elasticEnergy, *motion.state(solver.time),
                     float(x.mean()), float(y.mean()), level(y, x < -halfLength + 3 * spacing),
                     level(y, x > halfLength - 3 * spacing), *solver.energyBudget.values()])
        if index % 10 == 0:
            print(f'{case} {cells}: t {solver.time:.2f} of {end:.2f} s, {solver.clock["step"]} steps, closure {closure(rows):.1e}', flush = True)

    # Seven figures keep the closure's reading and a record under half a megabyte
    columns = {name: [float(f'{value:.7g}') for value in column]
               for name, column in zip([*stateColumns, *solver.energyBudget], zip(*rows))}
    return {'case': case, 'cells': cells, 'spacing': spacing, 'soundSpeed': soundSpeed, 'alpha': alpha, 'diffusion': diffusion,
            'delta': config.diffusionDelta, 'fluidParticles': int(water.sum()), 'steps': int(solver.clock['step']),
            'closure': closure(rows), 'columns': columns}

def closure(rows: list[list[float]]) -> float:
    '''The budget's sum less the energy's change, over the terms' summed sizes.'''
    terms = rows[-1][len(stateColumns):]
    return (sum(terms) - (sum(rows[-1][1:4]) - sum(rows[0][1:4]))) / max(sum(abs(term) for term in terms), 1e-12)

def split(record: dict) -> dict:

    '''A record's wave energy, the roll's input and each group's running work [J/m], against time.'''

    column = {name: np.array(values) for name, values in record['columns'].items()}
    spec = test10.reference['cases'][record['case']]
    density = test10.reference['fluids'][spec['fluid']]['density']
    depth = latticeDepth(spec['fill'], record['spacing'])
    weight = density * tankLength * depth * common.gravity
    sine, cosine = np.sin(column['angle']), np.cos(column['angle'])
    turned = weight * (sine * column['centerX'] + cosine * column['centerY'])
    level = density * common.gravity * (cosine * tankLength * depth**2 / 2 - sine**2 / cosine * tankLength**3 / 24)
    wave = column['kinetic'] + turned - level + column['elastic']
    wave = wave - wave[0]
    groups = {name: sum(column[term] for term in terms) for name, terms in lossGroups.items()}

    return {'times': column['time'], 'wave': wave, 'groups': groups, 'input': wave - sum(groups.values()),
            'loss': -sum(groups.values())}

def compare() -> dict:

    '''Each record's input, loss and shares, and its loss after two roll periods against the scheme's own settings.'''

    readings = {}
    for path in sorted(common.resultsDir.glob('rollEnergy_*.json')):
        record = readRecord(path.stem)
        parts = split(record)
        period = test10.reference['cases'][record['case']]['period']
        total = float(parts['loss'][-1])
        late = total - float(np.interp(2.0 * period, parts['times'], parts['loss']))
        readings[path.stem] = {'alpha': record['alpha'], 'diffusion': record['diffusion'], 'delta': record['delta'],
                               'end': float(parts['times'][-1]), 'input': float(parts['input'][-1]), 'loss': total,
                               'held': float(parts['wave'][-1]), 'largestWave': float(parts['wave'].max()), 'lateLoss': late,
                               'shares': {name: float(-values[-1] / total) for name, values in parts['groups'].items()}}
    for name, reading in readings.items():
        plain = '_'.join(name.split('_')[:3])
        if name != plain and plain in readings:
            reading['lateLossChange'] = reading['lateLoss'] / readings[plain]['lateLoss'] - 1.0

    return readings

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'The energy budget of a test 10 case')
    parser.add_argument('mode', choices = ['run', 'compare'])
    parser.add_argument('case', nargs = '?', default = 'roofWater', choices = list(test10.reference['cases']))
    parser.add_argument('--cells', type = int, default = 242, help = 'lattice cells along the tank')
    parser.add_argument('--soundSpeed', type = float, default = 95.0, help = 'c0 [m/s]')
    parser.add_argument('--alpha', type = float, default = 0.01, help = 'the artificial viscosity')
    parser.add_argument('--diffusion', default = 'hydrostatic', help = 'the density diffusion, or none')
    parser.add_argument('--delta', type = float, default = None, help = 'the diffusion\'s coefficient, the scheme\'s by default')
    parser.add_argument('--until', type = float, default = 0.0, help = 'end here [s]; 0.1 s past the fourth impact by default')
    parser.add_argument('--tag', default = '', help = 'a suffix for the record\'s name')
    arguments = parser.parse_args()
    if arguments.mode == 'compare':
        print(json.dumps(compare(), indent = 1))
    else:
        result = run(arguments.case, arguments.cells, arguments.soundSpeed, arguments.alpha, arguments.diffusion, arguments.delta, arguments.until)
        writeRecord(f'rollEnergy_{arguments.case}_{arguments.cells}' + (f'_{arguments.tag}' if arguments.tag else ''), result)
