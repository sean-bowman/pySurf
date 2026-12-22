# -- Boundary element chamber surfaces -- #

'''

Item 22g's single firing at 6 kPa in the boundary element model (validation/bemGenerators/
coupledGeneratorRuns.py, case 'single') again, with the sea's and the chamber's surfaces kept after
every step, for animateChamber.py to draw over the particle run. The run checks its chamber level
against the committed record before it saves.

    python bemSurfaces.py <output.npz> [--record coupledGenerator_single.json]

Sean Bowman [12/21/2026]

'''

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

repo = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(repo / 'validation' / 'bemGenerators')]
import coupledGeneratorRuns as bem  # noqa: E402  it puts src on the path

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'The single chamber firing in the boundary element model, its surfaces kept')
    parser.add_argument('output')
    parser.add_argument('--record', default = str(repo / 'validation' / 'bemGenerators' / 'results' / 'coupledGenerator_single.json'))
    arguments = parser.parse_args()
    committed, output = json.loads(Path(arguments.record).read_text(encoding = 'utf-8')), Path(arguments.output)
    settings = bem.cases['single']
    generator = bem.firingGenerator(settings)
    started = time.time()
    times, seas, chambers, levels = [], [], [], []
    def keep() -> None:
        solver = generator.slices[0]
        times.append(generator.time)
        seas.append(solver.sea.copy())
        chambers.append(solver.chamber.copy())
        levels.append(float(generator.chamberLevels()[0]))
    keep()
    while generator.time < settings['endTime'] - 1e-9:
        generator.step(min(generator.stableTimeStep(), settings['endTime'] - generator.time))
        keep()
        if generator.steps % 25 == 0:
            print(f't {generator.time:6.2f} of {settings["endTime"]:.2f}, {time.time() - started:.0f} s', flush = True)
    # The committed record's levels at its own times, against this run's
    expected = np.array(committed['series']['levels'])[:, 0]
    mine = np.interp(committed['series']['times'], times, levels)
    print(f'{len(times)} surfaces, {time.time() - started:.0f} s; level against the committed record: largest difference '
          f'{np.max(np.abs(mine - expected)):.2e} m of a largest fall {np.max(np.abs(expected)):.3f} m')
    np.savez_compressed(output, times = np.array(times), levels = np.array(levels),
                        **{f'sea{k}': sea for k, sea in enumerate(seas)}, **{f'chamber{k}': chamber for k, chamber in enumerate(chambers)})
