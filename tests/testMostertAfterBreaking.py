# -- Tests for the after-breaking reading on Mostert and Deike's beach (item 9b) -- #

'''

The reading in validation/gpuSph/mostertEnergy.py and the reference it reads. The loss since
breaking against a constructed energy history; the figure curves' resampling against a folded
path; the curves read from the paper (reference/mostert2020EnergyFigs.json) against what the paper
states: the kinetic and potential energy sum to the mechanical, and by the paper's own rule fig.
8(b) loses 0.31 of the energy at breaking by t2 = 26.3. The committed records' series against
the share `BreakingWave.breakingDissipation` reported for the same runs.

Sean Bowman [11/28/2026]

'''

import json
import sys
from pathlib import Path

import numpy as np
import pytest

gpuSphDir = Path(__file__).resolve().parents[1] / 'validation' / 'gpuSph'
sys.path.insert(0, str(gpuSphDir))

from mostertEnergy import lossSinceBreaking, readAfterBreaking, resampleCurve

reference = json.loads((gpuSphDir / 'reference' / 'mostert2020EnergyFigs.json').read_text(encoding = 'utf-8'))
grid = np.arange(0.2, 49.9, 0.01)

def curvesOn(curves: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

    '''A figure's kinetic, potential and mechanical energy on `grid`.'''

    return tuple(resampleCurve(curves[name], grid) for name in ('kinetic', 'potential', 'mechanical'))

def testTheLossSinceBreakingOfALinearDecay():

    # E = 10 - t from t1 = 2: E_b = 8, so the loss is (t - 2) / 8
    times = np.linspace(0.0, 10.0, 11)
    assert lossSinceBreaking(times, 10.0 - times, 2.0, [4.0, 6.0, 3.5]) == pytest.approx([0.25, 0.5, 0.1875])

def testTheResampledCurveSortsAFoldedPathAndAveragesItsRepeats():

    # A path drawn out of order, with two points at t = 1, resamples to the sorted, averaged curve
    curve = {'t': [2.0, 0.0, 1.0, 1.0, 3.0], 'E': [4.0, 0.0, 1.0, 3.0, 6.0]}
    assert resampleCurve(curve, np.array([0.0, 0.5, 1.0, 1.5, 2.5])) == pytest.approx([0.0, 1.0, 2.0, 3.0, 5.0])

@pytest.mark.parametrize('figure', ['fig8b', '2^13', '2^14', '2^15'])
def testTheReadCurvesSumToTheMechanicalEnergy(figure):

    # Each curve is read on its own, so their sum checks the reading (about 0.001 of E0 at worst)
    curves = reference['fig8b']['curves'] if figure == 'fig8b' else reference['fig2']['grids'][figure]
    kinetic, potential, mechanical = curvesOn(curves)
    assert np.max(np.abs(kinetic + potential - mechanical)) < 0.003

def testFig8bLosesTheSharePublishedByThePapersRule():

    # t2 is the first E_k = E_p after t1; the paper gives t1 = 17.95, t2 = 26.3 and a share of 0.31
    fig8b = reference['fig8b']
    kinetic, potential, mechanical = curvesOn(fig8b['curves'])
    t1 = fig8b['breakingTime']
    t2 = grid[np.flatnonzero((grid > t1) & (kinetic <= potential))[0]]
    assert t1 == pytest.approx(17.95, abs = 0.01)
    assert t2 == pytest.approx(26.3, abs = 0.1)
    assert fig8b['activeEndTime'] == pytest.approx(26.3, abs = 0.05)
    assert lossSinceBreaking(grid, mechanical, t1, [t2])[0] == pytest.approx(0.31, abs = 0.01)

@pytest.mark.parametrize('ppd', [32, 64])
def testTheCommittedSeriesGiveTheRecordedShare(ppd):

    # The series and breakingDissipation read the same run: the loss at t2 is the share it recorded
    record = json.loads((gpuSphDir / 'results' / f'mostertEnergy_{ppd}_budget.json').read_text(encoding = 'utf-8'))
    reading = readAfterBreaking(record)
    assert reading['run'][-1] == pytest.approx(record['dissipation']['energyShareLost'], abs = 0.002)
    assert reading['afterSplashUp']['run'] == pytest.approx(record['afterBreaking']['afterSplashUp']['run'], abs = 1e-9)
