# -- pySurf: Test 10 Surface Reading Tests -- #

'''

Checks of the reading that sets a run's surface against the laboratory's video of SPHERIC test 10
(`validation/wallPressure/surfaceVideo.py`), on the surfaces kept in reference/: a copy of the
laboratory's surface moved in time reads back its lead and one left alone reads none, a lattice of
particles reads its depth with a droplet above it left out, and the tracked surfaces hold the
closed tank's volume.

Sean Bowman [12/24/2026]

'''

from pathlib import Path

import numpy as np
import pytest

folder = Path(__file__).resolve().parents[1] / 'validation' / 'wallPressure'

@pytest.fixture
def surfaceVideo(monkeypatch):
    monkeypatch.syspath_prepend(str(folder))
    return pytest.importorskip('surfaceVideo')

@pytest.mark.parametrize('lead', [0.0, 0.05, 0.15])
def testAShiftedCopyReadsItsLead(surfaceVideo, lead):

    times, surface = surfaceVideo.readSurface('roofWater')
    period = surfaceVideo.test10.reference['cases']['roofWater']['period']
    inside = (times > 0.8 * period) & (times < times[-1] - 0.4 * period)
    # A run ahead by `lead` shows now what the laboratory shows later
    early = np.array([np.interp(times[inside] + lead * period, times, surface[:, column]) for column in range(surface.shape[1])]).T
    result = surfaceVideo.compare('roofWater', times[inside], early)
    assert abs(np.median(result['lead']) - lead) < 0.006
    assert np.median(result['shiftedRms']) < 1.5e-3
    if lead:
        assert np.median(result['rms']) > 5e-3
    else:
        assert np.max(result['rms']) < 1.5e-3

def testALatticeReadsItsDepthWithoutTheDroplet(surfaceVideo):

    spacing = 0.9 / 484
    x, y = np.meshgrid((np.arange(484) + 0.5) * spacing - 0.45, (np.arange(50) + 0.5) * spacing)
    points = np.vstack([np.column_stack([x.ravel(), y.ravel()]), [[0.0, 0.3]]])
    assert np.allclose(surfaceVideo.particleSurface(points, spacing), 50 * spacing, atol = 1e-9)

@pytest.mark.parametrize('case, drift', [('lateralOil', 0.02), ('roofWater', 0.02), ('roofOil', 0.02), ('lateralWater', 0.1)])
def testTheTrackedSurfaceHoldsTheTanksVolume(surfaceVideo, case, drift):

    # Water's spray reads as liquid, so the lateral water case drifts most
    fill = surfaceVideo.test10.reference['cases'][case]['fill']
    _, surface = surfaceVideo.readSurface(case)
    assert abs(surface.mean() / fill - 1.0) < drift
