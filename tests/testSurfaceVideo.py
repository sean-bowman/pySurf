# -- pySurf: Test 10 Surface Reading Tests -- #

'''

Checks of the reading that sets a run's surface against the laboratory's video of SPHERIC test 10
(`validation/wallPressure/surfaceVideo.py`), on the surfaces kept in reference/: a copy of the
laboratory's surface moved in time reads back its lead and one left alone reads none, a lattice of
particles reads its depth with a droplet above it left out, the tracked surfaces hold the closed
tank's volume, and an oscillator of known frequency and damping under the linear theory's forcing
reads them back.

Sean Bowman [12/24/2026]

'''

import numpy as np
import pytest
from scipy.integrate import solve_ivp

@pytest.fixture
def surfaceVideo(wallPressureModule):
    pytest.importorskip('imageio_ffmpeg')
    return wallPressureModule('surfaceVideo')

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

def testTheFirstModeReadsItsSizeFromTheSurface(surfaceVideo):

    # Modes 1 to 3 together: the fit takes the first alone
    x = surfaceVideo.columns / 0.9 + 0.5
    surface = 0.35 + 0.12 * np.cos(np.pi * x) - 0.03 * np.cos(2.0 * np.pi * x) + 0.02 * np.cos(3.0 * np.pi * x)
    assert abs(surfaceVideo.firstMode(surface[None], 0.35)[0] - 0.12) < 1e-9

@pytest.mark.parametrize('share, damping', [(1.0, 0.0), (1.0, 0.05), (0.88, 0.1), (1.05, 0.1)])
def testAKnownOscillatorReadsItsFrequencyAndDamping(surfaceVideo, share, damping):

    period, fill = 1.17, 0.3556
    rolling = 2.0 * np.pi / period
    times = np.arange(0.0, 5.0 * period, 0.02)
    angle = lambda t: np.radians(4.0) * np.sin(rolling * t)
    roll = {'times': times, 'angles': angle(times), 'accelerations': -rolling**2 * angle(times)}
    forcing, natural = surfaceVideo.modeForcing(1.0, -rolling**2, fill)
    w = share * natural
    solution = solve_ivp(lambda t, y: [y[1], forcing * angle(t) - 2.0 * damping * natural * y[1] - w**2 * y[0]],
                         (0.0, times[-1]), [0.0, 0.0], t_eval = times, rtol = 1e-9, atol = 1e-12)
    reading = surfaceVideo.wave(times, solution.y[0], roll, period, fill)
    # The slow start and the fit over 0.75 of a period leave a percent or two
    assert np.abs(reading['frequency'] - share).max() < 0.015
    assert np.abs(reading['damping'] - damping).max() < 0.015
    # Once settled the lag is the oscillator's phase
    if damping >= 0.1:
        phase = np.arctan2(2.0 * damping * natural * rolling, w**2 - rolling**2) / (2.0 * np.pi)
        assert abs(reading['lag'][-1] - phase) < 0.03
