# -- Tests for the Drag of a Narrow Tank's Front and Back Walls -- #

'''

`pysurf.plateDrag` against the exact answer of a flow between plates: the resistance its terms carry
against K(s) = s (1 / F - 1), and a flow from rest against the start-up of plane Poiseuille flow
(Batchelor, An Introduction to Fluid Dynamics, 1967, sec. 4.3). The linear sloshing between plates
against the inviscid response as the plates part, and against the free decay of a mode. The solver's
host, host-driven and device paths against each other, and the uses it refuses.

Sean Bowman [12/23/2026]

'''

import math

import numpy as np
import pytest

from pysurf.plateDrag import PlateDrag, plateMobility
from pysurf.rollingTank import RollMotion
from pysurf.sloshingTheory import LinearRollTank
from testRollingTank import closedTank, halfLength, needsCuda, run, solverFor

gap, viscosity = 0.062, 5e-5                                                    # [m], [m^2/s]

def testTheTermsCarryTheExactResistance():

    drag = PlateDrag(gap, viscosity)
    s = 1j * np.logspace(-2, 4, 61)
    exact = s * (1.0 / plateMobility(s, gap, viscosity) - 1.0)
    # As a share of the flow's inertia |s|, which the drag stands beside in the momentum equation
    assert np.max(np.abs(drag.resistance(s) - exact) / np.abs(s)) < 5e-3
    slow = np.abs(s) < 5.0
    assert np.max(np.abs(drag.resistance(s) - exact)[slow] / np.abs(exact)[slow]) < 1e-3
    assert drag.steady == pytest.approx(12.0 * viscosity / gap**2, rel = 1e-14)

def testAFlowFromRestFollowsPoiseuillesStartUp():

    drag = PlateDrag(gap, viscosity)
    n = np.arange(1, 4001, 2)
    exact = lambda t: gap**2 / viscosity * (1.0 / 12.0 - 8.0 / np.pi**4 * np.sum(np.exp(-(n * np.pi / gap)**2 * viscosity * t) / n**4))
    largest = {}
    for step in (1e-3, 2.5e-4):
        velocity, lagged = np.zeros((1, 2)), np.zeros((1, drag.terms, 2))
        errors = []
        for k in range(1, round(5.0 / step) + 1):
            velocity = velocity + step * (np.array([[1.0, 0.0]]) + drag.acceleration(velocity, lagged))
            drag.follow(lagged, velocity, step)
            if k % round(0.01 / step) == 0:
                errors.append(abs(velocity[0, 0] - exact(k * step)) / exact(5.0))
        largest[step] = max(errors)
        assert velocity[0, 1] == 0.0
    # The plates hold the flow to 0.62 of the inviscid 5 m/s
    assert exact(5.0) < 0.65 * 5.0
    # First order in the step
    assert largest[2.5e-4] < 1e-3
    assert largest[1e-3] / largest[2.5e-4] == pytest.approx(4.0, rel = 0.25)

def testSloshingBetweenFarPlatesIsInviscid():

    tank = LinearRollTank(0.9, 0.093, modes = 8)
    motion = RollMotion.harmonic(math.radians(1.0), 1.5 * tank.firstPeriod, rampTime = tank.firstPeriod)
    times = np.linspace(0.0, 2.0 * tank.firstPeriod, 201)
    free, far = tank.solve(motion, times), tank.solveBetweenPlates(motion, times, 50.0, 1e-9)
    point = (-0.45, 0.05)
    assert np.max(np.abs(tank.pressure(*point, far) - tank.pressure(*point, free))) < 1e-3 * np.max(np.abs(tank.pressure(*point, free)))

def testAModesFreeDecayBetweenPlates():

    # A roll that stops leaves the first mode ringing. Its rate is the root of s^2 / F(s) + sigma^2 = 0, found by Newton
    tank = LinearRollTank(0.9, 0.093, modes = 1)
    sigma = float(tank.frequencies[0])
    root = 1j * sigma
    residual = lambda s: s**2 / complex(plateMobility(np.array([s]), gap, viscosity)[0]) + sigma**2
    for _ in range(50):
        slope = (residual(root * (1.0 + 1e-6)) - residual(root)) / (root * 1e-6)
        root -= residual(root) / slope
    assert abs(residual(root)) < 1e-8 * sigma**2
    stop = 1.0
    angle = lambda t: math.radians(1.0) * (10.0 * t**3 - 15.0 * t**4 + 6.0 * t**5) if t < stop else math.radians(1.0)
    second = lambda t: math.radians(1.0) * (60.0 * t - 180.0 * t**2 + 120.0 * t**3) if t < stop else 0.0
    motion = RollMotion(lambda t: (angle(t), 0.0, second(t)))
    times = np.arange(0.0, 9.0, 1e-3)
    beta = tank.solveBetweenPlates(motion, times, gap, viscosity)['amplitudes'][:, 0]
    ringing = beta - 2.0 * math.radians(1.0) / (tank.halfLength * tank.wavenumbers[0]**2)
    peaks = np.flatnonzero((np.abs(ringing[1:-1]) >= np.abs(ringing[:-2])) & (np.abs(ringing[1:-1]) > np.abs(ringing[2:]))) + 1
    peaks = peaks[times[peaks] > 1.5]
    rate = np.polyfit(times[peaks], np.log(np.abs(ringing[peaks])), 1)[0]
    # The Stokes layers' memory adds a slow tail to the exponential, small beside it
    assert rate == pytest.approx(root.real, rel = 0.05)
    assert math.pi / np.mean(np.diff(times[peaks])) == pytest.approx(root.imag, rel = 0.01)

@needsCuda
def testThePlatesRunAlikeOnEveryPath():

    runs, lagged = {}, {}
    for name, backend, resident, width in (('host', 'numpy', False, gap), ('driven', 'gpu', False, gap),
                                           ('device', 'gpu', True, gap), ('none', 'gpu', True, None)):
        boundary, particles = closedTank()
        water = particles.isFluid
        particles.velocities[water, 0] = 0.1 * np.cos(np.pi * particles.positions[water, 0] / (2.0 * halfLength))
        solver = solverFor(boundary, particles, backend, kinematicViscosity = viscosity, plateGap = width)
        # Two calls on the device, so the lagged velocities cross to the host and back
        for until in (0.025, 0.05):
            run(solver, until, resident)
        runs[name], lagged[name] = particles.velocities[water].copy(), solver._lagged

    for name in ('driven', 'device'):
        assert np.max(np.abs(runs[name] - runs['host'])) < 1e-4
        assert np.max(np.abs(lagged[name] - lagged['host'])[water]) < 1e-4
    assert np.max(np.abs(runs['device'] - runs['none'])) > 5e-3

def testThePlatesRefuseWhatTheyDoNotHold():

    boundary, particles = closedTank()
    solver = solverFor(boundary, particles, 'numpy', kinematicViscosity = viscosity, plateGap = gap)
    with pytest.raises(ValueError, match = 'plates'):
        solver.trackEnergy()
    with pytest.raises(ValueError, match = 'lagged'):
        solver.refine(particles.isFluid)
    with pytest.raises(ValueError, match = 'lagged'):
        solver.restore(particles, **solver.clock)
    with pytest.raises(ValueError, match = 'kinematicViscosity'):
        solverFor(boundary, particles, 'numpy', plateGap = gap)
    with pytest.raises(ValueError, match = 'positive'):
        PlateDrag(0.0, viscosity)
