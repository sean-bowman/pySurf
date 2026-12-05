# -- pySurf: Wave Quality -- #

'''

Checks of pysurf.waveQuality, roadmap item 16a, set before it was built.

    steady peel     a straight crest moving at c_n and a straight break track at alpha to it, alpha
                    15 to 75 degrees, the crest along y and turned 20 degrees: alpha within 1e-9
                    rad, V_p and V_b within 1e-9 of c_n / tan(alpha) and c_n / sin(alpha)
    scatter         the same with the break positions and times scattered by up to half a particle
                    spacing (seeded): each reading inside three of the fit's own standard errors of
                    the exact value
    curved crest    a crest bent into a circular arc and a straight track: the local alpha at every
                    section within the bound the quadratic's window sets, 0.1 max|d3x/dy3| w^2 (the
                    slope error at a window's end when a quadratic stands in for a cubic), with a
                    margin of half again
    ride            a track that stops breaking at y*: the ride's length within one section spacing
                    of the track's length to y* (exact for a straight track)
    shoulder        crest heights linear along the crest: the shoulder width within 1e-9 of the
                    exact one, along y and along a crest turned in plan
    overturn        a tube built as a Longuet-Higgins cubic of known L, W and rotation: the fit
                    `JetGeometry` uses recovers L and W within 1 percent and theta_O within 0.5
                    degrees, and the vortex ratio is L / W of the fit
    shape           a_1 cos(theta) + a_2 cos(2 theta + phi) over whole periods: skewness and asymmetry
                    within 1e-6 of 3 a_1^2 a_2 cos(phi) / (4 sigma^3) and -3 a_1^2 a_2 sin(phi) /
                    (4 sigma^3)

All are checks of the implementation against closed forms.

Sean Bowman [12/05/2026]

'''

import math

import numpy as np
import pytest

from pysurf import waveQuality
from pysurf.bemSolver import JetGeometry, _fitOverturn, _longuetHigginsCurve
from pysurf.errors import InvalidInputError

crestSpeed = 1.3                                             # [m/s]
stations = np.arange(0.0, 6.01, 0.5)                         # [m]

def steadyPeel(angle: float, turn: float = 0.0, stationsHere: np.ndarray = stations) -> tuple:

    '''

    Break points of a straight crest at `turn` degrees to y, moving normal to itself at crestSpeed,
    broken along a straight track at `angle` degrees to the crest; and the crest line.

    '''

    gamma, alpha = math.radians(turn), math.radians(angle)
    trackSlope, crestSlopeValue = math.tan(gamma + alpha), math.tan(gamma)
    x = trackSlope * stationsHere
    # The crest's offset along x grows at c_n / cos(gamma); the break lies where it meets the track
    times = (trackSlope - crestSlopeValue) * stationsHere * math.cos(gamma) / crestSpeed

    def crestLine(time: float) -> tuple:
        y = np.linspace(-2.0, 8.0, 401)
        return y, crestSlopeValue * y + crestSpeed * time / math.cos(gamma), np.ones_like(y)

    return x, times, crestLine

@pytest.mark.parametrize('angle', [15.0, 30.0, 45.0, 60.0, 75.0])
@pytest.mark.parametrize('turn', [0.0, 20.0])
def testASteadyPeelReadsItsClosedForm(angle, turn):

    x, times, crestLine = steadyPeel(angle, turn)
    result = waveQuality.peel(stations, times, x, crestLine = crestLine if turn else None)
    alpha = math.radians(angle)
    # A track turned past 90 degrees from +y runs toward smaller y as the crest moves on
    ahead = math.tan(math.radians(turn + angle)) > math.tan(math.radians(turn))

    assert result.direction == (1 if ahead else -1)
    for point in result.points:
        assert math.radians(point.angle) == pytest.approx(alpha, abs = 1e-9)
        assert point.downlineVelocity == pytest.approx(crestSpeed / math.sin(alpha), rel = 1e-9)
        assert point.peelRate == pytest.approx(crestSpeed / math.tan(alpha), rel = 1e-9)
        assert point.crestSpeed == pytest.approx(crestSpeed, rel = 1e-9)

def testABreakRunningTowardSmallerYIsFollowed():

    x, times, _ = steadyPeel(40.0)
    result = waveQuality.peel(stations, times[::-1], x[::-1])

    assert result.direction == -1
    assert [point.y for point in result.points] == sorted(stations, reverse = True)
    for point in result.points:
        assert point.angle == pytest.approx(40.0, abs = 1e-7)

@pytest.mark.parametrize('angle', [15.0, 30.0, 45.0, 60.0, 75.0])
def testScatterStaysInsideTheFitsOwnErrors(angle):

    # Half of a 32-per-depth particle spacing in a 1 m depth
    spacing = 1.0 / 32.0
    generator = np.random.default_rng(16)
    sixteen = np.arange(16) * 0.5
    x, times, _ = steadyPeel(angle, stationsHere = sixteen)
    speed = crestSpeed / math.sin(math.radians(angle))
    x = x + generator.uniform(-0.5, 0.5, len(x)) * spacing
    times = times + generator.uniform(-0.5, 0.5, len(times)) * spacing / speed
    result = waveQuality.peel(sixteen, times, x, window = len(sixteen))

    for point in result.points:
        assert abs(point.angle - angle) <= 3.0 * point.angleError
        assert abs(point.downlineVelocity - speed) <= 3.0 * point.downlineError

def testACurvedCrestReadsItsLocalAngle():

    # x_c = c t + R - sqrt(R^2 - y^2): the crest's slope at y is y / sqrt(R^2 - y^2) = tan(asin(y / R)),
    # so a straight track at beta from y meets it at alpha = |beta - asin(y / R)|
    radius, beta, reach = 20.0, math.radians(35.0), 1.0
    bend = lambda y: radius - np.sqrt(radius**2 - y**2)
    x = math.tan(beta) * stations
    times = (x - bend(stations)) / crestSpeed

    def crestLine(time: float) -> tuple:
        y = np.arange(-2.0, 8.0001, 0.05)
        return y, crestSpeed * time + bend(y), np.ones_like(y)

    result = waveQuality.peel(stations, times, x, crestLine = crestLine, crestReach = reach)
    span = np.linspace(0.0, stations[-1] + reach, 2001)
    third = np.abs(3.0 * span * radius**2 / (radius**2 - span**2) ** 2.5)
    bound = 1.5 * 0.1 * third.max() * reach**2

    for point in result.points:
        exact = abs(beta - math.asin(point.y / radius))
        assert abs(math.radians(point.angle) - exact) <= bound

def testTheRideEndsWhereTheBreakStops():

    many = np.arange(0.0, 10.01, 0.5)
    x, times, _ = steadyPeel(30.0, stationsHere = many)
    times[many > 5.6] = np.nan
    result = waveQuality.peel(many, times, x)
    track = 5.5 / math.cos(math.radians(30.0))

    assert result.rideLength == pytest.approx(track, abs = 0.5)
    assert result.rideLength == pytest.approx(track, rel = 1e-12)
    assert result.rideDuration == pytest.approx(times[11] - times[0], rel = 1e-12)
    assert result.rideSections == list(many[:12])

def testABreakOutOfTurnEndsTheRide():

    x, times, _ = steadyPeel(30.0)
    times[4] = times[2] - 0.01
    result = waveQuality.peel(stations, times, x)

    # y = 2.0 breaks before y = 1.0 and 1.5, which ends the first run; the run from 2.0 to 6.0 is the longer
    assert result.rideSections == list(stations[4:])

@pytest.mark.parametrize('turn', [0.0, 26.565])
def testTheShoulderOfALinearCrestIsExact(turn):

    # Heights 3 - 0.5 y fall to half of H_b = 2 at y = 4; from y0 = 1 that is 3 along y
    y = np.linspace(0.0, 8.0, 33)
    x = math.tan(math.radians(turn)) * y
    width, bounded = waveQuality.shoulderWidth(y, x, 3.0 - 0.5 * y, 1.0, 1, 2.0, share = 0.5)

    assert bounded
    assert width == pytest.approx(3.0 / math.cos(math.radians(turn)), abs = 1e-9)

def testAShoulderThatNeverFallsIsALowerBound():

    y = np.linspace(0.0, 4.0, 9)
    width, bounded = waveQuality.shoulderWidth(y, np.zeros_like(y), np.ones_like(y), 1.0, 1, 1.0)

    assert not bounded
    assert width == pytest.approx(3.0, abs = 1e-12)

def testTheShoulderIsReadThroughPeel():

    x, times, _ = steadyPeel(45.0)

    def crestLine(time: float) -> tuple:
        y = np.linspace(-2.0, 8.0, 201)
        return y, crestSpeed * time * np.ones_like(y), 0.2 - 0.05 * (y - crestSpeed * time)

    # At each break the crest stands 0.2 at the break point and falls 0.05 per metre ahead: half of
    # H_b = 0.2 is reached 2 m on
    result = waveQuality.peel(stations, times, x, breakingHeights = np.full(len(stations), 0.2), crestLine = crestLine,
                              crestReach = 1.0)

    for point in result.points[:-4]:
        assert point.shoulderBounded
        assert point.shoulderWidth == pytest.approx(2.0, abs = 1e-9)

@pytest.mark.parametrize('angleDegrees', [20.0, 35.0, 50.0])
def testTheOverturnFitRecoversABuiltTube(angleDegrees):

    length, width = 0.40, 0.15
    count = 200
    curve = _longuetHigginsCurve(np.array([length, width, math.radians(angleDegrees), 1.0, 0.5]), count = count)
    # Ordered as an overturn boundary: from the jet's tip, under it round the back, and up to the tip
    boundary = np.roll(curve, -count, axis = 0)
    area = 2.0 * math.sqrt(3.0) * length * width / 5.0
    fitLength, fitWidth, fitAngle, error, back = _fitOverturn(boundary, area)

    assert fitLength == pytest.approx(length, rel = 0.01)
    assert fitWidth == pytest.approx(width, rel = 0.01)
    assert fitAngle == pytest.approx(angleDegrees, abs = 0.5)

    jet = JetGeometry(tip = boundary[0], impactPoint = boundary[-1], cavityArea = area, tubeLength = length,
                      tubeHeight = width, jetArea = 0.0, overturnLength = fitLength, overturnWidth = fitWidth,
                      overturnAngle = fitAngle, overturnBack = back, fitError = error, boundary = boundary)
    measures = waveQuality.barrel(jet, impactHeight = 1.0)

    assert waveQuality.vortexRatio(jet) == pytest.approx(fitLength / fitWidth, rel = 1e-12)
    assert measures['aspectRatio'] == pytest.approx(fitWidth / fitLength, rel = 1e-12)
    assert measures['overturnAngle'] == fitAngle

def testMeadAndBlackRegression():

    assert waveQuality.meadBlackVortexRatio(0.1) == pytest.approx(0.65 + 0.821, rel = 1e-12)
    with pytest.raises(InvalidInputError):
        waveQuality.meadBlackVortexRatio(0.0)

@pytest.mark.parametrize('phase', [0.0, math.pi / 3.0, math.pi / 2.0, 2.0 * math.pi / 3.0, math.pi])
def testSkewnessAndAsymmetryOfTwoHarmonics(phase):

    first, second = 1.0, 0.3
    theta = np.linspace(0.0, 8.0 * math.pi, 4096, endpoint = False)
    skewness, asymmetry = waveQuality.skewnessAsymmetry(first * np.cos(theta) + second * np.cos(2.0 * theta + phase))
    sigma = math.sqrt(0.5 * (first**2 + second**2))

    assert skewness == pytest.approx(3.0 * first**2 * second * math.cos(phase) / (4.0 * sigma**3), abs = 1e-6)
    assert asymmetry == pytest.approx(-3.0 * first**2 * second * math.sin(phase) / (4.0 * sigma**3), abs = 1e-6)

def testInputsAreChecked():

    with pytest.raises(InvalidInputError):
        waveQuality.peel([0.0, 1.0], [0.0], [0.0, 1.0])
    with pytest.raises(InvalidInputError):
        waveQuality.peel([0.0, 1.0, 2.0], [np.nan, np.nan, 1.0], [0.0, 1.0, 2.0])
    with pytest.raises(InvalidInputError):
        waveQuality.skewnessAsymmetry(np.ones(16))
