# -- pySurf: Wave Quality -- #

'''

The measures a surfer and a wave pool designer judge a wave by, read from a run's breaking points,
its crest and its overturn.

    peel angle          the angle in plan between the break point's track over the bed and the
                        unbroken crest beside the break point at its break (Walker 1974; Hutt et al.
                        2001; Scarfe et al. 2003)
    downline velocity   the break point's speed over the bed, V_b: the least speed of a surfer who
                        holds the pocket, the part of the wave just ahead of the break
    peel rate           the break point's speed along the crest, V_p = V_b cos(alpha) (Scarfe et al.
                        2003)
    crest speed         the speed the crest beside the break point moves normal to itself, which a
                        break point that stays on the crest implies: c_n = V_b sin(alpha), so that
                        V_p = c_n / tan(alpha) and V_b = c_n / sin(alpha)
    ride length         the length of the break point's track over the sections that break one after
                        another, and its duration
    shoulder width      the length of crest ahead of the break point, at its break, that stands at
                        least a share (one half) of the breaking height above still water
    breaking intensity  Mead and Black's (2001) vortex ratio, the length over the width of the
                        Longuet-Higgins (1982) cubic fitted to the tube at jet impact, and the ratio
                        their regression gives for the orthogonal bed gradient m, 0.065 / m + 0.821
    barrel              the overturn's aspect ratio W / L, its area over the squared impact height
                        and its rotation angle theta_O at jet impact (Feddersen et al. 2023, 2024),
                        read by `bemSolver.jetGeometry`
    shape               the skewness and asymmetry of a surface record over a stated window (Elgar
                        and Guza 1985), the asymmetry through the Hilbert transform

Kelly Slater Wave Company judge their pool by the barrel vortex ratio, the overturn's rotation
angle, the breaking height, the peel angle, the steepness, skewness and asymmetry, the shoulder
width and the downline velocity (Fincham and Pieszka 2023), but publish no definitions. Hutt et al.
(2001) and Mead and Black (2001) are read here through Scarfe et al.'s (2003) review and
Blenkinsopp and Chaplin's (2008) statement of the regression. The downline velocity, the ride
length and the shoulder width follow no published definition: each is this module's own, stated
above, and reported as a definition, not a validated measure.

A run gives its breaking points as sections: planes across the crest at stations y along it,
each with the time its face turned vertical, where the crest stood across it (x, the direction of
travel) and the breaking height. `peel` fits lines through neighboring sections' break points:
x against y for the track's direction, x and y against time for its velocity. The crest beside a
break point is read on its unbroken side, the side the break moves toward, from the crest line at
the break's time: a quadratic in y through the crest points within `crestReach` ahead, whose slope
at the break point gives the crest's direction there. Without a crest line the crest is taken as
straight along y, as an offshore crest is. The peel angle lies between 0 (a close-out, the whole
crest breaking at once) and 90 degrees.

A ride follows the sections in the order the break reaches them: it runs over consecutive
sections that all break, each later than the one before. A section that does not break, or breaks
out of turn, ends it; the longest such run is the ride.

References:
-----------
Walker, J.R. (1974) -- Recreational surf parameters, Technical Report 30, Look Laboratory,
    University of Hawaii.
Hutt, J.A., Black, K.P. & Mead, S.T. (2001) -- Classification of surf breaks in relation to surfing
    skill, J. Coastal Res. SI 29, 66-81.
Mead, S.T. & Black, K.P. (2001) -- Predicting the breaking intensity of surfing waves, J. Coastal
    Res. SI 29, 51-65.
Scarfe, B.E., Elwany, M.H.S., Mead, S.T. & Black, K.P. (2003) -- The science of surfing waves and
    surfing breaks: a review, Scripps Institution of Oceanography Technical Report.
Blenkinsopp, C.E. & Chaplin, J.R. (2008) -- The effect of relative crest submergence on wave
    breaking over submerged slopes, Coastal Engineering 55(12), 967-974.
Longuet-Higgins, M.S. (1982) -- Parametric solutions for breaking waves, J. Fluid Mech. 121, 403-424.
Elgar, S. & Guza, R.T. (1985) -- Observations of bispectra of shoaling surface gravity waves,
    J. Fluid Mech. 161, 425-448.
Feddersen, F., Fincham, A.M., Brodie, K.L., Young, A.P., Spydell, M.S., Grimes, D.J., Pieszka, M. &
    Hanson, K. (2023) -- Cross-shore wind-induced changes to field-scale overturning wave shape,
    J. Fluid Mech. 958, A4.
Feddersen, F., Hanson, K., Mostert, W. & Fincham, A. (2024) -- Modelling wind-induced changes to
    overturning wave shape, J. Fluid Mech. 1000, A48.
Fincham, A. & Pieszka, M. (2023) -- The effect of reef geometry on breaking wave shape:
    computational and field data comparative study, Coastal Engineering Proceedings 37, waves.28.

----------------------------------------------------------------------
                            Validation status
----------------------------------------------------------------------

The measures are tools, checked on constructed inputs in tests/testWaveQuality.py against closed
forms: on a steady peel, alpha within 1e-9 rad and V_p, V_b within 1e-9 of c_n / tan(alpha) and
c_n / sin(alpha), for alpha 15 to 75 degrees and a crest turned in plan; with the break points
scattered by half a particle spacing, each reading inside three of its own standard errors; on a
crest bent into a circular arc, the local alpha within the bound the quadratic's window sets; the
ride's length and the shoulder's width exact on built tracks and crests; the Longuet-Higgins fit
recovering a built tube's L and W within 1 percent and its rotation within 0.5 degrees; and the
skewness and asymmetry of two harmonics within 1e-6 of their closed forms.

A measure read from a run carries that run's own validation status, not a new one. Read from the
runs already made (validation/waveQuality/peelReadings.py): on the oblique reef at 30 degrees (16
particles per depth) alpha is 32.1 +- 0.3 degrees and V_b 8.6 percent under the endless reef's
closed form, the break's known creep between the tank's walls; on the turned Surf Ranch reef (32
particles per depth) the crest's speed measured on its face matches the V_b sin(alpha) the break
implies within 11 percent at the five sections clear of the far wall.

Sean Bowman [12/05/2026]

'''

# Standard library imports
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

# Third-party imports
import numpy as np
from scipy.signal import hilbert

# Local imports
from pysurf.bemSolver import JetGeometry
from pysurf.errors import InvalidInputError

# Mead and Black's (2001) regression of the vortex ratio on the orthogonal bed gradient m, Y = a / m + b
meadBlackSlope, meadBlackIntercept = 0.065, 0.821

#----------------------------------------------------------------------#
# -- Peel -- #
#----------------------------------------------------------------------#

@dataclass
class PeelPoint:

    '''

    The peel at one section's break.

    Parameters:
    -----------
    y, time, x : float
        The section's station along the crest [m], the time its face turned vertical [s] and where
        the crest stood across it then [m]
    breakingHeight : float
        H_b, crest less the trough ahead [m]; nan when not given
    angle : float
        Peel angle, between the break point's track and the crest beside it [deg]
    downlineVelocity : float
        The break point's speed over the bed, V_b [m/s]
    peelRate : float
        The break point's speed along the crest, V_p [m/s]
    crestSpeed : float
        The crest's speed normal to itself that the break point implies, V_b sin(alpha) [m/s]
    angleError, downlineError : float
        Standard errors of the angle [deg] and of V_b [m/s] from the fits' own scatter; nan where a
        fit has no spare points
    shoulderWidth : float
        Crest length ahead of the break point standing at least the share of H_b above still water
        [m]; nan without a crest line
    shoulderBounded : bool
        False when the crest stays above the share to the end of the crest line read, so the width
        is a lower bound

    '''

    y: float
    time: float
    x: float
    breakingHeight: float
    angle: float
    downlineVelocity: float
    peelRate: float
    crestSpeed: float
    angleError: float = float('nan')
    downlineError: float = float('nan')
    shoulderWidth: float = float('nan')
    shoulderBounded: bool = True

@dataclass
class Peel:

    '''

    The peel along a run's sections.

    Parameters:
    -----------
    points : list[PeelPoint]
        Every section that broke, in the order the break reached them
    direction : int
        +1 when the break moves toward larger y, -1 toward smaller
    rideLength : float
        Length of the break point's track over the ride [m]
    rideDuration : float
        Time from the ride's first break to its last [s]
    rideSections : list[float]
        The stations the ride covers [m]

    '''

    points: list[PeelPoint]
    direction: int
    rideLength: float
    rideDuration: float
    rideSections: list = field(default_factory = list)

    def summary(self) -> dict:

        '''The ride and the mean of every point's measures.'''

        def mean(name: str) -> float:
            values = np.array([getattr(point, name) for point in self.points], dtype = float)
            return float(np.nanmean(values)) if np.isfinite(values).any() else float('nan')

        return {'direction': self.direction, 'rideLength': self.rideLength, 'rideDuration': self.rideDuration,
                'rideSections': list(self.rideSections), 'angle': mean('angle'),
                'downlineVelocity': mean('downlineVelocity'), 'peelRate': mean('peelRate'),
                'crestSpeed': mean('crestSpeed'), 'breakingHeight': mean('breakingHeight'),
                'shoulderWidth': mean('shoulderWidth'),
                'points': [vars(point).copy() for point in self.points]}

def _lineFit(abscissa: np.ndarray, ordinate: np.ndarray) -> tuple[float, float]:

    '''Slope of the least-squares line and its standard error (nan with no spare point).'''

    if len(abscissa) < 2:
        return float('nan'), float('nan')
    if len(abscissa) == 2:
        return float((ordinate[1] - ordinate[0]) / (abscissa[1] - abscissa[0])), float('nan')
    coefficients, covariance = np.polyfit(abscissa, ordinate, 1, cov = 'unscaled')
    residual = ordinate - np.polyval(coefficients, abscissa)
    variance = float(np.sum(residual**2)) / (len(abscissa) - 2)
    return float(coefficients[0]), math.sqrt(max(variance * covariance[0, 0], 0.0))

def crestSlope(crestY: np.ndarray, crestX: np.ndarray, y0: float, direction: int, reach: float) -> float:

    '''

    dx/dy of a crest line at y0, from a quadratic through its points within `reach` of y0 on the side
    `direction` points to (the unbroken side of a peel).

    Parameters:
    -----------
    crestY, crestX : np.ndarray
        Points on the crest line [m]
    y0 : float
        Where the slope is wanted [m]
    direction : int
        +1 to read the crest at y >= y0, -1 at y <= y0
    reach : float
        How far along y the crest is read [m]

    Returns:
    --------
    float : dx/dy at y0, nan with fewer than three points

    '''

    side = (crestY - y0) * direction
    keep = (side >= -1e-12) & (side <= reach) & np.isfinite(crestX)
    if np.count_nonzero(keep) < 3:
        return float('nan')
    coefficients = np.polyfit(crestY[keep] - y0, crestX[keep], 2)
    return float(coefficients[1])

def shoulderWidth(crestY: np.ndarray, crestX: np.ndarray, crestHeight: np.ndarray, y0: float, direction: int,
                  breakingHeight: float, share: float = 0.5) -> tuple[float, bool]:

    '''

    Length of crest ahead of y0 that stands at least `share` of the breaking height above still
    water: the arc length in plan along the crest line from y0 to where its height first falls to
    that level, interpolated between points.

    Parameters:
    -----------
    crestY, crestX, crestHeight : np.ndarray
        The crest line and its height above still water [m]
    y0 : float
        The break point's station [m]
    direction : int
        +1 when the crest ahead lies at y > y0
    breakingHeight : float
        H_b [m]
    share : float
        The share of H_b the shoulder stands above

    Returns:
    --------
    tuple : (width [m], bounded): bounded False when the crest stays above the level to its end

    '''

    side = (crestY - y0) * direction
    keep = (side >= 0.0) & np.isfinite(crestHeight) & np.isfinite(crestX)
    order = np.argsort(side[keep])
    y, x, height = crestY[keep][order], crestX[keep][order], crestHeight[keep][order]
    if len(y) < 2:
        return float('nan'), False
    level = share * breakingHeight
    steps = np.hypot(np.diff(x), np.diff(y))
    along = np.concatenate([[0.0], np.cumsum(steps)])
    below = np.flatnonzero(height < level)
    if len(below) == 0:
        return float(along[-1]), False
    first = int(below[0])
    if first == 0:
        return 0.0, True
    # Linear between the last point above the level and the first below it
    share01 = (height[first - 1] - level) / (height[first - 1] - height[first])
    return float(along[first - 1] + share01 * steps[first - 1]), True

def peel(y, times, x, breakingHeights = None, crestLine: Callable | None = None, window: int = 3,
         crestReach: float = 1.0, shoulderShare: float = 0.5) -> Peel:

    '''

    The peel from sections' break points.

    Parameters:
    -----------
    y : array
        Each section's station along the crest [m]
    times : array
        When each section's face turned vertical [s]; nan for a section that did not break
    x : array
        Where the crest stood across each section at its break [m]
    breakingHeights : array or None
        H_b at each section [m]
    crestLine : callable or None
        crestLine(time) -> (y, x, height): points along the crest at a time, height above still
        water [m]. None takes the crest as straight along y, and gives no shoulder
    window : int
        Sections in each local fit, centred on the section where the ends allow
    crestReach : float
        How far along the crest beside a break point the crest is read for its direction [m]
    shoulderShare : float
        The share of H_b the shoulder stands above

    Returns:
    --------
    Peel : the measures at every section that broke, and the ride

    '''

    y = np.asarray(y, dtype = float)
    times = np.asarray(times, dtype = float)
    x = np.asarray(x, dtype = float)
    heights = np.full(len(y), np.nan) if breakingHeights is None else np.asarray(breakingHeights, dtype = float)
    if not (len(y) == len(times) == len(x) == len(heights)):
        raise InvalidInputError('Every section needs a station, a time and a position.', parameterName = 'y')
    if window < 2:
        raise InvalidInputError('A local fit needs two sections or more.', parameterName = 'window', value = window)

    broke = np.isfinite(times) & np.isfinite(x)
    if np.count_nonzero(broke) < 2:
        raise InvalidInputError('A peel needs two sections that broke.', parameterName = 'times')
    # The break moves the way its time grows along y
    slope, _ = _lineFit(y[broke], times[broke])
    direction = 1 if slope >= 0.0 else -1

    order = np.argsort(y * direction)
    stations, moments, across, tall, ok = y[order], times[order], x[order], heights[order], broke[order]
    valid = np.flatnonzero(ok)

    points = []
    for position, index in enumerate(valid):
        # The window of broken sections around this one, shifted inward at the ends
        start = min(max(position - window // 2, 0), max(len(valid) - window, 0))
        members = valid[start:start + window]
        trackSlope, trackError = _lineFit(stations[members], across[members])
        velocityX, errorX = _lineFit(moments[members], across[members])
        velocityY, errorY = _lineFit(moments[members], stations[members])

        speed = math.hypot(velocityX, velocityY)
        speedError = math.hypot(velocityX * errorX, velocityY * errorY) / speed if speed > 0.0 else float('nan')

        crest = crestLine(moments[index]) if crestLine is not None else None
        crestSlopeHere = 0.0
        if crest is not None:
            crestSlopeHere = crestSlope(np.asarray(crest[0], float), np.asarray(crest[1], float), stations[index],
                                        direction, crestReach)

        # Directions in plan measured from +y: the track's and the crest's
        angle = abs(math.atan(trackSlope) - math.atan(crestSlopeHere))
        angle = min(angle, math.pi - angle)
        angleError = trackError / (1.0 + trackSlope**2)

        width, bounded = float('nan'), True
        if crest is not None and len(crest) > 2 and np.isfinite(tall[index]):
            width, bounded = shoulderWidth(np.asarray(crest[0], float), np.asarray(crest[1], float),
                                           np.asarray(crest[2], float), stations[index], direction, tall[index],
                                           shoulderShare)

        points.append(PeelPoint(y = float(stations[index]), time = float(moments[index]), x = float(across[index]),
                                breakingHeight = float(tall[index]), angle = math.degrees(angle),
                                downlineVelocity = speed, peelRate = speed * math.cos(angle),
                                crestSpeed = speed * math.sin(angle), angleError = math.degrees(angleError),
                                downlineError = speedError, shoulderWidth = width, shoulderBounded = bounded))

    rideLength, rideDuration, rideSections = _ride(stations, moments, across, ok)
    return Peel(points = points, direction = direction, rideLength = rideLength, rideDuration = rideDuration,
                rideSections = rideSections)

def _ride(stations: np.ndarray, moments: np.ndarray, across: np.ndarray, ok: np.ndarray) -> tuple[float, float, list]:

    '''The longest run of consecutive sections, in the break's order, that all break each later than the last.'''

    best, current = (0, 0), [0, 0]
    for index in range(len(stations)):
        continues = index > 0 and ok[index] and ok[index - 1] and moments[index] > moments[index - 1]
        if ok[index] and not continues:
            current = [index, index]
        elif continues:
            current[1] = index
        if ok[index] and current[1] - current[0] > best[1] - best[0]:
            best = tuple(current)
    first, last = best
    if last == first:
        return 0.0, 0.0, [float(stations[first])] if ok[first] else []
    span = slice(first, last + 1)
    length = float(np.sum(np.hypot(np.diff(across[span]), np.diff(stations[span]))))
    return length, float(moments[last] - moments[first]), [float(value) for value in stations[span]]

#----------------------------------------------------------------------#
# -- Overturn -- #
#----------------------------------------------------------------------#

def vortexRatio(jet: JetGeometry) -> float:

    '''Mead and Black's (2001) vortex ratio, L / W of the Longuet-Higgins cubic fitted to the tube [-].'''

    return jet.overturnLength / jet.overturnWidth if jet.overturnWidth > 0.0 else float('nan')

def meadBlackVortexRatio(gradient: float) -> float:

    '''

    The vortex ratio Mead and Black's (2001) regression gives for an orthogonal bed gradient m (rise
    over run along the wave's direction), 0.065 / m + 0.821, as Blenkinsopp and Chaplin (2008) state
    it. Fitted to 28 natural breaks under irregular waves (R^2 = 0.71).

    '''

    if gradient <= 0.0:
        raise InvalidInputError('The orthogonal bed gradient must be positive.', parameterName = 'gradient', value = gradient)
    return meadBlackSlope / gradient + meadBlackIntercept

def barrel(jet: JetGeometry, impactHeight: float) -> dict:

    '''

    The overturn at jet impact in the measures of Feddersen et al. (2023, 2024) and Mead and Black
    (2001).

    Parameters:
    -----------
    jet : JetGeometry
        The tube and its fitted curve
    impactHeight : float
        H_I, the wave's height at impact [m]

    Returns:
    --------
    dict : vortexRatio L/W, aspectRatio W/L, overturnAreaOverImpactHeightSquared A_O / H_I^2,
           overturnAngle theta_O [deg]

    '''

    return {'vortexRatio': vortexRatio(jet), 'aspectRatio': jet.aspectRatio,
            'overturnAreaOverImpactHeightSquared': jet.cavityArea / impactHeight**2,
            'overturnAngle': jet.overturnAngle}

#----------------------------------------------------------------------#
# -- Shape -- #
#----------------------------------------------------------------------#

def skewnessAsymmetry(elevation) -> tuple[float, float]:

    '''

    Skewness and asymmetry of a surface record (Elgar and Guza 1985): <eta^3> / <eta^2>^(3/2) and
    <H(eta)^3> / <eta^2>^(3/2), eta measured from its mean and H the Hilbert transform. For eta =
    cos(theta), H(eta) = sin(theta). The record should hold whole periods, or the window that
    defines the measure; the values depend on it.

    Parameters:
    -----------
    elevation : array
        The surface at even steps in time or space [m]

    Returns:
    --------
    tuple : (skewness, asymmetry) [-]

    '''

    eta = np.asarray(elevation, dtype = float)
    eta = eta - eta.mean()
    variance = float(np.mean(eta**2))
    if variance <= 0.0:
        raise InvalidInputError('A flat record has no shape.', parameterName = 'elevation')
    transformed = np.imag(hilbert(eta))
    scale = variance**1.5
    return float(np.mean(eta**3)) / scale, float(np.mean(transformed**3)) / scale
