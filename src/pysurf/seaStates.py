
# -- pySurf: Sea States -- #

'''

The waves a generator is asked to make, as signals: spectra, directional spreading, irregular seas
as lists of linear components, wave groups with the long wave bound to them, and the firing
programs of surf pools.

    spectra     Pierson-Moskowitz, JONSWAP (Hasselmann et al. 1973) and TMA (Bouws et al. 1985),
                in frequency f [Hz], density S(f) [m^2/Hz], scaled to a target significant height
                H_m0 = 4 sqrt(m0)
    spreading   cos^2s((theta - theta_m) / 2) (Longuet-Higgins et al. 1963), its spread s constant
                or following Mitsuyasu et al. (1975) in frequency
    sea         components of frequency, wavenumber by linear dispersion, amplitude, phase and
                direction of travel (from +x, counterclockwise), with random phases and fixed
                amplitudes, or random amplitudes too (complex Gaussian coefficients); the
                first-order surface and velocity anywhere in the water at any time
    groups      bichromatic groups, and NewWave focused groups (Tromans et al. 1991) whose
                components all crest at one point and time
    bound wave  the long wave set down under a slowly varying group, from its radiation stress
                (Longuet-Higgins and Stewart 1962), carried by the group's envelope at the carrier's
                group speed; for any sea, every pair's second-order difference and sum waves from
                Sharma and Dean's (1981) coefficients, of which the narrow-band form is the limit
                as the pair's frequencies close
    programs    a surf pool's firing program: waves of given height and kind (exact solitary waves
                or periodic packets) reaching a reference point at given times
    reflection  incident and reflected waves separated by least squares from two or more gauges
                (Mansard and Funke 1980), on Airy's wavenumber or a model's own

Directions follow pySurf's frame: the angle a component travels toward, from +x counterclockwise.

Validation:
    tests/testSeaStates.py checks each spectrum against its defining formula, the scaling, TMA's
    depth function against its deep and shallow limits, the spreading's normalization and spread
    against closed forms, random-phase records against their exact variance and Fourier
    amplitudes, random-amplitude statistics against the chi-squared values, and groups and
    programs against their construction. Those are checks of the implementation.
    tests/testSgnIrregular.py checks Sharma and Dean's coefficients against Stokes's second order
    for one component (within 1e-9) and against the narrow-band set-down as the pair's frequencies
    close (within 1e-4 at a frequency difference of 0.002 omega), and the reflection analysis
    against waves of known incident and reflected parts. Against the GLOBEX flume (Ruessink et al.
    2013; validation/sgnIrregular/globex.py), Sharma and Dean's bound wave for the three
    bichromatic groups, from the measured primaries, matches the incident wave measured at the
    group frequency on the flat within 1 percent (2.27, 2.06 and 5.09 mm against 2.27, 2.07 and
    5.04).

References:
-----------
Hasselmann, K. et al. (1973) -- Measurements of wind-wave growth and swell decay during the Joint
    North Sea Wave Project (JONSWAP), Dtsch. Hydrogr. Z., Erganzungsheft A8(12).
Bouws, E., Gunther, H., Rosenthal, W. & Vincent, C.L. (1985) -- Similarity of the wind wave
    spectrum in finite depth water: 1. Spectral form, J. Geophys. Res. 90(C1), 975-986.
Longuet-Higgins, M.S., Cartwright, D.E. & Smith, N.D. (1963) -- Observations of the directional
    spectrum of sea waves using the motions of a floating buoy, Ocean Wave Spectra, Prentice-Hall.
Mitsuyasu, H. et al. (1975) -- Observations of the directional spectrum of ocean waves using a
    cloverleaf buoy, J. Phys. Oceanogr. 5(4), 750-760.
Tromans, P.S., Anaturk, A.R. & Hagemeijer, P. (1991) -- A new model for the kinematics of large
    ocean waves: application as a design wave, Proc. First Int. Offshore and Polar Eng. Conf.
Mansard, E.P.D. & Funke, E.R. (1980) -- The measurement of incident and reflected spectra using a
    least squares method, Proc. 17th Int. Conf. Coastal Engineering, Sydney.
Longuet-Higgins, M.S. & Stewart, R.W. (1962) -- Radiation stress and mass transport in gravity
    waves, with application to 'surf beats', J. Fluid Mech. 13(4), 481-504.
Sharma, J.N. & Dean, R.G. (1981) -- Second-order directional seas and associated wave forces, Soc.
    Petrol. Eng. J. 21, 129-140.
Ruessink, B.G. et al. (2013) -- GLOBEX: wave dynamics on a gently sloping laboratory beach, Proc.
    Coastal Dynamics 2013, 1351-1362; data doi:10.5281/zenodo.4009405.

Sean Bowman [11/30/2026]

'''

from __future__ import annotations

# Standard library imports
import math
from dataclasses import dataclass

# Third-party imports
import numpy as np
from scipy.integrate import quad
from scipy.special import gammaln

# Local imports
from pysurf import constants
from pysurf.errors import InvalidInputError
from pysurf.waveTheory import dispersionWavenumber, exactSolitarySurface, exactSolitaryWaveSpeed

#----------------------------------------------------------------------#
# -- Spectra -- #
#----------------------------------------------------------------------#

phillipsConstant = 0.0081           # Pierson-Moskowitz's alpha

def piersonMoskowitz(frequency, peakFrequency: float, alpha: float = phillipsConstant,
                     gravity: float = constants.gravity) -> np.ndarray:

    '''

    The Pierson-Moskowitz spectrum in its peak-frequency form,
    S(f) = alpha g^2 (2 pi)^-4 f^-5 exp(-5/4 (f_p / f)^4) [m^2/Hz].

    '''

    f = np.asarray(frequency, dtype = float)
    with np.errstate(divide = 'ignore', over = 'ignore', invalid = 'ignore'):
        density = alpha * gravity**2 * (2.0 * math.pi)**-4 * f**-5 * np.exp(-1.25 * (peakFrequency / f)**4)

    return np.where(f > 0.0, density, 0.0)

def jonswap(frequency, peakFrequency: float, peakEnhancement: float = 3.3, alpha: float = phillipsConstant,
            gravity: float = constants.gravity) -> np.ndarray:

    '''

    The JONSWAP spectrum: Pierson-Moskowitz times gamma^r, r = exp(-(f - f_p)^2 / (2 sigma^2 f_p^2)),
    sigma 0.07 below the peak and 0.09 above [m^2/Hz].

    '''

    f = np.asarray(frequency, dtype = float)
    width = np.where(f <= peakFrequency, 0.07, 0.09)
    shape = np.exp(-(f - peakFrequency)**2 / (2.0 * width**2 * peakFrequency**2))

    return piersonMoskowitz(f, peakFrequency, alpha, gravity) * peakEnhancement**shape

def kitaigorodskiiFactor(frequency, depth: float, gravity: float = constants.gravity) -> np.ndarray:

    '''

    TMA's depth function, the ratio of k^-3 dk/domega at depth d to its deep-water value:
    tanh^2(kd) / (1 + 2kd / sinh(2kd)), 1 in deep water and omega_h^2 / 2 in shallow water,
    omega_h = omega sqrt(d / g).

    '''

    f = np.asarray(frequency, dtype = float)
    if not math.isfinite(depth):
        return np.ones_like(f)
    k = np.asarray(dispersionWavenumber(2.0 * math.pi * f, depth, gravity), dtype = float)
    kd = k * depth
    with np.errstate(over = 'ignore', invalid = 'ignore'):
        ratio = np.where(kd < 350.0, 2.0 * kd / np.sinh(np.minimum(2.0 * kd, 700.0)), 0.0)

    return np.tanh(kd)**2 / (1.0 + ratio)

def tma(frequency, peakFrequency: float, depth: float, peakEnhancement: float = 3.3, alpha: float = phillipsConstant,
        gravity: float = constants.gravity) -> np.ndarray:

    '''The TMA spectrum: JONSWAP times Kitaigorodskii's depth function [m^2/Hz].'''

    return jonswap(frequency, peakFrequency, peakEnhancement, alpha, gravity) * kitaigorodskiiFactor(frequency, depth,
                                                                                                    gravity)

@dataclass
class Spectrum:

    '''

    A frequency spectrum scaled to a significant height.

    Parameters:
    -----------
    kind : str
        'piersonMoskowitz', 'jonswap' or 'tma'
    significantHeight : float
        H_m0 = 4 sqrt(m0) [m]
    peakPeriod : float
        1 / f_p [s]
    peakEnhancement : float
        JONSWAP's gamma (1 is Pierson-Moskowitz)
    depth : float
        For TMA [m]; infinite otherwise

    '''

    kind: str
    significantHeight: float
    peakPeriod: float
    peakEnhancement: float = 3.3
    depth: float = math.inf

    def __post_init__(self) -> None:
        if self.kind not in ('piersonMoskowitz', 'jonswap', 'tma'):
            raise InvalidInputError(f'Unknown spectrum {self.kind!r}.', parameterName = 'kind', value = self.kind,
                                    validRange = "'piersonMoskowitz', 'jonswap' or 'tma'")
        if self.significantHeight <= 0.0 or self.peakPeriod <= 0.0:
            raise InvalidInputError('Height and period must be positive.', parameterName = 'significantHeight',
                                    value = (self.significantHeight, self.peakPeriod), validRange = '> 0')
        if self.kind == 'tma' and not math.isfinite(self.depth):
            raise InvalidInputError('TMA needs a depth.', parameterName = 'depth', value = self.depth, validRange = '> 0')
        raw = lambda f: float(self._shape(np.array([f]))[0])
        fp = 1.0 / self.peakPeriod
        # m0 of the unscaled shape by adaptive quadrature, split at the peak and its decay
        pieces = [(0.0, 0.5 * fp), (0.5 * fp, fp), (fp, 2.0 * fp), (2.0 * fp, 10.0 * fp)]
        unscaled = sum(quad(raw, a, b, limit = 200, epsabs = 0.0, epsrel = 1e-13)[0] for a, b in pieces)
        unscaled += quad(raw, 10.0 * fp, math.inf, limit = 200, epsabs = 0.0, epsrel = 1e-13)[0]
        self._scale = (self.significantHeight / 4.0)**2 / unscaled

    @property
    def peakFrequency(self) -> float:
        return 1.0 / self.peakPeriod

    def _shape(self, frequency: np.ndarray) -> np.ndarray:
        fp = self.peakFrequency
        match self.kind:
            case 'piersonMoskowitz':
                return piersonMoskowitz(frequency, fp)
            case 'jonswap':
                return jonswap(frequency, fp, self.peakEnhancement)
            case _:
                return tma(frequency, fp, self.depth, self.peakEnhancement)

    def density(self, frequency) -> np.ndarray:
        '''S(f) [m^2/Hz], scaled so H_m0 is the significant height.'''
        return self._scale * self._shape(np.asarray(frequency, dtype = float))

#----------------------------------------------------------------------#
# -- Directional Spreading -- #
#----------------------------------------------------------------------#

def cosineSpreading(theta, meanDirection: float, spread) -> np.ndarray:

    '''

    D(theta) = N(s) cos^2s((theta - theta_m) / 2) [1/rad] over -pi to pi about theta_m, with
    N(s) = Gamma(s + 1) / (2 sqrt(pi) Gamma(s + 1/2)) so it integrates to 1. Its circular spread
    sqrt(2 (1 - m1)) is sqrt(2 / (s + 1)).

    '''

    theta = np.asarray(theta, dtype = float)
    s = np.asarray(spread, dtype = float)
    norm = np.exp(gammaln(s + 1.0) - gammaln(s + 0.5)) / (2.0 * math.sqrt(math.pi))
    half = 0.5 * np.angle(np.exp(1j * (theta - meanDirection)))

    return norm * np.cos(half)**(2.0 * s)

def mitsuyasuSpread(frequency, peakFrequency: float, maximumSpread: float = 25.0) -> np.ndarray:

    '''Mitsuyasu et al.'s spread in Goda's form: s_max (f / f_p)^5 below the peak, s_max (f / f_p)^-2.5 above.'''

    ratio = np.asarray(frequency, dtype = float) / peakFrequency

    return maximumSpread * np.where(ratio <= 1.0, ratio**5, ratio**-2.5)

def circularSpread(spread) -> np.ndarray:
    '''The circular spread of cos^2s spreading, sqrt(2 / (s + 1)) [rad].'''
    return np.sqrt(2.0 / (np.asarray(spread, dtype = float) + 1.0))

#----------------------------------------------------------------------#
# -- Seas of Linear Components -- #
#----------------------------------------------------------------------#

@dataclass
class Sea:

    '''

    A sea as a sum of linear components, each a cosine a cos(k (x cos theta + y sin theta) - omega t
    + phase), over still-water depth d.

    Parameters:
    -----------
    frequency : np.ndarray
        f [Hz]
    amplitude : np.ndarray
        a [m]
    phase : np.ndarray
        [rad]
    direction : np.ndarray
        Direction of travel from +x, counterclockwise [rad]
    depth : float
        [m]; infinite for deep water
    gravity : float
        [m/s^2]

    '''

    frequency: np.ndarray
    amplitude: np.ndarray
    phase: np.ndarray
    direction: np.ndarray
    depth: float
    gravity: float = constants.gravity

    def __post_init__(self) -> None:
        self.frequency = np.atleast_1d(np.asarray(self.frequency, dtype = float))
        size = self.frequency.size
        self.amplitude = np.broadcast_to(np.asarray(self.amplitude, dtype = float), (size,)).copy()
        self.phase = np.broadcast_to(np.asarray(self.phase, dtype = float), (size,)).copy()
        self.direction = np.broadcast_to(np.asarray(self.direction, dtype = float), (size,)).copy()
        self.omega = 2.0 * math.pi * self.frequency
        depth = self.depth if math.isfinite(self.depth) else 1e6
        self.wavenumber = np.asarray(dispersionWavenumber(self.omega, depth, self.gravity), dtype = float)

    @property
    def variance(self) -> float:
        '''m0 = sum of a^2 / 2 [m^2].'''
        return float(np.sum(0.5 * self.amplitude**2))

    @property
    def significantHeight(self) -> float:
        '''H_m0 = 4 sqrt(m0) [m].'''
        return 4.0 * math.sqrt(self.variance)

    def _phases(self, x, y, t) -> np.ndarray:
        x, y, t = (np.asarray(v, dtype = float)[..., None] for v in (x, y, t))
        kx = self.wavenumber * np.cos(self.direction)
        ky = self.wavenumber * np.sin(self.direction)
        return kx * x + ky * y - self.omega * t + self.phase

    def surfaceElevation(self, x = 0.0, y = 0.0, t = 0.0) -> np.ndarray:

        '''The first-order surface [m] at x, y [m] and time t [s], broadcast together.'''

        return np.sum(self.amplitude * np.cos(self._phases(x, y, t)), axis = -1)

    def velocity(self, x = 0.0, y = 0.0, z = 0.0, t = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

        '''

        First-order velocity (u, v, w) [m/s] at x, y, z [m] (z up from the still level, at most 0)
        and time t [s].

        '''

        z = np.asarray(z, dtype = float)
        psi = self._phases(x, y, t)
        zz = z[..., None]
        k, omega = self.wavenumber, self.omega
        if math.isfinite(self.depth):
            kd = k * self.depth
            horizontal = np.cosh(k * (zz + self.depth)) / np.sinh(kd)
            vertical = np.sinh(k * (zz + self.depth)) / np.sinh(kd)
        else:
            horizontal = vertical = np.exp(k * zz)
        speed = self.amplitude * omega * horizontal * np.cos(psi)
        u = np.sum(speed * np.cos(self.direction), axis = -1)
        v = np.sum(speed * np.sin(self.direction), axis = -1)
        w = np.sum(self.amplitude * omega * vertical * np.sin(psi), axis = -1)

        return u, v, w

    def boundLongWave(self, x = 0.0, y = 0.0, t = 0.0, carrierFrequency: float | None = None) -> np.ndarray:

        '''

        The long wave bound to the groups of a narrow-banded sea [m]: the set-down under the
        envelope's radiation stress, -S_xx' / (rho (g d - c_g^2)) with S_xx = E (2 c_g / c - 1/2)
        and E = rho g |A|^2 / 2 (Longuet-Higgins and Stewart 1962), the carrier's c and c_g taken
        at `carrierFrequency` (the energy-weighted mean by default). |A|^2 is the squared
        envelope of the first-order surface, less its mean, so the long wave holds no net volume.
        Valid in finite depth and for a narrow band; the components should share a direction.

        '''

        if not math.isfinite(self.depth):
            raise InvalidInputError('The bound long wave needs a finite depth.', parameterName = 'depth',
                                    value = self.depth, validRange = 'finite')
        g, d = self.gravity, self.depth
        weights = self.amplitude**2
        carrier = carrierFrequency if carrierFrequency is not None else float(np.sum(weights * self.frequency) / np.sum(weights))
        omega = 2.0 * math.pi * carrier
        k = float(dispersionWavenumber(omega, d, g))
        celerity = omega / k
        groupSpeed = 0.5 * celerity * (1.0 + 2.0 * k * d / math.sinh(2.0 * k * d))
        envelope = np.abs(np.sum(self.amplitude * np.exp(1j * self._phases(x, y, t)), axis = -1))**2
        stress = 2.0 * groupSpeed / celerity - 0.5

        return -g * stress * (envelope - np.sum(weights)) / (2.0 * (g * d - groupSpeed**2))

def realizeSea(spectrum: Spectrum, depth: float, components: int = 256, frequencyRange: tuple = (0.5, 3.0),
               meanDirection: float = 0.0, spread: float | str | None = None, randomAmplitude: bool = False,
               seed: int = 0, gravity: float = constants.gravity) -> Sea:

    '''

    A realization of a spectrum as linear components at evenly spaced frequencies, so the record
    repeats after 1 / df.

    Parameters:
    -----------
    spectrum : Spectrum
        The target
    depth : float
        Still-water depth [m]
    components : int
        Frequencies, f_i = i df over the range
    frequencyRange : tuple
        (low, high) as multiples of the peak frequency
    meanDirection : float
        Mean direction of travel [rad]
    spread : float | str | None
        cos^2s spread s, 'mitsuyasu' for Mitsuyasu et al.'s s(f) peaking at 25, or None for a
        long-crested sea; each component then takes one direction drawn from D(theta) at its
        frequency
    randomAmplitude : bool
        Random amplitudes as well as phases: Fourier coefficients complex Gaussian with
        E[a^2] = 2 S df. Otherwise a = sqrt(2 S df)
    seed : int
        Random seed

    Returns:
    --------
    Sea

    '''

    rng = np.random.default_rng(seed)
    fp = spectrum.peakFrequency
    low, high = frequencyRange[0] * fp, frequencyRange[1] * fp
    step = (high - low) / components
    # Multiples of df, so the record repeats exactly after 1 / df
    first = max(1, int(math.ceil(low / step)))
    frequency = (first + np.arange(components)) * step
    density = spectrum.density(frequency)
    if randomAmplitude:
        coefficient = np.sqrt(density * step) * (rng.standard_normal(components) + 1j * rng.standard_normal(components))
        amplitude, phase = np.abs(coefficient), np.angle(coefficient)
    else:
        amplitude = np.sqrt(2.0 * density * step)
        phase = rng.uniform(0.0, 2.0 * math.pi, components)
    if spread is None:
        direction = np.full(components, meanDirection)
    else:
        s = mitsuyasuSpread(frequency, fp) if spread == 'mitsuyasu' else np.full(components, float(spread))
        theta = np.linspace(-math.pi, math.pi, 4001)
        direction = np.empty(components)
        for i, value in enumerate(s):
            cumulative = np.cumsum(cosineSpreading(theta, 0.0, value))
            cumulative /= cumulative[-1]
            direction[i] = meanDirection + np.interp(rng.uniform(), cumulative, theta)

    return Sea(frequency, amplitude, phase, direction, depth, gravity)

#----------------------------------------------------------------------#
# -- Groups -- #
#----------------------------------------------------------------------#

def bichromaticGroup(frequencies: tuple, amplitudes: tuple, depth: float, direction: float = 0.0,
                     gravity: float = constants.gravity) -> Sea:

    '''Two components crested together at x = 0, t = 0: a group repeating at 1 / |f1 - f2| [s].'''

    return Sea(np.asarray(frequencies, dtype = float), np.asarray(amplitudes, dtype = float), np.zeros(2),
               np.full(2, direction), depth, gravity)

def focusedGroup(spectrum: Spectrum, depth: float, crestAmplitude: float, focusX: float = 0.0, focusTime: float = 0.0,
                 components: int = 256, frequencyRange: tuple = (0.5, 3.0), direction: float = 0.0,
                 gravity: float = constants.gravity) -> Sea:

    '''

    A NewWave group (Tromans et al. 1991): amplitudes in proportion to S(f) df, summing to the
    linear crest amplitude, phased so every component crests at focusX at focusTime. Its profile
    in time at the focus is the spectrum's normalized autocorrelation times the crest amplitude.

    '''

    fp = spectrum.peakFrequency
    frequency = np.linspace(frequencyRange[0] * fp, frequencyRange[1] * fp, components)
    weight = spectrum.density(frequency)
    amplitude = crestAmplitude * weight / weight.sum()
    sea = Sea(frequency, amplitude, np.zeros(components), np.full(components, direction), depth, gravity)
    kx = sea.wavenumber * math.cos(direction)
    sea.phase = -(kx * focusX - sea.omega * focusTime)

    return sea

#----------------------------------------------------------------------#
# -- Second Order -- #
#----------------------------------------------------------------------#

def secondOrderCoefficients(frequencyN, frequencyM, depth: float,
                            gravity: float = constants.gravity) -> tuple[np.ndarray, np.ndarray]:

    '''

    Sharma and Dean's (1981) second-order surface coefficients K- and K+ for two long-crested
    components travelling the same way, so that the pair's bound surface is

        (1/2) a_n a_m (K- cos(psi_n - psi_m) + K+ cos(psi_n + psi_m))      n != m
        (1/4) a_n^2 K+ cos(2 psi_n)                                         n = m

    with psi = k x - omega t + phase and k from linear dispersion. K- is the long wave bound to the
    pair's group (negative: a set-down under the group), K+ the bound harmonic. With R = omega^2 / g,

        D- = [(sqrt Rn - sqrt Rm) (sqrt Rm (kn^2 - Rn^2) - sqrt Rn (km^2 - Rm^2))
              + 2 (sqrt Rn - sqrt Rm)^2 (kn km + Rn Rm)] / [(sqrt Rn - sqrt Rm)^2 - k- tanh(k- d)]
        K- = (D- - (kn km + Rn Rm)) / sqrt(Rn Rm) + Rn + Rm

    and D+, K+ the same with the signs inside the sums turned (k+ = kn + km, kn km - Rn Rm).
    Checks: K+ for n = m is Stokes's second-order coefficient k cosh(kd) (2 + cosh 2kd) / sinh^3(kd),
    and K- tends to Longuet-Higgins and Stewart's (1962) narrow-band set-down,
    -2 g (2 c_g / c - 1/2) / (g d - c_g^2), as the frequencies close in. K- for equal frequencies
    (a steady set-down) is NaN: a closed tank's mean level is set by its volume.

    Parameters:
    -----------
    frequencyN, frequencyM : ArrayLike
        The two components' frequencies [Hz], broadcast together
    depth : float
        Still-water depth [m]

    Returns:
    --------
    tuple[np.ndarray, np.ndarray] : K- and K+ [1/m]

    '''

    omegaN = 2.0 * math.pi * np.asarray(frequencyN, dtype = float)
    omegaM = 2.0 * math.pi * np.asarray(frequencyM, dtype = float)
    kN = np.asarray(dispersionWavenumber(omegaN, depth, gravity), dtype = float)
    kM = np.asarray(dispersionWavenumber(omegaM, depth, gravity), dtype = float)
    rN, rM = omegaN**2 / gravity, omegaM**2 / gravity
    sN, sM = np.sqrt(rN), np.sqrt(rM)
    kDifference, kSum = np.abs(kN - kM), kN + kM

    with np.errstate(invalid = 'ignore', divide = 'ignore'):
        difference = sN - sM
        dMinus = ((difference * (sM * (kN**2 - rN**2) - sN * (kM**2 - rM**2)) + 2.0 * difference**2 * (kN * kM + rN * rM))
                  / (difference**2 - kDifference * np.tanh(kDifference * depth)))
        kMinus = (dMinus - (kN * kM + rN * rM)) / np.sqrt(rN * rM) + rN + rM
        total = sN + sM
        dPlus = ((total * (sM * (kN**2 - rN**2) + sN * (kM**2 - rM**2)) + 2.0 * total**2 * (kN * kM - rN * rM))
                 / (total**2 - kSum * np.tanh(kSum * depth)))
        kPlus = (dPlus - (kN * kM - rN * rM)) / np.sqrt(rN * rM) + rN + rM

    return np.where(omegaN == omegaM, np.nan, kMinus), kPlus

@dataclass
class BoundWaves:

    '''

    Second-order components of a long-crested sea, one per pair of first-order components, each
    A cos(K x - Omega t + E).

    Parameters:
    -----------
    frequency : np.ndarray
        Omega / 2 pi [Hz]
    wavenumber : np.ndarray
        K = k_n -/+ k_m, from linear dispersion [rad/m]
    amplitude : np.ndarray
        A, signed [m]
    phase : np.ndarray
        E [rad]
    parents : np.ndarray
        Indices (n, m) of the two first-order components, shape (P, 2)
    kind : np.ndarray
        -1 for a difference (bound long wave), +1 for a sum (bound harmonic)

    '''

    frequency: np.ndarray
    wavenumber: np.ndarray
    amplitude: np.ndarray
    phase: np.ndarray
    parents: np.ndarray
    kind: np.ndarray

    def surfaceElevation(self, x = 0.0, t = 0.0) -> np.ndarray:

        '''The second-order surface [m] at x [m] and time t [s], broadcast together.'''

        x, t = (np.asarray(v, dtype = float)[..., None] for v in (x, t))
        omega = 2.0 * math.pi * self.frequency

        return np.sum(self.amplitude * np.cos(self.wavenumber * x - omega * t + self.phase), axis = -1)

def _pairs(frequency: np.ndarray, upper: float, sum_: bool, block: int = 1_000_000):

    '''

    Index pairs (n, m) of sorted frequencies, m > n with f_m - f_n < upper or m >= n with
    f_n + f_m < upper, yielded in blocks of about `block` pairs so a broad spectrum's pairs are
    never all held at once.

    '''

    count = frequency.size
    start = np.arange(count) if sum_ else np.arange(count) + 1
    limit = upper - frequency if sum_ else upper + frequency
    end = np.maximum(np.searchsorted(frequency, limit, side = 'left'), start)
    lengths = end - start
    cumulative = np.cumsum(lengths)
    first = 0
    while first < count:
        before = cumulative[first - 1] if first > 0 else 0
        last = int(np.searchsorted(cumulative, before + block, side = 'right'))
        last = min(max(last, first + 1), count)
        span = lengths[first:last]
        if span.sum() > 0:
            n = np.repeat(np.arange(first, last), span)
            offsets = np.arange(span.sum()) - np.repeat(np.cumsum(span) - span, span)
            yield n, start[n] + offsets
        first = last

def boundWaves(sea: Sea, differenceBelow: float = math.inf, sumBelow: float = math.inf) -> BoundWaves:

    '''

    The second-order components of a long-crested sea from Sharma and Dean's coefficients
    (`secondOrderCoefficients`): every difference pair below `differenceBelow` and every sum pair,
    each component with itself included, below `sumBelow` [Hz]. The steady set-down of equal
    frequencies is left out. Valid while the second-order amplitudes stay small against the first
    order; Schäffer's (1996) bound for a regular wave is S = 2 |H G| <= 1.

    Raises:
    -------
    InvalidInputError : If the sea is not long-crested or its depth is not finite.

    '''

    if not math.isfinite(sea.depth):
        raise InvalidInputError('Bound waves need a finite depth.', parameterName = 'depth', value = sea.depth,
                                validRange = 'finite')
    if np.ptp(sea.direction) > 1e-12:
        raise InvalidInputError('Bound waves here are for a long-crested sea, one direction.', parameterName = 'direction',
                                value = float(np.ptp(sea.direction)), validRange = '0')
    order = np.argsort(sea.frequency, kind = 'stable')
    frequency, amplitude, phase, k = (sea.frequency[order], sea.amplitude[order], sea.phase[order], sea.wavenumber[order])
    pieces = []
    blocks = ((kind, n, m) for kind, upper in ((-1, differenceBelow), (1, sumBelow)) if upper > 0.0
              for n, m in _pairs(frequency, upper, sum_ = kind > 0))
    for kind, n, m in blocks:
        kMinus, kPlus = secondOrderCoefficients(frequency[m], frequency[n], sea.depth, sea.gravity)
        if kind < 0:
            # m is the higher frequency, so the difference f_m - f_n is positive; equal frequencies
            # (a steady set-down) are left out
            keep = frequency[m] > frequency[n]
            n, m, kMinus = n[keep], m[keep], kMinus[keep]
            pieces.append((frequency[m] - frequency[n], k[m] - k[n], 0.5 * amplitude[m] * amplitude[n] * kMinus,
                           phase[m] - phase[n], np.column_stack([order[m], order[n]]), np.full(n.size, -1)))
        else:
            factor = np.where(n == m, 0.25, 0.5)
            pieces.append((frequency[m] + frequency[n], k[m] + k[n], factor * amplitude[m] * amplitude[n] * kPlus,
                           phase[m] + phase[n], np.column_stack([order[m], order[n]]), np.full(n.size, 1)))
    if not pieces:
        empty = np.zeros(0)
        return BoundWaves(empty, empty, empty, empty, np.zeros((0, 2), dtype = int), np.zeros(0, dtype = int))

    return BoundWaves(*(np.concatenate(parts) for parts in zip(*pieces)))

#----------------------------------------------------------------------#
# -- Firing Programs -- #
#----------------------------------------------------------------------#

@dataclass
class ProgramWave:

    '''

    One wave of a firing program, as it reaches the reference point.

    Parameters:
    -----------
    time : float
        When its crest (the first crest, for a packet) reaches the reference point [s]
    height : float
        Crest height above still water for a solitary wave, crest to trough for a packet [m]
    kind : str
        'solitary' (the exact potential flow solitary wave) or 'packet' (periodic waves of the
        period given, at full height for `count` periods, ramped in and out over one period each)
    period : float
        For a packet [s]
    count : int
        Full-height periods in a packet

    '''

    time: float
    height: float
    kind: str = 'solitary'
    period: float = 0.0
    count: int = 1

@dataclass
class FiringProgram:

    '''

    A surf pool's firing program: waves reaching a reference point at given times, over a given
    still-water depth there.

    Parameters:
    -----------
    waves : list[ProgramWave]
        In time order
    depth : float
        Still-water depth at the reference point [m]

    '''

    waves: list
    depth: float
    gravity: float = constants.gravity

    def __post_init__(self) -> None:
        for wave in self.waves:
            if wave.kind not in ('solitary', 'packet'):
                raise InvalidInputError(f'Unknown wave kind {wave.kind!r}.', parameterName = 'kind', value = wave.kind,
                                        validRange = "'solitary' or 'packet'")
            if wave.kind == 'packet' and (wave.period <= 0.0 or wave.count < 1):
                raise InvalidInputError('A packet needs a period and at least one full wave.', parameterName = 'period',
                                        value = (wave.period, wave.count), validRange = '> 0, >= 1')

    def surfaceElevation(self, t) -> np.ndarray:

        '''

        The program's surface at the reference point [m] over times t [s]: each wave's surface
        added, the solitary waves exact (`waveTheory.exactSolitarySurface`), seen as they pass at
        their own celerity.

        '''

        t = np.asarray(t, dtype = float)
        total = np.zeros_like(t)
        for wave in self.waves:
            if wave.kind == 'solitary':
                speed = exactSolitaryWaveSpeed(wave.height, self.depth, self.gravity)
                # A solitary wave passing a point: its profile in x read back along -c (t - t_crest)
                eta, _ = exactSolitarySurface(-speed * (t - wave.time), wave.height, self.depth, gravity = self.gravity)
                total += eta
            else:
                omega = 2.0 * math.pi / wave.period
                # Full height from the first crest to the last of `count`, a period's ramp either side
                start, end = wave.time - wave.period, wave.time + (wave.count - 1) * wave.period
                ramp = np.clip((t - start) / wave.period, 0.0, 1.0) * np.clip((end + wave.period - t) / wave.period, 0.0, 1.0)
                envelope = 0.5 * (1.0 - np.cos(math.pi * ramp))
                total += 0.5 * wave.height * envelope * np.cos(omega * (t - wave.time))

        return total

#----------------------------------------------------------------------#
# -- Reflection Analysis -- #
#----------------------------------------------------------------------#

def reflectionAnalysis(records: np.ndarray, positions: np.ndarray, timeStep: float, depth: float,
                       frequencyBand: tuple | None = None, gravity: float = constants.gravity,
                       wavenumber=None) -> dict:

    '''

    Incident and reflected waves separated from gauges along the direction of travel, by Mansard
    and Funke's (1980) least squares: at each frequency of the records' Fourier transform the
    gauges' complex amplitudes are fitted by an incident wave travelling toward +x and a reflected
    one toward -x. Three gauges is their method; more over-determine the fit. Frequencies where the
    gauge spacing makes the fit singular (the system's condition number over 1e3) are left out.

    Parameters:
    -----------
    records : np.ndarray
        Surface elevation at the gauges (G, N), G >= 2 [m], sampled every timeStep, best over a
        whole number of wave periods
    positions : np.ndarray
        The gauges' x (G,) [m]; for three, Mansard and Funke advise x2 - x1 near L / 10 and
        x3 - x1 between L / 6 and L / 3, not L / 5 or 3 L / 10
    timeStep : float
        [s]
    depth : float
        Still-water depth at the gauges [m]
    frequencyBand : tuple | None
        (low, high) [Hz] over which the reflection coefficient is taken; every resolved frequency
        by default
    wavenumber : callable | None
        k [rad/m] from angular frequency [rad/s], for a model with its own dispersion; linear
        dispersion at `depth` by default

    Returns:
    --------
    dict : 'frequency' [Hz]; 'incident' and 'reflected' amplitudes [m] per frequency (NaN where
        singular); 'incidentPhase' and 'reflectedPhase' [rad], each wave a cos(+-k x - omega t +
        phase) with t from the first sample; 'reflectionCoefficient', sqrt(sum reflected^2 / sum
        incident^2) over the band

    '''

    records = np.asarray(records, dtype = float)
    positions = np.asarray(positions, dtype = float)
    if records.ndim != 2 or records.shape[0] < 2 or positions.shape != (records.shape[0],):
        raise InvalidInputError('The analysis takes two or more gauges, one record each.', parameterName = 'records',
                                value = records.shape, validRange = '(G, N), G >= 2, positions (G,)')
    samples = records.shape[1]
    transforms = np.fft.rfft(records, axis = 1)
    frequency = np.fft.rfftfreq(samples, timeStep)
    incident = np.full(frequency.size, np.nan)
    reflected = np.full(frequency.size, np.nan)
    incidentPhase = np.full(frequency.size, np.nan)
    reflectedPhase = np.full(frequency.size, np.nan)
    for index in range(1, frequency.size - 1):
        omega = 2.0 * math.pi * frequency[index]
        k = float(wavenumber(omega)) if wavenumber is not None else float(dispersionWavenumber(omega, depth, gravity))
        # numpy's transform takes exp(-i omega t): a cos(k x - omega t + phase) shows as (N / 2) a e^{-i(kx + phase)}
        system = np.column_stack([np.exp(-1j * k * positions), np.exp(1j * k * positions)])
        if np.linalg.cond(system) > 1e3:
            continue
        solution, *_ = np.linalg.lstsq(system, transforms[:, index], rcond = None)
        incident[index], reflected[index] = 2.0 * np.abs(solution) / samples
        incidentPhase[index], reflectedPhase[index] = -np.angle(solution)
    band = np.isfinite(incident)
    if frequencyBand is not None:
        band &= (frequency >= frequencyBand[0]) & (frequency <= frequencyBand[1])
    coefficient = math.sqrt(np.sum(reflected[band]**2) / np.sum(incident[band]**2)) if band.any() else math.nan

    return {'frequency': frequency, 'incident': incident, 'reflected': reflected, 'incidentPhase': incidentPhase,
            'reflectedPhase': reflectedPhase, 'reflectionCoefficient': coefficient}
