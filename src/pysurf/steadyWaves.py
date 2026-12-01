
# -- pySurf: Steady Periodic Waves -- #

'''

Steady periodic gravity waves of any height short of the highest, in any depth from deep water to
cnoidal waves hundreds of depths long: Clamond and Dutykh's (2018) conformal Babenko equation,
solved by Petviashvili's iterations in O(N log N).

    frame       in the frame moving with the wave the flow is steady. x runs along the wave's
                travel, z up from the mean level, the bed at z = -d; the crest stands at x = 0
    mapping     a conformal map takes the water to a strip in alpha + i beta, the surface to
                beta = 0, with the surface's position x(alpha) = alpha + X(alpha) and height
                y(alpha). Babenko's equation for y involves only operators diagonal in Fourier
                space: C of symbol kappa coth(kappa d'), and its deep-water limit |kappa|
    solve       Petviashvili's weighted fixed point on Upsilon = y - min(y), renormalised each
                iteration to the trough at 0 and the crest at H; between iterations, sigma =
                c_S / c_E by Newton on the mean-level condition, and the Bernoulli constant B from
                the equation at crest and trough (their 5.2 to 5.12)
    celerities  c_E, Stokes' first: the phase speed where the mean velocity at the bed is zero;
                c_S, his second: where the mean mass flux is zero. A wave on no current travels at
                c_E if the bed's mean velocity is zero, at c_S if no net water moves
    fields      the surface at any x by inverting the map; velocity and pressure anywhere in the
                water by the periodic Cauchy integral of the surface velocity (their D.3); the
                integral quantities of their appendix B

Validation (tests/testSteadyWaves.py; validation/steadyWaves/bernoulliMaximum.py, 2026-11-30):

    Bernoulli peak  the steepness kH/2 where B first peaks, against Maklakov's values in
                    Clamond and Dutykh's table 3 (six decimals guaranteed): kd = infinity 0.435906
                    (0.435907), 2 0.415165 (0.415166), 1 0.309415 (0.309415), 0.5 0.177626
                    (0.177626), 0.2 0.075763 (0.075763); every difference under 7e-7, B changing by
                    3e-13 or less when the modes double
    solitary limit  their steep cnoidal wave, L/d = 71 and H/d = 0.802, read on its trough depth:
                    H/d_inf within 2e-7 of their 0.8236847804878956 at 2^14 modes (8e-10 at 2^15);
                    the cnoidal wave of H/d = 0.6, its Froude number within 3e-13 of pySurf's exact
                    solitary wave (validated against Clamond and Dutykh 2013)
    linear limit    c_E^2 against (g/k) tanh(kd) within 1e-8 at kH/2 = 1e-6; at kd = 0.2 the
                    departure grows as (kH/2)^2, the second-order correction
    consistency     at the bed the Cauchy integral's mean velocity is zero within 1e-10 c_E and
                    its mean (u - c_E)^2 is B within 1e-10; the group celerity F / (K + V) tends to
                    the linear group speed as the square of the steepness; deep water equals kd = 14

The solve refuses steepness beyond table 3's highest computable wave, about 99 % of the highest
(`highestComputableSteepness`), where the iterations can settle on spurious waves.

References:
-----------
Clamond, D. & Dutykh, D. (2018) -- Accurate fast computation of steady two-dimensional surface
    gravity waves in arbitrary depth, J. Fluid Mech. 844, 491-518; arXiv:1702.04132.
Babenko, K.I. (1987) -- Some remarks on the theory of surface waves of finite amplitude, Sov. Math.
    Dokl. 35, 599-603.
Petviashvili, V.I. (1976) -- Equation of an extraordinary soliton, Soviet J. Plasma Phys. 2, 257-258.

Sean Bowman [11/30/2026]

'''

from __future__ import annotations

# Standard library imports
import math
from dataclasses import dataclass, field

# Third-party imports
import numpy as np
from scipy.interpolate import PchipInterpolator

# Local imports
from pysurf import constants
from pysurf.errors import ConvergenceFailureError, InvalidInputError
from pysurf.waveTheory import dispersionWavenumber

# Depth counted as infinite when 1 - tanh(kd) falls below this (their 5.1, double precision)
deepWaterTolerance = 1e-14

# The highest computable steepness kH/2 at each kd (Clamond and Dutykh 2018, table 3, epsilon_c):
# about 99 % of the highest wave's. Steeper, the iterations can settle on spurious 'ghost' waves
highestComputable = {'kd': [0.106814, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.5, 2.0, math.inf],
                     'steepness': [0.0427, 0.0780, 0.1142, 0.1488, 0.1818, 0.2130, 0.2421, 0.2688, 0.2930, 0.3146, 0.3876,
                                   0.4199, 0.4400]}

def highestComputableSteepness(kd: float) -> float:

    '''

    The steepest kH/2 the solve is trusted for at depth kd: table 3's epsilon_c, interpolated in
    tanh(kd) by monotone cubics. Below kd = 0.107, where the table stops, H/d runs linearly from
    the table's last value (0.7995) to the steep solitary wave they computed (H/d = 0.8237 on its
    trough depth, their section 6.5) as kd goes to 0.

    '''

    table = highestComputable
    if kd < table['kd'][0]:
        lastRatio = 2.0 * table['steepness'][0] / table['kd'][0]
        ratio = 0.8237 - (0.8237 - lastRatio) * kd / table['kd'][0]
        return 0.5 * kd * ratio
    nodes = np.tanh(np.asarray(table['kd'], dtype = float))

    return float(PchipInterpolator(nodes, table['steepness'])(min(math.tanh(kd), 1.0)))

#----------------------------------------------------------------------#
# -- Dimensionless Solve -- #
#----------------------------------------------------------------------#

@dataclass
class ConformalSolution:

    '''

    A steady wave in the conformal plane, dimensionless: g = d = 1 in finite depth, g = k = 1 in
    deep water.

    Parameters:
    -----------
    k, d : float
        Wavenumber and depth (d infinite in deep water)
    height : float
        Crest to trough
    sigma : float
        c_S / c_E (1 in deep water)
    delta : float
        The trough's height, min(y), above the mean level
    surfaceMean : float
        The conformal mean of y, (sigma - 1) d (their 3.20)
    bernoulli : float
        B, with 2p + 2gz + u^2 + v^2 = B in the wave's frame
    celerityEulerian, celerityStokes : float
        c_E and c_S
    upsilon : np.ndarray
        y - delta at the 2N nodes, evenly spaced over one wavelength from the crest
    iterations : int
        Petviashvili iterations taken
    change : float
        The last iteration's largest change of upsilon, over the height

    '''

    k: float
    d: float
    height: float
    sigma: float
    delta: float
    surfaceMean: float
    bernoulli: float
    celerityEulerian: float
    celerityStokes: float
    upsilon: np.ndarray
    iterations: int
    change: float

    @property
    def deep(self) -> bool:
        return not np.isfinite(self.d)

    def wavenumbers(self) -> np.ndarray:
        '''Fourier wavenumbers kappa of the nodes, in FFT order.'''
        points = self.upsilon.size
        return self.k * np.fft.fftfreq(points, 1.0 / points)

    def operatorC(self) -> np.ndarray:
        '''The symbol of C: kappa coth(kappa sigma d), 1 / (sigma d) at kappa = 0; |kappa| and 0 in deep water.'''
        return operatorSymbols(self.wavenumbers(), self.sigma, self.d)[0]

def operatorSymbols(kappa: np.ndarray, sigma: float, depth: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

    '''

    Fourier symbols of C (kappa coth(kappa d')), C_inf o C^-1 (tanh(|kappa| d')) and S
    (kappa csch(kappa d')), with d' = sigma d the depth in the conformal plane; at kappa = 0 they
    are 1/d', 0 and 1/d'. In deep water C is |kappa| (0 at kappa = 0), C_inf o C^-1 is 1 and S is 0.

    '''

    magnitude = np.abs(kappa)
    if not np.isfinite(depth):
        return magnitude.copy(), np.where(magnitude > 0.0, 1.0, 0.0), np.zeros_like(magnitude)
    conformalDepth = sigma * depth
    product = magnitude * conformalDepth
    nonzero = magnitude > 0.0
    symbolC = np.full_like(magnitude, 1.0 / conformalDepth)
    symbolC[nonzero] = magnitude[nonzero] / np.tanh(product[nonzero])
    symbolT = np.tanh(product)
    symbolS = np.full_like(magnitude, 1.0 / conformalDepth)
    # csch underflows long before the product reaches the overflow of sinh
    small = nonzero & (product < 700.0)
    symbolS[nonzero] = 0.0
    symbolS[small] = magnitude[small] / np.sinh(product[small])

    return symbolC, symbolT, symbolS

def solveConformal(kd: float, steepness: float, modes: int = 1024, tolerance: float = 1e-14,
                   maxIterations: int = 50000, guess: np.ndarray | None = None) -> ConformalSolution:

    '''

    The steady wave of steepness kH/2 at depth kd in the conformal plane, by Petviashvili's
    iterations on Clamond and Dutykh's (2018) Babenko equation (their 5.2 to 5.13).

    Parameters:
    -----------
    kd : float
        Wavenumber times depth; infinite, or with 1 - tanh(kd) under 1e-14, for deep water
    steepness : float
        kH/2, below the highest wave's (0.443 in deep water, less in finite depth)
    modes : int
        N, the positive Fourier modes; the wave is sampled at 2N nodes
    tolerance : float
        Largest change of upsilon between iterations at convergence, over the height
    maxIterations : int
        Iterations before giving up
    guess : np.ndarray | None
        Starting upsilon at the 2N nodes, from a nearby wave; the linear wave by default

    Returns:
    --------
    ConformalSolution : g = d = 1 in finite depth, g = k = 1 in deep water

    Raises:
    -------
    ConvergenceFailureError : If the iterations stop changing less than the tolerance asks.

    '''

    deep = (not np.isfinite(kd)) or (1.0 - math.tanh(kd) <= deepWaterTolerance)
    limit = highestComputableSteepness(math.inf if deep else kd)
    if not 0.0 < steepness <= limit:
        raise InvalidInputError(f'kH/2 = {steepness:.6g} at kd = {kd:.6g} lies beyond the highest computable wave '
                                f'({limit:.4f}, Clamond and Dutykh 2018, table 3).', parameterName = 'steepness',
                                value = steepness, validRange = f'(0, {limit:.4f}]')
    k, d = (1.0, math.inf) if deep else (float(kd), 1.0)
    height = 2.0 * steepness / k
    points = 2 * modes
    alpha = np.arange(points) * (2.0 * math.pi / k) / points
    kappa = k * np.fft.fftfreq(points, 1.0 / points)
    symbolInf = np.abs(kappa)
    trough = modes

    def apply(symbol: np.ndarray, values: np.ndarray) -> np.ndarray:
        return np.real(np.fft.ifft(symbol * np.fft.fft(values)))

    upsilon = (1.0 + np.cos(k * alpha)) * height / 2.0 if guess is None else np.asarray(guess, dtype = float).copy()
    sigma, change = 1.0, math.inf
    for iteration in range(1, maxIterations + 1):
        average = float(np.mean(upsilon))
        centred = upsilon - average
        if deep:
            symbolC, symbolT, _ = operatorSymbols(kappa, 1.0, d)
            surfaceMean = -float(np.mean(centred * apply(symbolC, centred)))
        else:
            # Newton on the mean-level condition E(sigma) = <<Y C{Y}>> + (sigma - 1) d (their 5.8, 5.9)
            for _ in range(4):
                symbolC, symbolT, symbolS = operatorSymbols(kappa, sigma, d)
                residual = float(np.mean(centred * apply(symbolC, centred))) + (sigma - 1.0) * d
                slope = d - d * float(np.mean(centred * apply(symbolS * symbolS, centred)))
                sigma -= residual / slope
                if abs(residual) < 1e-16:
                    break
            symbolC, symbolT, _ = operatorSymbols(kappa, sigma, d)
            surfaceMean = (sigma - 1.0) * d
        delta = surfaceMean - average
        ratio = 0.0 if deep else delta / d

        # The Bernoulli constant from the equation at the crest and the trough (their 5.12)
        cUpsilon = apply(symbolC, upsilon)
        cSquare = apply(symbolC, upsilon**2)
        span = cUpsilon[trough] - cUpsilon[0]
        bernoulli = (2.0 * delta - (1.0 + ratio + sigma * cUpsilon[0]) * height / (sigma * span)
                     + (cSquare[trough] - cSquare[0]) / (2.0 * span))

        # Petviashvili's weighted fixed point L{U} = N{U} (their 5.2 to 5.4)
        symbolL = (bernoulli - 2.0 * delta) * symbolInf - (1.0 + ratio) / sigma * symbolT
        linear = apply(symbolL, upsilon)
        nonlinear = 0.5 * apply(symbolInf, upsilon**2) + apply(symbolT, upsilon * cUpsilon)
        weight = float(np.mean(upsilon * linear)) / float(np.mean(upsilon * nonlinear))
        transformed = np.fft.fft(nonlinear)
        inverse = np.zeros_like(transformed)
        invertible = symbolL != 0.0
        inverse[invertible] = transformed[invertible] / symbolL[invertible]
        updated = weight**2 * np.real(np.fft.ifft(inverse))
        # The trough at zero and the crest at the height (their 5.5)
        updated = height * (updated - updated[trough]) / (updated[0] - updated[trough])
        change = float(np.max(np.abs(updated - upsilon))) / height
        upsilon = updated
        if change < tolerance:
            break
    else:
        raise ConvergenceFailureError(f'The steady wave of kd {kd} and kH/2 {steepness} did not converge; it may lie beyond '
                                      'the highest computable wave, or need more modes.', iterations = maxIterations,
                                      tolerance = tolerance, residual = change)

    # The celerities (their 5.13)
    centred = upsilon - float(np.mean(upsilon))
    symbolC, _, _ = operatorSymbols(kappa, sigma, d)
    slopeX = 1.0 + apply(symbolC, centred)
    slopeY = apply(1j * kappa, centred)
    celerityEulerian = math.sqrt(bernoulli / float(np.mean(slopeX / (slopeX**2 + slopeY**2))))

    return ConformalSolution(k = k, d = d, height = height, sigma = sigma, delta = delta, surfaceMean = surfaceMean,
                             bernoulli = bernoulli, celerityEulerian = celerityEulerian,
                             celerityStokes = sigma * celerityEulerian, upsilon = upsilon, iterations = iteration,
                             change = change)

#----------------------------------------------------------------------#
# -- The Wave in Physical Units -- #
#----------------------------------------------------------------------#

def seriesValues(coefficients: np.ndarray, k: float, alpha: np.ndarray, derivative: bool = False) -> np.ndarray:

    '''

    A real periodic function given by its FFT over 2N nodes, evaluated at any alpha (or its
    derivative), from its rfft coefficients.

    '''

    points = 2 * (coefficients.size - 1)
    n = np.arange(coefficients.size)
    weights = np.full(coefficients.size, 2.0)
    weights[0], weights[-1] = 1.0, 1.0
    alpha = np.asarray(alpha, dtype = float)
    values = np.empty(alpha.shape)
    flat, out = alpha.ravel(), values.reshape(-1)
    for start in range(0, flat.size, 512):
        phase = np.exp(1j * k * np.outer(flat[start:start + 512], n))
        terms = coefficients * weights
        if derivative:
            terms = terms * (1j * k * n)
        out[start:start + 512] = np.real(phase @ terms) / points

    return values

@dataclass
class SteadyWave:

    '''

    A steady periodic wave in SI units, travelling toward +x, its crest at x = 0 when t = 0; z is
    measured up from the mean level, the bed at z = -depth.

    Parameters:
    -----------
    depth : float
        Still-water depth [m]; infinite for deep water
    height : float
        Crest to trough [m]
    wavenumber, wavelength : float
        [1/m], [m]
    current : str
        'eulerian' (no mean velocity at the bed: the wave travels at c_E) or 'stokes' (no mean mass
        flux: at c_S)
    celerityEulerian, celerityStokes : float
        c_E and c_S [m/s]
    celerity : float
        The phase speed in the frame `current` names [m/s]
    period : float
        wavelength / celerity [s]
    bernoulli : float
        B [m^2/s^2], with 2p/rho + 2gz + u^2 + v^2 = B in the wave's frame
    crest, trough : float
        Crest and trough elevations above the mean level [m] (trough negative)
    solution : ConformalSolution
        The dimensionless solve behind it
    lengthScale, speedScale : float
        Metres and metres per second per dimensionless unit

    '''

    depth: float
    height: float
    wavenumber: float
    wavelength: float
    current: str
    celerityEulerian: float
    celerityStokes: float
    celerity: float
    period: float
    bernoulli: float
    crest: float
    trough: float
    solution: ConformalSolution
    lengthScale: float
    speedScale: float
    gravity: float = constants.gravity
    _surface: dict = field(default_factory = dict, repr = False)

    def _surfaceSeries(self) -> dict:

        '''The surface's x(alpha) - alpha and y(alpha) as rfft coefficients, dimensionless, built once.'''

        if not self._surface:
            solution = self.solution
            upsilon = solution.upsilon
            centred = upsilon - float(np.mean(upsilon))
            kappa = solution.wavenumbers()
            symbolC = solution.operatorC()
            transformed = np.fft.fft(centred)
            shiftX = np.zeros_like(transformed)
            nonzero = kappa != 0.0
            # X' = C{Y}, so X = C{Y} integrated with zero mean
            shiftX[nonzero] = symbolC[nonzero] * transformed[nonzero] / (1j * kappa[nonzero])
            height = upsilon + solution.delta
            self._surface = {'X': np.fft.rfft(np.real(np.fft.ifft(shiftX))), 'Y': np.fft.rfft(height),
                             'nodesX': np.arange(upsilon.size) * (2.0 * math.pi / solution.k) / upsilon.size
                             + np.real(np.fft.ifft(shiftX)),
                             'nodesY': height, 'slopeX': 1.0 + np.real(np.fft.ifft(symbolC * transformed)),
                             'slopeY': np.real(np.fft.ifft(1j * kappa * transformed))}

        return self._surface

    def _conformalAbscissa(self, x: np.ndarray) -> np.ndarray:

        '''The alpha whose surface point lies at dimensionless x, by Newton on x(alpha) = alpha + X(alpha).'''

        series = self._surfaceSeries()
        k = self.solution.k
        period = 2.0 * math.pi / k
        wrapped = np.mod(np.asarray(x, dtype = float) + 0.5 * period, period) - 0.5 * period
        alpha = wrapped.copy()
        for _ in range(60):
            residual = alpha + seriesValues(series['X'], k, alpha) - wrapped
            alpha = alpha - residual / (1.0 + seriesValues(series['X'], k, alpha, derivative = True))
            if np.max(np.abs(residual)) < 1e-14:
                break

        return alpha

    def surfaceElevation(self, x, t: float = 0.0) -> np.ndarray:

        '''

        Surface elevation above the mean level [m] at x [m] and time t [s].

        '''

        moving = (np.asarray(x, dtype = float) - self.celerity * t) / self.lengthScale
        alpha = self._conformalAbscissa(moving)

        return self.lengthScale * seriesValues(self._surfaceSeries()['Y'], self.solution.k, alpha)

    def velocity(self, x, z, t: float = 0.0) -> tuple[np.ndarray, np.ndarray]:

        '''

        Water velocity (u, w) [m/s] at x, z [m] and time t [s], in the frame `current` names, from
        the periodic Cauchy integral of the velocity along the surface (Clamond and Dutykh 2018,
        D.3) by the trapezoidal rule. Accurate to the solve's precision for points more than a node
        spacing below the surface; points above the surface come back as NaN.

        '''

        solution, series = self.solution, self._surfaceSeries()
        k, d = solution.k, solution.d
        x, z = np.broadcast_arrays(np.asarray(x, dtype = float), np.asarray(z, dtype = float))
        moving = (x - self.celerity * t) / self.lengthScale
        target = (moving + 1j * z / self.lengthScale).ravel()
        surface = series['nodesX'] + 1j * series['nodesY']
        slope = series['slopeX'] + 1j * series['slopeY']
        celerity = solution.celerityEulerian
        weight = celerity * slope - celerity            # c_E z' - c_R, with c_R = c_E
        step = (2.0 * math.pi / k) / surface.size
        result = np.empty(target.size, dtype = complex)
        for start in range(0, target.size, 256):
            point = target[start:start + 256, None]
            direct = weight / np.tan(0.5 * k * (surface - point))
            if np.isfinite(d):
                image = np.conj(weight) / np.tan(0.5 * (k * np.conj(surface) - 2j * k * d - k * point))
            else:
                image = 0.0
            result[start:start + 256] = 1j * k / (4.0 * math.pi) * np.sum(direct - image, axis = 1) * step
        # W = c_E + w is the complex velocity u - i v where the bed's mean velocity is zero
        complexVelocity = result.reshape(x.shape)
        u = np.real(complexVelocity) + (0.0 if self.current == 'eulerian' else solution.celerityStokes - celerity)
        w = -np.imag(complexVelocity)
        above = z > self.surfaceElevation(x, t)
        u, w = np.where(above, np.nan, u), np.where(above, np.nan, w)

        return self.speedScale * u, self.speedScale * w

    def pressure(self, x, z, t: float = 0.0, density: float = constants.seawaterDensity) -> np.ndarray:

        '''

        Gauge pressure [Pa] at x, z [m] and time t [s], from Bernoulli's equation in the wave's
        frame, 2p/rho + 2gz + |velocity - celerity|^2 = B.

        '''

        u, w = self.velocity(x, z, t)
        relative = (u - self.celerity)**2 + w**2

        return 0.5 * density * (self.bernoulli - 2.0 * self.gravity * np.asarray(z, dtype = float) - relative)

    def integralQuantities(self) -> dict:

        '''

        The wave's integral quantities per unit crest width (Clamond and Dutykh 2018, appendix B),
        in the frame `current` names, its phase speed c_R:

            impulse I = (c_R - c_S) d, kinetic energy K, potential energy V = <g eta^2 / 2>,
            radiation stress Sxx, momentum flux S (finite depth), energy flux F, and the group
            celerity c_g = F / (K + V)

        The products with d that grow without bound in deep water are written through
        q = (c_E - c_S) d = -c_E <<y>> (their C.1), which stays bounded. There (B - c_E c_S) d
        tends to c_E q, since the mean of y keeps a term <<y>>/d in their 3.22: (B - c_E^2) d
        vanishes and (B - c_S^2) d tends to (c_E + c_S) q.
        Per unit crest width and density: I in m^2/s, the energies and stresses in m^3/s^2, F in
        m^4/s^3, c_g in m/s.

        '''

        solution, series = self.solution, self._surfaceSeries()
        g, deep = 1.0, solution.deep
        cE, cS, B = solution.celerityEulerian, solution.celerityStokes, solution.bernoulli
        eulerian = self.current == 'eulerian'
        cR = cE if eulerian else cS
        flux = -cE * solution.surfaceMean                 # q = (c_E - c_S) d
        impulse = flux if eulerian else 0.0               # (c_R - c_S) d
        circulation = cR - cE
        kinetic = 0.5 * cE * flux if eulerian else 0.5 * cS * flux   # (c_R I - d c_S C) / 2
        potential = 0.5 * g * float(np.mean(series['nodesY']**2 * series['slopeX']))
        if deep:
            # (B - c_R^2) d in the deep-water limit
            excess = 0.0 if eulerian else (cE + cS) * flux
        else:
            excess = (B - cR**2) * solution.d
        radiation = 2.0 * cR * impulse - 2.0 * potential + excess
        momentum = None if deep else radiation - potential + 0.5 * g * solution.d**2
        energyFlux = 0.5 * excess * cR + 0.5 * (B + cR**2) * impulse + (kinetic - 2.0 * potential) * cR
        lengths, speeds = self.lengthScale, self.speedScale

        return {'impulse': impulse * lengths * speeds, 'circulation': circulation * speeds,
                'kineticEnergy': kinetic * lengths * speeds**2, 'potentialEnergy': potential * lengths * speeds**2,
                'radiationStress': radiation * lengths * speeds**2,
                'momentumFlux': None if momentum is None else momentum * lengths * speeds**2,
                'energyFlux': energyFlux * lengths * speeds**3,
                'groupCelerity': energyFlux / (kinetic + potential) * speeds}

def steadyWave(depth: float, height: float, wavelength: float | None = None, period: float | None = None,
               current: str = 'eulerian', modes: int = 1024, gravity: float = constants.gravity,
               tolerance: float = 1e-14) -> SteadyWave:

    '''

    The steady periodic wave of a given depth and height, with its wavelength or its period.

    Parameters:
    -----------
    depth : float
        Still-water depth [m]; math.inf for deep water
    height : float
        Crest to trough [m]
    wavelength : float | None
        [m]; give this or the period
    period : float | None
        [s], measured in the frame `current` names
    current : str
        'eulerian' (no mean velocity at the bed) or 'stokes' (no mean mass flux)
    modes : int
        Positive Fourier modes; steep and long waves need more (the solve raises if too few)
    gravity : float
        [m/s^2]
    tolerance : float
        Convergence of the dimensionless surface

    Returns:
    --------
    SteadyWave

    Raises:
    -------
    InvalidInputError : If the inputs are out of range.
    ConvergenceFailureError : If the wave is too high to compute or the period cannot be met.

    '''

    if (wavelength is None) == (period is None):
        raise InvalidInputError('Give the wavelength or the period, not both.', parameterName = 'wavelength',
                                value = (wavelength, period), validRange = 'one of the two')
    if current not in ('eulerian', 'stokes'):
        raise InvalidInputError(f'Unknown current {current!r}.', parameterName = 'current', value = current,
                                validRange = "'eulerian' or 'stokes'")
    if not (height > 0.0 and depth > 0.0):
        raise InvalidInputError('Height and depth must be positive.', parameterName = 'height', value = (height, depth),
                                validRange = '> 0')

    def build(k: float, guess: np.ndarray | None = None) -> SteadyWave:
        kd = k * depth
        solution = solveConformal(kd, 0.5 * k * height, modes = modes, tolerance = tolerance, guess = guess)
        lengthScale = 1.0 / k if solution.deep else depth
        speedScale = math.sqrt(gravity * lengthScale)
        celerityE, celerityS = solution.celerityEulerian * speedScale, solution.celerityStokes * speedScale
        celerity = celerityE if current == 'eulerian' else celerityS
        nodes = solution.upsilon + solution.delta
        return SteadyWave(depth = depth, height = height, wavenumber = k, wavelength = 2.0 * math.pi / k, current = current,
                          celerityEulerian = celerityE, celerityStokes = celerityS, celerity = celerity,
                          period = 2.0 * math.pi / k / celerity, bernoulli = solution.bernoulli * speedScale**2,
                          crest = float(nodes[0]) * lengthScale, trough = float(nodes[modes]) * lengthScale,
                          solution = solution, lengthScale = lengthScale, speedScale = speedScale, gravity = gravity)

    if wavelength is not None:
        return build(2.0 * math.pi / wavelength)

    # The period fixes k through the celerity: secant iterations from linear dispersion, the
    # second guess scaled as the period goes between k^-1/2 (deep) and k^-1 (shallow)
    first = float(dispersionWavenumber(2.0 * math.pi / period, depth if np.isfinite(depth) else 1e6, gravity))
    waveA = build(first)
    waveB = build(first * (waveA.period / period)**1.5)
    for _ in range(40):
        if abs(waveB.period / period - 1.0) < 1e-12:
            return waveB
        slope = (waveB.period - waveA.period) / (waveB.wavenumber - waveA.wavenumber)
        nextK = waveB.wavenumber - (waveB.period - period) / slope
        waveA, waveB = waveB, build(nextK)
    raise ConvergenceFailureError(f'No wavelength gives the period {period} s at height {height} m.', iterations = 40,
                                  tolerance = 1e-12, residual = abs(waveB.period / period - 1.0))
