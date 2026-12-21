# -- pySurf: Chamber Theory -- #

'''

Linear theory of a pneumatic chamber in two dimensions: a chamber of length a between a thin lip of
draft b and a back wall, in water of depth h, with air above the chamber's surface at an oscillating
pressure (an oscillating water column). Porter (2025) revisits and corrects Evans and Porter (1995);
this module follows his gap formulation.

The lip stands at x = 0 and the back wall at x = a; waves come from x = -infinity. Lengths are scaled
by K = omega^2 / g, so the progressive wavenumber k solves k tanh(kh) = 1 and the evanescent ones k_n
solve k_n tan(k_n h) = -1. The potential splits into a scattering part, the incident wave on the
chamber with no pressure in it, and a radiation part, the chamber's air at unit pressure with no
wave coming in:

    R^S     the scattering reflection, |R^S| = 1 with no power taken
    q^S     the flux through the chamber's surface in the scattering problem
    A^R     the amplitude of the wave the chamber's pressure sends out
    q^R     the flux in the radiation problem; i q^R = B + iD, B the radiation damping

with the chamber's flux and pressure scaled as Q = Re{(-igA/omega) q e^(-i omega t)} and P_i - P_a =
Re{rho g A p_i e^(-i omega t)} for an incident wave of amplitude A. A turbine passing Q = lambda_1 (P_i -
P_a) + lambda_2 dP_i/dt, lambda_2 = V_0 / (rho_a c_a^2) for air of volume V_0 per unit width, sets
q = i Lambda p_i with

    Lambda = rho omega lambda_1 - i rho omega^2 lambda_2 = (Ka)^(1/2) lambda_1~ - i Ka lambda_2~,
    lambda_1~ = rho (g/a)^(1/2) lambda_1,    lambda_2~ = rho g H_0 / (rho_a c_a^2),  H_0 = V_0 / a

(Porter's eqs. 20, 139 to 142). Then (eqs. 64, 73, 75)

    p_i = -i q^S / (Lambda + i q^R),    E = 1 - |Lambda - B + iD|^2 / |Lambda + B + iD|^2,
    E_max = 2B / (B + (D^2 + B^2)^(1/2)) over real Lambda.

The flux under the lip, U(z) on -h < z < -b, solves an integral equation whose kernel is a sum over
the evanescent modes; Galerkin's method with Chebyshev weights that carry the inverse square root at
the lip's edge reduces it to a few unknowns (eqs. 76 to 84):

    K_pq = 4 sum_n (1 + coth k_n a) J_2p(k_n (h - b)) J_2q(k_n (h - b)) / (2 k_n h + sin 2 k_n h)

with right-hand sides delta_q0 and sech(kh) (-1)^q I_2q(k (h - b)), giving the symmetric 2 x 2 matrix S
and from it every coefficient (eqs. 56, 59, 61, 63). The sum's terms fall as 1/n^2, so it is taken
over `modes` terms and the tail removed by Richardson extrapolation from half as many.

Validation status (2026-12-18): checked against Porter's paper (validation/bemGenerators/
chamberTheoryChecks.py, tests/testChamberTheory.py; criteria set before the theory was run), and
fails as set on one figure:

    Table 1         q^S and q^R within 4.1e-5 of his values at P = 0, 1 and 2 (bound 1e-3; the residual
                    is the truncation of his 16000-term sums, whose tail is removed here); P = 2 within
                    6e-10 of P = 6
    identities      |R^S| = 1, q^S = 2i kh N_0 A^R and B = kh N_0 |A^R|^2 within 4e-16
    low frequency   |q^S/q^I| 2.004 to 2.008 at Kh = 0.01, against his limit of 2 (bound 1 percent)
    figure 2        the four chambers' |q^S/q^I| within a median of 0.002 of the traced curves, peaks
                    within 0.5 percent
    figures 4, 5    every curve of E within a median of 2e-4 of the traced curves
    figure 3        FAILS AS SET: its curves stand 0.02 to 0.05 off. With lambda_1~ scaled by (g/h)^(1/2)
                    in place of (g/a)^(1/2), a factor (h/a)^(1/2) = 1.199 on Lambda (a one-parameter fit
                    gives 1.1975), all six agree within a median of 1.6e-4: the figure was drawn with
                    that scaling, not eq. 140's, which figures 4 and 5 follow.

The figures' geometry is figure 3's caption, a/h = 0.696 and b/h = 0.25 (E_max within a median of 1.4e-4
of figure 5's; the other caption's geometry sits 0.35 off), so figures 4 and 5's captions exchange a
and b. The theory is linear and inviscid; it is checked against Porter's computation, not against an
experiment.

References:
-----------
Porter, R. (2025) -- Hydrodynamic characteristics of an oscillating water column device - revisited,
    University of Bristol, 26 September 2025.
Evans, D.V. & Porter, R. (1995) -- Hydrodynamic characteristics of an oscillating water column
    device, Applied Ocean Research 17(3), 155-164.

Sean Bowman [12/18/2026]

'''

# Standard library imports
from __future__ import annotations

import math
from dataclasses import dataclass

# Third-party imports
import numpy as np
from scipy.optimize import brentq
from scipy.special import iv, jv

# Local imports
from pysurf.errors import InvalidInputError

#----------------------------------------------------------------------#
# -- Wavenumbers -- #
#----------------------------------------------------------------------#

def progressiveWavenumber(depth: float) -> float:
    '''k, with lengths scaled by K: k tanh(k h) = 1 for the scaled depth h = Kh.'''
    if depth <= 0.0:
        raise InvalidInputError('The depth must be positive.', parameterName = 'depth', value = depth, validRange = '> 0')
    # k tanh(kh) runs from 0 to infinity; k = 1 / tanh(h) bounds the root from below and 1 + 1/h from above
    return brentq(lambda k: k * math.tanh(k * depth) - 1.0, 1e-12, 1.0 + 1.0 / depth + 1.0 / math.sqrt(depth),
                  xtol = 1e-15, rtol = 4.0 * np.finfo(float).eps)

def evanescentWavenumbers(depth: float, count: int) -> np.ndarray:

    '''

    k_n, n = 1 to `count`, with lengths scaled by K: k_n tan(k_n h) = -1, k_n h in ((n - 1/2) pi, n pi).
    The fixed point k h = n pi - arctan(1 / k) contracts (its slope is under h / (pi^2 + h^2)), so it
    runs to rounding for every mode at once.

    '''

    multiples = math.pi * np.arange(1, count + 1, dtype = float)
    wavenumbers = multiples / depth
    for _ in range(200):
        updated = (multiples - np.arctan(1.0 / wavenumbers)) / depth
        if np.max(np.abs(updated - wavenumbers) / updated) < 1e-15:
            return updated
        wavenumbers = updated
    return wavenumbers

#----------------------------------------------------------------------#
# -- Coefficients -- #
#----------------------------------------------------------------------#

@dataclass
class ChamberCoefficients:

    '''

    The chamber's linear hydrodynamic coefficients at one frequency, lengths scaled by K. See the module
    docstring for each one's meaning.

    '''

    frequency: float               # Kh
    chamberLength: float           # a / h
    lipDraft: float                # b / h
    wavenumber: float              # kh
    sMatrix: np.ndarray            # S, 2 x 2, real and symmetric
    scatterReflection: complex     # R^S
    scatteredFlux: complex         # q^S
    radiatedAmplitude: complex     # A^R
    radiatedFlux: complex          # q^R

    @property
    def damping(self) -> float:
        '''B, the radiation damping: the real part of i q^R.'''
        return float((1j * self.radiatedFlux).real)

    @property
    def addedTerm(self) -> float:
        '''D, the imaginary part of i q^R.'''
        return float((1j * self.radiatedFlux).imag)

    @property
    def normalizedScatteredFlux(self) -> float:
        '''|q^S / q^I| = |q^S| / (Ka), Porter's figure 2.'''
        return abs(self.scatteredFlux) / (self.chamberLength * self.frequency)

    def chamberPressure(self, turbine: complex) -> complex:
        '''p_i, the chamber's pressure over rho g A, for a turbine parameter Lambda (eq. 64).'''
        return -1j * self.scatteredFlux / (turbine + 1j * self.radiatedFlux)

    def reflection(self, turbine: complex) -> complex:
        '''R = R^S + p_i A^R, the wave sent back with the turbine working (eq. 41).'''
        return self.scatterReflection + self.chamberPressure(turbine) * self.radiatedAmplitude

    def efficiency(self, turbine: complex) -> float:
        '''E, the share of the incident wave's power the turbine takes, for a turbine parameter Lambda (eq. 73).'''
        damping, added = self.damping, self.addedTerm
        return float(1.0 - abs(turbine - damping + 1j * added) ** 2 / abs(turbine + damping + 1j * added) ** 2)

    def maximumEfficiency(self) -> float:
        '''E_max, the most a real Lambda takes, at Lambda = (D^2 + B^2)^(1/2) (eq. 75).'''
        damping = self.damping
        return float(2.0 * damping / (damping + math.hypot(self.addedTerm, damping)))

    def turbineParameter(self, flowTerm: float, compressibility: float = 0.0) -> complex:
        '''Lambda = (Ka)^(1/2) lambda_1~ - i Ka lambda_2~ (eq. 139).'''
        scaledLength = self.chamberLength * self.frequency
        return math.sqrt(scaledLength) * flowTerm - 1j * scaledLength * compressibility

def galerkinMatrices(depth: float, length: float, draft: float, wavenumber: float, evanescent: np.ndarray,
                     terms: int) -> tuple[np.ndarray, np.ndarray]:

    '''

    Porter's Galerkin system for the gap under the lip (eqs. 78 to 83), lengths scaled by K: the
    matrix K_pq summed over the evanescent modes given, and the right-hand sides F^(1) and F^(2) as
    the two columns of an array.

    '''

    gap = depth - draft
    orders = 2 * np.arange(terms + 1)
    bessel = jv(orders[:, None], evanescent[None, :] * gap)                        # (P + 1, N)
    # (1 + coth k_n a) / (2 k_n h + sin 2 k_n h); tanh tends to 1 without overflow for large k_n a
    weight = (1.0 + 1.0 / np.tanh(evanescent * length)) / (2.0 * evanescent * depth + np.sin(2.0 * evanescent * depth))
    kernel = 4.0 * (bessel * weight[None, :]) @ bessel.T
    rightHandSide = np.zeros((terms + 1, 2))
    rightHandSide[0, 0] = 1.0
    rightHandSide[:, 1] = (-1.0) ** np.arange(terms + 1) * iv(orders, wavenumber * gap) / math.cosh(wavenumber * depth)
    return kernel, rightHandSide

def chamberCoefficients(frequency: float, chamberLength: float, lipDraft: float, terms: int = 4,
                        modes: int = 4000) -> ChamberCoefficients:

    '''

    The chamber's coefficients at a frequency Kh, for a chamber a / h long behind a lip of draft b / h.

    Parameters:
    -----------
    frequency : float
        Kh = omega^2 h / g
    chamberLength : float
        a / h
    lipDraft : float
        b / h, between 0 and 1
    terms : int
        P, the Galerkin truncation: P + 1 Chebyshev weights
    modes : int
        Evanescent modes in the kernel's sum; the sum's 1/n tail is removed by Richardson extrapolation
        from the first half

    Returns:
    --------
    ChamberCoefficients : R^S, q^S, A^R and q^R, and S

    Raises:
    -------
    InvalidInputError : For a frequency or chamber length that is not positive, a draft outside 0 to 1,
        or Ka at a multiple of pi, where the chamber's sloshing mode is undamped by the formulation.

    '''

    if frequency <= 0.0 or chamberLength <= 0.0:
        raise InvalidInputError('The frequency and chamber length must be positive.', parameterName = 'frequency',
                                value = (frequency, chamberLength), validRange = '> 0')
    if not 0.0 < lipDraft < 1.0:
        raise InvalidInputError("The lip's draft lies between the surface and the bed.", parameterName = 'lipDraft',
                                value = lipDraft, validRange = '0 < b/h < 1')
    depth, length, draft = frequency, chamberLength * frequency, lipDraft * frequency
    wavenumber = progressiveWavenumber(depth)
    if abs(math.sin(wavenumber * length)) < 1e-9:
        raise InvalidInputError('ka lies at a multiple of pi, where cot(ka) is unbounded.', parameterName = 'chamberLength',
                                value = chamberLength)
    evanescent = evanescentWavenumbers(depth, modes)
    half = modes // 2
    kernelFull, rightHandSide = galerkinMatrices(depth, length, draft, wavenumber, evanescent, terms)
    kernelHalf, _ = galerkinMatrices(depth, length, draft, wavenumber, evanescent[:half], terms)
    # The sum's tail falls as 1/N, so twice the full sum less the half sum removes its leading term
    kernel = 2.0 * kernelFull - kernelHalf
    coefficients = np.linalg.solve(kernel, rightHandSide)                         # alpha^(i) as columns
    normalization = wavenumber * depth * 0.5 * (1.0 + math.sinh(2.0 * wavenumber * depth) / (2.0 * wavenumber * depth)) \
        / math.cosh(wavenumber * depth) ** 2                                       # kh N_0
    sMatrix = coefficients.T @ rightHandSide / normalization                       # S_ij = sum_p alpha_p^(i) F_p^(j)
    sMatrix = 0.5 * (sMatrix + sMatrix.T)
    cotangent = 1.0 / math.tan(wavenumber * length)
    s11, s12, s22 = sMatrix[0, 0], sMatrix[0, 1], sMatrix[1, 1]
    denominator = s22 + 1j * (s22 * cotangent - 1.0)
    return ChamberCoefficients(
        frequency = frequency, chamberLength = chamberLength, lipDraft = lipDraft, wavenumber = wavenumber * depth,
        sMatrix = sMatrix,
        scatterReflection = complex(-(s22 - 1j * (s22 * cotangent - 1.0)) / denominator),
        scatteredFlux = complex(2j * normalization * s12 / denominator),
        radiatedAmplitude = complex(s12 / denominator),
        radiatedFlux = complex(normalization * ((1j * cotangent + 1.0) * (s11 * s22 - s12 * s12) - 1j * s11) / denominator))
