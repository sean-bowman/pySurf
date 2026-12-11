# -- Validation: Exact Linear Reflection from Blenkinsopp and Chaplin's Reef -- #

'''

Linear water-wave theory at normal incidence over a bed of flat steps: in each step the potential
is a sum of the propagating mode and M evanescent modes travelling both ways (Rey 1992; Massel
1993). At each step face the pressure is continuous over the shallower water column (projected on
the shallow side's modes), and the horizontal velocity is continuous there and zero on the face
(projected on the deep side's modes). The global system is sparse and banded.

The reference for the SGN train's reflection before breaking: Blenkinsopp and Chaplin's (2008) reef
at 0.6 Hz, with the model's 2:1 back and with the flume's vertical drop, at hc 62, 77 and 92 mm.
Checks: a single step against the long-wave limit (1 - sqrt(h2/h1)) / (1 + sqrt(h2/h1)) as k h
goes to zero, and the energy flux balance |R|^2 + |T|^2 c_g2 / c_g1 = 1; the reef in 40 to 160
face steps and 10 to 30 modes.

    python linearReflection.py

Writes results/linearReflection.json.

References:
Rey, V. (1992) -- Propagation and local behaviour of normally incident gravity waves over varying
    topography, Eur. J. Mech. B/Fluids 11(2), 213-232.
Massel, S.R. (1993) -- Extended refraction-diffraction equation for surface waves, Coastal Eng. 19,
    97-126.

Sean Bowman [12/11/2026]

'''

import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

g = 9.81

def wavenumbers(omega: float, depth: float, modes: int) -> np.ndarray:
    '''Propagating k (real) then evanescent i kappa_m, m = 1..modes, for omega^2 = g k tanh(k h).'''
    nu = omega**2 / g
    k0 = brentq(lambda k: k * math.tanh(k * depth) - nu, 1e-12, max(10.0 * nu, 10.0 / depth) + 50.0)
    values = [complex(k0)]
    for m in range(1, modes + 1):
        # kappa tan(kappa h) = -nu, kappa in ((m - 1/2) pi / h, m pi / h)
        low, high = (m - 0.5) * math.pi / depth + 1e-12, m * math.pi / depth - 1e-12
        kappa = brentq(lambda q: q * math.tan(q * depth) + nu, low, high)
        values.append(1j * kappa)
    return np.array(values)

def overlap(kA: np.ndarray, hA: float, kB: np.ndarray, hB: float, hMin: float, nodes: np.ndarray, weights: np.ndarray) -> np.ndarray:
    '''Matrix of the integrals over -hMin < z < 0 of cosh(kA_m (z + hA)) cosh(kB_n (z + hB)).'''
    z = 0.5 * hMin * (nodes - 1.0)
    w = 0.5 * hMin * weights
    fA = np.cosh(np.outer(kA, z + hA))
    fB = np.cosh(np.outer(kB, z + hB))
    return (fA * w) @ fB.T

def reflection(depths: list, widths: list, omega: float, modes: int = 20) -> tuple:

    '''

    Reflection and transmission coefficients of a stepped bed: depths[0] seaward, depths[-1]
    shoreward, widths of the interior steps. Returns (|R|, |T| scaled by energy flux, R, T).

    '''

    nodes, weights = np.polynomial.legendre.leggauss(160)
    regions = len(depths)
    k = [wavenumbers(omega, h, modes) for h in depths]
    M = modes + 1
    # Unknowns: region 0 b (M), interior regions a and b (2M each), last region a (M)
    def index(region: int, kind: str, m: int) -> int:
        if region == 0:
            return m
        if region == regions - 1:
            return M + 2 * M * (regions - 2) + m
        return M + 2 * M * (region - 1) + (0 if kind == 'a' else M) + m
    size = M + 2 * M * (regions - 2) + M
    A = lil_matrix((size, size), dtype = complex)
    rhs = np.zeros(size, dtype = complex)
    row = 0
    for j in range(regions - 1):
        L, R = j, j + 1
        hL, hR = depths[L], depths[R]
        kL, kR = k[L], k[R]
        # Phase factors at the interface: region L's a decays from its left end, b is 1 at its right
        # end; region R's a is 1 at its left end, b decays from its right end
        widthL = widths[L - 1] if 0 < L < regions - 1 else None
        widthR = widths[R - 1] if 0 < R < regions - 1 else None
        aL = np.exp(1j * kL * widthL) if widthL is not None else None   # region L's a at its right end
        bR = np.exp(1j * kR * widthR) if widthR is not None else None   # region R's b at its left end
        shallow, deep = (L, R) if hL <= hR else (R, L)
        hMin, hMax = min(hL, hR), max(hL, hR)
        kS, kD = k[shallow], k[deep]
        hS, hD = depths[shallow], depths[deep]
        # Pressure: project on the shallow side's modes over hMin
        PL = overlap(kL, hL, kS, hS, hMin, nodes, weights)   # (M_L, M_S)
        PR = overlap(kR, hR, kS, hS, hMin, nodes, weights)
        # Velocity: project on the deep side's modes; over hMin for the shallow side, hMax for the deep
        VL = overlap(kL, hL, kD, hD, hL if L == deep else hMin, nodes, weights)
        VR = overlap(kR, hR, kD, hD, hR if R == deep else hMin, nodes, weights)
        for n in range(M):
            # phi_L = phi_R
            for m in range(M):
                if L == 0:
                    if m == 0:
                        rhs[row] -= PL[0, n]          # incident, amplitude 1 at the first interface
                    A[row, index(L, 'b', m)] += PL[m, n]
                else:
                    A[row, index(L, 'a', m)] += PL[m, n] * aL[m]
                    A[row, index(L, 'b', m)] += PL[m, n]
                if R == regions - 1:
                    A[row, index(R, 'a', m)] -= PR[m, n]
                else:
                    A[row, index(R, 'a', m)] -= PR[m, n]
                    A[row, index(R, 'b', m)] -= PR[m, n] * bR[m]
            row += 1
        for n in range(M):
            # u_L = u_R, with u = d phi / dx: a-terms carry i k, b-terms -i k
            for m in range(M):
                if L == 0:
                    if m == 0:
                        rhs[row] -= 1j * kL[0] * VL[0, n]
                    A[row, index(L, 'b', m)] += -1j * kL[m] * VL[m, n]
                else:
                    A[row, index(L, 'a', m)] += 1j * kL[m] * VL[m, n] * aL[m]
                    A[row, index(L, 'b', m)] += -1j * kL[m] * VL[m, n]
                if R == regions - 1:
                    A[row, index(R, 'a', m)] -= 1j * kR[m] * VR[m, n]
                else:
                    A[row, index(R, 'a', m)] -= 1j * kR[m] * VR[m, n]
                    A[row, index(R, 'b', m)] -= -1j * kR[m] * VR[m, n] * bR[m]
            row += 1
    solution = spsolve(A.tocsc(), rhs)
    # Surface amplitudes: eta ~ phi at z = 0 times i omega / g, so ratios use cosh(k h)
    k0In, k0Out = k[0][0].real, k[-1][0].real
    R = solution[index(0, 'b', 0)]
    T = solution[index(regions - 1, 'a', 0)]
    etaR = abs(R) * math.cosh(k0In * depths[0]) / math.cosh(k0In * depths[0])
    etaT = abs(T) * math.cosh(k0Out * depths[-1]) / math.cosh(k0In * depths[0])
    return etaR, etaT, R, T

def reefSteps(crestDepth: float, reefHeight: float = 0.618, faceSlope: float = 0.1, backSlope: float | None = 2.0,
              faceSteps: int = 80, backSteps: int = 8) -> tuple:
    '''Depths and widths of the stepped reef: the face, then the back at backSlope (None: a vertical drop).'''
    d = crestDepth + reefHeight
    faceLength = reefHeight / faceSlope
    edges = np.linspace(0.0, faceLength, faceSteps + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    depths = list(d - faceSlope * centres)
    widths = list(np.diff(edges))
    if backSlope is not None:
        backLength = reefHeight / backSlope
        edges = np.linspace(0.0, backLength, backSteps + 1)
        centres = 0.5 * (edges[:-1] + edges[1:])
        depths += list(crestDepth + backSlope * centres)
        widths += list(np.diff(edges))
    return [d] + depths + [d], widths

results = Path(__file__).resolve().parent / 'results'

def stepChecks(omega: float) -> list[dict]:

    '''A single step from 1 to 0.25 m at omega and at a long-wave omega.'''

    checks = []
    for h1, h2, frequency in ((1.0, 0.25, omega), (1.0, 0.25, 0.05)):
        etaR, etaT, _, _ = reflection([h1, h2], [], frequency, modes = 20)
        k1 = wavenumbers(frequency, h1, 0)[0].real
        k2 = wavenumbers(frequency, h2, 0)[0].real
        n1 = 0.5 * (1.0 + 2.0 * k1 * h1 / math.sinh(2.0 * k1 * h1))
        n2 = 0.5 * (1.0 + 2.0 * k2 * h2 / math.sinh(2.0 * k2 * h2))
        groupRatio = (n2 * frequency / k2) / (n1 * frequency / k1)
        checks.append({'h1': h1, 'h2': h2, 'omega': frequency, 'k1h1': k1 * h1, 'R': etaR,
                       'longWaveR': (1.0 - math.sqrt(h2 / h1)) / (1.0 + math.sqrt(h2 / h1)),
                       'energyFlux': etaR**2 + etaT**2 * groupRatio})

    return checks

if __name__ == '__main__':
    omega = 2.0 * math.pi * 0.6
    record = {'frequency_Hz': 0.6, 'steps': stepChecks(omega), 'reef': []}
    for check in record['steps']:
        print(f"step {check['h1']} -> {check['h2']} m, k1 h1 {check['k1h1']:.4f}: R {check['R']:.4f} "
              f"(long wave {check['longWaveR']:.4f}), energy flux {check['energyFlux']:.6f}")
    for crest in (0.062, 0.077, 0.092):
        for faceSteps, modes in ((40, 10), (80, 20), (160, 30)):
            depths, widths = reefSteps(crest, faceSteps = faceSteps, backSteps = max(4, faceSteps // 10))
            etaR, etaT, _, _ = reflection(depths, widths, omega, modes)
            record['reef'].append({'crestDepth_mm': round(1000 * crest), 'back': '2:1', 'faceSteps': faceSteps,
                                   'modes': modes, 'Kr': etaR, 'Kt': etaT})
            print(f'hc {1000 * crest:.0f} mm, 2:1 back, {faceSteps} face steps, {modes} modes: Kr {etaR:.4f}, Kt {etaT:.4f}')
        depths, widths = reefSteps(crest, backSlope = None, faceSteps = 160)
        etaR, etaT, _, _ = reflection(depths, widths, omega, 30)
        record['reef'].append({'crestDepth_mm': round(1000 * crest), 'back': 'vertical', 'faceSteps': 160,
                               'modes': 30, 'Kr': etaR, 'Kt': etaT})
        print(f'hc {1000 * crest:.0f} mm, vertical back: Kr {etaR:.4f}, Kt {etaT:.4f}')
    results.mkdir(exist_ok = True)
    (results / 'linearReflection.json').write_text(json.dumps(record, indent = 1), encoding = 'utf-8')
