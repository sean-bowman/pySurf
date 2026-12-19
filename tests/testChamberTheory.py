# -- Tests: Chamber Theory -- #

'''

Porter's (2025) linear theory of a pneumatic chamber behind a thin lip (`chamberTheory`): his Table 1,
the formulation's identities, the low-frequency limit, a sample of his figure 5, and the pieces
(wavenumbers, efficiency, input checks). The full comparison with his figures 2 to 5 is
validation/bemGenerators/chamberTheoryChecks.py.

Sean Bowman [12/18/2026]

'''

import json
import math
from pathlib import Path

import numpy as np
import pytest

from pysurf.chamberTheory import chamberCoefficients, evanescentWavenumbers, progressiveWavenumber
from pysurf.errors import InvalidInputError

reference = json.loads((Path(__file__).resolve().parents[1] / 'validation' / 'bemGenerators' / 'reference'
                        / 'porter2025.json').read_text(encoding = 'utf-8'))

@pytest.mark.parametrize('terms', [0, 1, 2])
def testTable1IsReproduced(terms: int) -> None:
    table = reference['table1']
    result = chamberCoefficients(math.tanh(table['kh']), table['chamberLength'], table['lipDraft'], terms = terms)
    assert result.wavenumber == pytest.approx(1.0, abs = 1e-14)
    for value, printed in ((result.scatteredFlux, table['scatteredFluxS'][str(terms)]),
                           (result.radiatedFlux, table['radiatedFluxS'][str(terms)])):
        assert abs(value.real - printed[0]) <= 1e-3 and abs(value.imag - printed[1]) <= 1e-3

def testTheGalerkinSolutionConvergesByTwoTerms() -> None:
    two = chamberCoefficients(0.761594, 1.0, 0.5, terms = 2)
    six = chamberCoefficients(0.761594, 1.0, 0.5, terms = 6)
    assert abs(two.radiatedFlux - six.radiatedFlux) <= 1e-5 and abs(two.scatteredFlux - six.scatteredFlux) <= 1e-5

@pytest.mark.parametrize('frequency, length, draft', [(0.3, 0.125, 0.5), (1.5, 0.696, 0.25), (2.8, 0.25, 0.696)])
def testTheFormulationsIdentitiesHold(frequency: float, length: float, draft: float) -> None:
    result = chamberCoefficients(frequency, length, draft)
    kh = result.wavenumber
    khN0 = kh * 0.5 * (1.0 + math.sinh(2.0 * kh) / (2.0 * kh)) / math.cosh(kh) ** 2
    assert abs(result.scatterReflection) == pytest.approx(1.0, abs = 1e-12)
    assert result.scatteredFlux == pytest.approx(2j * khN0 * result.radiatedAmplitude, rel = 1e-12)
    assert result.damping == pytest.approx(khN0 * abs(result.radiatedAmplitude) ** 2, rel = 1e-12)

def testTheScatteredFluxTendsToTwiceTheIncidentAtLowFrequency() -> None:
    for length in (0.125, 1.0):
        assert chamberCoefficients(0.01, length, 0.5).normalizedScatteredFlux == pytest.approx(2.0, rel = 0.01)

def testEfficiencyPeaksAtItsMaximumAndCapturesEverythingAtTheConjugate() -> None:
    result = chamberCoefficients(1.2, 0.696, 0.25)
    damping, added = result.damping, result.addedTerm
    best = math.hypot(damping, added)
    assert result.efficiency(best) == pytest.approx(result.maximumEfficiency(), abs = 1e-12)
    assert result.efficiency(best * 1.1) < result.maximumEfficiency() > result.efficiency(best * 0.9)
    assert result.efficiency(damping - 1j * added) == pytest.approx(1.0, abs = 1e-12)
    # The power the turbine takes, |p_i|^2 Re(Lambda) / (kh N_0) (eq. 31), is the same efficiency
    turbine = result.turbineParameter(1.0, 0.035)
    khN0 = result.wavenumber * 0.5 * (1.0 + math.sinh(2.0 * result.wavenumber) / (2.0 * result.wavenumber)) \
        / math.cosh(result.wavenumber) ** 2
    assert abs(result.chamberPressure(turbine)) ** 2 * turbine.real / khN0 == pytest.approx(result.efficiency(turbine), rel = 1e-10)
    assert 1.0 - abs(result.reflection(turbine)) ** 2 == pytest.approx(result.efficiency(turbine), rel = 1e-10)

def testASampleOfFigure5IsReproduced() -> None:
    curve = reference['figure5']['curves']['1.0']
    kh, traced = np.array(curve[0])[::8], np.array(curve[1])[::8]
    theory = []
    for value in kh:
        result = chamberCoefficients(value, 0.696, 0.25)
        theory.append(result.efficiency(result.turbineParameter(1.0, 0.35)))
    assert np.median(np.abs(np.array(theory) - traced)) <= 0.005

@pytest.mark.parametrize('depth', [0.05, 0.76, 3.5])
def testTheWavenumbersSolveTheirDispersionRelations(depth: float) -> None:
    k = progressiveWavenumber(depth)
    assert k * math.tanh(k * depth) == pytest.approx(1.0, abs = 1e-13)
    modes = evanescentWavenumbers(depth, 500)
    assert np.allclose(modes * np.tan(modes * depth), -1.0, atol = 1e-9)
    n = np.arange(1, 501)
    assert np.all(modes * depth > (n - 0.5) * math.pi) and np.all(modes * depth < n * math.pi)

@pytest.mark.parametrize('arguments', [(0.0, 1.0, 0.5), (1.0, 0.0, 0.5), (1.0, 1.0, 0.0), (1.0, 1.0, 1.0)])
def testBadInputsAreRefused(arguments: tuple) -> None:
    with pytest.raises(InvalidInputError):
        chamberCoefficients(*arguments)
