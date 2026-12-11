# -- pySurf: Water Property Tests -- #

'''

Checks of `constants.Water` and its formulas against independent references (roadmap item 27).

The pure water density (CIPM, Tanaka et al. 2001) against NIST's IAPWS-95 values at 0.101325 MPa
from 0.01 to 40.01 degC, within 1e-5. The IAPWS 2008 viscosity against R12-08's check values,
within 1e-8, and the pure water viscosity at the CIPM density against NIST's, within 1e-4. The
surface tension against IAPWS G14-19's check values, within 1e-8, and R1-76's table to its
rounding. The seawater density against TEOS-10 (the gsw package) from 0 to 42 g/kg and 0 to 40
degC, within the 0.14 percent Sharqawy et al. state. The seawater viscosity, a cross-check, against
Isdale et al.'s own correlation within the sum of the two stated accuracies, 2.5 percent. At 20 degC
fresh water reads the constants the models default to.

The water carried to the models: a laminar sheet on the SGN smooth bed slows at the closed-form rate
of its water's viscosity; the surface model sets that viscosity, the particle model its reference
density and, under the turbulence closure, its viscosity; the continuations take the overturning
wave's water, and a 3D run records its water in its checkpoint only when given one. Without a water
every model keeps the constants it had.

Sean Bowman [12/11/2026]

'''

import numpy as np
import pytest

from pysurf import constants
from pysurf.constants import Water, iapwsViscosity, pureWaterDensity, pureWaterSurfaceTension
from pysurf.errors import InvalidInputError

# NIST Chemistry WebBook, water at 0.101325 MPa: t [degC], density [kg/m^3], viscosity [uPa s]
nistWater = [(0.01, 999.8438, 1791.132), (5.01, 999.9665, 1517.694), (10.01, 999.7016, 1305.524),
             (15.01, 999.1011, 1137.266), (20.01, 998.2051, 1001.351), (25.01, 997.0451, 889.8197),
             (30.01, 995.6464, 797.0521), (35.01, 994.0299, 718.9820), (40.01, 992.2125, 652.6060)]

@pytest.mark.parametrize('temperature, density, viscosity', nistWater)
def testPureWaterMatchesNist(temperature, density, viscosity):

    rho = pureWaterDensity(temperature)

    assert rho == pytest.approx(density, rel = 1e-5)
    assert iapwsViscosity(temperature + 273.15, rho) == pytest.approx(viscosity * 1e-6, rel = 1e-4)

@pytest.mark.parametrize('temperature, density, viscosity', [(298.15, 998.0, 889.735100), (298.15, 1200.0, 1437.649467),
                                                             (373.15, 1000.0, 307.883622)])
def testTheViscosityFormulationMatchesItsCheckValues(temperature, density, viscosity):

    assert iapwsViscosity(temperature, density) == pytest.approx(viscosity * 1e-6, rel = 1e-8)

# IAPWS G14-19 Table 2: S [g/kg], t [degC], sigma_w and sigma [mN/m]
seawaterSurface = [(35, -20, 78.321498330, 79.225179610), (35, 25, 71.972205230, 73.068674787),
                   (35, 80, 62.672854967, 63.910806802), (60, 25, 71.972205230, 73.851867328),
                   (60, 80, 62.672854967, 64.795058112), (120, 20, 72.736140422, 76.432940211),
                   (120, 80, 62.672854967, 66.917261258)]

@pytest.mark.parametrize('salinity, temperature, pure, sea', seawaterSurface)
def testTheSurfaceTensionMatchesTheIapwsCheckValues(salinity, temperature, pure, sea):

    a1, a2 = constants.seawaterSurfaceTension
    sigma = pureWaterSurfaceTension(temperature)

    assert sigma == pytest.approx(pure * 1e-3, rel = 1e-8)
    assert sigma * (1.0 + a1 * salinity + a2 * salinity * temperature) == pytest.approx(sea * 1e-3, rel = 1e-8)

def testThePureWaterSurfaceTensionMatchesTheIapwsTable():

    # R1-76 Table 1, the calculated column [mN/m]
    table = {0.01: 75.65, 5: 74.94, 10: 74.22, 15: 73.49, 20: 72.74, 25: 71.97, 30: 71.19, 35: 70.40, 40: 69.60}
    for temperature, sigma in table.items():
        assert Water(temperature).surfaceTension * 1e3 == pytest.approx(sigma, abs = 0.005)

def testSeawaterDensityMatchesTeos10():

    gsw = pytest.importorskip('gsw')
    # Every 5 degC and 5 g/kg to the top of Water's range; the largest difference, 0.057 percent, is at 42 g/kg
    # and 35 degC
    for salinity in (0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 42.0):
        for temperature in (0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0):
            reference = gsw.rho(salinity, gsw.CT_from_t(salinity, temperature, 0.0), 0.0)
            assert Water(temperature, salinity).density == pytest.approx(reference, rel = 0.0014)

def testSeawaterViscosityCrossChecksIsdale():

    '''Isdale et al.'s eq. 20 (Sharqawy et al. 2010, Table 5) on the same pure water: a cross-check of two fits.'''

    for salinity in (10.0, 20.0, 30.0, 35.0, 40.0, 42.0):
        for temperature in (10.0, 20.0, 30.0, 40.0):
            pure = Water(temperature).dynamicViscosity
            a = 1.474e-3 + 1.5e-5 * temperature - 3.927e-8 * temperature**2
            b = 1.073e-5 - 8.5e-8 * temperature + 2.230e-10 * temperature**2
            isdale = pure * (1.0 + a * salinity + b * salinity**2)
            assert Water(temperature, salinity).dynamicViscosity == pytest.approx(isdale, rel = 0.025)

def testFreshWaterAtTwentyDegreesReadsTheModelsConstants():

    water = Water()

    assert water.density == pytest.approx(constants.freshwaterDensity, rel = 1e-5)
    assert water.kinematicViscosity == pytest.approx(constants.freshwaterKinematicViscosity, rel = 1e-4)
    assert water.dynamicViscosity == pytest.approx(1.0016e-3, rel = 1e-4)
    # Salt makes water denser, more viscous and its surface tension higher
    sea = Water(20.0, 35.0)
    assert sea.density > water.density and sea.dynamicViscosity > water.dynamicViscosity
    assert sea.surfaceTension > water.surfaceTension

@pytest.mark.parametrize('temperature, salinity', [(-1.0, 0.0), (41.0, 0.0), (20.0, -1.0), (20.0, 43.0)])
def testWaterOutsideItsRangeIsRefused(temperature, salinity):

    with pytest.raises(InvalidInputError):
        Water(temperature, salinity)

#----------------------------------------------------------------------#
# -- The Water Carried to the Models -- #
#----------------------------------------------------------------------#

def testAColdSeaSheetSlowsAtItsOwnViscosity():

    '''A 2 mm laminar sheet in water at 5 degC and 35 g/kg: u = u0 exp(-3 nu t / h^2) with that water's nu.'''

    from pysurf.bathymetry import Bathymetry
    from pysurf.sgnSolver import SgnConfig, SgnSolver

    water = Water(5.0, 35.0)
    depth, speed, duration = 0.002, 0.05, 2.0
    flat = Bathymetry([0.0, 40.0], [0.0, 0.0], stillWaterLevel = depth)
    solver = SgnSolver(flat, SgnConfig(cellSize = 0.1, dispersive = False, bedFriction = 'smooth',
                                       kinematicViscosity = water.kinematicViscosity))
    solver.setState(np.full(solver.x.size, depth), np.full(solver.x.size, speed))
    while solver.time < duration - 1e-12:
        solver.step(min(1e-3, duration - solver.time))
    expected = speed * np.exp(-3.0 * water.kinematicViscosity * duration / depth**2)

    assert float(solver.velocity[solver.x.size // 2]) == pytest.approx(expected, rel = 0.005)
    # 5 degC seawater is half again as viscous as the default, so the sheet ends measurably slower
    assert water.kinematicViscosity > 1.5 * constants.freshwaterKinematicViscosity

def testTheSurfaceModelTakesItsWatersViscosity():

    from pysurf.SurfaceBreakingWave import SurfaceBreakingWave

    default = SurfaceBreakingWave(depth = 0.3, waveHeight = 0.09, cellsPerDepth = 10, bedFriction = 'smooth')
    sea = SurfaceBreakingWave(depth = 0.3, waveHeight = 0.09, cellsPerDepth = 10, bedFriction = 'smooth',
                              water = Water(10.0, 35.0))
    default.build()
    sea.build()

    assert default.solver.config.kinematicViscosity == constants.freshwaterKinematicViscosity
    assert sea.solver.config.kinematicViscosity == Water(10.0, 35.0).kinematicViscosity

def testTheParticleModelTakesItsWatersDensityAndClosureViscosity():

    from pysurf.BreakingWave import BreakingWave

    water = Water(25.0, 35.0)
    default = BreakingWave(particlesPerDepth = 8)
    sea = BreakingWave(particlesPerDepth = 8, water = water)
    closure = BreakingWave(particlesPerDepth = 8, scheme = 'deltaSph', water = water,
                           solverOptions = {'turbulenceClosure': 'deltaLes'})
    for wave in (default, sea, closure):
        wave.build()

    assert default.solver.config.referenceDensity == constants.freshwaterDensity
    assert sea.solver.config.referenceDensity == water.density
    assert sea.solver.config.kinematicViscosity is None
    assert closure.solver.config.kinematicViscosity == water.kinematicViscosity
    # The fluid's masses carry the water's density, so the start is the same water at another density
    assert np.allclose(sea.particles.masses / default.particles.masses, water.density / constants.freshwaterDensity)

def testTheContinuationsTakeTheOverturningWavesWater():

    from types import SimpleNamespace

    from pysurf.BreakingWave3D import BreakingWave3D
    from pysurf.PeelingWave import PeelingWave
    from pysurf.SplashUp import SplashUp

    water = Water(15.0, 30.0)
    for model in (SplashUp, PeelingWave):
        continuation = model.__new__(model)
        continuation.wave = SimpleNamespace(water = water)
        assert continuation.density == water.density
        continuation.wave = SimpleNamespace()
        assert continuation.density == constants.freshwaterDensity
    # A 3D run records its water in its checkpoint's settings only when it is given one
    from pysurf.bathymetry import HeightField
    field = HeightField.ridge(0.25, gridSpacing = 0.25)
    plain = BreakingWave3D(field, 0.3, 4.0, backend = 'numpy')
    salty = BreakingWave3D(field, 0.3, 4.0, backend = 'numpy', water = water)
    assert 'water' not in plain._checkpointSettings() and salty._checkpointSettings()['water'] == (15.0, 30.0)
    assert salty.density == water.density and plain.density == constants.freshwaterDensity
