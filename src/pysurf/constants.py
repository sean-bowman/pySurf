
# -- pySurf: Physical Constants -- #

'''

Physical constants shared by every pySurf model: gravity, the properties of the water a board rides
on, and those of the air a pneumatic wave generator drives it with (dry air, the standard
atmosphere).

Gravity is the standard value, derived from the unit registry rather than typed, so it cannot
drift from its definition. The models default to the reference values of pure water at 20 degC
(`freshwaterDensity`, `freshwaterKinematicViscosity`). `Water` gives the properties at any
temperature from 0 to 40 degC and salinity from 0 to 42 g/kg, and the models take one as an input
(`water`):

    density             pure water by the CIPM formula (Tanaka et al. 2001), the standard over
                        0 to 40 degC near atmospheric pressure (IAPWS Advisory Note 4), plus the
                        salinity increment of Sharqawy et al. (2010, eq. 8)
    dynamicViscosity    IAPWS 2008 (R12-08, without the critical enhancement, which matters only
                        near the critical point) at the pure water density, times Sharqawy et al.'s
                        factor 1 + A S + B S^2 (eq. 22), S in kg/kg
    kinematicViscosity  the dynamic viscosity over the density
    surfaceTension      IAPWS R1-76 for pure water, times IAPWS G14-19's 1 + a1 S + a2 S t

Sharqawy et al. fit their salinity increment beside their own pure water fit; adding it to the CIPM
density changes the seawater density by the difference of the two pure water fits, under 0.02
percent over 0 to 40 degC and inside the 0.14 percent they state. The coefficients of eqs. 8 and
22 are those of the authors' library (MIT seawater properties v3.1.5). The salinity is the
reference-composition salinity, about 1.0047 times the practical salinity.

References:
-----------
Tanaka, M., Girard, G., Davis, R., Peuto, A. & Bignell, N. (2001) -- Recommended table for the
    density of water between 0 degC and 40 degC based on recent experimental reports, Metrologia
    38, 301-309.
IAPWS AN4-09 -- Roles of IAPWS and CIPM standards for the density of water.
IAPWS R12-08 -- Release on the IAPWS formulation 2008 for the viscosity of ordinary water substance
    (Huber et al., J. Phys. Chem. Ref. Data 38, 101 (2009)).
IAPWS R1-76(2014) -- Revised release on the surface tension of ordinary water substance.
IAPWS G14-19 -- Guideline on the surface tension of seawater (Nayar et al., J. Phys. Chem. Ref. Data
    43, 043103 (2014)).
Sharqawy, M.H., Lienhard V, J.H. & Zubair, S.M. (2010) -- Thermophysical properties of seawater: a
    review of existing correlations and data, Desalination and Water Treatment 16, 354-380.

----------------------------------------------------------------------
                            Validation status
----------------------------------------------------------------------

Gravity is a definition (9.80665 m/s^2, CGPM 1901) and tests/testUnits.py checks the registry.
Freshwater density 998.2 kg/m^3 and dynamic viscosity 1.0016 mPa s (kinematic 1.0034e-6 m^2/s)
are the NIST/IAPWS values for pure water at 20 degC and 0.1 MPa. Seawater density 1025 kg/m^3 is
the conventional oceanographic reference for surface water at about 35 g/kg salinity; it is a
round value, not a property evaluation.

tests/testWater.py checks `Water` against independent references: the pure water density against
NIST's IAPWS-95 values from 0 to 40 degC, the viscosity formulation against R12-08's check values
and the pure water viscosity against NIST's, the surface tension against G14-19's check values and
R1-76's table, and the seawater density against TEOS-10 (the gsw package) from 0 to 42 g/kg. The
seawater viscosity's salinity factor is Sharqawy et al.'s fit to measured data (1.5 percent, by
their statement); it is cross-checked against Isdale et al.'s own fit, not validated against data
independent of the fit.

Sean Bowman [10/11/2026]

'''

# Standard library imports
from __future__ import annotations

import math
from dataclasses import dataclass

# Local imports
from pysurf.errors import InvalidInputError
from pysurf.units import Quantity

# Standard gravity [m/s^2]
gravity: float = Quantity(1.0, 'standard_gravity').to('m / s ** 2').magnitude

# Pure water at 20 degC, 0.1 MPa (NIST)
freshwaterDensity: float = 998.2                  # [kg/m^3]
freshwaterKinematicViscosity: float = 1.0034e-6   # [m^2/s]

# Surface seawater, about 35 g/kg salinity
seawaterDensity: float = 1025.0                   # [kg/m^3]

# Dry air: molar mass of the US Standard Atmosphere (1976) [kg/mol], specific gas constant from the SI molar gas
# constant [J/(kg K)], heat capacity ratio near room temperature, and the standard sea-level pressure [Pa] and
# temperature [K]
airMolarMass: float = 0.0289644
airGasConstant: float = Quantity(1.0, 'molar_gas_constant').to('J / mol / K').magnitude / airMolarMass
airHeatRatio: float = 1.4
atmosphericPressure: float = Quantity(1.0, 'atm').to('Pa').magnitude
atmosphericTemperature: float = 288.15

#----------------------------------------------------------------------#
# -- Water Properties -- #
#----------------------------------------------------------------------#

# CIPM pure water density (Tanaka et al. 2001): [degC], [degC], [degC^2], [degC], [kg/m^3]
cipmDensity = (-3.983035, 301.797, 522528.9, 69.34881, 999.974950)

# Sharqawy et al. (2010) eq. 8 salinity increment, s in kg/kg [kg/m^3]
seawaterDensityIncrement = (8.0200240891e2, -2.0005183488e0, 1.6771024982e-2, -3.0600536746e-5, -1.6132224742e-5)

# IAPWS 2008 viscosity (R12-08): reference temperature [K], density [kg/m^3], Table 1 and Table 2
viscosityReference = (647.096, 322.0)
viscosityDilute = (1.67752, 2.20462, 0.6366564, -0.241605)
viscosityResidual = {(0, 0): 5.20094e-1, (1, 0): 8.50895e-2, (2, 0): -1.08374, (3, 0): -2.89555e-1,
                     (0, 1): 2.22531e-1, (1, 1): 9.99115e-1, (2, 1): 1.88797, (3, 1): 1.26613, (5, 1): 1.20573e-1,
                     (0, 2): -2.81378e-1, (1, 2): -9.06851e-1, (2, 2): -7.72479e-1, (3, 2): -4.89837e-1,
                     (4, 2): -2.57040e-1, (0, 3): 1.61913e-1, (1, 3): 2.57399e-1, (0, 4): -3.25372e-2,
                     (3, 4): 6.98452e-2, (4, 5): 8.72102e-3, (3, 6): -4.35673e-3, (5, 6): -5.93264e-4}

# Sharqawy et al. (2010) eq. 22 salinity factor, S in kg/kg: A and B as quadratics in t [degC]
seawaterViscosityA = (1.5409136040e0, 1.9981117208e-2, -9.5203865864e-5)
seawaterViscosityB = (7.9739318223e0, -7.5614568881e-2, 4.7237011074e-4)

# IAPWS R1-76 pure water surface tension and G14-19's salinity terms
surfaceTensionConstants = (647.096, 235.8e-3, -0.625, 1.256)        # Tc [K], B [N/m], b [-], mu [-]
seawaterSurfaceTension = (3.766e-4, 2.347e-6)                       # a1 [kg/g], a2 [kg/(g degC)]

def pureWaterDensity(temperature: float) -> float:

    '''Air-free pure water's density at atmospheric pressure [kg/m^3], CIPM (Tanaka et al. 2001); temperature [degC].'''

    a1, a2, a3, a4, a5 = cipmDensity
    t = float(temperature)

    return a5 * (1.0 - (t + a1)**2 * (t + a2) / (a3 * (t + a4)))

def iapwsViscosity(temperature: float, density: float) -> float:

    '''

    Pure water's dynamic viscosity [Pa s] by IAPWS 2008 (R12-08 eq. 10 with the critical
    enhancement mu2 = 1, which R12-08 recommends away from the critical point), at an absolute
    temperature [K] and density [kg/m^3].

    '''

    temperatureStar, densityStar = viscosityReference
    reducedT, reducedRho = float(temperature) / temperatureStar, float(density) / densityStar
    dilute = 100.0 * math.sqrt(reducedT) / sum(h / reducedT**i for i, h in enumerate(viscosityDilute))
    inverse, excess = 1.0 / reducedT - 1.0, reducedRho - 1.0
    finite = math.exp(reducedRho * sum(h * inverse**i * excess**j for (i, j), h in viscosityResidual.items()))

    return 1e-6 * dilute * finite

def pureWaterSurfaceTension(temperature: float) -> float:

    '''Pure water's surface tension against its vapor [N/m], IAPWS R1-76; temperature [degC].'''

    critical, b0, b1, exponent = surfaceTensionConstants
    tau = 1.0 - (float(temperature) + 273.15) / critical

    return b0 * tau**exponent * (1.0 + b1 * tau)

@dataclass(frozen = True)
class Water:

    '''

    Water at a temperature and salinity, near atmospheric pressure (see the module docstring).

    Parameters:
    -----------
    temperature : float
        Celsius temperature t [degC], 0 to 40
    salinity : float
        Reference-composition salinity S [g/kg], 0 to 42; 0 for fresh water, about 35 for the open
        ocean

    Raises:
    -------
    InvalidInputError : If the temperature or salinity lies outside its range.

    '''

    temperature: float = 20.0
    salinity: float = 0.0

    def __post_init__(self) -> None:

        if not 0.0 <= float(self.temperature) <= 40.0:
            raise InvalidInputError('The water temperature must lie from 0 to 40 degC, the range of the CIPM density.',
                                    parameterName = 'temperature', value = self.temperature, validRange = '0 to 40 degC')
        if not 0.0 <= float(self.salinity) <= 42.0:
            raise InvalidInputError('The salinity must lie from 0 to 42 g/kg.', parameterName = 'salinity',
                                    value = self.salinity, validRange = '0 to 42 g/kg')

    @property
    def density(self) -> float:
        '''Density [kg/m^3]: the CIPM pure water density plus Sharqawy et al.'s salinity increment.'''
        t, s = float(self.temperature), float(self.salinity) / 1000.0
        b1, b2, b3, b4, b5 = seawaterDensityIncrement
        return pureWaterDensity(t) + b1 * s + b2 * s * t + b3 * s * t**2 + b4 * s * t**3 + b5 * s**2 * t**2

    @property
    def dynamicViscosity(self) -> float:
        '''Dynamic viscosity [Pa s]: IAPWS 2008 for pure water, times Sharqawy et al.'s salinity factor.'''
        t, s = float(self.temperature), float(self.salinity) / 1000.0
        pure = iapwsViscosity(t + 273.15, pureWaterDensity(t))
        a = seawaterViscosityA[0] + seawaterViscosityA[1] * t + seawaterViscosityA[2] * t**2
        b = seawaterViscosityB[0] + seawaterViscosityB[1] * t + seawaterViscosityB[2] * t**2
        return pure * (1.0 + a * s + b * s**2)

    @property
    def kinematicViscosity(self) -> float:
        '''Kinematic viscosity [m^2/s].'''
        return self.dynamicViscosity / self.density

    @property
    def surfaceTension(self) -> float:
        '''Surface tension against air [N/m]: IAPWS R1-76 for pure water, times G14-19's salinity factor.'''
        a1, a2 = seawaterSurfaceTension
        t, s = float(self.temperature), float(self.salinity)
        return pureWaterSurfaceTension(t) * (1.0 + a1 * s + a2 * s * t)

def waterDensity(water: Water | None) -> float:

    '''A model's water density [kg/m^3]: `water`'s, or `freshwaterDensity` for None.'''

    return freshwaterDensity if water is None else water.density

def waterKinematicViscosity(water: Water | None) -> float:

    '''A model's water kinematic viscosity [m^2/s]: `water`'s, or `freshwaterKinematicViscosity` for None.'''

    return freshwaterKinematicViscosity if water is None else water.kinematicViscosity
