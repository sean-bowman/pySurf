# References: Water Properties as Inputs

Sources behind roadmap item 27: the density, viscosity and surface tension of pure water and seawater as functions of temperature and salinity, and the independent references they are checked against.

## Revised Release on the Surface Tension of Ordinary Water Substance (IAPWS R1-76(2014))

- **URL:** <https://iapws.org/relguide/Surf-H2O.html> (PDF: <https://iapws.org/documents/release/Surf-H2O.download>)
- **Accessed:** 2026-12-11
- **Relevance:** The pure water surface tension pySurf uses, and its table of recommended and calculated values.
- **Key findings:**
  - sigma = B tau^mu (1 + b tau), tau = 1 - T/Tc, Tc = 647.096 K, B = 235.8 mN/m, b = -0.625, mu = 1.256 (T on ITS-90); valid from the triple point to Tc and extrapolable to -25 degC.
  - Table 1 gives the experimental values, their uncertainties (0.36 to 0.38 mN/m at 0 to 25 degC) and the equation's values every 5 degC: 75.65 at 0.01 degC, 72.74 at 20, 71.97 at 25, 69.60 at 40 mN/m.
  - The formulation is unchanged since 1994; the 2014 revision only adds the supercooled extrapolation.

## Guideline on the Surface Tension of Seawater (IAPWS G14-19)

- **URL:** <https://iapws.org/technical-guidance/release/Seawater-Surf> (PDF: <https://iapws.org/documents/release/Seawater-Surf.download>)
- **Accessed:** 2026-12-11
- **Relevance:** The salinity correction to the surface tension, adopted by IAPWS from Nayar et al. (2014), with check values to nine digits.
- **Key findings:**
  - sigma = sigma_w (1 + a1 S + a2 S t), a1 = 3.766e-4 kg/g, a2 = 2.347e-6 kg/(g degC), S the reference-composition salinity in g/kg, t in degC.
  - Valid for 0 to 131 g/kg at 1 to 92 degC and 0 to 38 g/kg at -25 to 1 degC; expanded uncertainty 0.38 mN/m (0.50 %) at 1 to 50 degC.
  - Check values (Table 2): S 35, t 25: sigma_w 71.972205230, sigma 73.068674787 mN/m; S 35, t -20: 78.321498330, 79.225179610; S 60, t 80: 62.672854967, 64.795058112.

## Release on the IAPWS Formulation 2008 for the Viscosity of Ordinary Water Substance (IAPWS R12-08)

- **URL:** <https://iapws.org/relguide/visc.html> (PDF: <https://iapws.org/technical-guidance/release/viscosity.download>); Huber et al., J. Phys. Chem. Ref. Data 38, 101 (2009), doi:10.1063/1.3088050
- **Accessed:** 2026-12-11
- **Relevance:** The pure water viscosity pySurf uses, as a function of temperature and density.
- **Key findings:**
  - mu = mu* mu0(T) mu1(T, rho) mu2, mu* = 1 uPa s, reduced by T* = 647.096 K and rho* = 322.0 kg/m^3; mu0 = 100 sqrt(T/T*) / sum_{i=0}^{3} H_i (T*/T)^i with H = 1.67752, 2.20462, 0.6366564, -0.241605; mu1 = exp[rho/rho* sum_i (T*/T - 1)^i sum_j H_ij (rho/rho* - 1)^j] with the 21 nonzero H_ij of Table 2.
  - The critical enhancement mu2 exceeds 2 % only for 645.91 < T < 650.77 K, so mu2 = 1 is the recommended simplification away from the critical point.
  - Check values (Table 4, mu2 = 1): 298.15 K, 998 kg/m^3: 889.735100 uPa s; 298.15 K, 1200 kg/m^3: 1437.649467; 373.15 K, 1000 kg/m^3: 307.883622.

## Recommended Table for the Density of Water between 0 degC and 40 degC (Tanaka et al. 2001)

- **URL:** doi:10.1088/0026-1394/38/4/3 (Metrologia 38, 301-309); coefficients read from <https://pythonhosted.org/chempy/_modules/chempy/properties/water_density_tanaka_2001.html>
- **Accessed:** 2026-12-11
- **Relevance:** The pure water density pySurf uses, the CIPM standard for metrology.
- **Key findings:**
  - rho = a5 [1 - (t + a1)^2 (t + a2) / (a3 (t + a4))], t in degC, a1 = -3.983035 degC, a2 = 301.797 degC, a3 = 522528.9 degC^2, a4 = 69.34881 degC, a5 = 999.974950 kg/m^3 (air-free water of standard isotopic composition near atmospheric pressure).
  - Valid from 0 to 40 degC; the source flags anything outside.
  - The paper itself was not read: the coefficients come from a third-party implementation that cites it, and are checked here against NIST's IAPWS-95 values.

## Roles of IAPWS and CIPM Standards for the Density of Water (IAPWS Advisory Note 4)

- **URL:** <https://iapws.org/documents/release/Advise4.download>
- **Accessed:** 2026-12-11
- **Relevance:** Which pure water density standard to use where.
- **Key findings:**
  - The CIPM formulation (Tanaka et al. 2001) is the preferred standard for metrology from 0 to 40 degC at pressures near atmospheric.
  - IAPWS-95 densities are consistent with the CIPM standard within its region of validity; outside it IAPWS-95 is preferred.

## The Thermophysical Properties of Seawater: A Review of Existing Correlations and Data (Sharqawy, Lienhard and Zubair 2010)

- **URL:** <https://web.mit.edu/lienhard/www/papers/journal/Thermophysical_properties_of_seawater-DWT-16-354-2010.pdf>; Desalination and Water Treatment 16, 354-380, doi:10.5004/dwt.2010.1079
- **Accessed:** 2026-12-11
- **Relevance:** The salinity terms of the seawater density and viscosity pySurf uses.
- **Key findings:**
  - Density, eq. 8: rho_sw = rho_w(t) + b1 s + b2 s t + b3 s t^2 + b4 s t^3 + b5 s^2 t^2, s in kg/kg, fit to the data of Isdale and Morris (1972) and Millero and Poisson (1981); 0 to 180 degC, 0 to 0.16 kg/kg, within 0.1 % of the data (0.14 % in the authors' library).
  - Viscosity, eq. 22: mu_sw = mu_w (1 + A S + B S^2), S in kg/kg, A = 1.541 + 1.998e-2 t - 9.52e-5 t^2, B = 7.974 - 7.561e-2 t + 4.724e-4 t^2, fit to the data of Fabuss et al. (1969), Isdale et al. (1972) and Millero (1974), each normalized by IAPWS 2008's pure water viscosity; within 1.5 % of the data, 0 to 180 degC, 0 to 0.15 kg/kg.
  - Table 5 also gives Isdale et al.'s own correlation, eq. 20: mu_sw = mu_w (1 + A S_P + B S_P^2), A = 1.474e-3 + 1.5e-5 t68 - 3.927e-8 t68^2, B = 1.073e-5 - 8.5e-8 t68 + 2.230e-10 t68^2, S_P in g/kg, within 1 % of their data at 10 to 180 degC.
  - The paper prints correlations and deviation figures, not the measured data.

## Seawater Thermophysical Properties Library, v3.1.5 (MIT, Lienhard group)

- **URL:** <https://web.mit.edu/seawater> (zip: <https://web.mit.edu/seawater/SEAWATER_v3.1.5_07Aug24.zip>)
- **Accessed:** 2026-12-11
- **Relevance:** The authors' own implementation, read for eq. 8's and eq. 22's coefficients at full precision (`SW_Density.m`, `SW_Viscosity.m`).
- **Key findings:**
  - Density, b1 to b5: 8.0200240891e2, -2.0005183488, 1.6771024982e-2, -3.0600536746e-5, -1.6132224742e-5 (s in kg/kg); stated accuracy 0.14 % at atmospheric pressure, 0 to 180 degC, 0 to 150 g/kg.
  - Viscosity: A = 1.5409136040 + 1.9981117208e-2 t - 9.5203865864e-5 t^2, B = 7.9739318223 - 7.5614568881e-2 t + 4.7237011074e-4 t^2 (S in kg/kg); stated accuracy 1.5 %.
  - The library asks users to cite Sharqawy et al. (2010) and Nayar et al. (2016, Desalination 390, 1-24, doi:10.1016/j.desal.2016.02.024).

## Thermophysical Properties of Fluid Systems, Water (NIST Chemistry WebBook)

- **URL:** <https://webbook.nist.gov/cgi/fluid.cgi?Action=Data&Wide=on&ID=C7732185&Type=IsoBar&Digits=7&P=0.101325&THigh=40&TLow=0&TInc=5&RefState=DEF&TUnit=C&PUnit=MPa&DUnit=kg%2Fm3&HUnit=kJ%2Fkg&WUnit=m%2Fs&VisUnit=uPa*s&STUnit=N%2Fm>
- **Accessed:** 2026-12-11
- **Relevance:** Independent pure water density and viscosity at 0.101325 MPa, the reference for the CIPM density and the IAPWS 2008 viscosity as implemented.
- **Key findings:**
  - Density [kg/m^3] at 0.01, 5.01, ..., 40.01 degC: 999.8438, 999.9665, 999.7016, 999.1011, 998.2051, 997.0451, 995.6464, 994.0299, 992.2125.
  - Viscosity [uPa s] at the same temperatures: 1791.132, 1517.694, 1305.524, 1137.266, 1001.351, 889.8197, 797.0521, 718.9820, 652.6060.
  - The WebBook computes water from IAPWS-95 and its viscosity from IAPWS 2008.

## TEOS-10, the Gibbs SeaWater Oceanographic Toolbox (gsw, Python 3.6.20)

- **URL:** <https://www.teos-10.org>; <https://pypi.org/project/gsw/>
- **Accessed:** 2026-12-11
- **Relevance:** The international standard for seawater's thermodynamic properties, the independent reference for the seawater density.
- **Key findings:**
  - `gsw.rho(SA, CT, p)` with Absolute Salinity SA [g/kg], Conservative Temperature CT from `gsw.CT_from_t`, and sea pressure p [dbar]; standard seawater (SA 35.16504 g/kg) at 20 degC and p = 0 reads 1024.765 kg/m^3.
  - Built on Feistel's (2008) Gibbs function, fit to measurements independent of Sharqawy et al.'s fit.

## Surface Tension of Seawater (Nayar, Panchanathan, McKinley and Lienhard 2014)

- **URL:** doi:10.1063/1.4899037 (J. Phys. Chem. Ref. Data 43, 043103)
- **Accessed:** 2026-12-11 (cited through IAPWS G14-19; not read)
- **Relevance:** The measurements and correlation IAPWS G14-19 adopts.
- **Key findings:**
  - The source of eq. 1 of G14-19 and its validation from 0 to 131 g/kg at 1 to 92 degC.
