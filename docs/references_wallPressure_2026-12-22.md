# References: Wall Pressure Under Wave Impact

Sources for roadmap item 30: wall pressure in the particle model, judged against the SPHERIC sloshing wave impact benchmark (test 10).

## SPHERIC test 10: sloshing wave impact problem

- **URL:** <https://spheric-sph.org/tests/test-10>; data package `SPHERIC_TestCase10.zip` (236 MB) linked from the page
- **Accessed:** 2026-12-22
- **Relevance:** The validation case. The page lists the four cases and the references to cite; the package holds the data and the benchmark's own description (`SOUTOIGLESIAS_BOTIA_SPHERIC_TESTCASE10_IMPACT_PRESSURE.pdf`). The page's second link (canal.etsin.upm.es/ftp/SPHERIC_BENCHMARKS/) returns 404. No terms of use are stated.
- **Key findings:**
  - Closed Plexiglas tank, 900 mm long and 508 mm high (the description's figure 1), breadth 62 mm (the 1x plate; 31 and 124 mm plates exist, only 1x data is in the package). The rotation axis is the center of the floor's line; the roll angle phi is counterclockwise positive in figure 1.
  - Sensors flush with the walls: 1 on the left wall at 93 mm, 2 on the left wall at 299 mm, 3 on the roof 25 mm from the left wall, 4 on the roof 50 mm from the right wall, 5 on the right wall at 483 mm, 6 on the right wall at 222 mm. Sensor 1 serves the low fill, sensor 3 the high fill.
  - Fills 93 mm (18 percent) and 355.6 mm (70 percent; the period table says 355.3). T1 from shallow water dispersion, 2 pi (pi g / L tanh(pi H / L))^(-1/2): 1.919 s and 1.167 s. Periods: lateral water 0.85 T1 (the period of the largest first impact), lateral oil 0.80 T1 (chosen for a flip-through), roof water and oil T1. The tank starts level with the liquid at rest.
  - Table 1: water rho 998, mu 8.94e-4, nu 8.96e-7, sigma 0.0728; oil rho 990, mu 0.045, nu 5e-5, sigma 0.033 (SI units). Water and sunflower oil at 19 C; air above at atmospheric pressure. The oil's density is a misprint: mu / nu = 0.045 / 5e-5 gives 900 kg/m^3, which Part 0's table 1 lists, while the water and glycerin rows satisfy mu / nu = rho.
  - Data files: four ASCII records (time, pressure [mbar], smoothed roll angle [deg], its rate and acceleration, measured angle), each the run whose first peak lies closest to the mean of 100 runs; repeatability files with the first four peaks of 102 runs per case; videos at 30 and 300 frames per second. The records sample every 50 microseconds (20 kHz).
  - Lateral water: overturning waves hit near the still level, air is trapped, flow turbulent (Re 97546). Lateral oil: laminar (Re 1748), no 3D structures seen. Roof impacts trap no air ("maybe more appropriate for monophasic models"); in the oil, the first roof impact comes after two complete oscillations.
  - Uncertainty in impact pressure is called an open topic; the description defers to its references 2 and 3.

## A set of canonical problems in sloshing. Part 0: Experimental setup and data processing

- **URL:** <https://www.sciencedirect.com/science/article/abs/pii/S0029801811002022>; Souto-Iglesias, A., Botia-Vera, E., Martin, A. & Perez-Arribas, F. (2011), Ocean Engineering 38(16), doi:10.1016/j.oceaneng.2011.09.008; open copy <https://oa.upm.es/11843/2/INVE_MEM_2011_107155.pdf>
- **Accessed:** 2026-12-22 (full text)
- **Relevance:** The rig, the sensors, the acquisition and its synchronization, and the least-squares spline that smooths the roll records. Source of the probe's face diameter and of the oil's density.
- **Key findings:**
  - Pressure sensors: KULITE XTL-190(M), 5 psi, piezoresistive (strain gauge), 5 mm diameter, natural frequency above 150 kHz, mounted flush. Calibration slope 29.92 mbar/V; bias 0.43 mbar on a first lateral peak.
  - Acquisition: NI PCI6221, up to 16 multiplexed channels at 20 kHz each; the A/D delay between channels is at most 0.5 ms. Roll angle from a 5000-pulse shaft encoder (0.072 deg) at the roll shaft.
  - Table 1: water rho 998, oil (sunflower) rho 900 with mu 0.045 and nu 5e-5, glycerin rho 1261. The tank's main dimensions are given as 900 mm by 520 mm; the benchmark's figure 1 gives 508 mm high, which its 70 percent fill (355.6 mm) matches.
  - The roll records' smoothed columns come from a cubic B-spline least-squares fit held within the encoder's 0.072 deg, with zero angle and zero rate at t = 0 built into the basis (about 150 nodes for 10,000 points); rate and acceleration are its exact derivatives. The motion starts counterclockwise, the positive sense.
  - Uncertainty of the first lateral peak (18 percent fill, 4 deg, 0.85 T1, N = 100): mean 37.10 mbar, standard deviation 7.32 mbar, total uncertainty of the mean 1.51 mbar (4.1 percent), 92 percent of it from run-to-run scatter. The package's lateral water repeatability file reproduces the mean and standard deviation (37.10 and 7.32 mbar over its 102 runs).

## A set of canonical problems in sloshing, Part I: Pressure field in forced roll

- **URL:** <https://ui.adsabs.harvard.edu/abs/2009OcEng..36..168D/abstract>; Delorme, L., Colagrossi, A., Souto-Iglesias, A., Zamora-Rodriguez, R. & Botia-Vera, E. (2009), Ocean Engineering 36(2), 168-178, doi:10.1016/j.oceaneng.2008.09.014
- **Accessed:** 2026-12-22 (abstract)
- **Relevance:** The first study on the rig: lateral impact pressure in shallow water sloshing under forced roll, against SPH. One of the references the benchmark asks users to cite.
- **Key findings:**
  - The largest impact pressures occur when the tank is forced below its first sloshing frequency, as test 10's 0.85 T1 lateral water case does.
  - The SPH runs study the influence of viscosity and of density reinitialization on the impact pressure.

## Three SPH novel benchmark test cases for free surface flows

- **URL:** <https://oa.upm.es/6801/2/INVE_MEM_2010_74751.pdf>; Botia-Vera, E., Souto-Iglesias, A., Bulian, G. & Lobovsky, L. (2010), 5th ERCOFTAC SPHERIC workshop
- **Accessed:** 2026-12-22 (not read: the host refuses automated downloads)
- **Relevance:** The workshop paper that proposed the sloshing impact case; a reference the benchmark asks users to cite.
- **Key findings:**
  - Not read; listed for the citation.

## Repeatability and two-dimensionality of model scale sloshing impacts

- **URL:** ISOPE 2011 proceedings; Souto-Iglesias, A., Botia-Vera, E. & Bulian, G. (2011)
- **Accessed:** 2026-12-22 (search listings only)
- **Relevance:** The 102-run repeatability study behind the package's peak files, and the comparison of the three breadths.
- **Key findings:**
  - More than 100 experiments, each with more than 100 impact events, run for the highest feasible repeatability; impact pressure treated statistically through the distribution of each impact's maximum.
  - The data's own spread, read from the package (first four impacts, 102 runs): lateral water cv 0.20 to 0.36, lateral oil 0.02 to 0.05, roof water 0.18 to 0.41, roof oil 0.12 to 0.20.

## Divergence cleaning for weakly compressible smoothed particle hydrodynamics

- **URL:** <https://arxiv.org/abs/2410.06038>; Fourtakas, G., Vacondio, R. & Rogers, B.D. (2024)
- **Accessed:** 2026-12-22
- **Relevance:** A recent single-phase weakly compressible SPH run of test 10's lateral water case (DualSPHysics), for what the method reads there.
- **Key findings:**
  - 2D, single phase, the tank rolled about the center of its floor with a prescribed motion; rho 1000 kg/m^3, artificial viscosity alpha 0.02, c0 = 28 m/s, H/dx = 46; a probe on the left wall at the fill level.
  - The divergence-cleaned scheme removes most of the acoustic noise the classical scheme shows after each impact.
  - It overestimates the pressure at the first and third impacts against the experiment, which the authors attribute to the missing air phase that cushions the impact.

## Comparative study on pressure sensors for sloshing experiment

- **URL:** <https://www.researchgate.net/publication/270223120_Comparative_study_on_pressure_sensors_for_sloshing_experiment>
- **Accessed:** 2026-12-22 (search listing only)
- **Relevance:** The impact sensors common in other sloshing facilities, for contrast with test 10's piezoresistive Kulite.
- **Key findings:**
  - The Kistler 211B5 ICP (piezoelectric) sensor, with a 5.5 mm sensing diameter, is in wide use in sloshing facilities (Pusan and Seoul National Universities). The UPM rig uses Kulite XTL-190(M) gauges (Part 0).

## Mechanical energy dissipation induced by sloshing and wave breaking in a fully coupled angular motion system

- **URL:** <https://arxiv.org/abs/1307.6064>; Bouscasse, B., Colagrossi, A., Souto-Iglesias, A. & Cercos-Pita, J.L., Part I: theoretical formulation and numerical investigation
- **Accessed:** 2026-12-22
- **Relevance:** The same tank (900 mm long, 62 mm across) on a pendulum rig, read for the rig's details.
- **Key findings:**
  - On the pendulum rig the pivot sits 0.47 m above the tank's floor, unlike test 10's forced roll about the center of the floor; its first sloshing period at the low fill is 1.925 s.
  - Treats the tank as 2D and rigid, with the fluid's torque from wall pressure and viscous stress.
