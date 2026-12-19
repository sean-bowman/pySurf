# References: generators in the boundary element model

Sources for particle methods roadmap item 22: a pressure applied to the free surface, a moving bed, a moving wall, and a pneumatic chamber with its air network, in pySurf's boundary element model. Copies of the papers read are in `docs/papers/` (kept locally, not in the repository).

## A note on tsunamis: their generation and propagation in an ocean of uniform depth

- **URL:** <https://www.cambridge.org/core/journals/journal-of-fluid-mechanics/article/note-on-tsunamis-their-generation-and-propagation-in-an-ocean-of-uniform-depth/9F177FCCE51A655D9B440B9D19E039F0>; free copy at <https://resolver.caltech.edu/CaltechAUTHORS:HAMjfm73>; Hammack, J.L. (1973), J. Fluid Mech. 60(4), 769-799 (docs/papers/hammack1973.pdf)
- **Accessed:** 2026-12-14
- **Relevance:** The moving bed (22b): an exact linear solution and laboratory records for a block of the bed rising or falling in uniform depth.
- **Key findings:**
  - A block of the bed, -b < x < b, moves as zeta_0 (1 - e^(-alpha t)) (exponential, eq. 18; t_c = 1.11 / alpha, where zeta / zeta_0 = 2/3) or as a half-sine over a time T (eq. 19); linear theory gives the surface as a single integral over wavenumber, eqs. 22 and 23, evaluated numerically.
  - Experiments in a tank 103.8 ft long, 2 ft deep and 15.5 in wide, the upstream end wall the plane of symmetry; blocks of 30.5 and 61 cm; depths 5 to 50 cm (0.61 <= b/h <= 12.2); |zeta_0| up to 5 cm; gauges at x = 0, x = b and three positions downstream.
  - The linear theory predicts the leading wave's amplitude at x = 0 over the whole range tested; at x = b nonlinear effects appear for impulsive and transitional motions once |zeta_0 / h| > 0.2 (figures 5 and 6). Figure 7 gives measured and linear records at x = 0 and x = b for b/h = 12.2.
  - Figure 10: zeta_0 / h = 0.1, b / h = 12.2, t_c (gh)^(1/2) / b = 0.148, h = 5 cm, records at (x - b)/h = 0, 20, 180 and 400; the intumescence splits into solitons. Viscosity is estimated to have taken about 57 percent of the leading soliton's height by (x - b)/h = 400 (Keulegan's 1948 laminar damping).
  - Linear theory and measurement agree to (x - b)/h = 20; a PBBM computation started from the linear solution there reproduces the soliton pattern, its leading soliton 40 percent above the measured.

## Tsunamis: a model of their generation and propagation

- **URL:** <https://resolver.caltech.edu/CaltechKHR:KH-R-28>; Hammack, J.L. (1972), W. M. Keck Laboratory of Hydraulics and Water Resources Report KH-R-28, California Institute of Technology (his PhD thesis; docs/papers/hammack1972.pdf)
- **Accessed:** 2026-12-14
- **Relevance:** The full account behind the 1973 paper, for 22b: the wave generator's response, the gauges and any records the paper does not reproduce.
- **Key findings:**
  - Held for reading before 22b's records are digitized; not yet read.

## Hydrodynamic characteristics of an oscillating water column device: revisited

- **URL:** <https://people.maths.bris.ac.uk/~marp/abstracts/eandp95.pdf>; Porter, R. (2025), University of Bristol, dated 26 September 2025 (docs/papers/porter2025.pdf)
- **Accessed:** 2026-12-14
- **Relevance:** The linear reference for the chamber (22e): radiation by an oscillating chamber pressure and absorption through a turbine, for a chamber behind a thin lip in front of a wall.
- **Key findings:**
  - Corrects errors in Evans and Porter (1995, Applied Ocean Research 17(3), 155-164) and adds what that paper left out: the efficiency at a fixed turbine parameter, not only its maximum, and the air's compressibility.
  - Geometry: lip of draft b at x = 0, back wall at x = a, depth h; the turbine law Q = lambda_1 (P_i - P_a) + lambda_2 dP_i/dt, lambda_2 = V_0 / (rho_a c_a^2), nondimensionalized as q = i Lambda p_i with Lambda = rho omega lambda_1 - i rho omega^2 lambda_2.
  - Scattering and radiation potentials by eigenfunction expansion matched under the lip and solved by a Galerkin method with Chebyshev weights carrying the edge singularity; R^S (eq. 56), A^R (eq. 61), q^R (eq. 63), p_i (eq. 64).
  - Efficiency E = 1 - |Lambda - B + iD|^2 / |Lambda + B + iD|^2 (eq. 73) with i q^R = B + iD; full capture needs Lambda = B - iD; for real Lambda, E_max = 2B / (B + sqrt(D^2 + B^2)) (eq. 75).
  - Suggests that Morris-Thomas et al.'s (2007) measured efficiencies sit about a third under the maximum because their fixed slot orifice could not reach the optimal turbine parameter at every frequency, not only because of viscous losses.

## Hydrodynamic characteristics of an oscillating water column device (1995)

- **URL:** <https://research-information.bris.ac.uk/en/publications/hydrodynamic-characteristics-of-an-oscillating-water-column-devic/>; Evans, D.V. & Porter, R. (1995), Applied Ocean Research 17(3), 155-164
- **Accessed:** 2026-12-14
- **Relevance:** The original of Porter (2025); cited for priority, superseded by the revisit for numbers.
- **Key findings:**
  - Not read; Porter (2025) states it contains errors and gives only curves of maximum efficiency.

## An investigation into the hydrodynamic efficiency of an oscillating water column

- **URL:** <https://tethys-engineering.pnnl.gov/publications/influence-chamber-configuration-hydrodynamic-efficiency-oscillating-water-column> (a later study citing it); Morris-Thomas, M.T., Irvin, R.J. & Thiagarajan, K.P. (2007), J. Offshore Mech. Arct. Eng. 129(4), 273
- **Accessed:** 2026-12-14 (abstract and secondary descriptions only; paywalled)
- **Relevance:** Laboratory efficiency of an Evans and Porter chamber with a slot orifice, the candidate data for the chamber and water coupling (22e).
- **Key findings:**
  - Front-wall draft, thickness and shape varied; peak hydrodynamic efficiency about 70 percent, the front shape of limited effect (from Kamath et al. and Porter 2025).
  - The power take-off was a rectangular vent 5 mm wide in the chamber roof.

## The approximate theories of pneumatic wave generators

- **URL:** <https://apps.dtic.mil/sti/pdfs/AD0733776.pdf>; Keulegan, G.H. (1966), U.S. Army Engineer Waterways Experiment Station Research Report 2-7, 109 pp.
- **Accessed:** 2026-12-14 (catalogue record only; DTIC refuses scripted downloads)
- **Relevance:** Pneumatic surge generators of the kind used for harbor tsunami models; candidate theory and data for the chamber (22e, 22g).
- **Key findings:**
  - Theory for long surges of constant height from a pneumatic chamber: the chamber's pressure head and its water level sum to a constant while the surge issues; the water's inertia makes the chamber pressure oscillate when the aperture opens (from the TRID abstract).
  - Applied to the generator of the Hilo Harbor tsunami model.

## Wave generation by an oscillating surface-pressure and its application in wave-energy extraction

- **URL:** <https://doi.org/10.1017/S0022112085000234>; Sarmento, A.J.N.A. & Falcão, A.F. de O. (1985), J. Fluid Mech. 150, 467-485
- **Accessed:** 2026-12-14 (abstract only)
- **Relevance:** Linear theory of waves radiated by an oscillating pressure on part of the free surface, the generator mode of a chamber (22e).
- **Key findings:**
  - Two-dimensional linear theory for an oscillating water column in water of constant depth; a turbine with a phase difference between pressure and flow shortens the chamber for little loss in capture.

## Generation of upstream advancing solitons by moving disturbances

- **URL:** <https://doi.org/10.1017/S0022112087002817>; free copy at <https://resolver.caltech.edu/CaltechAUTHORS:WUTjfm87>; Wu, T.Y. (1987), J. Fluid Mech. 184, 75-99
- **Accessed:** 2026-12-14 (abstract only)
- **Relevance:** The moving pressure (22c): forced KdV theory of solitons shed upstream by a disturbance at transcritical speed.
- **Key findings:**
  - Theoretical (fKdV); explains the periodic upstream solitons Wu and Wu (1982) found numerically with a generalized Boussinesq model. No experiments with a moving pressure.
  - The experiments that followed (Lee, Yates and Wu 1989, J. Fluid Mech. 199; in item 21's bibliography) tow a bottom bump, not a pressure.

## Pneumatic tsunami simulators (Frontiers in Built Environment, 2021)

- **URL:** <https://www.frontiersin.org/journals/built-environment/articles/10.3389/fbuil.2021.674659/pdf>; Chandler et al. (2021), Frontiers in Built Environment (open access; full author list and title to be taken from the paper)
- **Accessed:** 2026-12-14 (search result only)
- **Relevance:** Laboratory pneumatic generators that displace large volumes of water under control: candidate performance data for the chamber (22e, 22g).
- **Key findings:**
  - Three generations of pneumatic tsunami simulators and their laboratory performance; not yet read.
