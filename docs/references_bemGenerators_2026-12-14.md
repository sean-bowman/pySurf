# References: generators in the boundary element model

Sources for particle methods roadmap item 22: a pressure applied to the free surface, a moving bed, a moving wall, and a pneumatic chamber with its air network, in pySurf's boundary element and particle models. Copies of the papers read are in `docs/papers/` (kept locally, not in the repository).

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
- **Accessed:** 2026-12-14 (abstract), 2026-12-18 (in full; docs/papers/wu1987.pdf)
- **Relevance:** The moving pressure (22c): forced KdV theory of solitons shed upstream by a disturbance at transcritical speed.
- **Key findings:**
  - Theoretical (fKdV); explains the periodic upstream solitons Wu and Wu (1982) found numerically with a generalized Boussinesq model. No experiments with a moving pressure.
  - Forcing (eq. 18): (P / 2)(1 + cos(2 pi s / L)) over a length L = 2 h, started from rest at once. The fKdV equation (eq. 15) treats a surface pressure and a bed bump as the same forcing.
  - At F = 1, P = 0.2: drag maxima at t (g/h)^(1/2) = 24.5, 56.8 and 89.2, period 32.4, mean drag coefficient 0.044 (figure 1). At P = 0.1: period 58, soliton height 0.355 h, level behind the patch -0.18 h, drag 0.013 (figure 4, table 1).
  - The printed numbers come from the regularized equation (eq. 58). Solved here, it gives periods of 58.3 and 31.3; eq. 15 itself gives 54.6 and 28.4.
  - Exact steady forced soliton (eq. 47): eta = a sech^2(k x), a = 4 k^2 / 3, under p = 2 a (F - 1 - 2 k^2 / 3) sech^2(k x).
  - Mass and energy theorem at F = 1 (eqs. 33, 34): soliton height alpha = 2 (1 - h_1), h_1 the depth behind the patch; period (64 / 3^(3/2)) alpha^(-3/2).
  - The experiments that followed (Lee, Yates and Wu 1989, J. Fluid Mech. 199; in item 21's bibliography) tow a bottom bump, not a pressure.

## Nonlinear long waves generated by a moving pressure disturbance

- **URL:** <https://doi.org/10.1017/S0022112096008178>; Casciola, C.M. & Landrini, M. (1996), J. Fluid Mech. 325, 399-418
- **Accessed:** 2026-12-18 (abstract only)
- **Relevance:** The same problem as 22c in a fully nonlinear boundary integral model, set against Boussinesq and KdV models.
- **Key findings:**
  - Near the critical speed the flow stays unsteady and sends waves ahead periodically, with quantitative differences among the three models.
  - At larger amplitudes the waves steepen and break: at the crests of the trailing waves or of those sent ahead, at speeds slightly below and above critical respectively.

## Numerical computations of two-dimensional solitary waves generated by moving disturbances

- **URL:** <https://deepblue.lib.umich.edu/items/af795582-5fc5-48ad-a994-59020c55916f>; Cao, Y., Beck, R.F. & Schultz, W.W. (1993), Int. J. Numer. Methods Fluids 17, 905-920
- **Accessed:** 2026-12-18 (abstract only; the repository refuses scripted downloads)
- **Relevance:** A second fully nonlinear computation of 22c's problem (desingularized boundary integrals), for a surface pressure, a bed bump and a submerged cylinder.
- **Key findings:**
  - A surface pressure makes much larger waves than a bed bump with the same forcing in the fKdV equation.

## Evolution of Pneumatic Tsunami Simulators -- From Concept to Proven Experimental Technique

- **URL:** <https://www.frontiersin.org/journals/built-environment/articles/10.3389/fbuil.2021.674659/pdf>; Chandler, I. et al. (2021), Frontiers in Built Environment 7, 674659 (open access)
- **Accessed:** 2026-12-14 (search result), 2026-12-19 (pages on the second and third generations, figures 9 to 13)
- **Relevance:** A laboratory generator with every part of 22g's system: a vacuum pump, an air valve, a tank of water and the wave it releases. Read as a candidate reference for the coupled generator as a whole.
- **Key findings:**
  - Third generation: a tank 3.96 m wide, 4.0 m tall and 4.45 m long in 1.0 m of water, two side-channel vacuum pumps (Zepher RT-95330) and a 7 inch butterfly valve opened by up to about 31 degrees.
  - Figure 10 plots valve angle, pressure at the tank's base, tank level (1.5 to 3.0 m) and the surface at three gauges for a 200 s N-wave.
  - Not used as a reference: the 20 to 245 s waves are 63 to 769 m long in a flume with 27.6 m of flat bed, so they reflect from the slope while they are made; the largest overtop the slope; the pressure is plotted in volts; the valve's flow coefficient against angle and the pumps' curves are not given.

## Method and apparatus for producing progressive waves suitable for surfing using staggered wave generators in sequence

- **URL:** <https://patents.google.com/patent/US9777494B2/en>; US 9,777,494 B2, Lochtefeld, T.J. & Bastenhof, D., assigned to Surf Loch
- **Accessed:** 2026-12-19 (the passages below checked in the patent's text)
- **Relevance:** Published sizes and timing of a pneumatic pool's chambers, for 22g's pool case.
- **Key findings:**
  - Worked examples take a caisson width of 4.0 m and a starting wave height of 1.0 m on a floor depth of 2.0 m.
  - Neighbors fire about 1 s apart, the time a wave segment takes from one caisson's front wall to the next; the same chambers repeat after 10 s or less to 90 s or more.
  - The pool's walls stand 2 to 10 ft or more above the water.
  - Each caisson has its own compressed-air chamber behind it. No pressures, chamber lengths, lip drafts, valve sizes or fan data are given.

## How the Endless Surf wave technology system works

- **URL:** <https://wavepoolmag.com/how-the-endless-surf-wave-system-works/>; Wave Pool Magazine staff, 8 December 2026. With it: Ginestet, C. (17 March 2021), Guest blog: Pneumatic wave pool technology crash course, <https://wavepoolmag.com/guest-blog-pneumatic-wave-pool-technology-crash-course/>
- **Accessed:** 2026-12-19
- **Relevance:** Searched for a working pool's chamber sizes and pressures (22g); neither article gives any.
- **Key findings:**
  - 34 caissons in one model and 48 in a larger one; waves generally 3 to 6 ft, up to 7 ft.

## Dynamical pressure boundary condition for weakly-compressible smoothed particle hydrodynamics

- **URL:** <https://arxiv.org/html/2403.09485v1>; Zhang, S., Fan, Y., Wu, D., Zhang, C. & Hu, X. (2024), arXiv 2403.09485
- **Accessed:** 2026-12-19
- **Relevance:** The form in which a pressure on the surface enters the particle model's momentum equation (22h).
- **Key findings:**
  - The kernel gradient sums to about zero over a full support (their eq. 8), so the particles missing past an open boundary at a pressure p_t contribute -2 p_t sum_j V_j grad W_ij over the particles that are there (eqs. 9 and 10); the momentum equation gains 2 p_t sum_j m_j / (rho_i rho_j) grad W_ij (eq. 11).
  - The term applies to every particle of the buffer without finding which lie on the boundary, since it vanishes in a full support.
  - Validated on channel and pipe flows in and out of open ends (errors of about 1 to 3 percent), not on a free surface.

## Hydrodynamics of onshore oscillating water column devices: a numerical study using smoothed particle hydrodynamics

- **URL:** <https://pearl.plymouth.ac.uk/handle/10026.1/16527> (record; not reachable by script); Zhu, G., Graham, D., Zheng, S., Hughes, J. & Greaves, D. (2020), Ocean Engineering 218, 108226. Zhu's thesis (2023, University of Plymouth, doi 10.24382/5013): <https://pearl.plymouth.ac.uk/secam-theses/526>
- **Accessed:** 2026-12-19 (abstracts only; the thesis PDF refuses scripted downloads)
- **Relevance:** A single-phase particle model of a chamber behind a thin lip with its air pressure applied to the surface, compared with a published experiment: the candidate laboratory reference for the chamber in 22h.
- **Key findings:**
  - A pneumatic model sets the chamber's air pressure on its free surface from the flow through an orifice, and a regional ghost particle method treats a wall thinner than the kernel's support (from the abstract).
  - Validated under regular waves against published physical and numerical data; which, the abstract does not say.

## SPH chamber model towards pneumatic PTO representation for floating OWC devices

- **URL:** <https://spheric2025.upc.edu/wp-content/uploads/2025/04/2025_SPHERIC_Extended_Abstract_mina_beatrice.pdf>; Mina, B., Tagliafierro, B., Martinez-Estevez, I., Malara, G., Arena, F. & Gomez-Gesteira, M. (2025), 19th International SPHERIC Workshop, Barcelona
- **Accessed:** 2026-12-19
- **Relevance:** A recent particle model that presses on an oscillating water column's chamber and follows its air volume from the water's mass, as 22h does.
- **Key findings:**
  - The air pressure P_air = (K q)^2 enters the pair sum as (P_a + P_air) / (rho_a rho_b) + (P_b + P_air) / (rho_a rho_b) on the chamber's surface particles, found by the divergence of their positions (eq. 4, as printed).
  - The air's volume comes from the count of water particles in the chamber and not from its surface, over an interval longer than the time step (eqs. 2 and 3); the air is taken as incompressible.
  - Against an experiment on a floating chamber (0.3 m wide, draft 0.2 m, depth 0.6 m, waves of 4 cm at 1.5 s) the chamber pressure reads about 15 percent low and noisy, with few particles in the chamber.
