# Generators in the Boundary Element Model

Checks and validations of the boundary element model's generators (`bemSolver.BemSolver`): a pressure applied to the free surface (`applyPressure`), a bed whose nodes move (`moveBed`), and the left wall moving as a piston (`attachPiston`). The moving bed and wall enter the boundary solution as given flux, V . n at the two ends of each element, so the flux may jump at a corner of the bed; two bed nodes at one place make such a corner with no face between them. The air side of a pneumatic generator (`airNetwork`), which drives a chamber's surface pressure, is checked here against closed forms, and the linear theory of a chamber behind a lip (`chamberTheory`) against Porter (2025). The chamber itself runs in the boundary element model (`bemChamber`), checked against that theory. The piston that also absorbs is checked against linear absorption theory, and a pressure moving over the surface against exact linear theory, the hydraulic limit and Wu's (1987) forced KdV theory. The air network and the chambers' water run together as a whole generator (`coupledGenerator`), checked in its linear limits and by its energy balance.

## Contents

- [Exact checks](#exact-checks)
- [A block rising in the bed](#a-block-rising-in-the-bed)
- [The air network](#the-air-network)
- [Chamber theory](#chamber-theory)
- [Chamber in the boundary element model](#chamber-in-the-boundary-element-model)
- [The absorbing piston](#the-absorbing-piston)
- [The moving pressure](#the-moving-pressure)
- [The coupled generator](#the-coupled-generator)
- [Running](#running)

## Exact checks

`tests/testBemGenerators.py`, each against an exact solution set before the runs:

| Check | Reading | Band | Verdict |
| --- | --- | --- | --- |
| A uniform pressure on still water moves nothing | no node moves 1e-12 m; surface flux under 1e-10 m/s | as read | pass |
| The standing mode cos(kx), kd = 1, forced by p = P cos(kx) sin(Omega t), Omega = omega_0 / 2, P = 1e-4 rho g d, follows the forced linear oscillator over three forcing periods | 0.126 percent of its amplitude at 160 nodes a wavelength | 0.5 percent | pass |
| The water's energy over still water against the pressure's work, integrated with the step's Runge-Kutta weights | 3.9e-7 of the energy | 1e-4 | pass |
| A whole bed rising uniformly lifts the surface flat | within 1e-8 m, a step landing where the motion stops | 1e-8 m | pass |
| A block rising beside the wall (b = 2 d, zeta_0 = 0.1 d) leaves the water above still water equal to the water it displaced | 6.0e-5 of b zeta_0 at a surface spacing of d/10, 1.56e-5 at d/20 | 1e-6 | fail |
| A piston's progressive wave at H/d = 0.01 against Biesel's H/S, read over a wavelength of gauges from 3 d out | -0.06, -0.28 and -0.44 percent at kd = 0.5, 1 and 2 | 2 percent | pass |

The block's volume fails as set. The error is a drift of about 2e-6 of b zeta_0 a step that falls fourfold when the spacing halves, the flux balance of linear elements; a single boundary solution balances the block's inflow within 1e-5 to 2.5e-5 of it, and the solver's standing wave keeps its volume to about 5e-5 of the wave's own. A step straddling the instant a bed's motion stops (a jump in its acceleration) reads 6.8e-6 m, so the uniform rise lands a step there, as a run lands on a time it records. The last check is a validation against closed-form linear theory. `pm22a_forcedMode`, `pm22a_block` and `pm22a_piston` show the three that run in time.

## A block rising in the bed

Hammack (1973, J. Fluid Mech. 60) moved a block of a tank's bed, b wide from the end wall (the plane of symmetry of a block 2b wide), up or down in uniform depth, and measured the surface at the wall, at the block's edge and downstream. The runs here move the block as his exponential history, zeta_0 (1 - exp(-alpha t)) with alpha = 1.11 / t_c (his eq. 18), through `waveMakers.BlockBedMotion`, at b / h = 12.2 and h = 1 m. The far wall stands far enough that nothing it sends back reaches a gauge within the record; a peak counts only before a reflection could arrive at 1.1 (gh)^(1/2). The surface spacing is h/10 (h/5 for the creeping motion, whose wave is about 100 h long), the bed's twice it.

| Case | zeta_0 / h | t_c (gh)^(1/2) / b | Gauges | Record t' |
| --- | --- | --- | --- | --- |
| Impulsive | 0.2 | 0.069 | x = 0, x = b | 50 |
| Transitional | 0.1 | 0.39 | x = 0, x = b | 50 |
| Creeping | 0.3 | 8.70 | x = 0, x = b | 200 |
| Downstream | 0.1 | 0.148 | (x - b) / h = 0, 20 | 80 |
| Far field | 0.1 | 0.148 | (x - b) / h = 0, 20, 180, 400 (h/4) | 540 |
| Linear limit | 0.01 | each of the first three | x = 0, x = b | as above |

t' = t (g/h)^(1/2).

### Reference

`reference/hammack1973.json`, digitized before the runs from the CaltechAUTHORS scan at 400 dpi. Linear theory is his eq. 22, integrated here by Simpson's rule (`hammackBlock.linearSurface`); it matches the linear curves of his figures 5a and 6a within 3.4 percent at seven of eight points read and 5.9 percent at the eighth, where data symbols cover the curve, and his text's impulsive limits of zeta_0 at x = 0 and zeta_0 / 2 at x = b (0.999 and 0.500). Figure 7a's own linear curves read 2 to 8 percent under it, its impulsive plateau 0.958 where the text gives 1.0; figure 10b's linear plateau reads 0.050 = zeta_0 / 2, so figure 10's scale holds. Figure 7a's measured curves share its axes: the criteria take them as read, and each record also carries the measured peak scaled by the integral over figure 7a's linear curve, a reading.

### Criteria

Set before the runs: (i) linear limit, the zeta_0 / h = 0.01 runs at x = 0 and b within 0.02 zeta_0 of eq. 22 at the peak and 0.03 zeta_0 rms over the record; (ii) experiment, the leading wave's peak within 10 percent of the measured at x = 0 and b for figure 7a's three motions and at (x - b) / h = 0 and 20 for figure 10a; (iii) resolution, halving the surface spacing moves those peaks by under 2 percent. Readings without criteria: the soliton train at (x - b) / h = 180 and 400, where Hammack estimates viscosity took about 57 percent of the leading soliton's height in his 5 cm tank by 400; the record shapes.

### Results

Linear limit, all pass:

| Motion | Peak error, x = 0 | Peak error, x = b | rms, x = 0 | rms, x = b |
| --- | --- | --- | --- | --- |
| Impulsive | 0.0001 zeta_0 | -0.0019 zeta_0 | 0.0050 | 0.0035 |
| Transitional | 0.0002 | -0.0018 | 0.0019 | 0.0015 |
| Creeping | -0.0001 | -0.0002 | 0.0000 | 0.0001 |

Experiment:

| Case | Gauge | Model | Measured | Error | Verdict | Against the scaled measured |
| --- | --- | --- | --- | --- | --- | --- |
| Impulsive | x = 0 | 0.999 zeta_0 | 0.958 | +4.3 percent | pass | 0.0 percent |
| Impulsive | x = b | 0.463 | 0.530 | -12.7 percent | fail | -15.7 percent |
| Transitional | x = 0 | 0.889 | 0.871 | +2.1 percent | pass | +0.1 percent |
| Transitional | x = b | 0.474 | 0.431 | +10.1 percent | fail | +4.7 percent |
| Creeping | x = 0 | 0.121 | 0.124 | -2.4 percent | pass | -9.5 percent |
| Creeping | x = b | 0.109 | 0.119 | -8.4 percent | pass | -14.2 percent |
| Downstream | (x - b)/h = 0 | 0.0481 h | 0.046 | +4.5 percent | pass | |
| Downstream | (x - b)/h = 20 | 0.0563 h | 0.054 | +4.2 percent | pass | |

The moving bed fails as set: six of eight peaks inside 10 percent, the two failures at the block's edge. Resolution passes: halving the spacing moves every peak by under 0.1 percent. At the block's edge the model stands under linear theory at the experiment's amplitude (0.463 against 0.500 for the impulsive motion at zeta_0 / h = 0.2, 0.474 against 0.493 for the transitional), and matches it at zeta_0 / h = 0.01; the measured stands above linear theory for the impulsive motion and below it for the transitional. Hammack reports nonlinear effects at x = b for impulsive and transitional motions once zeta_0 / h passes 0.2. `pm22b_generation`, `pm22b_downstream` and `pm22b_peaks` show the records.

### Readings without criteria

- **Far field:** the leading soliton reads 0.0716 h at (x - b)/h = 180 and 0.0799 h at 400, +23.5 and +50.8 percent against the measured 0.058 and 0.053 h. An inviscid model should stand high there: Hammack estimates viscosity took about 57 percent of the measured soliton by 400.
- **Cross-check:** Hammack's PBBM computation, started from linear theory at (x - b)/h = 20, puts the leading soliton at 400 40 percent above the measured, and about 60 percent above once its own numerical decay (14 percent) is allowed for; the boundary element model's +50.8 percent lies between. Two models agreeing, not a validation.
- **Volume:** the water above still water keeps the block's displaced volume within 1e-5 to 8e-5 of b zeta_0 over the near-field records, and within 1.1e-3 over the far field's 540 t' at h/4.

## The air network

`airNetwork` models the air side of a pneumatic generator: a fan charges a plenum, inlet valves admit its air to chambers over water columns, and exhaust valves vent the chambers to the atmosphere. The air in each volume follows the polytropic chamber relation dp/dt = (n p / V)(m_net' / rho - dV/dt), integrated as each volume's mass, so the network keeps its mass to round-off. A valve passes the flow of an isentropic nozzle of discharge area C_d A, subsonic or choked, in either direction; a fan passes the volume flow its curve gives at its inlet's density. A chamber's air volume is V_0 - A_c eta_c, with its water level prescribed in these checks.

The checks test the implementation against closed forms and quadratures of its own equations. Fan curves and valve discharge areas are inputs, and no public data from a pool's air system was found, so the network is not validated against hardware.

### Criteria and results

Set before the build (2026-12-18). Errors are the largest over each record.

| Check | Case | Reference | Bound | Result | Status |
| --- | --- | --- | --- | --- | --- |
| 1. Choked blowdown | 1 m^3 at 5 p_atm through C_d A = 1e-3 m^2, n = 1 and 1.4 | p / p_0 = (1 + (n - 1) t / (2 tau))^(-2n / (n - 1)), tau = V / (C_d A Gamma (gamma R T_0)^(1/2)) | 1e-6 relative, while choked | 3.0e-11, 6.3e-11 | pass |
| 2. Subsonic blowdown | the same volume from 1.1 p_atm, n = 1.4, until dp falls to 2 percent | quadrature of dp/dt = -(n p / (rho V)) m'(p) | 1e-6 of dp_0 | 4.3e-11 | pass |
| 2. Orifice law | dp / p = 1e-4; r at the critical ratio | C_d A (2 rho dp)^(1/2); C_d A Gamma (gamma p rho)^(1/2) | 1e-4; 1e-12 | -5.4e-5; 2.2e-16 | pass |
| 3. Fan charge | 100 m^3 plenum, linear curve of 5 kPa shutoff and 10 m^3/s free flow | dp_s (1 - e^(-t / tau)) at n = 1, tau = V dp_s / (p_atm Q_free); quadrature at n = 1.4 | 1e-6 of dp_s | 6.1e-11, 1.7e-10 | pass |
| 4. Water column | shut 50 m^3 chamber of 25 m^2 over a column rising as 0.5 m sin(2 pi t / 8 s) | p_0 (V_0 / V)^n | 1e-9 relative | 2.2e-16, 4.4e-16 | pass |
| 5. Mass | fan, 500 m^3 plenum, four 60 m^3 chambers fired in sequence twice | the network's starting mass | 1e-9 of the total | 1.4e-14 | pass |

All five pass. The orifice law's departure from the incompressible flow at dp / p = 1e-4 is the next term of its series, -(3 / (4 gamma)) dp / p = -5.36e-5. `pm22d_checks` shows checks 1 to 4 against their references.

### Readings without criteria

The firing case of check 5 (`pm22d_firing`): a fan of 12 kPa shutoff and 60 m^3/s free flow charges the 500 m^3 plenum to 11.8 kPa by t = 3 s; four chambers of 30 m^2 then fire 1 s apart for 2 s each (inlet C_d A 2 m^2, exhaust 3 m^2, 0.3 s ramps), twice 8 s apart, their water pushed down 0.6 m and back over 4 s. While they fire the plenum falls to 7.6 kPa. Each chamber peaks at 8.8 to 11.4 kPa, either as its inlet opens onto the plenum (chamber 0, 10.7 kPa) or as the returning water compresses it between its inlet shutting and its exhaust opening (chamber 3, 11.4 kPa). The inlets peak at 52 to 68 kg/s as they open, the exhausts at 84 to 102 kg/s, and the fan's air power averages 88 kW over the 20 s. The sizes are illustrative, not a pool's, and the water levels are prescribed, not driven by the air.

## Chamber theory

`chamberTheory` implements Porter's (2025) linear theory of a pneumatic chamber: a chamber of length a between a thin lip of draft b and a back wall, in depth h, with the air above its surface at an oscillating pressure. It follows his gap formulation, a Galerkin method over the gap under the lip with Chebyshev weights that carry the flow's singularity at the lip's edge (his eqs. 76 to 84). It gives the scattering reflection R^S, the scattered flux q^S, the radiated amplitude A^R and the radiation flux q^R, and from them the chamber pressure p_i and the efficiency E for a turbine parameter Lambda = (Ka)^(1/2) lambda_1~ - i Ka lambda_2~. The kernel's series falls as 1/n^2; it is summed over 4000 modes with its tail removed by Richardson extrapolation. This theory is the reference for the chamber in the boundary element model.

### Reference

`reference/porter2025.json` holds Table 1 as printed (a/h = 1, b/h = 0.5, kh = 1, both of his formulations at P = 0, 1 and 2) and the curves of figures 2 to 5, traced by color from a 400 dpi render of the paper before the theory was run. One pixel is 0.00078 in E and 0.011 in |q^S/q^I|. The captions give two geometries for figures 3 to 5 (figure 3: a/h = 0.696, b/h = 0.25; figures 4 and 5: the two exchanged); the check runs both and keeps the one whose E_max matches figure 5's traced E_max.

### Criteria and results

Set before the theory was run (2026-12-18).

| Check | Bound | Result | Status |
| --- | --- | --- | --- |
| 1. Table 1: q^S and q^R at P = 2 against the printed S column | 1e-3 | 4.1e-5 (P = 0 and 1 likewise) | pass |
| 1. P = 2 against P = 6 | 1e-5 | 6.3e-10 | pass |
| 2. Identities: \|R^S\| = 1, q^S = 2i kh N_0 A^R, B = kh N_0 \|A^R\|^2 | 1e-12 | 3.7e-16 | pass |
| 3. \|q^S/q^I\| at Kh = 0.01, figure 2's four chambers, against 2 | 1 percent | 2.004 to 2.008 | pass |
| 4. Figure 2, b/h = 0.5, a/h = 0.125, 0.25, 0.5, 1: median difference; peak | 0.05; 2 percent at Kh within 0.05 | 0.0017 to 0.0019; peaks within 0.5 percent at Kh within 0.043 | pass |
| 4. Figure 4, lambda_2~ = 0.035: seven curves | median 0.005 in E; peak 0.02 at Kh within 0.1 | medians 1.1e-4 to 1.5e-4; peaks within 0.0023 at Kh within 0.07 | pass |
| 4. Figure 5, lambda_2~ = 0.35: seven curves | as figure 4 | medians 1.0e-4 to 1.6e-4; peaks within 0.0023 at Kh within 0.07 | pass |
| 4. Figure 3, lambda_2~ = 0: six curves (E_max mostly hidden, 222 traced pixels, not judged) | as figure 4 | medians 0.023 to 0.052; peaks up to 0.068 off | fail |

The theory fails as set on figure 3 alone. The geometry is figure 3's caption: E_max at a/h = 0.696, b/h = 0.25 lies within a median of 1.4e-4 of figure 5's trace, and the other caption's geometry 0.35 off, so the captions of figures 4 and 5 exchange a and b.

### Readings without criteria

- **Figure 3's scaling:** with lambda_1~ scaled by (g/h)^(1/2) in place of (g/a)^(1/2), which puts a factor (h/a)^(1/2) = 1.199 on Lambda, all six of figure 3's curves lie within a median of 1.0e-4 to 1.5e-4 of the theory. A single factor fitted over 1.10 to 1.30 lands on 1.1975. Figure 3 was drawn with that scaling; figures 4 and 5 follow eq. 140, as `chamberTheory` does.
- **Energy:** the turbine's power, \|p_i\|^2 Re(Lambda) / (kh N_0) (eq. 31), and 1 - \|R\|^2 both equal E within 1e-10 (tests/testChamberTheory.py).

`pm22e_theory` shows the theory against figures 2 to 5, with figure 3's curves at both scalings.

## Chamber in the boundary element model

`bemChamber.ChamberSolver` runs the chamber fully nonlinear: a lip of thickness t and draft b pierces the surface and splits it into the sea and the chamber, which the tank's right wall closes. One closed boundary carries the bed, the walls, both surfaces and the lip (`solveClosedBoundary`); the lip's faces are graded toward its tip. The chamber's gauge pressure is imposed or set by a linear turbine, Q = lambda_1 P + lambda_2 dP/dt, Q the chamber's water flux. The runs here take figures 3 to 5's geometry: h = 1 m, a/h = 0.696 (lip center to back wall), b/h = 0.25, t/h = 0.01, surfaces at h/25, the lip's faces graded from t/4 by 1.05.

- **Radiation:** the left wall still, P = P_0 r(t) sin(omega t) with P_0 = 0.002 rho g h and r a half-cosine ramp over two periods. The outgoing wave is fitted at nine sea gauges from 3 h to 3 h + one wavelength from the lip, and the chamber's flux at omega, over six periods from 8 T: A^R = rho g a_out / P^ and q^R = i rho omega Q^ / P^.
- **Scattering:** a piston wave of H/h = 0.004 and a linear turbine with lambda_1~ = 1 (lambda_1 = lambda_1~ / (rho (g/a)^(1/2))), lambda_2~ = 0; incident and reflected waves fitted at the same gauges. E = mean(P Q) / (rho g a_I^2 c_g / 2), p_i = P^ / (rho g a_I). The compressible case adds lambda_2~ = 0.35.

The sea is long enough that nothing the left wall sends back reaches a gauge inside the window. The reference is Porter's linear theory (`chamberTheory`, above), which treats the lip as infinitely thin.

### Criteria and results

Set before the build and any run (2026-12-18). Criterion 1 was read on short runs before the batch.

| Check | Case | Bound | Result | Status |
| --- | --- | --- | --- | --- |
| 1. The closed solve on the plain tank against `solveBoundary` | still and with a moving left wall | 1e-12 | within 1e-12 | pass |
| 1. A still tank with the lip stays still | | 1e-10 m/s | within 1e-10 m/s | pass |
| 1. Volume | | 1e-6 | within 1e-6 | pass |
| 1. Energy against the chamber pressure's work | 2.6 periods at the run layout | 1e-4 of the energy | 3.6e-4 | fail |
| 2. Radiation, Kh = 0.8 | radiated amplitude; \|q^R\|; phase of q^R | 3 percent; 3 percent; 3 degrees | +0.70 percent; +1.03 percent; +0.27 degrees | pass |
| 2. Radiation, Kh = 1.5 | as above | as above | +0.30 percent; +1.04 percent; +2.35 degrees | pass |
| 2. Radiation, Kh = 2.5 | as above | as above | -4.87 percent; -3.72 percent; +1.54 degrees | fail |
| 3. Scattering, Kh = 0.8 | E; \|p_i\| | 0.03; 5 percent | 0.8428 against 0.8430; -0.04 percent | pass |
| 3. Scattering, Kh = 1.5 | as above | as above | 0.9122 against 0.9057; +0.30 percent | pass |
| 3. Scattering, Kh = 2.5 | as above | as above | 0.5668 against 0.5898; -1.97 percent | pass |
| 3. Compressible, Kh = 1.5, lambda_2~ = 0.35 | as above | as above | 0.9169 against 0.9010; +0.80 percent | pass |
| 4. Resolution: radiation at Kh = 1.5 with surfaces at h/50 | change of the radiated amplitude; of \|q^R\| | 1 percent | +0.07 percent; -0.01 percent | pass |

The chamber fails as set on criterion 1's energy balance and on radiation at Kh = 2.5; scattering and resolution pass. The energy error sits at the corners where the lip meets the surfaces. An exact harmonic field on the lip's geometry puts the largest flux errors at the surface nodes beside the lip, and they shrink under refinement there, so the solve itself converges. The energy balance does not: uniform surface layouts read between -1.5e-4 and +5.4e-4 of the energy without settling as the spacing falls, and grading both surfaces toward the lip made it worse (9.6e-4 against 2.0e-4 uniform). `pm22e_chamber` shows the boundary and a radiating run, `pm22e_radiation` and `pm22e_scattering` the readings against the theory.

### Readings without criteria

- **The lip's thickness:** at Kh = 2.5 the radiated amplitude reads -2.52 percent at t/h = 0.005 and -4.87 percent at 0.01, \|q^R\| -1.99 and -3.72 percent; a straight line through the two reaches -0.17 and -0.25 percent at zero thickness. Surfaces at h/50 at the same Kh move them by 0.3 and 0.1 points (-4.58 and -3.62 percent). At Kh = 1.5, t/h = 0.02 reads +0.33 percent, +1.54 percent and +4.32 degrees against +0.30 percent, +1.04 percent and +2.35 degrees at 0.01; the line reaches +0.27 percent, +0.54 percent and +0.38 degrees at zero thickness. The Kh = 2.5 failure and the phase of q^R at Kh = 1.5 come from the lip's thickness, which the theory leaves out. The lines go through two thicknesses each, so the zero-thickness values are an estimate, not a result (`pm22e_thickness`).
- **1 - \|R\|^2 against E:** 0.8446 against 0.8428 at Kh = 0.8, 0.9051 against 0.9122 at 1.5, 0.5514 against 0.5668 at 2.5, and 0.9052 against 0.9169 with compressibility. Linear theory makes the two equal; the gaps of 0.002 to 0.015 combine the model's energy error and the wave separation's.
- **Phases:** A^R reads -0.09, +1.76 and +0.53 degrees against theory at Kh = 0.8, 1.5 and 2.5; p_i -0.02, +0.06, -0.12 and +0.06 degrees (the last with compressibility).
- **Energy in the runs:** at each run's end, the water's energy over still water exceeds the pressure's work by 1.6e-4 (Kh = 0.8), 4.8e-4 (1.5) and 7.7e-4 (2.5) of the energy; 3.7e-4 with the thicker lip, 2.2e-3 with the thinner, 6.5e-4 and 1.7e-3 at h/50. A thinner lip and a finer surface both raise it.
- **The left wall:** the inward wave at the radiation gauges is 3.5e-5, 1.4e-3 and 4.8e-3 of the outgoing at Kh = 0.8, 1.5 and 2.5.

## The absorbing piston

`attachPiston(motion, absorbing = True)` lets the left wall take in the waves that come back to it. Its speed is the signal's less (g / d)^(1/2) (eta - eta_target), eta the surface at the node on its face and eta_target the surface its own signal makes there, near field included (Schäffer and Klopman 2000, eq. 1). The gain is exact for long waves alone, so a share |R(kd)| of an arriving wave goes back; linear theory gives it in closed form (`waveMakers.absorptionReflection`, Schäffer and Skourup's balance with the near field), and that theory is the reference. `absorbingPiston.py` runs a flat tank of d = 1 m with surfaces at the shortest judged wavelength over 30, no coarser than d/5:

- **Generation:** a regular wave of H/d = 0.01 at kd = 0.5, 1 and 2 with absorption on, read over a wavelength of gauges from 3 d out before anything returns from the far wall.
- **Packets:** a packet of crest 0.005 d travels toward the piston, its wavenumbers a Gaussian of width 0.4 k_0 about k_0 d = 0.5, 1 and 2. Mansard and Funke's least squares at four gauges from 3 d out separates the waves toward and away from the piston; |R(kd)| is the ratio of their spectra. The same packets run against the piston held still, where |R| = 1.
- **Resonant tank:** 8 pi d long, a regular wave of H/d = 0.01 for 18 periods, the far wall sending all of it back.
- **Focused group:** a NewWave group (JONSWAP, gamma 3.3, k_p d = 1, 256 components from 0.6 to 2.5 f_p) of linear crest 0.005 d, focused 15 d from the rest face.

### Criteria and results

Set before the build and any run (2026-12-18). A packet's lines are judged wherever the arriving spectrum stands above a fifth of its peak.

| Check | Case | Bound | Result | Status |
| --- | --- | --- | --- | --- |
| A. Height against Biesel's H/S | kd = 0.5; 1; 2 | 2 percent | -0.08; -0.31; -0.40 percent | pass |
| B. \|R(kd)\| against linear theory, largest error | k_0 d = 0.5 | 0.01 | 0.0009 | pass |
| | k_0 d = 1 | 0.01 | 0.0013 | pass |
| | k_0 d = 2 | 0.01 | 0.593 at kd = 10.0; 0.0022 over the packet's own lines, kd 1.18 to 3.05 | fail |
| | k_0 d = 2, half spacing | 0.01 | 0.0007 | pass |
| B. Piston held still, \|R\| against 1 | k_0 d = 0.5 | 0.01 | 0.0115 at kd = 0.272; next largest 0.0098 at 0.739 | fail |
| | k_0 d = 1; 2 | 0.01 | 0.0051; 0.0057 | pass |
| B. Halving the spacing at k_0 d = 2, change of \|R\| | kd 1.18 to 3.06 | 0.005 | 0.0015 | pass |
| C. Leaving wave over its target against 1 / \|1 - R e^(-2ikL)\| | kd = 0.5 | 0.02 | 0.9803 against 0.9813 | pass |
| | kd = 1 | 0.02 | 0.9441 against 0.9449 | pass |
| D. Focused group against its components' linear sum | crest; time; rms over 2 T_p either side | 2 percent; 0.05 T_p; 3 percent of the crest | +0.27 percent; -0.0018 T_p; 0.36 percent, in the 49.6 d tank ([Tank length](#tank-length)) | pass |

The absorbing piston fails as set on B, at one spectral line in each of two cases; generation, the resonant tank, the focused group and resolution pass. `pm22f_absorption` shows |R| across frequency, `pm22f_packet` a packet against the piston and against the wall, `pm22f_generation` A and C, and `pm22f_focused` D.

- **k_0 d = 2:** the failing line is the separation's. Gauges a tenth of lambda_0 apart stand half a wavelength apart at k = 5 k_0, kd = 10, where no least squares can tell the two directions from each other; its condition number there is 463 against 1.0 to 2.3 over the packet's lines. The line passes the separation's own cutoff (1e3), and what little the gauges hold there comes out magnified to 0.31 of the packet's peak. At half the spacing the line stays under a fifth of the peak.
- **k_0 d = 0.5, piston held still:** the errors at the two edges of the packet's band are second order in its height. At half the crest they fall from +0.0115 to +0.0060 at kd = 0.272 and from -0.0098 to -0.0039 at kd = 0.739 (`wall0.5half`, a reading).

### Tank length

Two layouts let the far wall's reflection into the record, and the cases they affect were run again in longer tanks with the criteria unchanged. The layout rules as they stand: the reflected packet stays under a hundredth of the crest at the packet gauges, and the reflection of the piston's whole linear field under a thousandth of the crest at the focus. The short-tank records are kept as `results/absorbingPiston_<case>_shortTank.json`.

| Case | Short tank | Reading | Tank judged above |
| --- | --- | --- | --- |
| k_0 d = 2, absorbing | 17.8 d | 0.593 at kd = 10 (fails) | 26.5 d |
| k_0 d = 2, half spacing | 17.8 d | 0.0036 | 26.5 d |
| k_0 d = 2, piston held still | 17.8 d | 0.353 at kd = 1.03 (fails) | 26.5 d |
| Focused group | 30.7 d | crest +2.37 percent (fails), rms 2.50 percent | 49.6 d |

The focused tank has to hold back the early, unfocused part of the train, which reflects from the far wall and returns to the focus as the group arrives. The short tank's record matches the piston's linear field with the far wall's image added within +0.30 percent at the crest and 0.35 percent rms.

### Readings without criteria

- **The correction:** while it generates, the piston corrects its signal's amplitude by 0.018, 0.028 and 0.085 at kd = 0.5, 1 and 2. In the resonant tank the correction reaches 1.03 and 1.23 of the signal, since it takes in a wave as high as the one it makes.
- **Focused group, second order:** Sharma and Dean's bound waves of the same components stand at +0.24 percent of the crest at the focus, against the model's +0.27 percent over the linear sum, and correlate 0.68 with its departure over the judged window.

## The moving pressure

`waveMakers.MovingPressure` is Wu's (1987) pressure patch, p = (P / 2)(1 + cos(2 pi s / L)) over |s| <= L / 2 about its center, put on still water at t = 0 and moving at U = F (g h)^(1/2) from then on; `BemSolver.applyPressure` takes it. `movingPressure.py` runs it along a flat closed tank, h = 1 m. Lengths here are over h, times over (h / g)^(1/2) and P over rho g h. No experiment with a moving surface pressure was found: Lee, Yates and Wu (1989) tow a bump on the bed. The references are computed in the script:

- **Linear transient (P = 1e-4, L = 2):** exact. Each mode of the closed tank is an oscillator forced by the patch, and its Duhamel integral has a closed form, so the walls are in the reference.
- **Lee wave (the same patch at F = 0.6):** the steady wave of tanh(k) / k = F^2 behind the patch, amplitude 3.417 P.
- **Hydraulic limit (P = 0.1, L = 60):** the steady level under a long patch, fully nonlinear and without dispersion, F^2 (1 / D^2 - 1) / 2 + D - 1 + P = 0 for the depth D. Nonlinearity moves it 10 percent from linear theory at F = 0.5 and 34 percent at F = 1.5.
- **Solitons (L = 2, F = 1):** Wu's forced KdV equation (his eq. 15), solved by a Fourier method that keeps his exact forced soliton within 5e-9. The theory is approximate, so this comparison is a cross-check, not a validation.

### Criteria and results

| Criterion, set before the runs | Reading | Verdict |
| --- | --- | --- |
| (A) Linear surface over the whole tank at the end within 2 percent of its largest height, rms; highest crest within 2 percent | F = 0.6: 1.26 percent, crest +0.26; F = 1: 0.68, +0.51; F = 1.3: 0.66, +0.29 | pass |
| (B) Lee wave's amplitude within 2 percent | +0.08 percent | pass |
| (C) Level at the long patch's center within 2 percent of the closed form's deflection | F = 1.5: -0.79 percent; F = 0.5: -2.42 in a tank of 170, -0.41 in a tank of 230 | F = 1.5 passes; F = 0.5 fails as set in the shorter tank, passes in the longer |
| (D) At P = 0.1 the period between the first two drag maxima and the first soliton's height within 10 percent of the forced KdV solution's; both departures smaller at P = 0.05 | P = 0.1: period 47.3 against 54.7 (-13.5 percent), soliton 0.473 against 0.363 (+30 percent); P = 0.05: 99.1 against 106.2 (-6.7 percent), 0.266 against 0.232 (+15 percent) | fails as set at P = 0.1; the trend passes |
| (E) Half the spacing moves the F = 1 crest, and the P = 0.1 period and first soliton, by under 1 percent | -0.33 percent; under 0.1 in time (0.2 percent); +0.78 percent | pass |
| (F) Energy over still water within 1e-3 of the pressure's work in every run | linear runs within 5.3e-4, long patches within 3.1e-5; solitons -2.0e-2 (P = 0.1), -3.8e-3 (half the spacing), -4.9e-3 (P = 0.05), -4.7e-3 (P = 0.2) | linear and long-patch runs pass; the four soliton runs fail as set |

**(C), F = 0.5.** The wave that leaves the patch as it starts comes back off the tank's left wall and reaches the patch's center from t = 95 on. In the tank of 170 the exact linear level there is 5.9 percent off its steady value at t = 120, and 0.0 percent with the walls out of reach. The tank of 230 starts the patch 65 from the left wall, where reflections need until t = 200; its level stays within 0.7 percent of the closed form from t = 95 on.

**(D).** The departures belong mostly to the theory. Half the spacing moves the model by under 1 percent, and half the pressure halves both departures, as it should for a theory exact only as P goes to zero. The solitons are also the right waves once shed (below). Two pressures do not prove the limit, and no reference here checks the height of the shed soliton within 10 percent.

**(F).** The soliton runs smooth the surface every 50 steps and carry steep waves for a long time on nodes h/5 apart. Half the spacing cuts the loss about fivefold while the first soliton grows by 0.8 percent, so the loss does not explain (D).

### Readings without criteria

- **Shed soliton against the exact solitary wave.** Chosen after the first soliton run. Clear of the patch and running onto still water, the first soliton should be the solitary wave of its height. Its speed over the last six frames is 1.2057 at 0.473 h high against 1.2059 exact (`waveTheory.exactSolitaryWave`), 1.2042 against 1.2045 at the coarser spacing, and 1.1232 against 1.1233 at P = 0.05: within 0.03 percent in all three.
- **Drag.** Its mean over a cycle is 0.0206 rho g h^2 at P = 0.1 against 0.0123 in the forced KdV theory (+68 percent), and 0.00434 against 0.00326 at P = 0.05 (+33 percent). The departure halves with the pressure here too.
- **Level behind the patch.** It stands 0.201 h below still water at P = 0.1 and 0.128 h at 0.05. Wu's theorem, a soliton height of twice that drop, gives 0.402 and 0.256 against first solitons of 0.473 and 0.266.
- **P = 0.2.** The surface overturns under the patch at t = 10.7, 0.57 h ahead of its center and 0.55 h above still water, before any soliton leaves. The forced KdV theory, which cannot overturn, sheds solitons there every 28.
- **Wu's printed periods** (58 at P = 0.1, 32.4 at 0.2) belong to his regularized equation (eq. 58), which gives 58.3 and 31.3 here; his eq. 15 gives 54.6 and 28.4.

## The coupled generator

`coupledGenerator.CoupledGenerator` closes the air network and the chambers' water together: the chamber's gauge pressure presses on its water, and the water's level sets the chamber's air volume. Each chamber drives its own two-dimensional slice of water as wide as the chamber. The chambers share the plenum and the fan and exchange no water, which is exact for chambers fired together along a straight wall and leaves the wave's direction along the wall out of a peel. Over each water step the air's masses are integrated by LSODA under a polynomial of the chamber's volume, corrected once from the water's own step, and the pressure enters the water through its exact impulse.

**The generator as a whole is not validated.** No reference with a full system's inputs was found. The checks are its linear limits against Porter's theory, its own energy balance and its resolution.

The pool chamber has h = 2.0 m, a width of 4.0 m, neighbors fired 1 s apart and cycles 10 s apart, values Surf Loch's patent (US 9,777,494 B2) gives as examples. The rest is illustrative, because no published values were found: chamber length 3.0 m, lip 1.2 m deep and 0.2 m thick, freeboard 2.0 m, inlet C_d A 0.6 m^2, exhaust 0.12 m^2, inlets that start to shut 1.2 s after they start to open, with ramps of 0.4 s, and for four chambers a 200 m^3 plenum and a fan of 60 m^3/s free flow. The plenum starts at the fan's shutoff pressure, 6 kPa.

- **absorption1.5:** the chamber section's compressible case at Kh = 1.5 with its linear turbine replaced by one valve inside its linear stretch and V_0 = lambda_2 gamma p_a W.
- **firingLinear:** one pool chamber with a thin lip (t/h = 0.01) fired from 60 Pa. The reference is the Fourier synthesis of A^R P and q^R P under the run's own chamber pressure.
- **single, singleFine:** one pool chamber on a quarter of the plenum and fan, surfaces at h/25 and h/50.
- **sequence:** four chambers on the whole plenum, two cycles.

### Criteria and results

Set before the build and any run (2026-12-19).

| Check | Bound | Result | Status |
| --- | --- | --- | --- |
| 1. Still water under air at rest stays still | 1e-10 m/s | within 1e-10 m/s | pass |
| 1. Air mass, with what left for the atmosphere | 1e-9 | 4.0e-15 | pass |
| 1. Fan's work = stored change + valve losses + work on the water | 1e-6 of the fan's work | 2.6e-9 | pass |
| 1. Order of the coupled step on a shut chamber's oscillation | at least 3 | 4.2 to 4.4 | pass |
| 1. Two chambers fired together against one on half the plenum and fan | 1e-6 | 4.8e-9 | pass |
| 2. absorption1.5 against Porter: E; \|p_i\| | 0.03; 5 percent | 0.9169 against 0.9010; +0.79 percent | pass |
| 2. absorption1.5 against the linear turbine's run: E; \|p_i\| | 0.005; 0.5 percent | -4e-6; -0.001 percent | pass |
| 3. firingLinear, sea 3 h in front of the lip: rms; crest | 3 percent; 3 percent | 0.67 percent; -0.36 percent | pass |
| 3. firingLinear, chamber's mean level: rms over its largest fall | 3 percent | 0.49 percent | pass |
| 4. single: air's balance; water's energy over the work on it | 1e-6; 1 percent | 5.2e-10; +0.06 percent | pass |
| 4. sequence, the same | 1e-6; 1 percent, over both cycles | 1.4e-9; +0.05 percent, stopped at 12.26 of 21 s | fail |
| 5. Half the spacing: wave height at 3 h; work on the water | 2 percent | -0.02 percent; -0.03 percent | pass |

**(3), the theory's synthesis.** The Fourier synthesis repeats after a set number of run lengths. The run was first read at 8, where the theory's long slosh wrapped onto its own start and the readings were 1.56, +0.15 and 0.72 percent, inside the same bands. The table takes the converged value, 128.

**The sequence fails as set.** Its balances hold up to the stop, but the run does not reach its end. The first chamber's second firing meets a slosh standing 0.3 m high at the lip, 10 s after the first; as the inlet shuts, the water beside the lip rises and overturns inside the chamber, and the model cannot follow it (`pm22g_secondFiring`). The 6 kPa came from short runs of one chamber on a quarter of the plenum, where a second firing holds. The whole plenum sags less under one chamber, to 5.6 kPa as the first inlet opens against 4.6, and the first chamber peaks at 5.75 kPa against 5.13. One chamber on the whole plenum stops on its second firing at 6.0, 5.6 and 5.3 kPa and holds at 5.0.

**The same sequence at 5 kPa runs to its end** (`sequenceLower`, added after the failure and read beside it, not one of the judged cases). Both cycles complete, the air's balance closes within 2.5e-9 of the fan's work and the water's energy stays within 0.06 percent of the work on it. The first chamber's slosh stands 0.2 m high at the lip as it fires again, and its steepest surface reaches dx/ds = 0.60, short of upright (0).

The model has nothing to damp the slosh, where a real chamber loses energy to turbulence at the lip, so this limit belongs to the model and not to a pool.

`pm22g_firing` shows one chamber through its firing, `pm22g_linear` checks 2 and 3, `pm22g_energy` check 4 and where the fan's work goes, `pm22g_sequence` and `pm22g_sequenceLower` the four chambers.

### Readings without criteria

- **Wave height:** one push makes a wave of 0.47 m from crest to trough at 3 h on a quarter of the plenum, 0.54 to 0.55 m on the whole one. In the short runs a single push at 7 kPa held and made 0.57 m; at 10 to 12 kPa the water overturned inside the chamber at every chamber length tried, 2 to 4 m. The patent's example of 1.0 m on 2.0 m of water is out of this model's reach with these inputs.
- **Plenum sag:** in the sequence's first cycle the plenum falls from 6.0 to 5.1 kPa as each inlet opens. The four waves stand 0.551, 0.537, 0.537 and 0.544 m: the sag costs the later chambers 1 to 3 percent. At 5 kPa it falls to 4.3 and the waves stand 0.474, 0.464, 0.464 and 0.470 m, 1 to 2 percent down.
- **Second cycle:** at 5 kPa the waves are 0.9 to 1.0 percent higher than the first cycle's (0.479, 0.469, 0.469 and 0.474 m), on water still moving from it.
- **Where the fan's work goes:** single: 77 percent to the water, 10 to the inlet valves, 13 to the exhausts, of 25.0 kJ. The sequence's first cycle: 77, 8 and 15 percent of 134 kJ. Both cycles at 5 kPa: 79, 8 and 13 percent of 195 kJ. The fan's Q dp is 1.6 to 1.9 percent above its work in the balance: Q dp keeps the air at its inlet density, and the balance follows the density as the fan compresses it.
- **Returning water:** it compresses the chamber's air through the exhaust to 0.78 kPa at t = 3.4 s in single, 1.0 kPa in the sequence.
- **The slosh:** the chamber's mean level settles to 1 cm within 10 s of a firing. The side-to-side slosh persists past 26 s.

## Running

```bash
python hammackBlock.py check
python hammackBlock.py impulsive --spacing 0.1
python airNetworkChecks.py
python chamberTheoryChecks.py
python chamberBem.py radiation1.5
python absorbingPiston.py packet1
python absorbingPiston.py plan
python movingPressure.py linear1
python movingPressure.py reference
python movingPressure.py compare
python coupledGeneratorRuns.py single
python coupledGeneratorRuns.py compare
```

`check` integrates eq. 22 against figures 5a, 6a and 7a and writes `results/hammackBlock_linearCheck.json`; each case writes `results/hammackBlock_<case>_<spacing>.json`. The near-field cases take 3 to 15 minutes on the CPU at h/10, the far field 10 hours at h/4. `airNetworkChecks.py` runs the air network's five checks in about 9 seconds and writes `results/airNetwork_checks.json`. `chamberTheoryChecks.py` checks the chamber theory against Porter's table and figures in about 2 minutes and writes `results/chamberTheory_checks.json`. Each `chamberBem.py` case writes `results/chamberBem_<case>.json`; the cases take 6 minutes (radiation at Kh = 2.5) to 5.5 hours (scattering at Kh = 0.8, whose sea is longest) on one CPU core with two BLAS threads. Each `absorbingPiston.py` case writes `results/absorbingPiston_<case>.json` in 2 to 14 minutes, the half spacing in 1.1 hours and the focused group in 2.9 hours; `plan` prints every case's tank length, nodes and record. Each `movingPressure.py` case writes `results/movingPressure_<case>.json`: 9 to 26 minutes for most, 1 to 2.1 hours for `linear1fine`, `linear0.6` and `soliton0.1`, 7.2 and 7.6 hours for `soliton0.1fine` and `soliton0.05`, each with two BLAS threads. `reference` checks the forced KdV solver and the lee wave's reading and writes `results/movingPressure_reference.json`; `compare` prints the readings that take more than one run and the shed solitons' speeds. Each `coupledGeneratorRuns.py` case writes `results/coupledGenerator_<case>.json`: 6 to 7 minutes for `firingLinear` and `single`, 42 minutes for `singleFine`, 1.8 hours for `absorption1.5`, and 56 minutes for a sequence that runs to its end; `--surfaces` also keeps the surfaces every 0.1 s, and `compare` judges every record there is.
