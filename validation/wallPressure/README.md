# Wall Pressure

Runs that judge the pressure the particle model puts on a tank's walls when the tank rolls and its water strikes them. The tank is SPHERIC's sloshing wave impact benchmark (test 10; Souto-Iglesias and Botia-Vera, UPM): a closed tank rolled about the center of its floor, with pressure measured at 20 kHz on its walls and roof. The model holds the tank still and gives the water the rolling frame's forces (`WcsphSolver.attachRoll`, `pysurf.rollingTank`), and reads each sensor as the wall pressure averaged over the sensor's face (`WcsphSolver.attachProbes`). Two references: linear sloshing theory for a gentle roll (`pysurf.sloshingTheory`, 30c), and the benchmark's measured impacts (30d). Every run uses the δ-SPH scheme of the breaking runs with h = 3 spacings (`common.tankScheme`) on the GPU, with the tank's faces carrying the container's standoff force (`ContainerBoundary.standoffAccelerations`, beta = 0.1).

The standoff force pushes fluid within half a spacing of a face back along the face's inward normal, beta c0^2 / r0 (1 - d / r0)^2 at a distance d under r0 = spacing / 2, zero where the lattice holds the fluid. Without it the extrapolated wall lets fluid pressed slowly toward a face walk onto it: the density diffusion, which runs over fluid pairs only, removes the compression the wall pairs add, and the kernel's gradient falls to zero at short range. The container's enforcement then holds what reaches a face there with no velocity through it, and its density never rises to push it off; on the floor such particles gather into stacks at one spot. In a dam break in this tank at L / 242 that put 13 percent of the fluid on the faces by 3 s, and in the lateral cases at L / 968 8 to 10 percent by the fourth impact. With the force no fluid comes within a quarter spacing of a face in the same dam break, its front stays within 1.6 percent of the run without it, and 30c at L / 242 reads 0.75 and 1.05 percent RMS against 0.66 and 0.85 without it.

## Contents

- [Verdicts](#verdicts)
- [The tank](#the-tank)
- [Rolling frame against linear theory](#rolling-frame-against-linear-theory)
- [Wall friction in a channel](#wall-friction-in-a-channel)
- [Front and back walls](#front-and-back-walls)
- [SPHERIC test 10](#spheric-test-10)
  - [Surface against the laboratory's videos](#surface-against-the-laboratorys-videos)
  - [How the wave follows the roll](#how-the-wave-follows-the-roll)
- [Limits of the model](#limits-of-the-model)
- [Figures](#figures)
- [Running](#running)
- [Sources](#sources)

## Verdicts

The criteria were set before any run, on 2026-12-22 and for the plates on 2026-12-23. The references are closed forms, except 30d's measured data. The channel reading carries no criterion.

| Criterion | Case | Reference | Reading | Band | Verdict |
| --- | --- | --- | --- | --- | --- |
| 30c | sensor 2, L / 484 | linear theory | 1.05 percent RMS of the theory's largest | 5 percent | pass |
| 30c | sensor 6, L / 484 | linear theory | 1.62 percent RMS of the theory's largest | 5 percent | pass |
| none set | walls with friction, 20 to 40 spacings across | a channel's flow from rest, closed form | 0.92 to 0.64 percent RMS of the largest speed | none | reading |
| plates, start | a flow from rest between plates | plane Poiseuille start-up, closed form | 0.89 percent RMS of the steady mean | 1 percent | pass |
| plates, roll | sensors 2 and 6, plates 62 mm apart, L / 242 | linear theory between plates | 0.43 and 0.58 percent RMS of the theory's largest | 5 percent | pass |
| plates, roll | sensors 2 and 6, plates 20 mm apart, L / 242 | linear theory between plates | 0.44 and 0.48 percent RMS of the theory's largest | 5 percent | pass |
| none set | surface along the tank, lateral oil with friction and drag, L / 968 | the laboratory's video | 4.4 to 9.0 mm RMS at the four impacts, fill 93 mm | none | reading |
| 30d A to D | four cases, L / 1936 | SPHERIC test 10 | no run at L / 1936 | see [Criteria](#criteria) | none |

The rolling frame, the walls' pressure in it and the probes reproduce linear theory within 2 percent RMS. Test 10 has no verdict: its criteria are judged at L / 1936, which has not been run. At L / 484 and L / 968 every run misses criterion A, the impacts' timing, and the peaks fall outside their bands in all but one, so the model is not validated for impact pressure. [Results](#results) gives the readings.

## The tank

A Plexiglas tank 900 mm long, 508 mm high and 62 mm across, closed, rolled about the center of its floor. The axes put the pivot at the origin: the floor at y = 0 from x = -0.45 to 0.45 m, the roof at y = 0.508 m. The roll angle phi is counterclockwise positive and raises the +x end. Six sensors sit flush with the walls, as the benchmark's figure 1 places them:

| Sensor | Wall | Position |
| --- | --- | --- |
| 1 | left | y = 93 mm, the still level of the low fill |
| 2 | left | y = 299 mm |
| 3 | roof | 25 mm from the left wall |
| 4 | roof | 50 mm from the right wall |
| 5 | right | y = 483 mm |
| 6 | right | y = 222 mm |

The sensors are KULITE XTL-190(M) piezoresistive gauges, 5 psi, 5 mm across, with a natural frequency above 150 kHz (Part 0, section 2.3.1). The benchmark's package does not name them. Each probe averages the wall pressure over five points spread across the 5 mm face (`common.probePoints`), each point the extrapolated wall pressure formula evaluated on the face: the Shepard average of p + rho g_eff . d over the fluid in its support, with the rolling frame's body force in g_eff. A point counts only while its support holds at least half the fluid volume of a wet wall point (V >= 0.25), so a stray drop does not read as a wet sensor. The steps' face pressures are averaged into the experiment's 50 microsecond samples before any peak is read.

`pm30d_setup` shows the tank, its sensors, the two fills and each case's roll.

## Rolling frame against linear theory

`linearRoll.py` rolls the tank gently at the high fill and compares the pressure at sensors 2 and 6 with linear potential flow for the same roll.

- **Roll:** theta = 0.5 deg r(t) sin(2 pi t / T), T = 1.5 T1 = 1.752 s, r rising as a half cosine over the first period; four periods. Small and away from resonance, so linear theory holds.
- **Water:** 355.6 mm rounded to whole lattice rows (355.2 mm at L / 484), fresh water, c0 = 10 sqrt(g H) = 18.7 m/s.
- **Theory:** the Stokes-Joukowski potential of the rotating rectangle plus 40 sloshing modes, each odd mode forced by theta'' and theta (`LinearRollTank`, 400 terms in the rectangle's series). The pressure at a wall point is p = rho g (H - y) - rho g x theta - rho theta'' Psi - rho sum R_n'' phi_n. It is derived in the module and checked as a solution of its own problem (tests/testSloshingTheory.py): Psi is harmonic and meets its four wall conditions, the modal projections match quadrature, the assembled flow meets the linearized surface conditions to 0.2 percent, and held at an angle the surface lies level in the ground. Its first natural period at the high fill matches the benchmark's 1.1676 s within 2e-4.
- **Dynamic pressure:** the rolled run's probe less a still run's under the same settings, both in 2 ms samples. The lattice's surface sits half a spacing above its top row (9 Pa of head at L / 484 against a signal near 90 Pa) and the scheme drifts slowly at rest; the roll causes neither. The theory's is p - rho g (H - y). Both are low-passed at 20 Hz (4th order Butterworth, forward and back).

**Criterion** (set before any run): at L / 484 the dynamic pressure at each sensor within 5 percent RMS of the theory's largest value over the run.

| Spacing | Sensor | RMS, share of the theory's largest | Largest, theory | Peak, particles over theory | Still run's drift over 7 s | Fluid particles | GPU time, roll and still |
| --- | --- | --- | --- | --- | --- | --- | --- |
| L / 484 (1.86 mm) | 2 | 1.05 percent | 97.4 Pa | +1.4 percent | 5.3 Pa | 92,444 | 15 and 15 min |
| L / 484 | 6 | 1.62 percent | 89.5 Pa | +4.1 percent | 17.9 Pa | | |
| L / 242 (3.72 mm) | 2 | 0.75 percent | 97.3 Pa | +0.9 percent | 1.5 Pa | 23,232 | 4 and 3 min |
| L / 242 | 6 | 1.05 percent | 89.4 Pa | +3.4 percent | 7.7 Pa | | |

Passes. Most of what remains is the water column's vertical acoustic mode at the artificial sound speed: the residual's spectrum peaks at 12.6 to 13.7 Hz, where c0 / 4H = 13.1 Hz for a column with a rigid floor and a free surface. The 20 Hz low-pass keeps it, and it rings more at the finer spacing, which damps less. `pm30c_linearRoll` shows both sensors at both spacings and the particles less the theory.

## Wall friction in a channel

The particle walls are free-slip by default. `SimulationConfig.wallFriction` carries the fluid's own viscosity to the pairs of fluid and wall particles, each wall particle taking the reflected velocity of Adami et al. (2012). `channelFlow.py` checks it on fluid between two walls 20 mm apart, periodic along them, driven from rest by a constant body force, against the closed form (Batchelor 1967, sec. 4.3). The fluid is the oil, at Reynolds number 2, on test 10's kernel and oil viscosity; the density diffusion is Antuono's, since the channel has no hydrostatic state.

| Spacings across | RMS error at nu t / D^2 = 0.6, share of the largest speed | Largest speed's error |
| --- | --- | --- |
| 20 | 0.92 percent | -1.1 percent |
| 30 | 0.81 percent | -0.7 percent |
| 40 | 0.64 percent | -0.5 percent |

While the layer on each wall is thin the kernel smears it and the walls drag too little. The momentum the walls have taken, over the closed form's, is the same at 40 and 60 spacings across:

| sqrt(nu t) / h | 0.25 | 0.5 | 1 | 1.5 | 2 |
| --- | --- | --- | --- | --- | --- |
| Taken over exact | 0.51 | 0.81 | 0.97 | 1.00 | 1.00 |

For the lateral oil the Stokes layer sqrt(2 nu / omega) is 5.0 mm, against h = 5.6 mm at L / 484 and 1.4 mm at L / 1936. Water's is 0.7 mm. The judged runs keep free-slip walls; `test10.py --wallFriction` turns the friction on.

## Front and back walls

A 2D run leaves out the tank's front and back walls, 62 mm apart. `SimulationConfig.plateGap` adds the laminar drag they put on the flow's mean across the gap (`pysurf.plateDrag`). A flow between plates b apart answers a driving acceleration G as s W = F(s) G, F = 1 - tanh(q) / q with q = (b / 2) sqrt(s / nu), in the Laplace variable s. The drag this leaves is 12 nu / b^2 on the velocity, plus 8 nu / b^2 on its difference from each of a series of lagged copies of itself, which each particle carries. Twelve copies are exact and a thirteenth stands for the rest; the sum stays within 0.42 percent of the flow's inertia at every frequency (tests/testPlateDrag.py). The drag is linear in the velocity and assumes laminar layers and particles that wet both walls.

`plateFlow.py` checks it on two flows, both with the oil's viscosity.

- **From rest between plates.** Particles between free-slip walls, periodic along a constant body force, plates 20 mm apart, against the mean of plane Poiseuille flow's start-up (Batchelor 1967, sec. 4.3) at twenty times to nu t / b^2 = 0.6. Criterion: within 1 percent RMS of the steady mean. It reads 0.89 percent at the scheme's own step, 7 ms, and 0.25 percent at a tenth of it. Test 10's step is near 0.02 ms.
- **Gentle roll.** 30c's roll at L / 242 with plates 62 and 20 mm apart, less a still run between the same plates, against linear sloshing between plates (`LinearRollTank.solveBetweenPlates`). Criterion: 30c's 5 percent RMS.

| Plates | Sensor | RMS from the theory with plates | Peak, particles over theory | RMS from the theory without plates |
| --- | --- | --- | --- | --- |
| 62 mm | 2 | 0.43 percent | +0.2 percent | 16.8 percent |
| 62 mm | 6 | 0.58 percent | -0.0 percent | 15.0 percent |
| 20 mm | 2 | 0.44 percent | -0.2 percent | 34.5 percent |
| 20 mm | 6 | 0.48 percent | +0.4 percent | 30.2 percent |

The still run must have the plates too. The water column rings at c0 / 4H from its seeding, and the plates lower the ring from 13.02 to 12.90 Hz (62 mm) and 12.73 Hz (20 mm), against 12.96 and 12.72 Hz from F(s). Less a still run without plates, the two rings no longer cancel and the same rolled records read 3.5 to 11.8 percent. `pm30_plates` shows both flows.

The judged test 10 runs leave the plates out; `test10.py --plates` turns them on.

## SPHERIC test 10

### Case

Each case is driven by its own representative run's roll: the package's smoothing spline of the measured angle, with its rate and acceleration (`RollMotion.fromRecord`), from rest at t = 0.

| Case | Fill | Period | Sensor | Representative run's peaks [mbar] | Impact 1 over the 102 runs: mean, cv, p5 to p95 [mbar] |
| --- | --- | --- | --- | --- | --- |
| lateralWater | 93 mm | 0.85 T1 (1.637 s) | 1 | 36.8, 38.9, 26.6, 71.5 | 37.1, 0.20, 27.0 to 50.2 |
| lateralOil | 93 mm | 0.80 T1 (1.541 s) | 1 | 7.06, 6.60, 5.64, 5.64 | 6.8, 0.02, 6.6 to 7.1 |
| roofWater | 355.6 mm | T1 (1.170 s) | 3 | 43.0, 47.3, 228.1, 133.3 | 43.0, 0.18, 32.3 to 56.9 |
| roofOil | 355.6 mm | T1 (1.171 s) | 3 | 20.2, 37.3, 42.8, 29.5 | 20.2, 0.12, 16.4 to 24.0 |

The roll is about plus and minus 4 degrees in every record. An impact is a run of the sensor's pressure above 0.7 times the 102 runs' 5th percentile first peak, its peak the largest sample in it; impacts stand at least half a roll period apart (`sphericTest10.impacts`). The same rule reads the representative run and the particles.

**Fluids.** Water: rho 998 kg/m^3, nu 8.96e-7 m^2/s. Sunflower oil: rho 900 kg/m^3, nu 5e-5 m^2/s. The package's table 1 lists the oil at 990 kg/m^3, but its own mu / nu = 0.045 / 5e-5 gives 900, as Part 0's table 1 does; the water and glycerin rows satisfy mu / nu = rho. Part 0's uncertainty example is the lateral water case's first peak, 37.10 mbar mean and 7.32 mbar standard deviation over 100 runs, which the package's repeatability file reproduces over its 102.

**Scheme.** 2D, single phase, the tank closed. Water keeps the scheme's alpha 0.01 and carries its nu; oil carries nu with alpha 0, since alpha 0.01 would add about as much again (alpha h c0 / 8). c0 by rule: ten times the largest fluid speed before the fourth impact in a run at L / 484 with c0 = 40 m/s, rounded up to 5 m/s.

### Runs

| Case | Largest speed at L / 484, c0 40 m/s | c0 by the rule | Fluid particles at L / 484, 968, 1936 |
| --- | --- | --- | --- |
| lateralWater | 4.88 m/s | 50 m/s | 24,200; 96,800; 387,200 |
| lateralOil | 5.93 m/s | 60 m/s | 24,200; 96,800; 387,200 |
| roofWater | 9.30 m/s | 95 m/s | 92,444; 369,776; 1,481,040 |
| roofOil | 11.35 m/s | 115 m/s | 92,444; 369,776; 1,481,040 |

Spacings are L / 484, 968 and 1936 (1.86, 0.93 and 0.465 mm; H/dx 50, 100 and 200 at the low fill), so the tank holds whole cells. Every case has run at L / 484 and L / 968. L / 1936 and L / 968 at twice c0 have not: by the finished runs' step rates they need about 220 and 58 hours on an RTX 2070 SUPER. L / 968 also keeps the fluid every 10 ms within 0.1 s of each measured impact. Each run ends 0.3 s after the representative run's fourth impact.

### Criteria

Set on 2026-12-22 before any run, per case at L / 1936:

- **A.** Each of the first four impacts' peak within 0.02 T of the representative run's.
- **B.** The first two impacts' peaks inside the 102 runs' 5th to 95th percentiles.
- **C.** The record low-passed at 20 Hz (4th order Butterworth, forward and back) within 15 percent RMS of the representative run's low-passed maximum, from t = 0 to 0.2 s past its fourth impact.
- **D.** From L / 968 to L / 1936 the low-passed record moves under 5 percent RMS of that maximum.

Readings without criteria: impacts 3 and 4 against their percentiles; the peaks at each spacing and at twice c0; the face's middle point alone; each impact's pressure impulse; L / 484 against L / 968 as criterion D measures it. Criteria A and B pair the particles' impacts with the measured ones in order, so a missed or extra impact shifts every later pair. `compare` also pairs each measured impact with the particles' impact nearest it in time, within a quarter period (`pairedByTime`), and reads the timing, the peak against its band and the impulse on that pairing. The impulse is the integral of the pressure from 20 ms before each peak to 30 ms after, at 50 microseconds, on the particles' window and on the representative run alike. The middle point's peaks are its own record's impacts in order; the records keep no times for them, so they are not paired with the face's.

The rig's acquisition delays one channel against another by up to 0.5 ms (Part 0, section 2.3.4), well inside criterion A's 0.02 T (23 to 33 ms).

### Results

Readings, not verdicts: the criteria are judged at L / 1936. `test10.py compare` reads them from the records. Each measured impact is paired with the particles' impact nearest it within a quarter period; a dash marks an impact with none. *Friction* is no-slip on the floor, roof and end walls; *drag* adds the front and back walls.

| Case | Walls | L / | Impacts 1 to 4 off the measured [T] | Peaks 1 to 4 [mbar] | Record, percent RMS | Change to L / 968, percent RMS |
| --- | --- | --- | --- | --- | --- | --- |
| Lateral water | free slip | 484 | -0.009, -0.001, +0.008, -- | 191.6, 43.5, 19.1, -- | 8.6 | 10.0 |
| Lateral water | free slip | 968 | -0.007, -0.016, +0.001, -- | 217.3, 23.2, 48.8, -- | 10.9 | -- |
| Lateral oil | free slip | 484 | -0.062, -0.057, -0.039, -0.062 | 155.4, 14.2, 9.6, 16.1 | 31.2 | 26.2 |
| Lateral oil | free slip | 968 | -0.061, -0.033, +0.189, -0.062 | 106.1, 14.9, 16.4, 12.0 | 32.2 | -- |
| Lateral oil | friction | 484 | -0.046, -0.051, -0.039, -0.033 | 137.8, 18.2, 10.6, 11.2 | 30.4 | -- |
| Lateral oil | friction and drag | 484 | -0.005, -0.005, +0.007, +0.025 | 9.6, 11.4, 9.6, 9.1 | 14.1 | 2.7 |
| Lateral oil | friction and drag | 968 | +0.001, +0.003, +0.012, +0.025 | 10.0, 12.4, 9.6, 9.0 | 15.4 | -- |
| Roof water | free slip | 484 | +0.006, -0.026, --, -- | 35.8, 51.6, --, -- | 10.6 | 2.4 |
| Roof water | free slip | 968 | -0.015, -0.034, --, -- | 105.0, 24.5, --, -- | 10.9 | -- |
| Roof oil | free slip | 484 | -0.068, --, --, -0.054 | 54.5, --, --, 15.4 | 12.2 | 3.2 |
| Roof oil | free slip | 968 | -0.072, --, --, -- | 37.5, --, --, -- | 12.5 | -- |
| Roof oil | friction and drag | 484 | --, --, --, -- | --, --, --, -- | 11.3 | -- |

**Criterion C is weak in three of the four cases.** The record is near zero between impacts, so a sensor that never read anything would score 14.7 percent RMS on lateral water, 10.9 on roof water and 11.3 on roof oil, all inside the 15 percent band. Roof water at L / 968 scores the same 10.9 percent as silence. Roof oil scores worse at both spacings with free slip, and with friction and drag its sensor is silent. By this measure neither case does better at the roof sensor than no run at all, whatever the band says. On lateral oil silence scores 30.6 percent, and there the criterion separates the runs: free slip and friction alone do no better than silence, and friction with drag halves it.

- **Lateral water.** The first three impacts are within 0.02 T at both spacings. The fourth stays under the impact threshold. The first peak is five to six times the 102 runs' median. The record moves 10 percent RMS from L / 484 to L / 968, so it is not converged.
- **Lateral oil.** The front and back walls set the timing. Without their drag the oil arrives 0.03 to 0.06 T early and its first peak is 106 to 155 mbar against 6.8. With it the first three impacts are within 0.012 T, the fourth is 0.025 T late, and the peaks come down to 9 to 12.4 mbar, still above their bands. The record moves 2.7 percent RMS from L / 484 to L / 968, so resolution does not explain the rest of the excess; its cause is not known.
- **Roof water.** The first two impacts reach sensor 3 and the third and fourth do not, at both spacings. The scheme's budget at L / 242 (`rollEnergy.py`) shows where the energy goes: by 5.58 s the roll has put in 194 J per meter of width, the wave holds 36 and the scheme has lost 157, of which density diffusion takes 67 percent, viscosity 26 and the walls 7. The wave peaks at 58 J/m near 2.7 s; after that the scheme loses more than the roll puts in. Neither dissipative term sets that loss: with half the density diffusion, or with no artificial viscosity, the other term takes up its share and the loss from 2.34 to 5.58 s changes by 3.5 and 2.5 percent. With no density diffusion at all it falls 11 percent, but that wave dies: it takes 15 percent less work from the roll and holds 24 J/m at the end. The videos show a wave of about the right size that runs ahead of the laboratory's ([Surface against the laboratory's videos](#surface-against-the-laboratorys-videos)), so the loss alone does not explain the missing impacts.
- **Roof oil.** With free slip the oil reaches sensor 3 a full period before the measured first impact, at both spacings, and again 0.07 T before it. It misses the second and third. The fourth reads at L / 484 only, at 15 mbar; a late impact like it comes and goes between runs that differ in spacing or in the scheme's settings, so it is not evidence of a match. The record moves 3.2 percent RMS from L / 484 to L / 968, so resolution does not explain the misses. With friction and drag at L / 484 the sensor reads nothing at any time: the early impact goes, and the four measured ones do not appear.

### Surface against the laboratory's videos

The package's 300 frames a second videos show the whole tank, so they give the liquid's surface as well as the sensor's record. `surfaceVideo.py` reads it every 10 mm along the tank and 20 ms in time, to 0.42 m either side of the middle; the tank's frame hides the last 30 mm at each end wall. The roll alone sets the clock, and the still level sets the height's zero, which calibrates one offset per case. These are readings: no criterion was set for the surface before the runs.

| Video | Tracked roll off the record's, RMS | Offset the still level needed | Drift of the mean level, zero in a closed tank |
| --- | --- | --- | --- |
| Lateral oil | 0.05 degrees | +3.0 mm | +1.5 percent |
| Lateral water | 0.08 degrees | -7.0 mm | +8.5 percent, spray read as water |
| Roof water | 0.10 degrees | +0.6 mm | +1.1 percent |
| Roof oil | 0.14 degrees | -1.4 mm | +0.6 percent |

Medians of the frames within 0.105 s of each measured impact. The difference is the RMS along the tank at the same time. The lead is how far ahead of the laboratory the run is: the smallest shift of the video whose fit is within a tenth of the best.

| Case | Walls | L / | Difference at impacts 1 to 4 [mm] | Lead at impacts 1 to 4 [T] |
| --- | --- | --- | --- | --- |
| Lateral water | free slip | 968 | 6.7, 14.6, 24.6, 25.2 | 0.001, 0.001, 0.004, 0.001 |
| Lateral oil | free slip | 968 | 14.3, 21.2, 24.8, 21.5 | 0.060, 0.057, 0.058, 0.047 |
| Lateral oil | friction | 484 | 12.3, 16.7, 19.3, 22.9 | 0.047, 0.067, 0.058, 0.052 |
| Lateral oil | friction and drag | 484 | 4.4, 6.3, 7.8, 8.1 | 0.003, 0.003, 0.010, 0.203 |
| Lateral oil | friction and drag | 968 | 4.4, 5.7, 7.4, 9.0 | 0.006, 0.002, 0.006, 0.000 |
| Roof water | free slip | 242 | 7.3, 36.1, 57.8, 57.4 | 0.009, 0.039, 0.095, 0.176 |
| Roof water | free slip | 968 | 6.3, 33.1, 63.1, 57.4 | 0.009, 0.033, 0.140, 0.187 |
| Roof oil | free slip | 968 | 32.9, 46.8, 38.2, -- | 0.076, 0.096, 0.108, -- |
| Roof oil | friction and drag | 484 | 22.7, 25.3, 27.0, -- | 0.087, 0.087, 0.104, -- |

The 0.203 T at the oil's fourth impact is not a real lead: shifting the video there gains 1 to 2 mm of about 9, and the frames just after it read zero.

- **Lateral oil.** With the walls' friction and drag the surface stays within 9 mm RMS of the laboratory's through the fourth impact, in a tank filled to 93 mm. Without the front and back walls it runs ahead and stands too high: 1.20 to 1.52 times the laboratory's size (the surface's standard deviation) period by period, against 1.07 to 1.15 with them.
- **Lateral water.** The wave is on time at all four impacts, though the fourth stays under the sensor's threshold. The surface's difference grows to 25 mm, part of it spray that the video reads as water.
- **Roof water.** The wave keeps 0.86 to 1.11 times the laboratory's size but runs further ahead each period from the third on, by 0.14 and 0.19 T at the third and fourth impacts at L / 968. L / 242 does the same, so finer spacing does not cure it. The laboratory's wave slows once it strikes the roof and the run's does not ([How the wave follows the roll](#how-the-wave-follows-the-roll)).
- **Roof oil.** With free slip at L / 968 the surface runs 0.076 to 0.108 T ahead and differs by 33 to 47 mm. With friction and drag at L / 484 the difference falls to 23 to 27 mm and the lead stays, 0.087 to 0.104 T.

### How the wave follows the roll

`surfaceVideo.py wave` follows the first sloshing mode through the surface: its size, its lag behind the roll, and the natural frequency and damping of the oscillator it behaves as under linear theory's forcing. The lag is a quarter of a period at resonance, which both roof cases sit at. An oscillator of known frequency and damping reads back within 1.5 percent (tests/testSurfaceVideo.py). These are readings with no criterion: they take the forcing as linear and the wave as one mode.

| Roof water | Window's center [T] | 1.4 | 1.9 | 2.4 | 2.9 | 3.4 | 3.9 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Lag [T] | laboratory | 0.245 | 0.257 | 0.277 | 0.307 | 0.343 | 0.373 |
| | free slip, L / 242 | 0.236 | 0.235 | 0.226 | 0.222 | 0.224 | 0.228 |
| Natural frequency over the linear one | laboratory | 0.975 | 0.957 | 0.917 | 0.882 | 0.868 | 0.871 |
| | free slip, L / 242 | 1.005 | 1.016 | 1.023 | 1.017 | 1.011 | 1.002 |
| Damping, percent of critical | laboratory | 3.3 | 6.9 | 8.5 | 9.8 | 10.1 | 8.7 |
| | free slip, L / 242 | 1.8 | 5.9 | 10.2 | 11.4 | 10.3 | 10.2 |

| Roof oil | Window's center [T] | 1.4 | 1.9 | 2.4 | 2.9 | 3.4 | 3.9 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Lag [T] | laboratory | 0.271 | 0.284 | 0.298 | 0.311 | 0.319 | 0.326 |
| | free slip, L / 242 | 0.235 | 0.233 | 0.225 | 0.222 | 0.226 | 0.234 |
| | friction and drag, L / 484 | 0.253 | 0.265 | 0.270 | 0.265 | 0.258 | 0.256 |
| Natural frequency over the linear one | laboratory | 0.944 | 0.938 | 0.934 | 0.934 | 0.933 | 0.930 |
| | free slip, L / 242 | 1.007 | 1.018 | 1.024 | 1.011 | 1.001 | 0.992 |
| | friction and drag, L / 484 | 0.967 | 0.970 | 0.988 | 1.002 | 1.001 | 0.993 |
| Damping, percent of critical | laboratory | 7.1 | 7.8 | 8.9 | 9.7 | 10.2 | 10.4 |
| | free slip, L / 242 | 2.1 | 6.5 | 10.5 | 11.3 | 10.6 | 10.4 |
| | friction and drag, L / 484 | 5.4 | 6.6 | 9.1 | 11.0 | 11.1 | 10.7 |

- **The run loses about the right energy and has the wrong timing.** Damping and size agree; the laboratory's wave slows by 13 percent from its first roof impact at 1.6 T on, and the run's does not. A free standing wave of this size would slow by 1.3 percent (third order; Tadjbakhsh and Keller 1960), so the wave's steepness does not explain the laboratory's.
- **Friction and drag slow the oil's wave for a time.** Up to the measured first impact, 2.6 T, they bring its natural frequency to 0.95 to 0.99 of the linear one, against the laboratory's 0.93 to 0.94 and 1.01 to 1.02 with free slip. After it the frequency climbs back to 1.00 while the laboratory's stays, so the lag peaks at 0.27 T where the laboratory's reaches 0.33.
- **The roof decides it.** In coarse trials at L / 60, whose records are not kept, half the sound speed, no artificial viscosity, no standoff force, and the walls' friction and drag each left the mean lag from 3 to 4.25 T within 0.013 T of the base run's 0.224 T; the laboratory's is 0.359. A roof raised to 0.8 m, out of the water's reach, gave 0.345 T there and at L / 121. That is no match: without a roof the wave grows to 226 mm against the laboratory's 136 mm.
- **Suction explains part of it at most.** In the video the water hangs from the roof for 0.36 s after the first strike, against 0.12 s in the run, and sensor 3 reads 4 to 7 mbar below ambient for about as long. The scheme holds the pressure at zero or above, so its water cannot hang. An estimate from sensor 3's record, for one sensor and one mode, covers 17 to 54 percent of the difference in frequency. The rest has no tested cause.

## Limits of the model

- **Single phase.** The lateral water impact traps air and breaks; the model has no air to cushion it. The package says the roof impacts trap none ("maybe more appropriate for monophasic models").
- **No suction.** The scheme holds the water's and the walls' pressure at zero or above, so water leaves the roof at once where the laboratory's hangs from it below ambient pressure.
- **Two dimensions.** The tank's front and back walls, b = 62 mm apart, add viscous damping the judged 2D runs lack. Their laminar Stokes layers alone damp a standing wave at zeta = sqrt(nu / 2 omega) / b of critical (an estimate): 3.5 percent for the oil at T1 and 4.0 percent at the lateral oil's period, against 0.5 percent for water. At resonance that is enough to change when the oil first reaches the roof.
- **Thinned fluid under the roof.** From about 2.6 s on the roof runs hold 1 to 2.3 percent of their fluid at about twice the particle spacing, one smoothing length below the roof, for 0.06 to 0.14 s at a time; the lateral runs at L / 968 reach 5 to 6 percent. It is not physical, and its main cause is not known. Two suspects were tried on the free slip roof cases, in runs whose records are not kept. The first is the density floor of 0.9 rho0, which makes thinned fluid press back after a tenth's recompression: at L / 242 a floor of 0.1 left 0.72 (water) and 0.88 (oil) of the thinned share and clumped the particles, and with no floor the water run broke down at 2.5 s. The second is the kernel gradient correction in the continuity equation: without it 0.65 and 0.57 of the share remained. Neither moved the wave's lag by more than 0.014 T, and at L / 484 without the correction neither case gained an impact.
- **Scatter.** Each row of the results is one run. Two roof oil runs at L / 242 with sound speeds 1 percent apart, whose records are not kept, read 12 and 62 mbar at the same impact, so a single run's peak says little against criterion B's band. Their wave lags agree within 0.002 T.
- **Viscosity.** The scheme's artificial viscosity acts as about alpha h c0 / 8: for water at L / 1936 and c0 = 50 to 95 m/s, 0.9e-4 to 1.7e-4 m^2/s, two orders of magnitude above water's own and above the oil's 5e-5. The oil runs carry alpha 0.

## Figures

`plotReadings.py` draws each figure from the records:

- `pm30d_setup`: the tank, its sensors, fills and pivot; each case's roll with its measured impacts.
- `pm30c_linearRoll`: the dynamic pressure at sensors 2 and 6 against linear theory at both spacings, and the particles less the theory against 5 percent of the theory's largest.
- `pm30_plates`: a flow from rest between plates against its closed form, and the gentle roll at sensor 2 between plates 62 and 20 mm apart against linear theory with and without them.
- `pm30d_records`: each case's sensor record against the representative run, at 1 ms with the impacts marked (A), and low-passed over the judged window (C) with the score of a silent sensor.
- `pm30d_peaks`: each case's first four peaks at every spacing against the 102 runs (B), with the face's middle point.
- `pm30d_walls`: the cases run with the walls' friction and drag, their low-passed records and first four peaks beside the free slip run's.
- `pm30d_energy`: the roof water run's energy at L / 242, put in, held and lost; the losses by part of the scheme; the loss with the density diffusion halved or off and with no artificial viscosity.
- `pm30d_surface`: the lateral oil and roof water surfaces against the laboratory video's at each measured impact, and their lead and difference in time.
- `pm30d_wave`: the roof cases' first sloshing mode, the laboratory's and the runs' that kept every frame: its lag behind the roll and the natural frequency it behaves with.
- `pm30d_impacts`: every impact at 50 microseconds, the particles' impact nearest each measured one in time against the representative run.
- `pm30d_frames_<case>`: the fluid near the sensor around each impact at L / 968, colored by speed.

`tools/animations/animateTank.py` draws runs of one case side by side from their saved frames:

- [lateralOilWalls.mp4](../../examples/wallPressure/lateralOilWalls.mp4): the lateral oil case at L / 484 and half speed, with friction on the floor, roof and end walls, without and with the drag of the front and back walls. The first four impacts come 0.033 to 0.051 T early without the drag; with it the first three are within 0.01 T and the fourth is 0.025 T late. The low-passed record's error falls from 30.4 to 14.1 percent RMS. Not validated: with the drag the first two peaks, 9.6 and 11.4 mbar, are still above their bands of 6.6 to 7.1 and 6.1 to 6.8 mbar.

## Running

```bash
python sphericTest10.py fetch                 # the package from SPHERIC's site into cache/ (236 MB, then 139 MB kept)
python sphericTest10.py reference             # reference/sphericTest10.json from cache/
python linearRoll.py roll --cells 484         # and still, and both at --cells 242
python linearRoll.py compare                  # 30c's criterion over the records
python channelFlow.py                         # wall friction against a channel's closed form, a minute or two on six cores
python plateFlow.py start                     # the front and back walls: from rest, a few minutes
python plateFlow.py roll --gap 0.062          # and still, and both at --gap 0.02; 7 minutes each
python plateFlow.py compare                   # the plates' criteria over the records
python test10.py lateralWater --cells 484 --soundSpeed 40 --tag speed            # the speed reading, each case
python test10.py lateralWater --cells 1936 --soundSpeed 50 --checkpoint lw.pkl   # the judged run, each case
python test10.py lateralOil --cells 484 --soundSpeed 60 --wallFriction --plates --tag plates    # with the walls' friction and drag
python test10.py compare                      # A to D over the records
python rollEnergy.py run roofWater            # the energy budget at L / 242, about 20 minutes
python rollEnergy.py run roofWater --delta 0.05 --tag halfDiffusion              # and --diffusion none, and --alpha 0
python rollEnergy.py compare                  # the input, the loss and its shares
python surfaceVideo.py track roofWater        # the laboratory's surface from its video, each case, into reference/
python test10.py roofWater --cells 242 --soundSpeed 95 --frames rw.npz           # a run that keeps its fluid every 20 ms
python surfaceVideo.py compare roofWater rw.npz --cells 242                      # its surface against the laboratory's
python surfaceVideo.py read                   # the difference and the lead over the records
python surfaceVideo.py wave roofWater         # the first mode's lag, natural frequency and damping
python plotReadings.py --frames <folder>      # the figures, into temp/wallPressure
```

The package states no terms of use, so neither it nor any picture from its videos is kept in the repository; cache/ is gitignored, and reference/ holds the readings taken from it. Records go to results/, or to the folder the environment variable PYSURF_VALIDATION_RESULTS names.

## Sources

- SPHERIC test 10, sloshing wave impact problem: <https://spheric-sph.org/tests/test-10>, and the description in its package.
- Souto-Iglesias, A., Botia-Vera, E., Martin, A. and Perez-Arribas, F. (2011). A set of canonical problems in sloshing. Part 0: Experimental setup and data processing. Ocean Engineering 38(16), 1823-1830.
- Delorme, L., Colagrossi, A., Souto-Iglesias, A., Zamora-Rodriguez, R. and Botia-Vera, E. (2009). A set of canonical problems in sloshing, Part I: Pressure field in forced roll. Ocean Engineering 36(2), 168-178.
- Botia-Vera, E., Souto-Iglesias, A., Bulian, G. and Lobovsky, L. (2010). Three SPH novel benchmark test cases for free surface flows. 5th ERCOFTAC SPHERIC workshop.
- Souto-Iglesias, A., Botia-Vera, E. and Bulian, G. (2011). Repeatability and two-dimensionality of model scale sloshing impacts. ISOPE.
- Adami, S., Hu, X. Y. and Adams, N. A. (2012). A generalized wall boundary condition for smoothed particle hydrodynamics. Journal of Computational Physics 231(21), 7057-7075.
- Tadjbakhsh, I. and Keller, J. B. (1960). Standing surface waves of finite amplitude. Journal of Fluid Mechanics 8(3), 442-451.
- Batchelor, G. K. (1967). An Introduction to Fluid Dynamics. Cambridge University Press.
- The annotated list: docs/references_wallPressure_2026-12-22.md.
