# GPU SPH Validation -- The δ-SPH Breaking-Wave Model

The runs that validate pySurf's particle model of a breaking wave: `BreakingWave` in 2D and `BreakingWave3D` in 3D, on the 'deltaSph' scheme and the GPU backend. Each script runs one case, prints its verdicts against criteria set before the runs, and writes its record to `results/`. The runs take from minutes to 32 GPU hours each, so they live here rather than in the test suite.

## Contents

- [Summary](#summary)
- [Running the cases](#running-the-cases)
- [The cases](#the-cases)
- [Validation status](#validation-status)
- [Files](#files)
- [References](#references)

## Summary

The model's claim is the breaking point: where and when a solitary wave breaks, in 2D from 64 particles per depth and in 3D at 32 particles per depth with the crest's water split once. In 2D the overturn's shape at the jet's landing also passes, at 128 particles per depth. After breaking, the model dissipates too little energy, and the shortfall grows as the spacing shrinks: bores, runup and splashes are unvalidated and probably high.

| Case | Script | Reference | Criteria | Recorded | Verdict |
| --- | --- | --- | --- | --- | --- |
| Breaking point, $H/h_0 = 0.3$ on 1:35 | `grilliBreaking.py` | Grilli et al. (1997), potential flow | $H_b$ within 10%, $h_b$ within 15% | 64 ppd: +4.3%, -8.4%; 128: +1.6%, -2.8%; 32: +2.1%, -19.5% | Pass at 64 and 128 |
| Overturn at the jet's landing, Surf Ranch soliton | `surfRanchOverturn.py` | Feddersen et al. (2024), DNS | Impact x 0.5 $h_0$; $H_I$ 5%, $A_O/H_I^2$ 15%, $A_J/H_I^2$ 20%, $\theta_O$ 5° | 128 ppd: all five; 64: four ($\theta_O$ -5.2°) | Pass at 128 |
| Surface 0.1 $\sqrt{h_0/g}$ before the jet lands | `surfRanchOverturn.py` | pySurf's boundary element model | Within 2 spacings | 11, 15, 14 spacings at 32, 64, 128 ppd | Fail |
| Energy lost in active breaking, $H_0/h_0 = 0.3$ on 3° | `mostertEnergy.py` | Mostert and Deike (2020), DNS | Share within 30% of 0.31 | 0.20, 0.17 at 32, 64 ppd (-35%, -47%) | Fail |
| The same with DualSPHysics's settings | `mostertEnergy.py --dualSphysicsSettings` | Mostert and Deike (2020) | The same | 0.607, 0.545 at 32, 64 ppd (+96%, +76%) | Fail, a diagnostic |
| Where that energy goes | `mostertEnergy.py --energyBudget` | The budget's own closure | Walls or time stepping over a tenth of the loss reads as part of the deficit | Diffusion 0.60, 0.74; viscosity 0.17, 0.26; walls 0.38, 0.14; correction -0.17 at 32, 64 ppd; closure under 1e-5 J/m | Walls part of the deficit, a diagnostic |
| What the δ-LES-SPH closure would remove there | `closureAPriori.py` | The run's own budget, for the sampling | Scheme rebuilt from the saved states within 10% of the budget; predicted share above 0.174 at 64 ppd | Predicted share 0.331, 0.303 at 32, 64 ppd; sampling within 4.5% | Gate passes; a frozen-flow estimate, unvalidated |
| The same with the closure in the solver | `mostertEnergy.py 64 --energyBudget --densityDiffusion antuono --viscosity closure` | Mostert and Deike (2020), DNS | Share within 30% of 0.31 | 0.156 (-50%), against 0.155 with the scheme and the same diffusive term; with the scheme's viscosity added, 0.182 | Fail |
| Energy lost by a plunging breaker, confined dam break | `damBreakEnergy.py 200 --form deltaSph` | Marrone et al. (2016), single-phase δ-SPH, converged and matched by a level-set finite volume solver | Lost by $t\sqrt{g/H}$ = 10 within 0.42 to 0.52 of the potential energy released | 0.887 with the continuity correction; scheme 0.914, with Re 5000 viscosity 1.031 | Fail |
| The same without the continuity correction | `damBreakEnergy.py 200 --form deltaSphNoCorrection` | The same | None: a reading | 0.465 against their 0.468, within 0.008 at every reading from $t\sqrt{g/H}$ = 6 to 10; the breaking runs' scheme 0.439 and 0.415 at H/Δx 100 and 200 | Matches |
| Mostert and Deike, and the overturn, without the correction | `mostertEnergy.py 64 --energyBudget --noContinuityCorrection`, `surfRanchOverturn.py 64 --noContinuityCorrection` | As above | None: readings | Share 0.163 (0.165 with it); surface before impact 11.1 spacings (15.1 with it), the overturn unread: the tracker reads breaking at the toe | Reported |
| Where the loss falls after breaking | `mostertEnergy.py 64 --energyBudget --reread` | Mostert and Deike (2020), fig. 8(b), read from the paper's vector paths | None: a reading | Lost since breaking by $t_1 + 4$, then from there to $t_2$, of the energy at breaking: 0.142, 0.023 at 64 ppd; 0.165, 0.038 at 32; DNS 0.100, 0.205 | Deficit after the splash-up, a limit |
| Overturn at 64 ppd with the closure | `surfRanchOverturn.py 64 --densityDiffusion antuono --viscosity closure` | Feddersen et al. (2024), DNS; the scheme's run | The five overturn criteria; the jet landing whole | Four pass, as with the scheme (impact x -0.06 $h_0$; $A_O/H_I^2$ -22.8% fails); no detached particles | Reported, a pre-check |
| Bore over a reef flat, $H_0/h_0 = 0.4$ | `reefFlat.py` | Quiroga and Cheung (2013), flume | WG12 to WG14 within 10% at 128 ppd | WG12 +24.5% to +29.3% over three runs, clear of their scatter | Fail |
| Exact solitary wave over 30 $h_0$ of flat bed | `solitaryWave.py` | Clamond and Dutykh (2013), exact | Height lost under 2% | 0.42 to 0.50% at 32 ppd, 0.76% at 64 | Pass |
| Still water after 20 $\sqrt{d/g}$ | `stillTank.py` | At rest | rms speed under $10^{-3}\sqrt{gd}$, fastest under $10^{-2}$ | 60 ppd: $7.1 \times 10^{-4}$, $3.2 \times 10^{-3}$; 30: rms $1.1 \times 10^{-3}$ | Pass at 60 |
| The same, the fluid sorted in cell order every 0.1 $\sqrt{d/g}$ | `stillTank.py --sorted` | At rest | The same | 60 ppd: $6.1 \times 10^{-4}$, $2.7 \times 10^{-3}$ | Pass |
| Exact solitary wave at h = 2 spacings, the momentum correction | `solitaryWave.py --smoothingLengthRatio 2 --momentumCorrection pairAverage` | Clamond and Dutykh (2013), exact | Height lost under 2% | 0.67%, 0.53% at 32, 64 ppd; uncorrected 6.52%, 6.16%; `reverse` 3.03%, 2.56% | Pass with `pairAverage` |
| Still water at h = 2 spacings, the momentum correction | `stillTank.py 60 --smoothingLengthRatio 2 --momentumCorrection pairAverage` | At rest | rms speed under $10^{-3}\sqrt{gd}$, fastest under $10^{-2}$ | `pairAverage` $6.1 \times 10^{-2}$, $2.1 \times 10^{-1}$; `reverse` $4.8 \times 10^{-4}$, $1.02 \times 10^{-2}$; with shifting, R = 0 or the walls uncorrected, rms $1.1$ to $7.3 \times 10^{-2}$; uncorrected $8.5 \times 10^{-5}$, $5.3 \times 10^{-4}$ | Fail with every correction |
| Still water with particle shifting, no correction | `stillTank.py 60 --shifting reference [--antiClumping 0]` | At rest | The same | R = 0.2: rms $9.8 \times 10^{-3}$ at h = 3, $3.6 \times 10^{-1}$ at h = 2; R = 0: $7.3 \times 10^{-4}$, $1.2 \times 10^{-4}$ | Fail with R = 0.2, pass with R = 0 |
| Still water with semi-analytical walls in place of boundary particles | `stillTank.py 30 --walls semiAnalytical`, with `--wallGradient difference` or `blended` | At rest | The same; the particle walls at 30 ppd reach rms $1.1 \times 10^{-3}$ | Ferrand et al.'s symmetric gradient: rms $2.8 \times 10^{-3}$ at 5 $\sqrt{d/g}$, $6.6 \times 10^{-3}$ at 40, growing; `difference`: stops at 0.5 $\sqrt{d/g}$, fastest 1.1 $\sqrt{gd}$; `blended`: $8.3 \times 10^{-3}$ at 5, stops at 7.5 | Fail with every gradient |
| Breaking point on a 1:12 reef face, flats 0.3 m and dry, 6 cases | `reefFaceBreaking.py` | Quiroga and Cheung (2013), flume video | $H_b$ within 10%, $h_b$ within 15% where the flume's wave breaks on the face | 64 ppd: $H_b$ +0.4% to +20.6%, $h_b$ +0.9% to +21.4%, every error high and deeper; within 2.5% of the boundary element model on the 0.3 m flat | Fail in 3 of 6 |
| Breaking point, the fluid sorted every 10 breaking checks | `grilliBreaking.py --sortInterval 10` | The unsorted run; Grilli et al. (1997) | Time, $H_b$ and $h_b$ within 1% of the unsorted run; Grilli's criteria | 64 ppd: within $2 \times 10^{-6}$ of the unsorted run; +4.3%, -8.4% | Pass |
| 3D breaking point, sloping ridge, k = 0.10 to 0.50 | `ridge.py` | Guyenne and Grilli (2006), 3D potential flow | Time and crest height 5%, crest position 0.5 $h_0$ | 32 ppd: four of five k pass; k = 0.25 crest +0.53 $h_0$ | Fail at k = 0.25 |
| The same at k = 0.25 with the crest zone | `ridge.py --zone` | Guyenne and Grilli (2006) | The same | Time +2.9%, crest +0.39 $h_0$, height -0.2% | Pass |
| Flow under the crest, k = 0.25 | `ridge.py` | Guyenne and Grilli (2006), figure 16 | Largest speed 10%, spanwise ratio 30% | -0.3%, +0.1%; with the zone -0.6%, +1.0% | Pass |
| Crest crossing an oblique reef at 30° | `obliqueReef.py` | Closed form, $c_0 / \tan 30°$ | Read against the closed form | Within 1.7% at every distance, 16 ppd, 16 $h_0$ across | Pass |
| The Surf Ranch reef extruded across y | `extrudedReef.py` | pySurf's 2D model | Half the gates' tolerances | All eight readings, split, 32 ppd | Consistent |
| The Surf Ranch reef turned 25° | `shoalReef.py` | DualSPHysics, the same tank | None: a cross-check | Breaks within 0.04 s, 8% to 11% higher; lands 0.03 to 0.13 s later | Reported |
| Tube at touchdown, turned Surf Ranch reef, 3D | `cavityArea.py` | Blenkinsopp and Chaplin (2008), flume, a cross-check | $A_c/H_b^2$ within their points at $h_c/H_o \le 0.9$ (0.154 to 0.408) | 0.233 to 0.258 over the seven inner sections at 32 ppd with the zone | Consistent, a cross-check |

## Running the cases

The scripts need an NVIDIA GPU and pySurf's GPU dependency, NVIDIA Warp (`pip install -e .[gpu]` from the repository root). Run them from this folder:

```bash
python grilliBreaking.py 64 [--sortInterval 10]
python surfRanchOverturn.py 128 [--densityDiffusion antuono] [--viscosity closure] [--snapshot DIR]
python mostertEnergy.py 64 [--dualSphysicsSettings] [--energyBudget] [--densityDiffusion antuono] [--viscosity closure] [--noContinuityCorrection] [--reread]
python damBreakEnergy.py 200 [--form deltaSph | deltaSphNoCorrection | scheme | schemeNoCorrection | schemeRe]
python closureAPriori.py 64 [--workers 1] [--captures DIR] [--keepCaptures]
python reefFlat.py 128 [--cflNumber 0.225] [--shift 0.5] [--energyBudget]
python reefFaceBreaking.py --ppd 64
python cavityArea.py [<run folder>]
python solitaryWave.py 32 [--smoothingLengthRatio 2] [--momentumCorrection pairAverage | reverse] [--momentumWalls uncorrected] [--shifting reference | local] [--antiClumping 0]
python stillTank.py 60 [--sorted] [--smoothingLengthRatio 2] [--momentumCorrection pairAverage | reverse] [--momentumWalls uncorrected] [--shifting reference | local] [--antiClumping 0]
python stillTank.py 30 --walls semiAnalytical [--wallGradient difference | blended]
python ridge.py 0.25 32 [--zone]
python obliqueReef.py 16 --span 16 --skip -3
python extrudedReef.py 2d 32 --split
python extrudedReef.py 3d 32 --split
python extrudedReef.py compare 32 --split
python shoalReef.py 32 --zone
```

Each script's docstring states its case, reference, criteria and recorded result. Records go to `results/<case>_<resolution>.json`; setting `PYSURF_VALIDATION_RESULTS` sends them elsewhere, for trial runs at low resolution. `--densityDiffusion antuono` runs a case with Antuono et al.'s (2010) diffusive term in place of the scheme's hydrostatic one, its record ending `_antuono`. With it the still tank, the solitary wave, Grilli's breaking point at 64 and 128 ppd and the Surf Ranch overturn at 128 ppd pass to the criteria they pass with the hydrostatic term; the surface before impact still fails (13.9 spacings at 128 ppd, against 14.3), and the lip's water and the energy lost in active breaking at 64 ppd read as with the hydrostatic term. The 3D cases have not been run with it. `--viscosity` runs a case with no artificial viscosity ('none'), the δ-LES-SPH closure of Meringolo et al. (2019) alone ('closure', `SimulationConfig.turbulenceClosure`), or the closure with the scheme's limited viscosity ('hybrid', not the published model), its record ending in that name. `surfRanchOverturn.py` runs pySurf's boundary element model once for its reference surface (about 20 minutes) and caches it in `results/surfRanchBem.pkl`.

Cost on an RTX 2070 Super (8 GB), one run at a time:

| Case | Resolution | GPU time |
| --- | --- | --- |
| Grilli breaking point | 64 ppd | 11 minutes |
| Reef flat | 64 / 128 ppd | 17 minutes / 2 hours |
| Mostert and Deike | 64 ppd | 23 minutes, the still-water reference included |
| Closure a priori | 64 ppd | 21 minutes, then 98 minutes of analysis on one CPU worker |
| Ridge | 32 ppd | 5 to 7 hours; 28 with the crest zone |
| Oblique reef, 16 $h_0$ across | 16 ppd | 3.8 hours |
| Extruded reef, 3D | 32 ppd | 4.7 hours; 8.5 split, 6.8 split and merged |
| Shoal reef | 32 ppd with the zone | 32 hours |

`stillTank.py --walls semiAnalytical` runs on the numpy backend, on one CPU core: about an hour at 30 particles per depth. Runs of an hour or more are best started from a process that outlives the terminal, with the output sent to a log.

## The cases

The 2D cases use `BreakingWave` with its defaults for 'deltaSph': Wendland C2 at three spacings, hydrostatic δ-SPH density diffusion, the kernel gradient correction in the continuity equation, wall pressure from the water, a limited artificial viscosity at α = 0.01, a density floor of 0.9 ρ₀, and the water laid in columns fitted to the bed. The 3D cases use `BreakingWave3D` with the same scheme. The breaking point is the start of the front face's last vertical run before the jet lands, read on the smoothed surface; a run with no landing takes the longest vertical run.

- **Breaking point.** `grilliBreaking.py` is gate 1's breaking-point case and `ridge.py` gate 2's. In 3D the scheme's 2D lag at 32 particles per depth carries over: on the ridge's centre line, run in 2D, the wave breaks 0.37 $\sqrt{h_0/g}$ after Guyenne and Grilli's 2D result, against 0.10 at 64. The crest zone (`--zone`) closes most of it. `reefFaceBreaking.py` takes the breaking point to a steep 1:12 reef face, against Quiroga and Cheung's (2013) video of their flume, and fails in 3 of 6 cases, every error high and deeper. The boundary element model fails the same reference the same way, and on the 0.3 m flat the two models agree within 2.5% in $H_b$ and 0.7% in $h_b$. Read at the flume's own gauges up the face (`validation/overturning/reefFaceGauges.py`, the 0.1 m flat), the boundary element model's crest at breaking lies within 4% of the largest elevation those gauges recorded, while the video's breaking heights sit 7 to 14% below them: the failure measures the gap to the video's breaking heights, which the gauges do not bear out.
- **Overturn.** `surfRanchOverturn.py` reads five measures at the jet's landing. The pass at 128 particles per depth is not converged: the overturn area runs 0.495, 0.308 and 0.341 $H_I^2$ at 32, 64 and 128, against 0.352.
- **After breaking.** `mostertEnergy.py` and `reefFlat.py` both fail, in the same direction: the model keeps too much energy once the wave breaks. The model has no turbulence. Its artificial viscosity and density diffusion stand in for the loss, and both shrink with the spacing. The energy budget (`--energyBudget`, `pysurf.sphEnergy`) splits the loss by term: at 64 particles per depth the density diffusion takes three quarters of it and the limited viscosity a quarter, the continuity correction gives a sixth back, and the walls take 14% through the extrapolated wall pressure's work and the clamp at the bed, neither of which a free-slip wall would do. The share lost moves 6% under a rounding-level change to the device kernels (0.165 to 0.156), and the walls' share with it (14% to 8.5%). `reefFlat.py`'s scatter runs (`--cflNumber 0.225`, `--shift 0.5`) show the WG12 failure and its growth from 64 to 128 particles per depth are both larger than the run-to-run spread. The reef edge's position, 54.8 m, is scaled from the thesis's figure; the thesis bounds it to 54.4 to 54.9 m, which moves WG12 by 0.011 $H_0$ at most. `closureAPriori.py` saves the particle state through active breaking and rebuilds from it the dissipation of Meringolo et al.'s (2019) δ-LES-SPH closure, with its eddy viscosity and diffusion set by the local strain rate. With the closure's dissipation in place of the scheme's two terms, the share lost would be 0.303 at 64 particles per depth (0.331 at 32), where the closure removes 1.8 times what the scheme does. Run in the solver, the closure leaves the share at 0.156, against 0.155 for the scheme with the same diffusive term: it takes the loss over from the diffusion and removes about half what the estimate read, since the frozen flow's strain is the scheme's. A subgrid closure does not close the gap. `damBreakEnergy.py` runs Marrone et al.'s (2016) confined dam break, whose single-phase energy history converges with resolution and agrees with a level-set finite volume solver; their two-phase model loses the same energy. With the continuity correction pySurf loses most of the energy in the wall impact and fails; without it pySurf follows their history within 0.008 of the energy released at H/Δx = 200. Without the correction the share lost on Mostert and Deike's beach stays at 0.163. Marrone et al.'s case tests the loss in impacts and cavity collapses, where their single-phase and two-phase models agree; it does not test the bubbly, turbulent flow after a splash-up. Read against Mostert and Deike's own curves (`reference/mostert2020EnergyFigs.json`), the comparison holds: by their rule the curves give 0.305, and 0.293 to 0.304 on their three grids, and active breaking lasts 9.28 $\sqrt{h_0/g}$ at 64 particles per depth against their 8.38. The whole deficit lies after the splash-up. By $t_1 + 4$ the model has lost 0.142 of the energy at breaking at 64 particles per depth (0.165 at 32) against the DNS's 0.100. It then loses only 0.023 more (0.038 at 32), while the DNS loses another 0.205 as its turbulent, bubbly cloud fills the depth. Three quarters of the DNS's loss is viscous dissipation resolved in layers about 0.005 $h_0$ thick. The model has no air phase, the leading suspect though unproven: Derakhti and Kirby (2014) find bubble-induced dissipation over half the total in a breaking region. The energy lost after the splash-up is a limit of the model, and its claim stops at the breaking point.
- **3D construction.** `obliqueReef.py` checks the bed's rotation and the crest's kinematics against a closed form, and `extrudedReef.py` checks the 3D form against the 2D one. In the oblique tank the break crosses 9 to 11% slower than the closed form: the free-slip walls mirror the bed into a chevron, a limit of a walled tank.
- **Cross-check.** `shoalReef.py` sets the 3D model beside DualSPHysics on a tank with no measurement. The two break together, but pySurf's jet lands after DualSPHysics's, where in 2D it lands 0.55 s before; the runs do not say which code departs from 2D in that tank. `cavityArea.py` reads the tube at touchdown from a 3D run that saved its whole fluid, against Blenkinsopp and Chaplin's (2008) flume cavities: the shelf's relative depth lies below their range, so the comparison takes their points nearest it, and their waves are regular where this one is solitary. DualSPHysics's runs of every gate case, with the settings they used and what they read, are in [reference/dualSphysics/](reference/dualSphysics/README.md).
- **Narrower kernels.** `--smoothingLengthRatio`, `--momentumCorrection`, `--momentumWalls`, `--shifting` and `--antiClumping` test whether a kernel narrower than three spacings carries the wave; in 3D it would cut a step's neighbors by about (h/3)², before the correction's own cost. At h = 2 the scheme loses 6.2% of the solitary wave at 64 particles per depth, an error that barely shrinks with resolution. Zago et al.'s (2021) kernel gradient correction in the momentum equation, weighted by the kernel sum as Schulze et al. (2025) weight it (`pairAverage`), takes the loss to 0.53%, under h = 3's 0.75% in the same batch, at 1.19 times h = 3's cost per step in 2D. Zhang, Adams and Hu's (2024) reverse form, weighted as Ren et al. (2023) weight it, loses 2.56%. Both fail still water. With `pairAverage` two cells grow, mirrored about the tank's middle: the water sinks beside each side wall, crosses the bed and rises in the middle. Particle shifting (Lind et al. 2012, sized as Sun et al. 2017 size it, or by the local speed) delays the cells and does not stop them, with or without Sun et al.'s anti-clumping term; leaving the correction off beside the walls, as Schulze et al. do, makes them grow sooner and costs the wave 1.6 points at 32 particles per depth. Without the correction the same cells grow under shifting with Sun et al.'s anti-clumping weight R = 0.2, at h = 3 and 2; with R = 0 still water stays at rest. What makes the cells grow is not established, and the scheme stays at h = 3 without the correction.
- **Semi-analytical walls.** `--walls semiAnalytical` replaces the six layers of boundary particles with Ferrand et al.'s (2013) walls: one layer of vertex particles on the walls, the kernel's integrals over the wall segments, γ and ∇γ, computed from the geometry each step (`pysurf.sphWalls`, γ within $10^{-7}$ of an independent quadrature), and Mayrhofer et al.'s (2013) continuity equation. Still water fails at 30 particles per depth with each pressure gradient. With Ferrand et al.'s symmetric gradient the water rises beside each side wall from the start. At rest the discrete sum of the kernel gradient beside a wall departs from ∇γ by about 0.01 / h, which the symmetric gradient turns into a force of about 2 (d / h) 0.01 g at depth d, growing with resolution. A gradient exact for uniform pressure (`difference`) removes it, and also treats the empty side of the free surface's truncated support as water: where the side walls rise above the water, the top rows lose a third to a half of their support and the tank blows up. Blending the two by the sum's departure from ∇γ (`blended`) leaves a band 3 to 6 spacings under the surface beside each wall, 7 to 10% of g short at rest, and the water sinks there faster than it rises under the symmetric gradient. Where the surface meets a wall, as it meets the bed in runup, the surface's truncation swamps the walls' discrete error, so no particle-by-particle rule separates them. The scheme keeps the particle walls.
- **Sorted particle data.** `--sorted` and `--sortInterval` reorder the fluid's state in the GPU hash grid's cell order (`WcsphSolver.sortParticles`). Sorted, the still tank passes and the breaking point at 64 particles per depth matches the unsorted run to $2 \times 10^{-6}$; after breaking the two part as rounding changes make them. Timed on the turned Surf Ranch reef at 16 particles per depth with the crest zone, from a checkpoint at $t' = 17$ to 18.5 (429 steps), sorting every 10 and 40 breaking checks took 0.3% and 4.1% less time than no sorting. The rule set before the runs made sorting the default only at 15% or more, so `sortInterval` is off by default.

## Validation status

- **Validated:**
  - the breaking point in 2D at 64 and 128 particles per depth;
  - the overturn's shape at the jet's landing in 2D at 128 particles per depth;
  - the breaking point and the flow under it in 3D at 32 particles per depth with the crest zone;
  - the solitary wave over a flat bed, and still water at 60 particles per depth, sorted or not.
- **Cross-checked, not validated:** the 3D model against 2D on an extruded reef, and against DualSPHysics on a turned reef.
- **Failed, standing as limits of the scheme:**
  - the surface before the jet lands;
  - the energy lost in active breaking, the whole deficit after the splash-up, where the model has no air phase;
  - the energy a plunging breaker loses in a confined dam break, with the continuity correction; without it pySurf follows the converged single-phase reference (a reading, not a gate);
  - the bore over a reef flat;
  - the breaking point on a steep reef face against the flume's video, where the boundary element model fails the same way;
  - the overturn's shape in 3D, which no measurement covers and which the crest zone does not carry in 2D;
  - still water with the momentum correction at h = 2 spacings, where `pairAverage` carries the solitary wave, so the scheme stays at h = 3;
  - still water under particle shifting with Sun et al.'s anti-clumping weight; with R = 0 it passes at h = 3 and 2.
  - still water with semi-analytical walls in place of boundary particles, with each pressure gradient tried, so the scheme keeps six layers of boundary particles.

## Files

| File | Contents |
| --- | --- |
| `common.py` | Paths, the time unit, and the results writer the scripts share |
| `grilliBreaking.py`, `surfRanchOverturn.py`, `mostertEnergy.py`, `solitaryWave.py`, `stillTank.py` | Gate 1, 2D |
| `damBreakEnergy.py` | Marrone et al.'s confined dam break: the energy a plunging breaker loses, against their converged single-phase history |
| `reference/marrone2016EnergyFigs.json` | Marrone et al.'s figs. 4, 5 and 10, the energy histories, digitized from the published rasters |
| `reference/mostert2020EnergyFigs.json` | Mostert and Deike's figs. 2 and 8(b), the energy histories of the 3° case, read from the paper's vector paths |
| `closureAPriori.py` | The δ-LES-SPH closure's dissipation in active breaking, rebuilt from saved states of `mostertEnergy.py`'s run |
| `reefFlat.py`, `reefFaceBreaking.py` | The Oregon State fringing reef, 2D: the bore over the flat and the breaking point on the face |
| `ridge.py` | Gate 2, 3D |
| `obliqueReef.py`, `extrudedReef.py`, `shoalReef.py`, `cavityArea.py` | The 3D model over reefs |
| `reference/quiroga2012Fig25Bf0.json` | The flume's smooth-bed gauge peaks, digitized from Quiroga (2012) figure 25, with the gauge positions and the reef edge's bounds |
| `reference/dualSphysics/` | DualSPHysics's reference runs of the gate cases, the ridge, the turned reef and the reef flat: each run's record, the scheme's settings, results and example outputs (cross-checks; [its README](reference/dualSphysics/README.md)) |
| `results/` | Each run's record |

## References

- Clamond, D. & Dutykh, D. (2013). Fast accurate computation of the fully nonlinear solitary surface gravity waves. *Computers & Fluids* 84, 35-38.
- Derakhti, M. & Kirby, J.T. (2014). Bubble entrainment and liquid-bubble interaction under unsteady breaking waves. *J. Fluid Mech.* 761, 464-506.
- Domínguez, J.M. et al. (2022). DualSPHysics: from fluid dynamics to multiphysics problems. *Computational Particle Mechanics* 9, 867-895.
- Feddersen, F., Hanson, K., Mostert, W. & Fincham, A. (2024). Modelling wind-induced changes to overturning wave shape. *J. Fluid Mech.* 1000, A48.
- Ferrand, M., Laurence, D.R., Rogers, B.D., Violeau, D. & Kassiotis, C. (2013). Unified semi-analytical wall boundary conditions for inviscid, laminar or turbulent flows in the meshless SPH method. *Int. J. Numer. Methods Fluids* 71, 446-472.
- Grilli, S.T., Svendsen, I.A. & Subramanya, R. (1997). Breaking criterion and characteristics for solitary waves on slopes. *J. Waterway, Port, Coastal, Ocean Eng.* 123(3), 102-112.
- Guyenne, P. & Grilli, S.T. (2006). Numerical study of three-dimensional overturning waves in shallow water. *J. Fluid Mech.* 547, 361-388.
- Lind, S.J., Xu, R., Stansby, P.K. & Rogers, B.D. (2012). Incompressible smoothed particle hydrodynamics for free-surface flows: a generalised diffusion-based algorithm for stability and validations for impulsive flows and propagating waves. *J. Comput. Phys.* 231, 1499-1523.
- Marrone, S., Colagrossi, A., Di Mascio, A. & Le Touzé, D. (2016). Analysis of free-surface flows through energy considerations: single-phase versus two-phase modeling. *Physical Review E* 93, 053113.
- Mayrhofer, A., Rogers, B.D., Violeau, D. & Ferrand, M. (2013). Investigation of wall bounded flows using SPH and the unified semi-analytical wall boundary conditions. *Comput. Phys. Commun.* 184, 2515-2527.
- Meringolo, D.D., Marrone, S., Colagrossi, A. & Liu, Y. (2019). A dynamic δ-SPH model: how to get rid of diffusive parameter tuning. *Computers & Fluids* 179, 334-355.
- Mostert, W. & Deike, L. (2020). Inertial energy dissipation in shallow-water breaking waves. *J. Fluid Mech.* 890, A12.
- Quiroga, P.D. & Cheung, K.F. (2013). Laboratory study of solitary-wave transformation over bed-form roughness on fringing reefs. *Coastal Engineering* 80, 35-48.
- Quiroga, P.D. (2012). *Effects of bed-form roughness on long-wave transformation over fringing reefs*. MS thesis, University of Hawaii at Manoa.
- Ren, Y., Lin, P., Zhang, C. & Hu, X. (2023). An efficient and generalized consistency correction method for weakly-compressible SPH. arXiv:2304.14865.
- Schulze, L.J., Zago, V., Bilotta, G. & Dalrymple, R.A. (2025). Localized kernel gradient correction for SPH simulations of water wave propagation. arXiv:2511.10064.
- Sun, P.N., Colagrossi, A., Marrone, S. & Zhang, A.M. (2017). The δplus-SPH model: simple procedures for a further improvement of the SPH scheme. *Computer Methods in Applied Mechanics and Engineering* 315, 25-49.
- Zago, V., Schulze, L.J., Bilotta, G., Almashan, N. & Dalrymple, R.A. (2021). Overcoming excessive numerical dissipation in SPH modeling of water waves. *Coastal Engineering* 170, 104018.
- Zhang, B., Adams, N.A. & Hu, X. (2024). Towards high-order consistency and convergence of conservative SPH approximations. arXiv:2406.02576.
