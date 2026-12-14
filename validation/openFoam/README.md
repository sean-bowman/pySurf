# OpenFOAM Reference Runs

Runs of OpenFOAM's interFoam that serve pySurf as a reference: the Surf Ranch soliton's overturn, the problem pySurf's boundary element and particle models are validated on, run in the industry's two-phase volume-of-fluid solver and judged against the same DNS. pySurf does not depend on OpenFOAM; the cases are written by `examples/openFoam/tools/makeSurfRanch2D.py` and run in WSL as `examples/openFoam/gettingStarted.md` describes.

## Contents

- [The Surf Ranch overturn](#the-surf-ranch-overturn)
- [Running](#running)
- [Reading](#reading)
- [Criteria](#criteria)
- [Results](#results)

## The Surf Ranch overturn

Feddersen et al. (2024) ran the Surf Ranch soliton in Basilisk, a two-phase DNS in 2D: a Green-Naghdi solitary wave of a0 = 0.6 h0 started at x = 15 h0, shoaling over a 0.0693 face from x = 30 h0 to a shelf 0.371 h0 deep and overturning onto it. Without wind its jet lands at t~ = 19.96 sqrt(h0/g), x = 42.05 h0. The case here is the same problem at h0 = 1 m:

| Item | Value |
| --- | --- |
| Fluids | Re_w = sqrt(g h0^3) / nu_w = 4e4, Bo = (rho_w - rho_a) g h0^2 / sigma = 4000, rho_a / rho_w = 0.001, mu_a / mu_w = 0.018: nu_w = 7.830e-5 m^2/s, nu_a = 1.409e-3 m^2/s, sigma = 2.450 N/m |
| Wave | Their eq. 2.4: eta = a0 sech^2(k (x - x0)), k = sqrt(3 a0 / (4 h0^3 (1 + a0 / h0))); u = C eta / (h0 + eta), C = sqrt(g (h0 + a0)), and w = -(z + h0) du/dx from continuity; still air |
| Bed | Flat at z = -h0 to x = 30 h0, the face to the shelf at 39.08 h0, the shelf to 60 h0; no slip |
| Ends | No-slip walls from the bed to still water at x = 0 and 60 h0, open air above them, a free-slip ceiling at z = 10 h0 |
| Solver | interFoam (ESI v2606), laminar; MULES with the semi-implicit correction, cAlpha 1; maxCo = maxAlphaCo = 0.3 |
| Mesh | Structured: bed-fitted below z = -0.3 h0, square cells of side D in the band x 4 to 48 h0, z -0.3 to 1.0 h0, graded outside it; D = h0/40, h0/80, h0/160 (152,544, 610,176 and 2,440,704 cells), every cell halving from one grid to the next |

The soliton is written into the starting fields, each band cell's water from eight sub-columns: the water above still level matches 2 a0 / k within 1e-5. The DNS's finest cells are h0/270 on an adaptive quadtree; the jet at impact is about 0.05 h0 across, so it spans 2, 4 and 8 cells on the three grids here.

## Running

```bash
python ../../examples/openFoam/tools/makeSurfRanch2D.py 160 //wsl.localhost/Ubuntu-24.04/home/<user>/foam/surfRanch/surfRanch2D-160 --endTime 20.6
wsl.exe -d Ubuntu-24.04 --exec bash /home/<user>/foam/surfRanch/surfRanch2D-160/run.sh
python surfRanchOverturn.py read //wsl.localhost/Ubuntu-24.04/home/<user>/foam/surfRanch/surfRanch2D-160 160
python surfRanchOverturn.py converge
```

On four cores in WSL the three grids take 21 minutes, 3.7 hours and 47 hours of solver time. A run pauses when `stopAt writeNow;` is set in its `system/controlDict`, and `run.sh ./Allrun.resume` carries it on. OpenFOAM counts write times from the restart, so a resumed run's frames fall off the 0.01 sqrt(h0/g) grid; the h0/160 run was resumed at t = 3.38 s, and its frames sit 0.0041 sqrt(h0/g) after the grid (t~ = 18.8041, 18.8141 and on).

## Reading

The surface is the alpha = 0.5 contour of the cell values in the band (`waveBreaking.gridSurface`). Impact is the DNS's definition: the first frame, at its output interval of 0.01 sqrt(h0/g), in which the vertical gap between the jet's underside (from its tip to the tube's roof) and the water below is 0.015 h0 or less; when the gap closes between two frames, a pocket of air closing under the jet, the frame before. The five measures come from `BreakingWave.touchdownJet` on that surface, the code that reads pySurf's own models against this DNS.

`tests/testSurfRanchFoam.py` checks the reading on the boundary element model's own surfaces, rastered into volume fractions: at h0/160 the read matches the surface's measures within a fifth of each DNS band, and the gap within a cell. The read's own error is under 0.7 percent and 0.012 degrees at h0/80 and h0/160, and 1.9 percent (A_O) and 0.32 degrees at h0/40.

## Criteria

Set before the runs, on the h0/160 grid against the DNS, pySurf's own at impact:

| Measure | DNS | Band |
| --- | --- | --- |
| Impact x | 42.05 h0 | 0.5 h0 |
| H_I / h0 | 0.64 | 5 percent |
| A_O / H_I^2 | 0.352 | 15 percent |
| A_J / H_I^2 | 0.22 | 20 percent |
| theta_O | 33 degrees | 5 degrees |

Convergence: from h0/80 to h0/160 each measure moves by under half its band. The observed order and Roache's grid convergence index over the three grids are reported, at p = 2 where the sequence oscillates or diverges.

Readings without criteria: the impact time; the water volume; the soliton's crest over the flat. Cross-checks, two models agreeing and not a validation: the five measures against pySurf's boundary element model and its particle model at 128 particles per depth, and the surface 0.1 sqrt(h0/g) before the boundary element model's impact against its surface there.

## Results

| Grid | Impact t~ | Impact x [h0] | H_I / h0 | A_O / H_I^2 | A_J / H_I^2 | theta_O [deg] |
| --- | --- | --- | --- | --- | --- | --- |
| DNS | 19.96 | 42.05 | 0.64 | 0.352 | 0.22 | 33 |
| h0/40 | 19.31 | 41.09 | 0.653 | 0.156 | 0.145 | 39.9 |
| h0/80 | 19.53 | 41.34 | 0.659 | 0.218 | 0.148 | 40.5 |
| h0/160 | 19.70 | 41.54 | 0.655 | 0.275 | 0.162 | 37.9 |
| h0/160 against the DNS | -0.26 | -0.509 | +2.4 percent | -21.8 percent | -26.4 percent | +4.9 |
| Band | none | 0.5 | 5 percent | 15 percent | 20 percent | 5 |
| Verdict | | fail | pass | fail | fail | pass |

interFoam fails as set on the h0/160 grid. H_I and theta_O pass; the overturn is too small (A_O and A_J), and the jet lands short of the DNS's impact point by 0.009 h0 more than the band allows. The records are `results/surfRanchFoam_40.json`, `_80.json` and `_160.json`.

### Grid convergence

| Measure | h0/80 to h0/160 | Half band | Verdict | Observed order | GCI band at h0/160 |
| --- | --- | --- | --- | --- | --- |
| Impact x | +0.205 h0 | 0.25 h0 | pass | 0.27 | 1.25 h0 |
| H_I / h0 | -0.6 percent of the DNS | 2.5 percent | pass | oscillates | 0.0016 |
| A_O / H_I^2 | +16.3 percent of the DNS | 7.5 percent | fail | 0.10 | 1.04 |
| A_J / H_I^2 | +6.5 percent of the DNS | 10 percent | pass | oscillates | 0.006 |
| theta_O | -2.57 degrees | 2.5 degrees | fail | oscillates | 1.07 degrees |
| Impact t~ | +0.17 | none | | 0.34 | 0.83 |

The convergence criterion fails on A_O and theta_O. The grids are not in the asymptotic range for the overturn's size: A_O / H_I^2 grows by nearly equal steps with each halving of the cells (+0.062, then +0.057), and impact x (+0.25, then +0.21 h0) and impact time (+0.22, then +0.17) move toward the DNS by nearly equal steps too. At observed orders of 0.1 to 0.3, Richardson extrapolation carries no information, and the GCI bands say the same. H_I moves by under 1 percent of the DNS between grids; A_J barely moves from h0/40 to h0/80 and then grows by 0.014; theta_O rises and then falls. The trend fits an interface smeared over a few cells under a jet only 8 cells across, so the gap under the jet closes early and the jet lands early and short over a small tube; these runs do not isolate that cause. `results/surfRanchFoam_convergence.json` holds the study.

### Frame timing

The h0/160 frames sit 0.0041 sqrt(h0/g) after the DNS's 0.01 grid (see [Running](#running)). Around impact the jet's tip moves 0.014 to 0.019 h0 per frame, and A_O / H_I^2 moves by 0.001. Between the frames at t~ = 19.694 and 19.704 the gap falls from 0.021 to 0.013 h0, crossing 0.015 h0 at about 19.701 by linear interpolation. On the DNS's grid the impact frame would be t~ = 19.71, with the impact x about 41.552 h0 (-0.498) by interpolation between the run's frames. The impact x sits on its band edge either way; the verdict above is the reading at the run's own frames, and the failures of A_O and A_J do not depend on the frame timing.

### Readings without criteria

- **Impact time:** t~ = 19.70 against the DNS's 19.96.
- **Water:** the water volume stays within 4.6e-5 of its start through the h0/160 run (2.7e-5 at h0/80, 1.7e-5 at h0/40).
- **The soliton over the flat:** it crosses at 1.26 sqrt(g h0) and grows from 0.600 to 0.676, 0.673 and 0.670 h0 by t~ = 9 on the three grids. pySurf's boundary element model, started from the same Green-Naghdi wave, reads 0.677 at t~ = 9, so the growth is the starting wave adjusting and not the solver.

### Cross-checks

Two models agreeing, not a validation. pySurf's boundary element model and its particle model at 128 particles per depth both pass the criteria against the DNS (`validation/gpuSph/results`):

| Measure | interFoam h0/160 | Boundary element | Particles, 128 per depth | DNS |
| --- | --- | --- | --- | --- |
| Impact t~ | 19.70 | 19.76 | 19.87 | 19.96 |
| Impact x [h0] | 41.54 | 41.85 | 41.99 | 42.05 |
| H_I / h0 | 0.655 | 0.654 | 0.636 | 0.64 |
| A_O / H_I^2 | 0.275 | 0.349 | 0.341 | 0.352 |
| A_J / H_I^2 | 0.162 | 0.195 | 0.195 | 0.22 |
| theta_O [deg] | 37.9 | 30.0 | 29.3 | 33 |

interFoam approaches the boundary element model with each halving of the cells: the difference in A_O / H_I^2 goes -0.192, -0.131, -0.074, in impact x -0.76, -0.52, -0.31 h0, and in A_J / H_I^2 -0.050, -0.047, -0.033. theta_O stays 7.9 to 10.4 degrees larger. At t~ = 19.675, 0.1 sqrt(h0/g) before the boundary element model's impact, the interFoam surface lies up to 0.218, 0.253 and 0.195 h0 from that model's surface (rms 0.060, 0.066 and 0.056 h0) on the three grids; interFoam's jet is nearer impact by then.

### After impact

The item's reason for running interFoam past impact was a cross-check of the particle model's energy loss after the splash-up. With the overturn failing at impact and its size not converged at h0/160, interFoam's splash-up on these grids is not a reference, and the runs stop at t~ = 20.6.
