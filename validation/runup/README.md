# Runup on Synolakis's Beach

Runs of `SurfaceBreakingWave`, pySurf's Serre-Green-Naghdi model, against the 77 laboratory runs of Synolakis's (1987) table 1: solitary waves up a 1:19.85 beach of anodized aluminium panels "with a hydrodynamically smooth surface", in 6.25 to 38.32 cm of water. Each run stands at its own depth in meters, since bed friction breaks Froude similarity. `BreakingWave`, the particle model, runs three of the rows on a free-slip bed, reported and not judged. The suite's slow tests keep the frictionless non-breaking case; the runs here take longer.

## The runs

```bash
python breakingRunup.py check                       # non-breaking, H/d 0.019 at d 0.30 m, with and without friction
python breakingRunup.py grid                        # H/d 0.298 at 50 and 100 cells per depth, smooth bed
python breakingRunup.py runs smooth --workers 4     # all 77 rows, about 50 minutes
python breakingRunup.py runs none --workers 4       # without friction, about 30 minutes
python breakingRunup.py runs manning --manning 0.010 --workers 4
python breakingRunup.py read                        # the criteria and the reported readings, from results/
```

- **Bed.** `bedFriction = 'smooth'` puts the Darcy factor of a hydraulically smooth wide channel on the depth-averaged velocity: 96/Re for a laminar sheet, Haaland's smooth-wall law above, the larger of the two, Re = 4|u|h/ν. No coefficient is set. Manning's law with n = 0.010, Chow's (1959) normal value for glass, is the nearest smooth surface he lists; no n is published for anodized aluminium, so it is reported and not judged.
- **Height.** Synolakis measured H a distance L = arccosh(√20)/γ seaward of the toe, γ = sqrt(3H/4d). Each run reads the largest surface there, and repeats once from a corrected start if that misses the table's H by more than 1 percent.
- **Runup.** The waterline is the tip of water deeper than 1e-3 d; the runup is its highest point above still water. A run ends when the waterline falls a fifth below that point, or at four times the wave's arrival at the shoreline.
- **Breaking.** The 43 rows with H/d > 0.055, where he reports breaking during runup.

## Results

50 cells per depth, the beach 1.2 d high above still water.

| Criterion, smooth bed | Model | Bound | Verdict |
| --- | --- | --- | --- |
| Breaking runup, mean of R_model/R_table - 1 over 43 runs | +6.6 % | ±10 % | Pass |
| Breaking runup, worst run (d 14.54 cm, H/d 0.610: 0.916 against 0.780) | +17.4 % | ±20 % | Pass |
| R/d at 50 against 100 cells per depth, H/d 0.298 | -0.09 % | 3 % | Pass |
| Non-breaking runup at H/d 0.019, d 0.30 m, against his two runs there (0.078, 0.076) | -2.2 %, +0.4 % | ±10 % | Pass |

| Reported | Reading |
| --- | --- |
| Breaking error against height | +2.2 % on average below H/d 0.2 (16 runs), +14.1 % above 0.5 (9 runs). Fit R/d = 1.253 (H/d)^0.630, against the table's own 1.078 (H/d)^0.568 and his 1.109 (H/d)^0.582 |
| Non-breaking rows, smooth bed | Mean -2.0 % over 34 rows. 13 break in the model, the lowest at H/d 0.034; he reports breaking in the backwash from H/d 0.044 |
| Non-breaking runup at H/d 0.019 against his inviscid law, 0.0890 | Smooth bed 0.0763 (-14.2 %); without friction 0.0874 (-1.8 %). His 29 rows below H/d 0.044, where nothing breaks, stand 14.5 % under the law on average |
| Waterline at 1 mm of water (his gauge's probe tips stood 0.1 cm above the bed) | Breaking mean +5.3 % |
| Run ending, smooth bed | 36 of 43 breaking runs reach the time bound: the laminar part of the law holds a film near the top. Each reached its highest waterline at 0.30 to 0.51 of the run, so the readings are maxima |
| Without friction | Breaking mean +93 %, 39 to 146 %; 24 runs reach the top of the 1.2 d beach, so those are lower bounds |
| Manning n = 0.010 | Breaking mean +0.9 %, worst -9.4 %; non-breaking rows -0.3 % |

The breaking runup with the smooth law is validated on this beach. Breaking runup on a rough bed, and without friction, is not.

## The particle model without friction

`particleBound.py` runs `BreakingWave`, pySurf's δ-SPH model ('deltaSph' scheme, GPU backend), at three of the table's breaking rows: H/d 0.097, 0.298 and 0.607, in 9.81, 15.62 and 14.54 cm of water. Its bed is free-slip, so no criterion applies; the readings are reported beside the table and the SGN runs, not judged. With no physical viscosity the model is Froude-similar, so each run stands in 1 m of water, at 32 and 64 particles per depth, on a beach 4 d above still water.

```bash
python particleBound.py run                         # six runs, about 80 minutes on the GPU
python particleBound.py read                        # results/particleBound.json
```

- **Runup.** R is the highest point of the landward end of continuous water. Walking up the beach from the toe in bins 16 spacings wide, the edge is the seaward side of the first bin holding fewer than one particle per spacing of its width. Each run keeps the fluid of the swash zone at every frame (0.25 s), and the edge is read again over bins of 4 to 32 spacings and fills of 0.5 to 2 particles per spacing. In still water at the start the edge reads -0.018 d.
- **Reach.** The breaking tracker's waterline, the third most landward particle within two spacings of the bed, as the peak of its running median over sqrt(d/g). Above about 0.3 d the frictionless bed carries isolated particles, 0.02 to 0.3 per spacing of its length, that slid up one by one; they set this waterline, not the water.
- **Height.** The crest's height as it passes Synolakis's L seaward of the toe; no start is corrected.
- **Ending.** After the wave's arrival at the shoreline, once the reach's median falls a fifth below its peak, or at four arrival times. The isolated particles peak after the water has run back, so each run's record holds the whole of the water's uprush.

| H/d | Table | Edge, 32 ppd | Edge, 64 ppd | Edge over the grid, 32 / 64 ppd | Reach, 32 / 64 ppd |
| --- | --- | --- | --- | --- | --- |
| 0.097 | 0.274 | 0.209 (-23.7 %) | 0.259 (-5.3 %) | 0.083 to 0.209 / 0.215 to 0.263 | 0.553 / 0.478 |
| 0.298 | 0.551 | 0.511 (-7.2 %) | 0.524 (-4.9 %) | 0.171 to 0.562 / 0.269 to 0.537 | 1.584 / 1.771 |
| 0.607 | 0.7925 (rows 0.805 and 0.780) | 0.612 (-22.8 %) | 0.725 (-8.5 %) | 0.322 to 0.814 / 0.401 to 0.889 | 2.584 / 3.272 |

| Reported | Reading |
| --- | --- |
| The edge's definition | At one resolution the edge spans a factor of 1.2 to 3.3 over the grid of bins and fills: the swash film is one or two particles thick and holed at every scale |
| 32 against 64 ppd | At the same physical definition (the bin's width in d, a film 1/32 or 1/64 d deep), 64 ppd reads above 32 in 16 of 18 pairs: median +24 %, largest +45 % (H/d 0.607, bins 0.5 d, film 1/64 d). The edge is not converged, so 64 ppd's central readings within 9 % of the table are not a result |
| The measured tip | His runup gauge's probe tips stood 0.1 cm above the bed, 0.006 to 0.010 d at these rows' depths. One particle layer is 0.031 d at 32 ppd and 0.016 d at 64, so the edge of resolved water stands seaward of the tip he measured |
| The reach | 1.7 to 4.1 times the table. The 64 ppd run at H/d 0.607 ends at four arrival times with the reach still climbing, so its 3.272 is a lower bound; its edge had run back by t' 62 |
| Reach against SGN without friction, H/d 0.097 | 32 ppd 0.553 against 0.552 (+0.2 %); 64 ppd 0.478 (-13 %), its highest single reading 0.571 (+3 %). Two of pySurf's models agreeing: a cross-check, not validation. At the breaking heights the SGN runs reach the top of their 1.2 d beach |
| Gauge height | 0.107 and 0.100 at H/d 0.097 (+10 % and +3 % at 32 and 64 ppd), 0.306 and 0.302 at 0.298, 0.614 and 0.613 at 0.607 |
| Breaking | H/d 0.097 does not break in the model at either resolution. 0.298 breaks at h_b/d 0.172 and 0.199 (H_b/d 0.442, 0.433), 0.607 at 0.365 and 0.395 (H_b/d 0.710, 0.709), at 32 and 64 ppd |

The particle model's runup on this beach is not validated, and these runs cannot validate it: the bed is frictionless, the reading depends on how much water counts as the edge, and it does not converge from 32 to 64 particles per depth. The table lies between the edge and the reach in all six runs.

## Files

| File | Contents |
| --- | --- |
| `breakingRunup.py` | The runs and the reading |
| `reference/synolakis1987Table1.json` | Table 1: depth, H/d and R/d for 77 runs, transcribed from the page |
| `results/nonBreakingCheck.json` | The non-breaking check |
| `results/runupGrid.json` | The resolution check |
| `results/runup_<law>_50.json` | Every row's run for each bed |
| `results/breakingRunup.json` | The criteria and the reported readings |
| `particleBound.py` | The particle model's runs and their reading |
| `results/particleBound_<ppd>_<H/d>.json` | Each particle run: the edge, the reach, the gauge height, breaking, and the edge's and waterline's histories |
| `results/particleBound.json` | The six particle runs against the table and the SGN runs, with the edge over the grid of bins and fills |

## Reference

Synolakis, C.E. (1987). The runup of solitary waves. *J. Fluid Mech.* 185, 523-545. [doi:10.1017/S002211208700329X](https://doi.org/10.1017/S002211208700329X)
