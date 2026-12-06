# Runup on Synolakis's Beach

Runs of `SurfaceBreakingWave`, pySurf's Serre-Green-Naghdi model, against the 77 laboratory runs of Synolakis's (1987) table 1: solitary waves up a 1:19.85 beach of anodized aluminium panels "with a hydrodynamically smooth surface", in 6.25 to 38.32 cm of water. Each run stands at its own depth in meters, since bed friction breaks Froude similarity. The suite's slow tests keep the frictionless non-breaking case; the runs here take longer.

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

## Files

| File | Contents |
| --- | --- |
| `breakingRunup.py` | The runs and the reading |
| `reference/synolakis1987Table1.json` | Table 1: depth, H/d and R/d for 77 runs, transcribed from the page |
| `results/nonBreakingCheck.json` | The non-breaking check |
| `results/runupGrid.json` | The resolution check |
| `results/runup_<law>_50.json` | Every row's run for each bed |
| `results/breakingRunup.json` | The criteria and the reported readings |

## Reference

Synolakis, C.E. (1987). The runup of solitary waves. *J. Fluid Mech.* 185, 523-545. [doi:10.1017/S002211208700329X](https://doi.org/10.1017/S002211208700329X)
