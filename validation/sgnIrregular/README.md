# Irregular and Grouped Waves in the SGN Model

Runs of pySurf's Serre-Green-Naghdi model (`sgnSolver`, α = 1.159, the breaking switch of Tissier et al. 2012a) driven by `SpectralSource`: Wei et al.'s (1999) mass source carrying any sum of components, each set at its own SGN wavenumber, with each pair's bound long wave added as a second-order correction (Sharma and Dean 1981). `constantDepth.py` holds the source and the far-end absorbers to closed forms over a flat bed 0.85 m deep. `globex.py` holds the model to the GLOBEX flume (Ruessink et al. 2013): JONSWAP seas A1 to A3, bichromatic groups B1 to B3 and the long wave C1 on a 1:80 concrete beach, read at 181 gauges from x = 6.96 m into the swash.

The source, its correction and both absorbers pass on the flat bed. On the beach, with Manning's n = 0.013, A2 passes every check; A1 and A3 pass on the mean and fail at their swash gauges; C1 passes with the source at first order; set-up passes in A1 to B3. The bichromatic groups fail: their infragravity heights in all three, and their short waves at the worst gauge. Their infragravity heights do not converge with resolution: B2's mean error falls from 41 to 18 percent at 160 cells per peak wavelength (check 9, which fails) and rises to 55 percent at 320, and B1's rises from 24 to 32 percent at 160 (reported). At the group frequency B2's 160- and 320-cell runs approach the flume. The error that remains is a long wave that does not repeat from one group to the next, which the model's surf zone sends offshore and the flume does not carry; in B2 it grows with resolution.

## The runs

```bash
python -I convertGlobex.py D:/globex/download/A1.zip D:/globex/converted   # once per condition, A1 to C1
python constantDepth.py run --workers 4                                    # checks 2 to 4, flat bed
python constantDepth.py read
python globex.py run --laws manning013 --workers 6                         # the judged bed, all seven, about 7.5 h
python globex.py run --cases B2 --cells 160 --workers 1                    # check 9, about 10 h
python globex.py run --laws smooth none manning017 --workers 6             # the reported beds, about 13 h
python globex.py run --cases C1 --laws smooth none manning017 manning013 --secondOrder   # C1 with the correction, reported
python globex.py run --cases B1 B3 --cells 160 --workers 2                 # reported, about 10.5 h
python globex.py run --cases B2 --cells 320 --workers 1                    # reported, about 30 h
python globex.py read                                                      # checks 5 to 9
python globex.py bands                                                     # the B cases' infragravity bands, reported
```

- **Data.** The GLOBEX archives (Zenodo, CC-BY 4.0, one zip of 150 to 500 MB per condition) stay outside the repository. `convertGlobex.py` turns each condition's gauge record (128 Hz) into a 32 Hz npz; `globex.py` reads it from `<store>/converted` (`--store`, default `D:/globex`) and keeps the model's gauge records in `<store>/model`. `rebuild` writes a run's record from those gauge records without running the model, and keeps the step count and run time of the record it replaces when the readings are equal.
- **Forcing.** The incident wave is separated from the flume's gauges on the flat (x below 16.4 m) by least squares on Airy's wavenumber (Mansard and Funke 1980, `seaStates.reflectionAnalysis`). Its first order drives the source at x = 3 m so that the model's incident wave matches it at x_r = 6.96 m, the first gauge: for the A series every bin from the band split to the source's limit, less the bound harmonics the bins' own pairs carry (removed by fixed-point iteration at x_r); for the B series the two primaries; for C1 its one component at 0.042 Hz. The model makes its own harmonics, and its bound long wave comes from the correction. The incident infragravity wave on the flat is a reading, not an input.
- **Bound long wave.** A linear source sheds a free long wave each way where a group's bound wave should be. The correction adds to the source, for each pair, the volume flux the pair's bound wave carries, from Sharma and Dean's difference-frequency coefficient, which tends to Longuet-Higgins and Stewart's (1962) set-down as Δω → 0 (ratio 1.0000 at Δω/ω = 0.002, kd 0.58 to 1.51).
- **C1 at first order.** C1's component stands at kh 0.078 with a/(h(kh)²) = 2.3 (HL²/h³ = 178), where the second-order harmonic exceeds the primary and Sharma and Dean's expansion does not hold; the A and B cases stand at 0.06 or less. C1 runs without the correction. With it, the source adds a free 19.60 mm wave at 0.084 Hz (the flume's incident wave there is 0.22 mm), and C1's H_m0 on the flat doubles: 64.0 mm against the flume's 32.7. `--secondOrder` runs C1 with the correction, reported.
- **Source limit.** The source keeps components up to 1.097 Hz at 0.85 m, where the model's linear phase speed departs from Airy's by 3 percent. 5.7 percent of A1's measured incident short-wave variance lies above that limit (A2 1.1, A3 0.3), about 2.9 percent of A1's H_m0; each record keeps the share as `source.droppedVariance`. The B series and C1 give the source only their chosen components, all below the limit. A1's short waves start 6.5 percent low at the first gauge (95.7 against 102.3 mm).
- **Domain.** A sponge 200 m wide seaward of the paddle, the source at x = 3 m, the beach to x = 95 m, 0.13 m above still water. 80 cells per peak wavelength: 7.2 to 7.4 cm, 4.4 cm for A1 (C1 takes the B cases' cell). The model runs 300 s, then records at 16 Hz over a window holding a whole number of group periods: 4096 s for the A series, 4125 s for B1, 4000 s for B2 and B3, 1000 s for C1.
- **Bed.** Judged with Manning's n = 0.013, Chow's (1959) normal value for trowel-finished concrete: a literature value, not fitted. Reported: the smooth law, validated on Synolakis's aluminium beach (`validation/runup`) but not suited to concrete carrying loose 0.75 mm grains; no friction; n = 0.017 (unfinished concrete).
- **Bands.** Short waves from the band split to 8 Hz, infragravity waves from 0.005 Hz to the split; the split is the paper's, 0.37 Hz for A1 and 0.26 Hz for the rest. H_m0 = 4√variance.
- **Gauges.** A gauge counts when it never goes dry: its record's minimum stands more than 3 mm above the bed, since the processing sets a dry swash gauge to the bed level. 171 to 173 of the 181 count (all 181 for C1).
- **Set-up.** The mean level less its value at the first gauge. The flume is closed, so the water piled against the beach lowers the level offshore (3.4 mm at x = 6.96 m in B2), where the model's sponge holds still water.

## Criteria

Set before any run.

| # | Check | Measure | Bound |
| --- | --- | --- | --- |
| 1 | One component | `WaveSource` against a one-component `SpectralSource` | The regular source bit for bit |
| 2 | A2's spectrum at H_s 0.02 m, flat bed | H_m0 at gauges 2 to 4 peak wavelengths from the source; energy in each 0.1 f_p band over 0.7 to 1.5 f_p | H_m0 within 3 percent; each band within 10 |
| 3 | B2 and B3 at a tenth of their amplitudes, flat bed, with the correction | Group-frequency amplitude at gauges 1 to 6 group lengths from the source | Mean within 10 percent of Sharma and Dean; spread (max - min)/mean at most 20 percent |
| 4 | Far-end sponge and relaxation zone (Jacobsen et al. 2012), each 1.5 wavelengths of 0.042 Hz wide | Reflection coefficient of a small 0.042 Hz long wave and of A2's short-wave band | At most 5 percent each |
| 5 | GLOBEX A1 to A3, B1 to B3 | Short-wave H_m0 at every gauge that counts | Mean of abs(model/measured - 1) at most 10 percent; every gauge within 20 |
| 6 | Same | Infragravity H_m0, same gauges | Mean at most 20 percent; every gauge within 35 |
| 7 | Same | Set-up, same gauges | Mean absolute difference at most 2 mm |
| 8 | C1, the source at first order | H_m0 (0.005 to 8 Hz), same gauges | Mean at most 10 percent |
| 9 | Resolution, B2 | Means of checks 5 and 6 at 80 and 160 cells per peak wavelength | Change at most 3 points |

Two checks were revised after they failed as first set:

- **Check 3** first took B2 and B3 at their full amplitudes, and failed: B2's group-frequency amplitude read 0.74 of Sharma and Dean's on average with a spread of 80 percent, B3's 0.57 with 104. Over the 290 m of gauges the primaries trade energy at third order, which second-order theory leaves out, and the group-frequency amplitude follows them; GLOBEX's whole flume spans 1.7 group lengths. At a tenth of the amplitudes that exchange is a hundred times weaker against the bound wave. B2 at a tenth was run before the revision; B3 at a tenth ran after it, held out.
- **Check 8** first ran C1 with the correction, and failed (mean 91.4 percent). It was revised to the source at first order, since the correction lies outside second-order theory there, before the first-order run's result.

## Results

### Flat bed

| Check | Model | Bound | Verdict |
| --- | --- | --- | --- |
| 1. One component | `WaveSource` unchanged; a one-component `SpectralSource` has its width and strength within 1e-12 | Bit for bit | Pass |
| 2. H_m0 at five gauges | -0.9 to -1.3 % | ±3 % | Pass |
| 2. Each band | Within 3.6 % | ±10 % | Pass |
| 3. B2 at a tenth, mean / spread | -5.9 % / 12.6 % | ±10 % / 20 % | Pass |
| 3. B3 at a tenth, mean / spread | -5.6 % / 11.3 % | ±10 % / 20 % | Pass |
| 4. Sponge, 0.042 Hz / short-wave band | 4.1e-6 / 0.78 % | 5 % | Pass |
| 4. Relaxation zone, 0.042 Hz / short-wave band | 3.6e-6 / 0.78 % | 5 % | Pass |

The two absorbers' short-wave reflection agrees to five digits, so 0.78 percent is the separation's floor and each absorber reflects less. Without the correction the group-frequency amplitude beats along the flat: at a tenth of the amplitudes it reads 1.21 of Sharma and Dean's with a spread of 117 percent (B2) and 116 percent (B3). The source drops 1.2 percent of A2's variance, above 1.09 Hz.

### GLOBEX, Manning's n = 0.013, 80 cells per peak wavelength

Mean / worst gauge of abs(model/measured - 1). Bold marks a failure.

| Case | Short-wave H_m0 (10 / 20 %) | Infragravity H_m0 (20 / 35 %) | Set-up (2 mm) |
| --- | --- | --- | --- |
| A1 | 5.5 / **21.8** % | 10.5 / 19.8 % | 0.31 mm |
| A2 | 3.2 / 10.7 % | 4.7 / 19.1 % | 0.55 mm |
| A3 | 4.0 / **22.6** % | 7.4 / 15.7 % | 0.27 mm |
| B1 | **11.0** / **61.6** % | **23.7** / **83.5** % | 1.74 mm |
| B2 | 8.8 / **50.4** % | **41.3** / **380** % | 1.97 mm |
| B3 | 6.9 / **38.2** % | **23.9** / **463** % | 0.89 mm |

| Check | Model | Bound | Verdict |
| --- | --- | --- | --- |
| 8. C1, H_m0 mean | 5.5 % (worst 28.0 % at x 82.1 m) | 10 % | Pass |
| 9. B2, short-wave mean, 80 to 160 cells | 8.8 to 9.4 %, 0.7 points | 3 points | Pass |
| 9. B2, infragravity mean, 80 to 160 cells | 41.3 to 18.4 %, 22.8 points | 3 points | **Fail** |

A1's short waves fail at three gauges (x 81.3, 81.7 and 82.4 m, up to 21.8 percent) and A3's at one (x 81.3 m, 22.6 percent), all within 3.3 m of the still-water shoreline at x = 84.57 m. A2 holds every gauge.

The B cases break late: their short-wave H_m0 falls to 0.6 of its mean over x 30 to 50 m 3.6 to 5.3 m shoreward of the flume's (B1 69.1 against 63.8 m, B2 68.4 against 64.0, B3 70.4 against 66.8), and their short waves' asymmetry reaches only -0.6 to -0.8 where the flume's reach -1.0 to -1.4. Their standing infragravity wave is weaker than the flume's. At the group frequency on the flat, the beach returns 0.36 mm of the model's 2.54 mm incident wave in B2 against 1.45 of 2.07 mm in the flume, and 2.12 of 6.22 mm in B3 against 3.88 of 5.04; B1 returns more than the flume (0.85 against 0.35 mm). The worst infragravity gauges of B2 and B3 stand at x 27 to 28 m, the node of the flume's standing wave, where the flume measures 1.8 mm and the model 8.7 and 10.5 mm.

### Resolution of the bichromatic groups

Manning's n = 0.013. Check 9 judges B2 at 80 against 160 cells; the other rows are reported.

| Case, cells per peak wavelength | Short-wave H_m0, mean / worst | Infragravity H_m0, mean / worst | Set-up | Reflected at f2 - f1 on the flat (flume) |
| --- | --- | --- | --- | --- |
| B1, 80 (7.42 cm) | 11.0 / 61.6 % | 23.7 / 83.5 % | 1.74 mm | 0.85 mm (0.35) |
| B1, 160 | 9.4 / 38.6 % | 31.7 / 155 % | 2.04 mm | 1.48 mm |
| B2, 80 (7.26 cm) | 8.8 / 50.4 % | 41.3 / 380 % | 1.97 mm | 0.36 mm (1.45) |
| B2, 160 | 9.4 / 43.9 % | 18.4 / 131 % | 2.05 mm | 1.24 mm |
| B2, 320 | 9.8 / 50.7 % | 55.4 / 399 % | 1.38 mm | 1.57 mm |
| B3, 80 (7.26 cm) | 6.9 / 38.2 % | 23.9 / 463 % | 0.89 mm | 2.12 mm (3.88) |
| B3, 160 | 7.6 / 38.2 % | 23.5 / 562 % | 1.33 mm | 2.89 mm |

The short waves hold within 1.6 points of their 80-cell means, but they break where the flume's do: at 160 cells H_m0 falls to 0.6 of its slope value 1.0 to 1.4 m seaward of the flume's (B1 62.6, B2 63.0, B3 65.4 m), and the asymmetry in the breaking zone overshoots, to -1.5 to -2.0. The infragravity wave does not hold: at 160 cells the beach reflects more of it in all three cases, toward the flume in B2 and B3 and past it in B1, whose mean error rises by 8 points. At B2's node the model's height falls from 8.7 to 4.2 mm (flume 1.8). Set-up grows with resolution, past check 7's 2 mm in B1 and B2. Check 6's B verdicts at 80 cells carry a resolution error of the same size as the failure, and 160 cells does not settle the sign of B1's.

At 320 cells B2's short waves match the 160-cell run: the mean error moves 0.4 points, and H_m0 falls to 0.6 of its slope value at x 62.9 m against 63.0 (flume 64.0). Its infragravity mean rises to 55.4 percent. Along the flat its infragravity height stands about 1.5 times the flume's (13.1 against 7.0 mm at the first gauge), while the beach's reflection at f2 - f1 comes within 8 percent of the flume's (1.57 against 1.45 mm). The set-up difference falls to 1.38 mm. The rise lies outside the group frequency; the next section splits it by band.

### Infragravity bands of the bichromatic groups

`globex.py bands` (reported, `results/globexBands.json`) splits each B case's infragravity band around its group frequency df = f2 - f1: below it (0.005 Hz to 0.7 df), at it (0.7 to 1.3 df) and above it (1.3 df to the split, where the harmonics of df lie). On the flat it separates each part into incident and reflected waves, as the forcing separates the flume's. For B2 (df = 0.042 Hz), H_m0 in mm, incident / reflected on the flat:

| Band | Flume | 80 cells | 160 cells | 320 cells |
| --- | --- | --- | --- | --- |
| Below df, 0.005 to 0.029 Hz | 0.41 / 0.35 | 0.18 / 4.08 | 0.14 / 0.46 | 0.33 / 1.24 |
| At df, 0.029 to 0.055 Hz | 5.86 / 4.12 | 7.18 / 1.50 | 7.34 / 3.53 | 7.32 / 4.65 |
| Above df, 0.055 to 0.26 Hz | 0.31 / 0.99 | 0.36 / 4.60 | 0.41 / 3.37 | 0.60 / 7.73 |
| Median variance density above df at x = 6.96 m [m²/Hz] | 5.8e-8 | 3.9e-6 | 3.0e-6 | 1.7e-5 |

At df the 160- and 320-cell runs follow the flume's standing wave, its node at x 27 m included, and the beach's reflected wave approaches the flume's (1.50, 3.53 and 4.65 mm against 4.12). The incident wave stays 22 to 25 percent high at every resolution; this is the excess the Reported table gives for the group frequency on the flat.

The forcing is two primaries, and each window holds a whole number of group periods. A response that repeats with the group period therefore holds energy only at multiples of df, and the variance density between those lines measures how far the response departs from repeating. The flume's stands at 5.5e-8 to 5.8e-8 m²/Hz in all three cases. B1 and B3 repeat at 80 cells: nothing below df, and 5.0e-9 and 1.2e-8 m²/Hz above it. At 160 cells all three cases depart from repeating (1.6e-6, 3.0e-6 and 3.2e-7 m²/Hz), and the reflected wave above df rises to 3.35, 3.37 and 9.75 mm against the flume's 1.13, 0.99 and 1.06. B2 departs at all three resolutions, most at 320 cells. There the band above df peaks at 14.7 mm at x 73.9 m in the inner surf zone, where the flume's peaks at 7.7 mm at x 84.3 m in the swash. The source carries only discrete components, so the model's surf zone makes this energy and sends it offshore. Its cause is not established. A likely source is the breaking switch, which decides front by front and step by step where dispersion is off: a decision that differs from one group to the next breaks the repetition. This has not been tested.

B2's check 6 failure at 320 cells lies in this part of the band, not in the group-forced wave, and refining the grid enlarges it. B1 at 160 cells also misses at df: its beach reflects 4.23 mm there against the flume's 0.99. pySurf's SGN model does not converge toward the flume's long waves under bichromatic groups, and a finer grid does not close checks 6 and 9. Models of the same class have matched such long waves. Tissier et al. (2012b) ran the same breaking switch against bichromatic groups on a 1:35 beach and matched the surf zone's long waves. Michallet et al. (2014) report that Serr1D, an SGN model with breaking, reproduces B3's low-pass surface and mean level. Both point to pySurf's implementation, its breaking switch first, rather than to the equations. pySurf's switch departs from Tissier et al.'s in two ways, which `sgnSolver`'s docstring lists.

### Other beds

Means at 80 cells per peak wavelength: short-wave / infragravity H_m0 error [%] / set-up difference [mm]. C1, the source at first order: H_m0 error over 0.005 to 8 Hz [%] (worst gauge) / set-up difference [mm].

| Case | Manning 0.013 (judged) | Manning 0.017 | Smooth law | No friction |
| --- | --- | --- | --- | --- |
| A1 | 5.5 / 10.5 / 0.31 | 6.0 / 14.2 / 0.30 | 5.4 / 6.1 / 0.32 | 4.8 / 12.6 / 0.35 |
| A2 | 3.2 / 4.7 / 0.55 | 3.4 / 4.8 / 0.55 | 3.0 / 5.4 / 0.52 | 2.9 / 8.7 / 0.53 |
| A3 | 4.0 / 7.4 / 0.27 | 4.2 / 9.9 / 0.26 | 3.9 / 6.3 / 0.28 | 3.7 / 13.8 / 0.32 |
| B1 | 11.0 / 23.7 / 1.74 | 11.0 / 25.6 / 1.73 | 6.5 / 94.4 / 3.17 | 7.1 / 94.2 / 3.05 |
| B2 | 8.8 / 41.3 / 1.97 | 10.4 / 35.5 / 1.68 | 7.3 / 61.7 / 2.16 | 5.2 / 122.5 / 2.25 |
| B3 | 6.9 / 23.9 / 0.89 | 7.0 / 27.2 / 0.91 | 6.9 / 28.6 / 0.87 | 7.1 / 56.6 / 0.90 |
| C1 | 5.5 (28.0) / 0.16 | 8.7 (27.5) / 0.21 | 5.1 (24.3) / 0.21 | 18.2 (43.2) / 0.38 |

The short waves of the A series move by at most 1.2 points across the four beds. The infragravity heights carry the bed: without friction B2's mean error reaches 122 percent, and the smooth law, which resists less than concrete, gives 94 percent in B1. The judged Manning 0.013 gives the smallest infragravity error in A2, B1 and B3, Manning 0.017 in B2, and the smooth law in A1 and A3.

### Reported

| Reading | Value |
| --- | --- |
| Incident group-frequency wave on the flat, B1 / B2 / B3 | Flume 2.27 / 2.07 / 5.04 mm against Sharma and Dean's 2.27 / 2.06 / 5.09; model 2.67 / 2.54 / 6.22 (+18 to +23 %) |
| Incident infragravity H_m0 on the flat, A1 / A2 / A3 | Flume 3.6 / 20.2 / 5.7 mm; model 2.9 / 23.8 / 7.3 mm |
| C1 on the flat, first order | Incident H_m0 32.73 mm against the flume's 32.75; at 0.042 Hz 11.57 mm in both. The beach reflects 1.80 mm in the model against 2.29 in the flume (-21 %) |
| C1 with the correction | Mean 91.4 %, worst 147 % |
| Short-wave skewness, A series (Ruessink et al. 2013, figure 8) | Within 0.15 of the flume from x = 20 m to 78 m (A1), 75 m (A2) and 64 m (A3); shoreward the model's falls early, 0.47 to 0.83 under the flume's at x 81 to 82 m. Over the first 10 m, where the model's bound harmonics are still forming, it differs by up to 0.33 |
| Spectra at x = 16.2, 44.1, 66.2 and 81.7 m, A series (their figure 7) | The peak and infragravity bands follow the flume. Over 1.1 to 2 Hz, above the source's limit, the model holds 10^-1.4 (A1) to 10^-0.8 of the flume's variance at x 16.2 m and 10^-0.8 to 10^-0.3 at 44.1 m; at 66.2 m, inside the surf zone, within 10^-0.15 |
| C1 on the other beds, first order | Smooth 5.1 % (worst 24.3), no friction 18.2 % (43.2), n = 0.017 8.7 % (27.5) |

Validated, on GLOBEX's 1:80 beach with n = 0.013 at 80 cells per peak wavelength: the JONSWAP seas' short-wave and infragravity heights seaward of x = 81.3 m, 3.3 m from the still-water shoreline; set-up in A1 to B3; C1's long wave with the source at first order. On the flat bed: the spectral source, its correction where second-order theory holds, and both absorbers. Not validated: the bichromatic groups' infragravity waves, which do not converge with resolution (B2 at 80, 160 and 320 cells), and their short waves through the surf zone; the second-order correction for long waves as steep as C1's.

## Files

| File | Contents |
| --- | --- |
| `constantDepth.py` | Checks 2 to 4 on the flat bed |
| `globex.py` | The GLOBEX runs, `rebuild`, `read` (checks 5 to 9) and `bands` (reported) |
| `convertGlobex.py` | A GLOBEX archive to the npz `globex.py` reads |
| `results/constantDepth_<run>.json` | Each flat-bed run |
| `results/constantDepth.json` | Checks 2 to 4 and the reported flat-bed readings |
| `results/globex_<case>_<law>[_<cells>].json` | Each GLOBEX run: H_m0 by band, set-up, skewness and asymmetry at every gauge, model and flume; the source's components; the incident and reflected waves on the flat |
| `results/globex_C1_<law>_secondOrder.json` | C1 with the correction |
| `results/globex.json` | Checks 5 to 9 and the reported readings |
| `results/globexBands.json` | The B cases' infragravity waves below, at and above df: incident and reflected on the flat, H_m0 at every gauge, the variance density between the harmonics; flume and model at each resolution |
| `tests/testSgnIrregular.py` (repository root) | Check 1, and unit tests of the coefficients, bound waves, reflection analysis, source and relaxation zone |

## References

- Chow, V.T. (1959). *Open-Channel Hydraulics*. McGraw-Hill.
- Jacobsen, N.G., Fuhrman, D.R. & Fredsøe, J. (2012). A wave generation toolbox for the open-source CFD library: OpenFoam. *Int. J. Numer. Meth. Fluids* 70, 1073-1088. [doi:10.1002/fld.2726](https://doi.org/10.1002/fld.2726)
- Longuet-Higgins, M.S. & Stewart, R.W. (1962). Radiation stress and mass transport in gravity waves, with application to 'surf beats'. *J. Fluid Mech.* 13, 481-504. [doi:10.1017/S0022112062000877](https://doi.org/10.1017/S0022112062000877)
- Mansard, E.P.D. & Funke, E.R. (1980). The measurement of incident and reflected spectra using a least squares method. *Proc. 17th Int. Conf. Coastal Eng.* [doi:10.9753/icce.v17.8](https://doi.org/10.9753/icce.v17.8)
- Michallet, H. et al. (2014). GLOBEX: wave dynamics on a shallow sloping beach. *Proc. Hydralab IV Joint User Meeting*, Lisbon. In the GLOBEX data archive, [doi:10.5281/zenodo.4009405](https://doi.org/10.5281/zenodo.4009405)
- Ruessink, B.G., Michallet, H., Bonneton, P., Mouazé, D., Lara, J.L., Silva, P.A. & Wellens, P. (2013). GLOBEX: wave dynamics on a gently sloping laboratory beach. *Proc. Coastal Dynamics 2013*, 1351-1362. Data: [doi:10.5281/zenodo.4009405](https://doi.org/10.5281/zenodo.4009405)
- Sharma, J.N. & Dean, R.G. (1981). Second-order directional seas and associated wave forces. *Soc. Petrol. Eng. J.* 21, 129-140. [doi:10.2118/8584-PA](https://doi.org/10.2118/8584-PA)
- Tissier, M., Bonneton, P., Marche, F., Chazel, F. & Lannes, D. (2012a). A new approach to handle wave breaking in fully non-linear Boussinesq models. *Coastal Eng.* 67, 54-66. [doi:10.1016/j.coastaleng.2012.04.004](https://doi.org/10.1016/j.coastaleng.2012.04.004)
- Tissier, M., Bonneton, P., Ruessink, B.G., Marche, F., Chazel, F. & Lannes, D. (2012b). Fully nonlinear Boussinesq-type modelling of infragravity wave transformation over a low-sloping beach. *Proc. 33rd Int. Conf. Coastal Eng.* [icce-ojs-tamu.tdl.org/icce/article/view/6994](https://icce-ojs-tamu.tdl.org/icce/article/view/6994)
- Wei, G., Kirby, J.T. & Sinha, A. (1999). Generation of waves in Boussinesq models using a source function method. *Coastal Eng.* 36. [doi:10.1016/S0378-3839(99)00009-5](https://doi.org/10.1016/S0378-3839(99)00009-5)
