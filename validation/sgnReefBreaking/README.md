# SGN Breaking on Steep Reefs

Runs of pySurf's Serre-Green-Naghdi model (`sgnSolver`) with each of its breaking closures on two reefs: Blenkinsopp and Chaplin's (2008) reef flume, regular waves over a 1:10 face, and Quiroga and Cheung's (2013) smooth fringing reef in Oregon State University's flume, a solitary wave over a 1:12 face onto a shallow flat. The first sets the criteria `ReefOverturn` already fails with the switch of Tissier et al. (2012); the second was held out, chosen before any closure was built.

Neither published closure passes. Kennedy et al.'s (2000) eddy viscosity never starts on the reef face with dispersion on, and blows up on the Oregon State reef. Kazolea and Ricchiuto's (2018) turbulent kinetic energy closure, with their values for a reef in the Oregon State flume, halves the switch's error in reflection but dissipates too much, so transmission runs 10 to 25 percent low; it stands the bore over the Oregon State flat 25 to 40 percent high and moves 13 percent in reflection between 40 and 80 cells per depth. The two reefs pull opposite ways, so no coefficient was set on either. The switch stays the default; the closures are options of `SgnConfig.breakingModel`, unvalidated.

## The runs

```bash
python linearReflection.py                                   # exact linear reflection, about 2 minutes
python reefTrain.py run --workers 5                          # every variant at 62, 77 and 92 mm, about 25 minutes
python reefTrain.py run --variants tke --crests 67 72 82 87 97 102
python oregonState.py run --variants switch switchNoStop --ratios 0.1 0.2 0.3 0.4 0.45
python oregonState.py run --variants eddy tke tkeShallowWater --ratios 0.3 0.4 0.45   # eddy fails after 19 to 39 minutes
python oregonState.py run --variants switch tke --ratios 0.4 --cells 200
python reefTrain.py read                                     # criteria 1 and 3, and the reported variants
python oregonState.py read                                   # criterion 2 and the resolution readings
```

## Cases

- **Blenkinsopp and Chaplin's reef.** `ReefOverturn`'s SGN train, run to periodic: 0.6 Hz, H0 = 75.5 mm in deep water (H0/L0 = 0.0174), a reef 0.618 m high with a 1:10 face, its 2:1 back standing in for the flume's vertical drop, 40 cells per depth, α = 1.159, sponges at both ends. Kr and Kt are read as `ReefOverturn` reads them: the first harmonic ahead of the reef split into incident and reflected waves; behind it, the mean crest-to-trough height a wavelength on. The flume values are their points at nine water levels, hc = 62 to 102 mm, digitized from figures 10 and 11 for `tests/testValidationReefOverturn.py`.
- **The Oregon State reef.** Quiroga and Cheung's smooth reef (BF0) at the flume's scale: h0 = 2.66 m, a 1:12 face to a flat under hf = 0.30 m, a wall 28.9 m past the edge, Manning's n = 0.013 (Chow's value for trowel-finished concrete, as for GLOBEX), 100 cells per h0. The exact SGN solitary wave starts 7 h0 seaward of the toe. Each gauge's eta_max is the incident bore's, read by the rule of `validation/gpuSph/reefFlat.py`, against the thesis's figure 25 (`validation/gpuSph/reference/quiroga2012Fig25Bf0.json`, about 0.02 from digitizing).
- **Exact linear reflection.** Eigenfunction matching over a bed of flat steps (Rey 1992; Massel 1993), 30 evanescent modes, 160 face steps: the reflection the reef gives before any breaking, with the model's 2:1 back and with the flume's vertical drop.

## Closures

| `breakingModel` | Closure | Values |
| --- | --- | --- |
| `'switch'` (default) | Tissier et al. (2012): dispersion off in a zone 2.5 roller lengths wide about each breaking front; onset at a 30-degree face, end once the bore's Froude number has stayed under 1.3 for 5 sqrt(h/g) | Published |
| `'eddyViscosity'` | Kennedy et al. (2000): dispersion on, q_t gains (ν q_x)_x, ν = B δ_b² h η_t, with η_t* falling from 0.65 to 0.15 sqrt(gh) over 5 sqrt(h/g) | δ_b 1.2, published |
| `'both'` | The switch's zone and Kennedy et al.'s term together | As above |
| `'turbulentKineticEnergy'` | Kazolea and Ricchiuto (2018): dispersion on, ν_t = C_ν sqrt(k) κh from a depth-averaged k equation with production from the surface shear, in breaking regions flagged by \|η_t\| ≥ γ sqrt(gh) or \|η_x\| ≥ tan φ_c and dropped under Fr 1.3 | Their reef values: γ 0.6, φ_c 30°, κ 0.75, σ 0.8; a hydraulic jump κ 1.5, σ 15.5 |
| `tkeShallowWater = True` | The last with dispersion also off in its breaking regions: pySurf's combination, not the paper's | As above |

Kazolea and Ricchiuto set κ and σ per benchmark (κ 0.75 to 2.8) and call κ case dependent; their reef values come from Roeber's (2010) reef in the same Oregon State flume the held-out case comes from. Here k is carried by first-order upwind fluxes, then its destruction and diffusion are taken implicitly in one tridiagonal solve, and the momentum term is taken implicitly in u; they use a third-order transport.

## Criteria

Set before any closure was built.

| # | Check | Bound |
| --- | --- | --- |
| 1 | Blenkinsopp and Chaplin's reef at all nine levels: Kr and Kt; the incident height | Each within 20 %; 5 % |
| 2 | The Oregon State bore's eta_max/H0 at WG12 and WG14 (H0/h0 0.3), WG12 to WG14 (0.4 and 0.45) | Each within 10 % |
| 3 | Resolution: Kr and Kt at hc 77 mm, 80 against 40 cells per depth | Within 5 % |
| 4 | Regressions: Grilli's breaking point, Synolakis's breaking runup on the smooth bed, the suite | As recorded |

A coefficient set on Blenkinsopp and Chaplin's reef is calibration, and would become a default only if it passed the Oregon State reef unchanged.

## Results

### The switch, diagnosed (reported)

At hc 62, 77 and 92 mm each wave starts breaking 0.28 to 0.51 m seaward of the crest, over 0.126 to 0.139 m of water, and stops 3.4 to 3.5 m behind the crest at Fr 1.04 to 1.05. By the linear balance 1 - Kr² - Kt² the reef takes 0.34, 0.23 and 0.13 of the incident energy, against the flume's 0.70, 0.55 and 0.33.

| Variant, hc 62 / 77 / 92 mm | Kr | Kt |
| --- | --- | --- |
| Flume | 0.122 / 0.161 / 0.192 | 0.537 / 0.653 / 0.796 |
| Switch as built | 0.256 / 0.329 / 0.287 | 0.773 / 0.811 / 0.885 |
| Never stops breaking | 0.119 / 0.232 / 0.324 | 0.661 / 0.711 / 0.664 |
| Never stops, zone twice as wide | 0.199 / 0.241 / 0.290 | 0.542 / 0.590 / 0.646 |
| Never stops, onset at 20° | 0.164 / 0.174 / 0.275 | 0.664 / 0.693 / 0.702 |
| Onset at 20° | 0.278 / 0.349 / 0.294 | 0.827 / 0.799 / 0.957 |
| Smooth-bed friction | 0.254 / 0.337 / 0.287 | 0.773 / 0.805 / 0.881 |
| Breaking off | 0.223 / 0.267 / 0.308 | 0.918 / 1.022 / 1.126 |
| Breaking off, a twentieth of the height | 0.433 / 0.410 / 0.395 | 0.907 / 0.914 / 0.911 |

No setting of the switch brings Kr within 20 percent at all three levels. Breaking that never stops would also never stop on a plane beach, so those rows bound the switch; they are not candidates. Kt above 1 is the measure, not the energy: free harmonics released over the crest beat with the first harmonic behind the reef, and the mean crest-to-trough height over one wavelength takes the beat in.

On the Oregon State reef the switch's bore stands +11.6 and +14.7 % at WG12 and WG14 (H0/h0 0.3), +21.6, +20.0 and +12.3 % (0.4) and +17.5, +14.9 and +7.8 % (0.45); +14.5 % at WG14 (0.2) and within 10 % at H0/h0 0.1. It starts breaking at h/h0 0.214, 0.291 and 0.328 (0.3, 0.4, 0.45), against the video's 0.113, 0.112 and 0.135. Breaking that never stops changes the bore by under 1.5 points.

### Linear reflection

| hc [mm] | Exact, 2:1 back | SGN, a twentieth of the height | Exact, vertical back |
| --- | --- | --- | --- |
| 62 | 0.411 | 0.433 (+5 %) | 0.459 |
| 77 | 0.383 | 0.410 (+7 %) | 0.426 |
| 92 | 0.357 | 0.395 (+11 %) | 0.396 |

The exact solver reflects 0.3333 from a 4:1 step at k h = 0.016, the long-wave limit, and conserves the energy flux to 1e-6. On the reef it converges from below: 0.387, 0.404 and 0.411 at 40, 80 and 160 face steps (hc 62 mm). SGN's linear reflection lies 5 to 11 percent above it, a cross-check. The flume's breaking cuts reflection to 0.27 to 0.48 of the linear value for its vertical back; the switch's cuts it to 0.62 to 0.86 of the value for the model's 2:1 back. The gap in Kr is the breaking, not the dispersion or the back slope.

### Kennedy et al.'s eddy viscosity

| Closure, hc 62 / 77 / 92 mm | Kr | Kt |
| --- | --- | --- |
| Eddy viscosity | 0.214 / 0.251 / 0.298 | 0.959 / 1.062 / 1.150 |
| Switch and eddy viscosity | 0.326 / 0.100 / 0.135 | 1.305 / 1.199 / 1.324 |

Fails criterion 1. With dispersion on, the face never rises at 0.65 sqrt(gh) on the slope: events start at the crest, and the train passes much as with breaking off. With the switch's zone as well, the viscosity smears the bore and the transmitted waves grow. On the Oregon State reef the eddy viscosity alone fails at every height: the dispersive solve meets non-finite values at t' = 16.0 to 18.1, after 19 to 39 minutes of steps held to a seventh of the CFL step by the explicit diffusion (`results/oregonState_eddy_*.json` keep the time reached).

### Kazolea and Ricchiuto's turbulent kinetic energy closure

Criterion 1, 40 cells per depth:

| hc [mm] | Kr, flume | Kr | Kt, flume | Kt |
| --- | --- | --- | --- | --- |
| 62 | 0.122 | 0.181 (+48 %) | 0.537 | 0.452 (-16 %) |
| 67 | 0.14 | 0.184 (+32 %) | 0.57 | 0.455 (-20.2 %) |
| 72 | 0.15 | 0.192 (+28 %) | 0.60 | 0.503 (-16 %) |
| 77 | 0.161 | 0.199 (+23 %) | 0.653 | 0.539 (-17 %) |
| 82 | 0.18 | 0.210 (+17 %) | 0.72 | 0.554 (-23 %) |
| 87 | 0.19 | 0.222 (+17 %) | 0.75 | 0.564 (-25 %) |
| 92 | 0.192 | 0.222 (+15 %) | 0.796 | 0.656 (-18 %) |
| 97 | 0.20 | 0.231 (+16 %) | 0.82 | 0.727 (-11 %) |
| 102 | 0.19 | 0.239 (+26 %) | 0.84 | 0.757 (-10 %) |

| # | Reading | Verdict |
| --- | --- | --- |
| 1 | Kr within 20 % at 4 of 9 levels, Kt at 6 of 9; Hi 67.7 to 68.3 mm, within 5 % at all nine | Fail |
| 2 | WG12, WG14 +28.8, +34.2 % (0.3); WG12 to WG14 +40.3, +37.0, +29.9 % (0.4); +35.9, +34.1, +25.3 % (0.45) | Fail, all eight |
| 3 | hc 77 mm, 80 against 40 cells per depth: Kr +13 %, Kt -7 % (62 mm: +10, -5; 92 mm: 0, -8) | Fail |
| 4 | Not run: no candidate passed the reefs | |

At 62, 77 and 92 mm the error in Kr falls to between a quarter and a half of the switch's (+48, +23 and +15 percent, against +110, +104 and +49), and the dissipation now overshoots. On the Oregon State flat the bore's front is not a shock with dispersion on: its leading crest overshoots (eta_max/H0 0.853 at WG12 for H0/h0 0.4, against the switch's 0.739 and the flume's 0.608), and behind that crest the two closures agree. There the closure is converged: at 200 cells per h0 WG12 to WG14 move under 0.2 percent, where the switch's move 3 to 5 percent, as Kazolea and Ricchiuto report for it.

The reefs pull opposite ways. Blenkinsopp and Chaplin's reef needs less dissipation than these values give; the Oregon State bore needs its leading crest gone. Lowering κ or σ to fit the first would raise the bore on the second, so no calibration was run.

### Dispersion off in the closure's regions (reported)

`tkeShallowWater = True` reads Kr 0.166, 0.186 and 0.216 (+36, +16, +12 %) and Kt 0.420, 0.504 and 0.607 (-22, -23, -24 %) at 62, 77 and 92 mm, and the Oregon State bore +6.5 and +11.6 % (0.3), +17.9, +14.9 and +9.3 % (0.4), +12.6, +11.2 and +4.6 % (0.45): five of eight gauges over 10 percent. It is the nearest to the Oregon State flume of anything run, and still fails both reefs. It was devised after the published closure's readings, so it is not a held-out result.

## Validation status

Not validated: breaking in the SGN model on steep reefs, by any of its closures. The switch under-dissipates on Blenkinsopp and Chaplin's reef (Kr +49 to +110 percent at 62, 77 and 92 mm) and stands the Oregon State bore 8 to 22 percent high; Kennedy et al.'s eddy viscosity fails both reefs; Kazolea and Ricchiuto's closure over-dissipates on the first and fails the second worse than the switch. What is checked: the closures' terms against closed forms and conservation (`tests/testSgnSolver.py`), the exact linear reflection against the long-wave step and energy flux, and SGN's linear reflection against it as a cross-check (`tests/testValidationSgnReefBreaking.py`). Closing the gap needs a closure whose dissipation follows a plunging breaker on a steep face rather than the shallow-water bore it becomes, with Kt measured on the first harmonic behind the reef so the released harmonics do not enter it.

## Files

| File | Contents |
| --- | --- |
| `reefTrain.py` | Blenkinsopp and Chaplin's reef with each closure; criteria 1 and 3 |
| `oregonState.py` | The Oregon State reef with each closure; criterion 2 and resolution |
| `linearReflection.py` | Exact linear reflection over a stepped bed |
| `results/reefTrain_<variant>_<hc>.json` | Hi, Kr, Kt, the linear balance, and each start and stop of breaking over the last two periods |
| `results/oregonState_<variant>_<cells>_r<100 H0/h0>.json` | eta_max/H0 and the gauge series at WG9 to WG14, the first breaking, or the time a failed run reached |
| `results/linearReflection.json` | The step checks and the reef's exact Kr and Kt |

## References

- Blenkinsopp, C.E. & Chaplin, J.R. (2008). The effect of relative crest submergence on wave breaking over submerged slopes. *Coastal Eng.* 55, 967-974. doi:10.1016/j.coastaleng.2008.03.004
- Quiroga, P.D. & Cheung, K.F. (2013). Laboratory study of solitary-wave transformation over bed-form roughness on fringing reefs. *Coastal Eng.* 80, 35-48. doi:10.1016/j.coastaleng.2013.05.002
- Tissier, M., Bonneton, P., Marche, F., Chazel, F. & Lannes, D. (2012). A new approach to handle wave breaking in fully non-linear Boussinesq models. *Coastal Eng.* 67, 54-66. doi:10.1016/j.coastaleng.2012.04.004
- Kennedy, A.B., Chen, Q., Kirby, J.T. & Dalrymple, R.A. (2000). Boussinesq modeling of wave transformation, breaking, and runup. I: 1D. *J. Waterway, Port, Coastal, Ocean Eng.* 126(1), 39-47. doi:10.1061/(ASCE)0733-950X(2000)126:1(39)
- Kazolea, M. & Ricchiuto, M. (2018). On wave breaking for Boussinesq-type models. *Ocean Modelling* 123, 16-39. doi:10.1016/j.ocemod.2018.01.003
- Bacigaluppi, P., Ricchiuto, M. & Bonneton, P. (2019). Implementation and evaluation of breaking detection criteria for a hybrid Boussinesq model. *Water Waves* 2, 207-241. doi:10.1007/s42286-019-00023-8
- Roeber, V. & Cheung, K.F. (2012). Boussinesq-type model for energetic breaking waves in fringing reef environments. *Coastal Eng.* 70, 1-20. doi:10.1016/j.coastaleng.2012.06.001
- Rey, V. (1992). Propagation and local behaviour of normally incident gravity waves over varying topography. *Eur. J. Mech. B/Fluids* 11(2), 213-232.
- Massel, S.R. (1993). Extended refraction-diffraction equation for surface waves. *Coastal Eng.* 19, 97-126.

The annotated bibliography is [docs/references_sgnReefBreaking_2026-12-10.md](../../docs/references_sgnReefBreaking_2026-12-10.md).
