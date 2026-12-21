# Particle Generators

Runs that judge three generators in the particle model: a pressure on the water's surface (`WcsphSolver.attachSurfacePressure`, `surfacePressure`), the pneumatic generator over water made of particles (`particleGenerator`), and a block rising in the bed (`waveMakers.TowedBody` lifted by `BlockBedMotion`). The references are a closed form, Hammack's (1973) measurements and the boundary element model's runs of the same cases (validation/bemGenerators). Every run uses the δ-SPH scheme of the breaking runs with h = 3 spacings (`common.waterScheme`) on the GPU.

## Contents

- [Verdicts](#verdicts)
- [Pressure checks](#pressure-checks)
- [Open water](#open-water)
- [Chamber and generator](#chamber-and-generator)
- [Rising bed](#rising-bed)
- [Readings without criteria](#readings-without-criteria)
- [Running](#running)

## Verdicts

The criteria were set before the build (2026-12-19). Checks against the boundary element model are cross-checks between two models; Hammack's measurements and the closed form are validations.

| Criterion | Case | Reference | Reading | Band | Verdict |
| --- | --- | --- | --- | --- | --- |
| 1 | still | the still tank's gate | rms 9.3e-4, fastest 4.9e-3 sqrt(g d) | 1e-3, 1e-2 | pass |
| 1 | held | P / (rho g) | -1.1 percent | 2 percent | pass |
| 1 | every generator run | the air's balance against the fan's work | 2.5e-10 at most | 1e-6 | pass |
| 2 | hydraulic1.5 | closed form | -4.7 percent | 3 percent | fails as set |
| 3 | transient0.6 | boundary element model | 2.7 percent rms at 64 per depth, 1.3 at 128 | 5, closer at 128 | pass |
| 4 | overturn0.2 | boundary element model | 1.9 percent rms | 5 percent | pass |
| 5 | gentle | boundary element model | level 1.7, sea 2.4 percent rms | 5 percent | pass |
| 6 | single | boundary element model | wave -12.9, fall -6.6 percent at 60 per depth | 5 percent | fails as set |
| 6 | single to singleFine | itself | wave -4.3, work -0.8 percent | 3 percent | fails as set |
| 7 | sequenceLower | boundary element model | eight waves -14 to -21 percent | 5 percent | fails as set |
| 8 | every generator run | the work on the water | the water's energy at most 0.974 of it | 1.01 | pass |
| 9 | rising bed | Hammack at x = 0; boundary element model at x = b | +4.6 and +2.4; +0.2 and +1.1 percent at 64 per depth; +4.4 and +2.2; +0.4 and +0.4 at 128 | 10; 5 percent | pass |

The pressure passes everywhere but under the long patch, where it fails the closed form. The pneumatic generator matches the boundary element model at a tenth of the pool's pressure and fails at the pool's pressure, where the water leaving and re-entering the chamber separates at the lip. The rising bed passes.

Criterion 1's other parts are in tests/testSurfacePressure.py and tests/testParticleGenerator.py: with nothing attached, a run is unchanged bit for bit on the host and the device; the device's accelerations under a pressure are within 1e-5 of the host's; and water under a uniform pressure moves as it does under none, 0.02 of a spacing apart after 0.5 s. The net force a patch adds to water of one density is P times its width within 0.3 percent. On the solver's still water, whose density rises 1 percent toward the bed, the added term alone reads 2 percent short, outside the 1 percent set. The water's own pressure sum carries the same error with the other sign and cancels it, which the uniform-pressure test shows.

## Pressure checks

`checks.py` runs two cases whose answers are known exactly.

- **still:** gate 1's still tank (validation/gpuSph/stillTank.py: 0.2 m wide, 0.075 m deep, 60 particles per depth) under a uniform pressure of half the water's head, raised over 5 sqrt(d/g) and held to 40. After 20 sqrt(d/g) the rms speed stays under 9.3e-4 sqrt(g d) and no particle exceeds 4.9e-3. Passes.
- **held:** a chamber behind a lip, 0.5 m of water at 48 particles per depth, its pressure raised to a fifth of the head over 4 s and held. Averaged over the held time, the sea stands 0.0989 m above the chamber, against P / (rho g) = 0.1000 m: -1.1 percent. Passes.

`pm22h_checks` shows both.

## Open water

Wu's (1987) patch of pressure (`waveMakers.MovingPressure`) put on still water at t = 0 and moved at U = F sqrt(gh), as validation/bemGenerators/movingPressure.py runs it in the boundary element model. h = 1 m; lengths are over h, times over sqrt(h/g), pressures over rho g h.

| Case | P | Patch length | F | Record | Particles per depth | Fluid particles | GPU time |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hydraulic1.5 | 0.1 | 60 | 1.5 | t' = 90 | 64 | 839,680 | 1.5 h |
| transient0.6 | 0.02 | 2 | 0.6 | t' = 30 | 64 | 344,064 | 0.2 h |
| transient0.6fine | 0.02 | 2 | 0.6 | t' = 30 | 128 | 1,376,256 | 1.6 h |
| overturn0.2 | 0.2 | 2 | 1 | t' = 16 | 64 | 327,680 | 0.1 h |

### Criteria

(2) hydraulic1.5: the surface at the patch's center at the end within 3 percent of the closed form's deflection, a validation. (3) transient0.6: the surface over the tank at the end within 5 percent rms of the boundary element run's largest height at 64 particles per depth, and closer at 128. (4) overturn0.2: the surface within 5 percent rms of the boundary element run's highest crest, within 10 of the patch, at t' = 8.25, the boundary element record's frame nearest the t' = 8 the criterion names; the surface overturns at t' = 10.7, where that model stops. (3) and (4) are cross-checks.

### Results

| Case | Reading | Band | Verdict |
| --- | --- | --- | --- |
| hydraulic1.5 | 0.1020 h against the closed form's 0.1070: -4.7 percent (the boundary element model -0.8) | 3 percent | fails as set |
| transient0.6 | 2.7 percent rms; crest -7.5, trough -3.6 percent | 5 percent | pass |
| transient0.6fine | 1.3 percent rms; crest -4.4, trough -2.3 percent | closer than at 64 | pass |
| overturn0.2 | 1.9 percent rms; crest -9.7 percent | 5 percent | pass |

The long patch fails as set. The particles stay within 0.5 percent of the boundary element model to t' = 20 and fall behind it as the level fills toward the closed form: 2.5 percent under it at t' = 40 and 3.9 percent at t' = 90, where both are still rising slowly. A trial at 32 particles per depth read -6.0 percent. Extrapolated to first order from these two resolutions, the reading would be -3.4 percent, still outside the band; two points are too few to establish the order. The short patches pass. The departure there is mostly a low crest: from 64 to 128 particles per depth the rms halves and the crest's shortfall falls from 7.5 to 4.4 percent. `pm22h_openWater` shows the three.

## Chamber and generator

Item 22g's pool chambers and air network (validation/bemGenerators/coupledGeneratorRuns.py) over water made of particles, beside the boundary element model's records: 2.0 m of water, a lip 0.2 m thick reaching 1.2 m down, a chamber 3 m long and 4 m wide, the sea gauged 3 h in front of the lip. The spacing divides the lip and its place, so every face stands on the lattice; at 60 particles per depth the lip is six particles thick, the least the scheme allows. Each run first leaves one tank of the same water alone for as long, so the energy the air gives the water is read over that idle tank's.

| Case | Firing | Particles per depth | Fluid particles | GPU time |
| --- | --- | --- | --- | --- |
| gentle | one chamber on a quarter of the plenum and fan, at a tenth of the pool's pressure, once | 120 | 267,216 | 0.9 h |
| single | one chamber at 6 kPa, once | 60 | 66,804 | 0.1 h |
| singleFine | the same | 120 | 267,216 | 1.2 h |
| singleFinest | the same, a reading | 240 | 1,068,864 | 4.6 h |
| sequenceLower | four chambers on one plenum and fan at 5 kPa, two cycles | 60 | 425,136 | 0.6 h |
| sequence | the same at 6 kPa, a reading | 60 | 425,136 | 0.7 h |
| sequenceFine | the same, a reading | 120 | 1,700,544 | 4.4 h |

### Criteria

(5) gentle: the chamber's level and the sea at 3 h within 5 percent rms of the boundary element run's largest. (6) single: the wave's height at 3 h, the work on the water, the chamber's largest fall and its peak pressure each within 5 percent of the boundary element record; from 60 to 120 particles per depth the height and the work move by under 3 percent. (7) sequenceLower: all eight waves within 5 percent of the boundary element record's. (8) every generator run: the water's energy over the idle tank's never above the work done on it by over 1 percent. Before the runs, a failure of (6) or (7) beside a pass of (5) was expected to point at separation under the lip, which the particles can carry and the boundary element model cannot; it stands as a failure either way.

### Results

| Case | Wave at 3 h | Work on the water | Fall | Peak pressure | Level, sea rms | Most energy kept | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gentle | 0.060 m, -4.4 percent | -2.4 percent | -3.4 percent | +0.1 percent | 1.7, 2.4 percent | 0.974 | pass |
| single | 0.411 m, -12.9 percent | +4.5 percent | -6.6 percent | +0.2 percent | 5.3, 10.4 percent | 0.956 | fails as set |
| singleFine | 0.394 m, -16.6 percent | +3.7 percent | -9.6 percent | +0.2 percent | 6.3, 11.8 percent | 0.953 | fails as set |
| singleFinest | 0.394 m, -16.5 percent | +4.3 percent | -8.9 percent | +0.2 percent | 6.6, 11.7 percent | 0.966 | a reading |
| sequenceLower | 0.39 to 0.41 m, then 0.38 to 0.39: -14 to -21 percent | -1.9 to +1.1 percent | -7.8 to -9.3 percent | +0.1 to +0.6 percent | 6.7, 13.2 percent | 0.961 | fails as set |

Against the boundary element record. The wave is the first crest to the following trough. Criterion 8 passes in every run, the sequences included (0.954 and 0.962 at most).

The single chamber fails as set, and the four chambers at 5 kPa fail with it. From 120 to 240 particles per depth the wave moves by +0.2 percent and the work by +0.6, so the particles settle on a wave 16.5 percent under the boundary element model's; this difference does not come from resolution. At 240 particles per depth its first crest stands 8 percent low (0.200 m against 0.217) and the trough behind it 24 percent (0.194 against 0.255). Most of the gap comes as the water flows back into the chamber: the boundary element chamber overshoots its rest level by 0.076 m and its pressure rises again to 0.78 kPa; the particles' chamber overshoots by 0.025, 0.009 and 0.004 m at 60, 120 and 240 particles per depth, and its pressure reaches 0.41 to 0.48 kPa. The water leaving under the lip and coming back rolls into eddies, the returning one about half the chamber's depth across, which keep the energy the boundary element model returns to the sea (`pm22h_lip`). At a tenth of the pressure the same chamber passes. That matches the departure expected before the runs, though no run here isolates separation as its cause.

`pm22h_single`, `pm22h_gentle` and `pm22h_sequence` show the series beside the boundary element model's.

## Rising bed

Hammack's (1973) tsunami generator: a block of the bed b wide beside the tank's end wall rises as zeta_0 (1 - exp(-alpha t)), alpha = 1.11 / t_c (his eq. 18), in water h = 1 m deep, b / h = 12.2. The block is a body of boundary particles lifted by its motion (`TowedBody`, axis 1); its speed comes up over the first 0.4 sqrt(h/g), the period of the depth's lowest sound mode at c_0 = 10 sqrt(gh). Started at full speed, the block strikes the water with rho c_0 v and throws it. The ramp delays the motion by 0.2 sqrt(h/g); in the boundary element model it moves the impulsive peaks by 0.2 percent.

| Case | zeta_0 / h | t_c sqrt(gh) / b | Particles per depth | Fluid particles | GPU time |
| --- | --- | --- | --- | --- | --- |
| impulsive | 0.2 | 0.069 | 64 | 176,128 | 0.5 h |
| transitional | 0.1 | 0.39 | 64 | 176,128 | 0.5 h |
| impulsiveFine | 0.2 | 0.069 | 128 | 704,512 | 1.5 h |
| transitionalFine | 0.1 | 0.39 | 128 | 704,512 | 1.5 h |

The surface comes from the water's mass over nodes a spacing apart, through a window four spacings wide, plus the block's own height through the same window. Beside a wall, and over the gap the particles keep along the block's side face, the window loses mass the surface does not show, so x = 0 is read 4 to 8 spacings from the wall, and x = b as a cubic through the nodes 5 to 12 spacings off the edge on both sides.

### Criteria

(9) The leading wave's peak within 10 percent of Hammack's measured at x = 0, a validation, and within 5 percent of the boundary element model's at x = b, a cross-check: that model itself stands outside Hammack's 10 percent at x = b.

### Results

| Case | x = 0: particles | Hammack | Error | x = b: particles | Boundary element model | Error | Hammack | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| impulsive | 1.002 | 0.958 | +4.6 percent | 0.463 | 0.463 | +0.2 percent | 0.530 | pass |
| transitional | 0.892 | 0.871 | +2.4 percent | 0.479 | 0.474 | +1.1 percent | 0.431 | pass |
| impulsiveFine | 1.001 | 0.958 | +4.4 percent | 0.465 | 0.463 | +0.4 percent | 0.530 | pass |
| transitionalFine | 0.890 | 0.871 | +2.2 percent | 0.476 | 0.474 | +0.4 percent | 0.431 | pass |

Peaks over zeta_0. The rising bed passes. At x = b the particles stand -12.6 and +11.2 percent from Hammack's measured at 64 particles per depth and -12.3 and +10.5 at 128, as the boundary element model does (-12.7 and +10.1), so water free to separate at the block's edge does not close that gap. From 32 particles per depth (trial runs) to 64 the peaks move by 1.1 percent or less, and from 64 to 128 by 0.7 percent or less. At most one particle of water entered the block. `pm22h_risingBed` shows both gauges at both resolutions.

## Readings without criteria

- **Slosh in the chamber:** after a firing at 6 kPa the chamber's surface tilts, the back wall's side over the lip's swinging by 0.19 to 0.21 m either way from 4 to 12 s, with no decay at 120 or 240 particles per depth. The eddy that comes in under the lip stirs the chamber (`pm22h_lip`); its part in the tilt is not tested. The boundary element records hold the chamber's mean level but not its tilt, so there is no comparison.
- **The second firing at 6 kPa:** the boundary element model stops on the second cycle at 12.3 s. The particles fire both cycles at 60 and 120 particles per depth: waves of 0.43 to 0.46 m, then 0.41 to 0.45. From 60 to 120 the first cycle's waves move by -1.3 to -3.7 percent and the second's by -5.9 to +7.9. The first cycle's waves stand 16 to 18 percent under the boundary element model's at 60, and 19 to 20 percent at 120.
- **The work the water loses:** at 12 s the single chamber's water keeps 0.69, 0.72 and 0.75 of the work done on it at 60, 120 and 240 particles per depth, and the gentle firing's 0.88; the sequences keep 0.64 to 0.69 at 21 s. The boundary element model keeps all of it. The share rises with resolution, so part of the loss is numerical.
- **The idle tank:** left alone, a tank's water loses energy as it settles on its lattice: 733, 497 and 290 J over 12 s at 60, 120 and 240 particles per depth. Criterion 8 adds that loss back, which raises the water's energy and makes the check harder to pass. It is 1.4 to 3.7 percent of the work in the runs at 5 and 6 kPa, and 1.6 times the work in the gentle firing, whose work is small, so that firing's energy reading rests on the two tanks settling alike.
- **overturn0.2 toward the overturn:** the particles' crest stands 5.5 percent under the boundary element model's at t' = 0.75, 9.7 under at t' = 8.25 and 19 under at t' = 10.5, as the boundary element crest sharpens toward the overturn at t' = 10.7. The particles run on to t' = 16, past where that model stops, so nothing here judges them there.
- **Water inside the lip:** at the end of a run at most 6 of 1.7 million particles stand inside a lip (sequenceFine). The water's mass holds to 5e-12 of itself.

## Running

```bash
python checks.py still
python openWater.py transient0.6 --particles transient0.6.npz
python chamberRuns.py single --particles single.npz
python risingBed.py impulsive --particles impulsive.npz
python chamberRuns.py compare
python openWater.py compare
python risingBed.py compare
```

Each run writes `results/<script>_<case>.json`; `compare` judges the records there are. `chamberRuns.py compare` reads the boundary element records from validation/bemGenerators/results, and `chamber_bemGentle.json` and `openWater_bemTransient0.6.json`, written by `chamberRuns.py bemGentle` and `openWater.py bemTransient0.6` on the CPU, from here. `--particles` saves the water near the lip, the patch or the block's edge for figures. impulsiveFine and transitionalFine run the rising bed at 128 particles per depth.
