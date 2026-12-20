# Moving-Body Generators

Runs that judge the particle model's moving-body generators: a body of boundary particles towed along the bed (`waveMakers.TowedBody`) against a published experiment, a piston split across a channel's wall into modules with signals of their own (`waveMakers.PaddleModules`) against linear theory, and a foil towed along a basin's wall, its height calibrated to the Surf Ranch soliton. All run on the δ-SPH scheme of the breaking runs on the GPU (`validation/waveMaker/common.waveScheme`), in water h0 = 1 m deep.

## Contents

- [Towed bump](#towed-bump)
- [Paddle modules](#paddle-modules)
- [Surf Ranch foil](#surf-ranch-foil)
- [Running](#running)

## Towed bump

Lee, Yates and Wu (1989, J. Fluid Mech. 199) towed a two-dimensional circular-arc bump, chord 4.9 cm and height 0.65 cm on a flat base 0.05 cm above the floor, along a 7.5 m flume at transcritical speeds, and measured the solitary waves it shed ahead of it at fixed gauges (their figure 10): depth (a) h0 = 5.33 cm, the bump 0.122 h0 high, gauges 52.5 and 68.1 h0 ahead of its starting leading edge; depth (b) h0 = 4.0 cm, 0.1625 h0, gauges 49.3 and 70.0 h0.

| Item | Value |
| --- | --- |
| Flume | 110 h0 long, walled, flat; the bump on the bed at its own height, its rear end 10 h0 from the wall behind it |
| Tow | `TowMotion` to F sqrt(g h0) over 2 sqrt(h0/g) by a smooth ramp (the experiment's carriage record is not given) |
| Gauge | The paper's distance ahead of the bump's starting leading edge; the surface from the water column's mass every 0.1 sqrt(h0/g), plus the bump's height while it passes under the gauge |
| Reading | The first precursor: the first local maximum above half the highest surface before the bump's rear end passes the gauge, refined by a parabola |
| Resolution | 64 particles per depth (450,000 fluid particles, 62,000 to 79,000 steps, 0.7 to 0.9 h a case) |

The reference is digitized from the 400 dpi scan of their figure 10, calibrated per panel from its axis ticks; the reading uncertainty is about 0.015 h0 in height and 0.3 sqrt(h0/g) in time.

### Criteria

Set before the runs: at 64 particles per depth, the first precursor's peak within 20 percent of the measured in each of the six transcritical cases; from 64 to 128 particles per depth it moves by under 10 percent at F 1.01 at both depths. Readings without criteria: arrival times, the four subcritical cases, the bump at the effective height of 0.8 cm the paper's models use, and fluid inside the bump.

### Results

| Case | F | Measured | Their fKdV | Particles | Error | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| (a) | 0.90 | 0.20 | 0.20 | 0.152 | -24.1 percent | fail |
| (a) | 1.01 | 0.35 | 0.33 | 0.257 | -26.7 percent | fail |
| (a) | 1.11 | 0.38 | 0.21 | 0.210 | -44.7 percent | fail |
| (b) | 0.89 | 0.25 | 0.32 | 0.243 | -2.7 percent | pass |
| (b) | 1.01 | 0.42 | 0.49 | 0.407 | -3.1 percent | pass |
| (b) | 1.12 | 0.53 | 0.61 | 0.436 | -17.8 percent | pass |

Peaks in h0. The towed bump fails as set: every case at depth (a) stands low, by 24 to 45 percent, and every case at depth (b) passes. At (a) F 1.11 the surface rises until the bump's front reaches the gauge; the first precursor is the wave riding over the bump, and the paper's own fKdV model reads the same 0.21 h0 there. Lee, Yates and Wu report breaking between F 1.1 and 1.2 under strong forcing. The records are `results/towedBump_<case>_64.json`; `pm21a_precursors` and `pm21a_peaks` show them.

### Convergence

From the first batch (`results/firstRead`, whose gauge sat one chord nearer the bump's start and whose 64 and 128 particle runs share it): at F 1.01 the peak moves -0.45 percent at depth (a) and +3.3 percent at depth (b) from 64 to 128 particles per depth, inside the 10 percent. The criterion passes.

### Readings without criteria

- **Arrival:** the first precursor reaches the gauge -0.07 to +2.40 sqrt(h0/g) after the measured; the start-up differs from the experiment's.
- **Gauge placement:** the first batch's gauge, a chord nearer the start, read the five peaks it found within 0.2 to 1.9 percent of the peaks above; at (a) F 1.11 its reader found none, the wave riding over the bump reaching it after its window closed.
- **Effective height:** the bump at 0.8 cm, the height the paper's models stand in for the bed's unevenness, the bump's clearance and its boundary layer, raises the F 1.01 peaks to 0.325 h0 at (a), -7.0 percent, and 0.503 h0 at (b), +19.7 percent (first batch).
- **Subcritical:** the first upstream peak reads (a) F 0.72 0.047 h0 and F 0.79 0.073; (b) F 0.73 0.096 and F 0.82 0.158 (first batch).
- **Fluid inside the bump:** none to 2 particles at 64 particles per depth; 51 and 64 at 128, about 4 and 3 percent of the bump's area.

## Paddle modules

A piston split across a 3D channel's offshore wall into modules, each driven by its own signal, in a flat channel periodic across its width. Phased as a snake, X_j(t) = (S/2) sin(omega t - k_y y_j), the modules make an oblique wave whose amplitude linear theory gives (Dean and Dalrymple 1991, ch. 6; Dalrymple 1989; `waveMakers.snakeAmplitude`):

    a = (S / 2) TF(kd) sinc(k_y b / 2) / cos(theta),    k_y = k sin(theta)

| Item | Value |
| --- | --- |
| Wave | kd = 1.5 (lambda = 4.19 d, T = 1.72 s), H = 0.05 d |
| Tank | Modules resting 0.75 d ahead of the bed's start; a damping zone of 1.5 x-wavelengths before the far wall; 12 periods with a 2-period ramp |
| In phase | Four modules in phase across a channel 1 d wide: the 2D transfer function |
| Snake | Sixteen modules across one period of the snake at 30 degrees, W = lambda / sin 30 degrees = 8.38 d, b = 0.52 d (sinc 0.994) |
| Reading | The surface over an (x, y) grid from the water column's mass, 20 times a period; over the last 4 periods and two x-wavelengths starting 1 d past the rest face, a least-squares fit of the oblique wave, its mirror at -30 degrees and their reflections |

### Criteria

Set before the runs, at 32 particles per depth: in phase, the wave's height within 5 percent of H; the snake, the oblique wave's amplitude within 10 percent of linear theory's H / 2, and the mirror wave under 10 percent of it. 24 particles per depth is a resolution reading.

### Results

| Case | Particles per depth | Oblique amplitude | Against theory | Mirror | Reflected | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| In phase | 32 | 0.02520 d | +0.79 percent (band 5) | 0 | 0.19 percent | pass |
| Snake, 30 degrees | 32 | 0.02518 d | +0.70 percent (band 10) | 0.02 percent (band 10) | 0.33 percent | pass |
| In phase | 24 | 0.02533 d | +1.33 percent | 0 | 0.33 percent | a reading |
| Snake, 30 degrees | 24 | 0.02525 d | +1.00 percent | 0.24 percent | 0.54 percent | a reading |

The paddle modules pass. The fit leaves a residual of 0.045 to 0.052 of the surface's rms. The snake at 32 particles per depth holds 4,922,624 fluid particles and ran 27,703 steps in 40.1 h on the GPU; at 24 particles per depth, 2,074,320 and 11.9 h. The records are `results/paddleModules_<case>_<perDepth>.json`; `pm21b_paddleModules` shows the modules' wall at four instants of a period beside the readings. The runs keep the fitted amplitudes only, not the surface or the particles.

## Surf Ranch foil

A foil towed along the wall of a flat 3D basin makes an oblique soliton, as the Surf Ranch's does (Feddersen et al. 2023). The foil's shape, size and depth are unpublished, so the body here is generic, the towed bump's circular arc extruded across the track, and its height b is calibrated: set so the crest stands H / h = 0.60, the soliton Feddersen et al. (2024) model the basin with. Matching that height is a calibration. The check is the crest's direction, which does not depend on the foil: a free solitary wave keeps up with it only where U cos(alpha), alpha the crest's direction of travel from the track, is the wave's own speed.

| Item | Value |
| --- | --- |
| Speed | U = 1.494 sqrt(gh), the field's 7.4 m/s over 2.5 m of water |
| Basin | 60 h long, 10 h across, flat and walled; damping over the last 2 h across and the first 3 h along |
| Foil | Chord 2 h, span 2 h from the wall, on the bed, its rear edge 5 h from the start wall; towed 45 h |
| Reading | The crest line over 3 h < y < 7 h, where y is the distance from the wall, every quarter of sqrt(h/g) over the last 10 h of travel |
| Resolution | 16 particles per depth to calibrate (2.45 million fluid particles, 5.7 to 6.1 h a run), 24 at the calibrated height (8.26 million, 31.2 h) |

### Criteria

Set before the runs: U cos(alpha) within 2 percent of the exact solitary wave's speed at the crest's mean height; over the last 10 h of travel, the mean height varying by under 5 percent and alpha by under 1 degree. The calibration ends when H / h falls within 0.60 +- 0.03 at 16 particles per depth.

### Results

| b / h | Particles per depth | H / h | alpha [deg] | U cos(alpha) | Exact speed | Error | Height varies | alpha varies [deg] | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.500 | 16 | 0.244 | 47.6 | 1.008 | 1.114 | -9.5 percent | 1.9 percent | 1.3 | fail |
| 0.750 | 16 | 0.460 | 42.3 | 1.106 | 1.201 | -7.9 percent | 5.2 percent | 1.6 | fail |
| 0.787 | 16 | 0.527 | 41.4 | 1.121 | 1.226 | -8.5 percent | 9.8 percent | 1.5 | fail |
| 0.804 | 16 | 0.575 | 40.4 | 1.138 | 1.242 | -8.4 percent | 11.9 percent | 2.8 | fail |
| 0.804 | 24 | 0.583 | 40.3 | 1.140 | 1.244 | -8.4 percent | 12.5 percent | 2.3 | fail |
| 0.900 | 16 | 1.022 | 40.8 | 1.132 | none so high | | 43.8 percent | 9.9 | fail |

Speeds in sqrt(gh). The calibration lands at b / h = 0.804, and both criteria fail as set in every run. The crest is too slow for a free solitary wave of its height: at 0.583 h exact theory puts it at 33.6 degrees, and it travels at 40.3. It is not steady either, rising from 0.547 to 0.620 h over the last 10 h of travel, so b / h = 0.804 holds for a 45 h tow and not for a longer one. The records are `results/surfRanchFoil_<b>_<perDepth>.json`; `pm21c_foil` shows them.

### Readings without criteria

- **Resolution:** from 16 to 24 particles per depth the height moves by +1.3 percent, alpha by -0.1 degree and the speed error by 0.04 points, so the failure is not one of resolution.
- **Growth:** the crest line gains on the foil as the wave grows. Counting that motion, the crest between 4 and 7 h from the wall is still 6 to 7 percent slow at 24 particles per depth.
- **Age of the crest (not tested):** the band starts 1 h from the foil's outer end, and a crest crossing the basin at U cos(alpha) sin(alpha) = 0.74 sqrt(gh) has travelled for 1 to 7 sqrt(h/g) when it is read. A solitary wave of this height takes about 11 to outrun a long wave by its own width at half height, so the crest may still be forming. A wider basin, read farther out and with the surface kept, would test it; these records keep the crest line alone.
- **The field's direction:** 25.5 degrees. No run comes near it, and exact theory puts every free solitary wave at this depth and speed at 30.0 degrees or more.
- **Water inside the foil:** water worth 17 to 38 percent of the foil's volume sits among its particles at the end of the tow, 23 percent at 24 particles per depth. Nothing in the boundary stops it, so the calibrated height is this model's and not a solid foil's.
- **Tallest foil:** at b / h = 0.9 the crest peaks at 1.28 h, above the tallest solitary wave's 0.833 h, and falls. In 5 percent of that run's readings the highest water sits at the end of the search, level with the foil's front edge, so its height there is a lower bound.

## Running

```bash
python towedBump.py transcritical --perDepth 64
python paddleModules.py snake30 --perDepth 32 --checkpoint D:/runs/snake30_32.pkl --pauseFile pause
python surfRanchFoil.py 0.804 --perDepth 24 --checkpoint D:/runs/foil_0.804_24.pkl --pauseFile pause
```

`paddleModules.py` writes its state every 0.1 period with `--checkpoint` and takes up from it, bit for bit, when the file exists; the snake at 32 particles per depth was taken up this way after a restart at period 4.
