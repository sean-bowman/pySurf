# Wave quality readings

`pysurf.waveQuality` read from runs already made: the peel from sections' breaking points and the crest, and the tube at jet impact. The measures themselves are checked against closed forms in `tests/testWaveQuality.py`; a reading here carries its run's own validation status and adds none.

```bash
python peelReadings.py oblique       # the oblique reef at 30 degrees, from obliqueReef_wide16.json, the run's record
python peelReadings.py shoal         # the turned Surf Ranch reef's whole-fluid frames on D:/pySurfRuns/surfRanch32
python peelReadings.py overturn2d    # the 2D boundary element overturn, from validation/gpuSph/results/surfRanchBem.pkl
```

Each writes its record to `results/`, the inputs it read included.

| Reading | Reference | Model | Verdict |
| --- | --- | --- | --- |
| Peel angle, oblique reef at 30°, 16 particles per depth, 16 $d$ across | Closed form, 30° | 32.1 ± 0.3° | Reported |
| Downline velocity, the same ($d$ = 1 m) | Closed form, $c_0 / \sin 30°$ = 7.83 m/s | 7.15 m/s, -8.6% | Reported: the break's known creep between the walls |
| Peel, turned Surf Ranch reef, 32 particles per depth with the crest zone, five sections clear of the far wall | | α 19° to 22°, $V_b$ 10.1 to 11.0 m/s, $V_p$ 9.4 to 10.3 m/s | Reported |
| The crest's speed normal to itself, the same five sections | $V_b \sin\alpha$ | 3.55 to 3.66 m/s measured, 3.34 to 3.96 implied | Consistent |
| Vortex ratio $L/W$, 2D Surf Ranch overturn at impact | Mead and Black's regression at $m$ = 0.0693, 1.76 | 2.59, +48% | Context |
| $W/L$ at impact, turned reef, seven sections | Feddersen et al. (2023), field, 0.38 | 0.242 to 0.276 | Reported: the 3D overturn lies outside the model's claim |

The turned reef's tank is 4 $d$ across between free-slip walls, so its shoulder reaches the far wall from every section and its ride is the span: both are lower bounds. At the two sections nearest the far wall the crest bends, and the crest speed the peel implies falls to 2.7 and 1.7 m/s against 3.6 measured.

On the turned reef the crest's direction comes from where its front face crosses half its height. Near breaking the crest is flat on top, and its highest particle wanders along $x$ by 0.1 $d$ from strip to strip; read from the highest particle, the peel angle reached 30° and implied a crest speed of 5.3 m/s, faster than the wave moves.

## The pool's own peel (item 16c)

`poolPeel.py` runs the shoal reef tank with its contours turned to the Surf Ranch pool's angle. Feddersen et al. (2023) report the pool's soliton meeting the bar at 64.5°, so the break runs along the reef at $V_b = c_0 / \sin 64.5°$, the closed form for an endless oblique reef. The tank holds the 2D Surf Ranch profile along the wave's direction (the 1:14.4 face up to a shelf 0.371 $d$ deep), its toe along $x = 30 + y \tan 64.5°$, 4 $d$ across between free-slip walls, with the exact solitary wave of $H/d$ = 0.6 and breaking trackers on nine sections from $y$ = 0 to 4 $d$. At 32 particles per depth the crest's water splits once, as in the shoal reef run.

```bash
python poolPeel.py run 16 D:/pySurfRuns/poolPeel16                  # 4.4 GPU hours, 0.94 million particles
python poolPeel.py run 32 D:/pySurfRuns/poolPeel32 --end 29.6       # with the crest zone; 78 GPU hours, 7.4 million at the end
python poolPeel.py read 16 D:/pySurfRuns/poolPeel16
python poolPeel.py read 32 D:/pySurfRuns/poolPeel32
```

A run stops 0.3 t' after the seven inner sections have touched down. At 32 per depth the section at $y$ = 3.0 broke at t' 25.11 and never registered a touchdown, so the run ends at t' 29.6, 0.3 t' after the 16 per depth run's last touchdown.

The criteria were set before either run: read at 32 per depth, on the mean of the sections $y$ = 0.5 to 2.5 (the two beside the far wall read the wall, not the peel).

| Reading | Reference | Model | Verdict |
| --- | --- | --- | --- |
| Peel angle α, 32 per depth, mean of $y$ = 0.5, 1.5, 2.0 and 2.5 | 64.5° ± 5° | 59.4°, -5.1° | Fails |
| Downline velocity $V_b$, the same ($d$ = 1 m) | $c_0 / \sin 64.5°$ = 4.337 m/s ± 10% | 4.277 m/s, -1.4% | Passes |
| α and $V_b$ as set, every judged section ($y$ = 1.0 included) | | 61.0°, 4.143 m/s (-4.5%) | Reported: rests on a misfired tracker |
| α and $V_b$, 16 per depth, $y$ = 0.5 to 2.5 | | 64.7°, 4.205 m/s (-3.0%) | Reported |
| $V_b$ at the pool's scale ($d$ = 2.5 m) | The foil's speed, $C_y$ = 7.4 m/s | 6.76 m/s (6.65 at 16 per depth) | Reported: also carries $H/d$ = 0.6 against the pool's wave |
| The crest's speed normal to itself, judged sections | $V_b \sin\alpha$, 3.58 to 3.73 m/s | 3.67 to 4.79 m/s measured | Reported |
| $W/L$ at jet impact, judged sections | Feddersen et al. (2023), field, 0.38 | 0.392 (0.316 to 0.434) | Reported: the 3D overturn lies outside the model's claim |
| $A_O / H_I^2$ at jet impact, the same | Field, 0.31 | 0.330 (0.279 to 0.468) | Reported: the same |

**The section left out.** At 32 per depth the tracker at $y$ = 1.0 misfired. The frames show that section breaking in step with its neighbors: the face vertical at about t' 22.2, the lip curling by t' 23.1 and the jet landing at about t' 24.1. The tracker did not register that touchdown. It took an air pocket in the splash-up as the touchdown, at t' 24.73, and dated the break from the vertical face just before it, at t' 24.66 and $x$ = 46.4: after every section from $y$ = 1.5 to 2.5 had broken, and 2.9 $d$ along $x$ from the line through its neighbors' break points. The peel's local fits span three sections, so that one point also set the readings at $y$ = 0.5 and 1.5 (angle errors of 41 to 53°, against 0.5 and 2.5° at $y$ = 2.0 and 2.5), and the overturn measures at $y$ = 1.0 are the splash's. The judged read leaves $y$ = 1.0 out (`misfires` in `poolPeel.py`, decided after the run on that evidence); the record keeps the read as set beside it. Without it, the sections at $y$ = 0.5 to 2.0 read 60.1 to 61.4° with fit errors of 0.7° or less, and $y$ = 2.5 reads 55.2 ± 2.5°.

**Resolution.** The peel angle has not converged: 64.7° at 16 per depth, 59.4° at 32. Section by section, $y$ = 0.5 to 2.0 fall from 63.6 to 67.7° to 60.1 to 61.4°. The downline velocity holds within 3% at both. The measured crest speed at $y$ = 2.0 and 2.5 (4.79 and 4.39 m/s) runs faster than the peel implies there (3.69 and 3.58 m/s); at 16 per depth the two agreed within 0.14 m/s at those sections.

Shoulder and ride are lower bounds in a tank 4 $d$ across. At 32 per depth the ride starts at $y$ = 1.5, since the section left out breaks the run of sections.

**Validation status.** Not validated. The pool's peel angle at 32 per depth is 5.1° under the field's 64.5°, outside the 5° bound, and it fell 5.3° from 16 per depth, so finer runs could move it further. The downline velocity passes at both resolutions, within 1.4% (32 per depth) and 3.0% (16) of the closed form; it tests the break's speed along the reef, not its direction. No reading covers the flow past the breaking point.

| File | Holds |
| --- | --- |
| `poolPeel.py` | The tank, the run (frames, checkpoints, STOP and `--resume`) and the read |
| `results/poolPeel_16.json` | The 16 per depth read |
| `results/poolPeel_32.json` | The 32 per depth read without $y$ = 1.0, with the read as set under `asSet` |
