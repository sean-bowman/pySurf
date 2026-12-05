# Wave quality readings

`pysurf.waveQuality` read from runs already made: the peel from sections' breaking points and the crest, and the tube at jet impact. The measures themselves are checked against closed forms in `tests/testWaveQuality.py`; a reading here carries its run's own validation status and adds none.

```bash
python peelReadings.py oblique       # the oblique reef at 30 degrees, from temp/phase3/obliqueReef_wide16.json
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
