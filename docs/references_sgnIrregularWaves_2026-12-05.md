# References: Irregular and Grouped Waves in the SGN Model

Sources gathered for roadmap item 19: generating irregular seas and wave groups in the 1D SGN model, the long wave bound to the groups, and the laboratory records the model is held to.

## GLOBEX data base

- **URL:** https://doi.org/10.5281/zenodo.4009405
- **Accessed:** 2026-12-05
- **Relevance:** The laboratory records item 19 is validated against: irregular and bichromatic waves on a 1:80 beach, with wave gauges at 190 positions from the paddle into the swash. Licensed CC-BY 4.0.
- **Key findings:**
  - Seven archives of 150 to 500 MB, one per condition (A1 to A3, B1 to B3, C1), holding free-surface and horizontal-velocity records; a separate archive of ADV velocities.
  - The two conference papers below describe the experiment and are part of the record.

## GLOBEX: wave dynamics on a gently sloping laboratory beach

- **URL:** https://zenodo.org/api/records/4009405/files/Ruessink_et_al_CD2013.pdf/content (Ruessink, Michallet, Bonneton, Mouazé, Lara, Silva and Wellens, Proc. Coastal Dynamics 2013, 1351-1362)
- **Accessed:** 2026-12-05
- **Relevance:** The experiment's set-up, wave conditions and processing, which fix the model's domain, forcing and the statistics it is read by.
- **Key findings:**
  - Scheldt flume (Deltares), 110 m long, 1 m wide; piston paddle with active reflection compensation; impermeable concrete beach at 1:80 with its toe 16.57 m from the paddle; still water 0.85 m over the flat, shoreline at 84.57 m. Loose material on the bed had D50 0.75 mm (D10 0.49, D90 1.15 mm).
  - Conditions (table 1): A1 JONSWAP H_s 0.10 m, T_p 1.58 s, γ 3.3; A2 0.20 m, 2.25 s, γ 3.3; A3 0.10 m, 2.25 s, γ 20; B1 bichromatic a 0.09 and 0.01 m at 6/15 and 7/15 Hz; B2 0.09 and 0.01 m at 0.420 and 0.462 Hz; B3 0.07 and 0.03 m at 0.420 and 0.462 Hz; C1 a single long wave, H 0.02 m, T 23.8 s. Series A and B used second-order steering; C1 first-order.
  - Each 7-case session repeated 10 times with instruments moved between sessions; the gauge at x = 6.96 m stayed fixed and shows the paddle repeated each session within about 5 mm (2 to 3 mm for all but A2). Effective records 69 min (A, B) and 24 min (C1), sampled at 128 Hz.
  - Processing: short-wave and infragravity bands split at 0.37 Hz (A1) and 0.26 Hz (A2, A3), upper limit 15 Hz; spectra from 3-minute, 50 percent overlapping Hamming blocks; gauges zeroed on the first still minute.
  - Figure 5: short-wave H_s, infragravity H_s and mean water level across the flume for A1 to A3. The infragravity height grows over the slope to the outer surf zone and stays nearly constant inside it; set-up reaches about 1 to 1.7 cm near x = 84 m.

## GLOBEX: wave dynamics on a shallow sloping beach

- **URL:** https://zenodo.org/api/records/4009405/files/Michallet_et_al_HydralabIV_Lisbon_v4.pdf/content (Michallet et al., Proc. Hydralab IV Joint User Meeting, Lisbon, 2014)
- **Accessed:** 2026-12-05
- **Relevance:** The bichromatic case B3 in detail, and a Boussinesq-type model (Serr1D) compared with it: the nearest published model result to pySurf's on these data.
- **Key findings:**
  - B3's long wave forms a standing pattern: the reflected free long wave is about as large as the incoming bound wave, unlike series A, where most incoming infragravity energy is dissipated.
  - Breaking point near x = 60 to 63.6 m for B3; short waves on long-wave crests travel faster and pile up on the long-wave front.
  - Serr1D reproduces the mean level, the standard deviation of the total and low-pass surface and the breaking location; skewness and asymmetry depend on the breaking parameters (figure 6).

## Fully nonlinear Boussinesq-type modelling of infragravity wave transformation over a low-sloping beach

- **URL:** https://icce-ojs-tamu.tdl.org/icce/article/view/6994 (Tissier, Bonneton, Ruessink, Marche, Chazel and Lannes, Proc. ICCE 2012)
- **Accessed:** 2026-12-05
- **Relevance:** The SGN model with the same breaking switch as pySurf's (front slope 30°, termination Froude number 1.3) run against bichromatic groups on a 1:35 beach (van Noorloos 2003, case A-1).
- **Key findings:**
  - Waves generated at the offshore boundary by linear theory with a generating-absorbing condition; quadratic friction, C_f = 0.005; dx = 0.035 m, dt = 0.01 s.
  - Good agreement in the surf zone, including long-wave steepening and breaking and bore merging; the largest long-wave discrepancies sit at the most offshore gauges (figure 3a), where linear generation leaves the bound wave without its correction.
  - Long-wave steepening and decay were the same without friction.

## Breakpoint generated surf beat induced by bichromatic wave groups

- **URL:** https://doi.org/10.1016/S0378-3839(99)00061-7 (Baldock, Huntley, Bird, O'Hare and Bullock, Coastal Engineering 39, 213-242, 2000)
- **Accessed:** 2026-12-05 (abstract only; full text not open)
- **Relevance:** Named in the roadmap for breakpoint-forced long waves under bichromatic groups on a 1:10 slope.
- **Key findings:**
  - Surf beat generation agrees with Symonds, Huntley and Bowen's (1982) theory, depends on the normalized surf-zone width and grows linearly with short-wave amplitude (abstract).
  - Records are published only in figures; GLOBEX's B series carries bichromatic groups with public records.

## Applicability of nonlinear wavemaker theory

- **URL:** https://doi.org/10.3390/jmse7010014 (Eldrup and Lykke Andersen, J. Mar. Sci. Eng. 7, 14, 2019)
- **Accessed:** 2026-12-05
- **Relevance:** Where second-order generation holds, for setting which of GLOBEX's conditions a second-order bound wave can describe.
- **Key findings:**
  - Schäffer's (1996) second-order theory is valid for S = 2 |H G| ≤ 1, the second-order amplitude a quarter of the first-order one; capping S at 1 extends it to about S = 1.5 with errors under 10 percent.
  - Free spurious waves from generation outside a theory's range change runup and breaking.
  - The paper gives no explicit subharmonic transfer function; the one used in pySurf is Sharma and Dean's (1981), checked against Longuet-Higgins and Stewart's (1962) narrow-band set-down (ratio 1.0000 at Δω/ω = 0.002, kd 0.58 to 1.51).

## Non-hydrostatic modelling of infragravity waves under laboratory conditions

- **URL:** https://doi.org/10.1016/j.coastaleng.2013.11.011 (Rijnsdorp, Smit and Zijlema, Coastal Engineering 85, 30-42, 2014)
- **Accessed:** 2026-12-05 (the open copy returned a web page, not the paper)
- **Relevance:** SWASH run against flume infragravity records from bichromatic and irregular forcing on a plane slope and a barred beach: a cross-check of model skill for the same quantities.
- **Key findings:**
  - Bulk wave parameters (height, mean period) agree with the observations; the full text, with its error figures, was not read.
