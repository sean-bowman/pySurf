# Wave Quality References -- Peel, Breaking Intensity and the Barrel

The sources behind `pysurf.waveQuality` (roadmap item 16): how surf science and wave pool designers define the measures a surfing wave is judged by, and the field values the Surf Ranch pool gives for them. "docs/papers" means a copy sits in `docs/papers/` (gitignored).

## Contents

- [The Science of Surfing Waves and Surfing Breaks: A Review](#the-science-of-surfing-waves-and-surfing-breaks-a-review)
- [The Effect of Reef Geometry on Breaking Wave Shape](#the-effect-of-reef-geometry-on-breaking-wave-shape)
- [Cross-Shore Wind-Induced Changes to Field-Scale Overturning Wave Shape](#cross-shore-wind-induced-changes-to-field-scale-overturning-wave-shape)
- [The Effect of Relative Crest Submergence on Wave Breaking over Submerged Slopes](#the-effect-of-relative-crest-submergence-on-wave-breaking-over-submerged-slopes)
- [The Influence of Sand Bar Morphology on Surfing Amenity at New Zealand Beach Breaks](#the-influence-of-sand-bar-morphology-on-surfing-amenity-at-new-zealand-beach-breaks)
- [Classification of Surf Breaks in Relation to Surfing Skill](#classification-of-surf-breaks-in-relation-to-surfing-skill)
- [Predicting the Breaking Intensity of Surfing Waves](#predicting-the-breaking-intensity-of-surfing-waves)
- [Observations of Bispectra of Shoaling Surface Gravity Waves](#observations-of-bispectra-of-shoaling-surface-gravity-waves)
- [Yeppoon Surf Pool: Full-Scale Validation of a CFD Model](#yeppoon-surf-pool-full-scale-validation-of-a-cfd-model)
- [Surf Pool Patents: Peel Angle Range](#surf-pool-patents-peel-angle-range)

## The Science of Surfing Waves and Surfing Breaks: A Review

- **URL:** <https://escholarship.org/uc/item/6h72j1fz> (docs/papers/scarfe2003.pdf)
- **Accessed:** 2026-12-05
- **Relevance:** The one readable source that states the surf-science definitions; it reviews Walker (1974), Hutt et al. (2001) and Mead and Black (2001), whose full texts are not online.
- **Key findings:**
  - Four parameters describe a surfing wave: breaking height H_b (crest to trough), peel angle α, breaking intensity B_I and section length S_L; the others derive from them.
  - Peel angle: "the angle between the trail of the broken whitewater and the crest of the unbroken wave as it propagates shoreward" (Walker 1974; Hutt 1997; Hutt et al. 2001), 0° to 90°; 0° is a close-out, low angles make fast waves.
  - Peel rate: how fast the break point advances along the crest; a surfer must at least match it.
  - Breaking intensity: Mead and Black's vortex ratio from a cubic fitted to the barrel at 28 world-class breaks, regressed on the orthogonal seabed gradient, Y = 0.065 X + 0.821 (R² = 0.71); classes medium to extreme, ranges not given in the review.
  - Surfable maneuvers by peel angle (Scarfe 2002): take-off 45° to 60°, cutback 55° to 65°, speed section 35° to 45°, barrel 30° to 45°.

## The Effect of Reef Geometry on Breaking Wave Shape

- **URL:** <https://doi.org/10.9753/icce.v37.waves.28> (docs/papers/fincham2023.pdf)
- **Accessed:** 2026-12-05
- **Relevance:** Kelly Slater Wave Company's list of the wave quality measures they designed Surf Ranch against.
- **Key findings:**
  - A one-page extended abstract: RANS k-epsilon VOF with a moving mesh and adaptive refinement, against field data at Surf Ranch.
  - Measures named: barrel vortex ratio, rotation angle of the overturn, wave height at the breaking point, peel angle, steepness, skewness, asymmetry, shoulder width, downline velocity.
  - None is defined and no value is given; agreement with the pool is reported without an error figure.

## Cross-Shore Wind-Induced Changes to Field-Scale Overturning Wave Shape

- **URL:** <https://doi.org/10.1017/jfm.2023.40> (docs/papers/feddersen2023.pdf)
- **Accessed:** 2026-12-05 (pages 3 to 7 read for item 16)
- **Relevance:** Field values at Surf Ranch: the geometry of the peel and the overturn's shape at zero wind.
- **Key findings:**
  - The foil, towed at C_y ≈ 7.4 m/s (profile CT3), makes a soliton H ≈ 2 m in 2.5 m of water that travels at 25.5° to the foil's path: from the shore the soliton arrives about 65° oblique, so its crest meets the bar's contours at about 64.5°.
  - The crest stays straight to the overturn: the soliton is too wide (about 6 m) against the depth change to refract.
  - The cross-basin slope projected on the soliton's direction halves the depth over 16 m, the 0.0693 profile pySurf's Surf Ranch reef uses.
  - At zero wind the overturn's W/L is 0.38 and A/H² 0.31 (used in `OverturningWave`'s validation).

## The Effect of Relative Crest Submergence on Wave Breaking over Submerged Slopes

- **URL:** <https://doi.org/10.1016/j.coastaleng.2008.03.004> (docs/papers/blenkinsopp2008.pdf)
- **Accessed:** 2026-12-05
- **Relevance:** States Mead and Black's regression in a usable form and measures the cavity with the same cubic.
- **Key findings:**
  - Mead and Black's relation as l_c / w_c = 0.065 / m + 0.821, m the orthogonal reef gradient (their eq. 5).
  - The cavity is fitted with Longuet-Higgins's cubic, y / w_c = ±(3√3/4) √(x / l_c) (x / l_c - 1) (their eq. 4), the curve `bemSolver.JetGeometry` fits.
  - Breaking point after Iversen (1952): where any part of the forward face first turns vertical.

## The Influence of Sand Bar Morphology on Surfing Amenity at New Zealand Beach Breaks

- **URL:** <https://doi.org/10.2112/SI87-005.1> (docs/papers/bryan2019.pdf)
- **Accessed:** 2026-12-05
- **Relevance:** A second statement of the peel angle's definition and of how bar orientation sets it.
- **Key findings:**
  - "Peel angle is the angle of the line tracking the interface between the broken and unbroken wave crest" (citing Hutt, Black and Mead 2001; Walker 1974).
  - A bar parallel to the crest breaks everywhere at once (α near 0, a close-out); an oblique bar moves the breaking face along and shoreward, raising α.
  - Breaking begins where the depth falls below H_s / γ, γ about 0.7 (Ruessink et al. 2003).

## Classification of Surf Breaks in Relation to Surfing Skill

- **URL:** <https://ref.coastalrestorationtrust.org.nz/documents/classification-of-surf-breaks-in-relation-to-surfing-skill/> (catalog page; "not available electronically")
- **Accessed:** 2026-12-05
- **Relevance:** The source of the peel angle's skill classification; cited through Scarfe et al. (2003).
- **Key findings:**
  - Journal of Coastal Research SI 29, 66-81 (2001).
  - Defines boundaries between waves rideable by beginners and experts by peel angle and wave height (0 to 4 m); the table itself was not read.

## Predicting the Breaking Intensity of Surfing Waves

- **URL:** <https://www.jstor.org/stable/25736205> (not read; catalog page at ref.coastalrestorationtrust.org.nz)
- **Accessed:** 2026-12-05
- **Relevance:** The vortex ratio as breaking intensity; cited through Scarfe et al. (2003) and Blenkinsopp and Chaplin (2008).
- **Key findings:**
  - Journal of Coastal Research SI 29, 51-65 (2001).
  - Vortex ratio (length over width of the barrel) linear in the inverse orthogonal seabed gradient across 28 breaks; its intensity classes were not read.
  - A later ICCE study of field waves found the vortex ratio could not be predicted from standard breaking parameters (search excerpt only).

## Observations of Bispectra of Shoaling Surface Gravity Waves

- **URL:** <https://doi.org/10.1017/S0022112085003007>
- **Accessed:** 2026-12-05 (listing only)
- **Relevance:** The skewness and asymmetry measures KSWC list.
- **Key findings:**
  - J. Fluid Mech. 161, 425-448 (1985), Elgar and Guza.
  - The bispectrum's real and imaginary parts give the surface's skewness and its asymmetry about a vertical axis.
  - `waveQuality` takes the asymmetry through the Hilbert transform, <H(η)³> / <η²>^(3/2), with H(cos θ) = sin θ.

## Yeppoon Surf Pool: Full-Scale Validation of a CFD Model

- **URL:** <https://doi.org/10.9753/icce.v37.papers.39>
- **Accessed:** 2026-12-05 (search excerpt)
- **Relevance:** How DHI measures rides for Surf Lakes, the closest published practice to the ride length here.
- **Key findings:**
  - DHI's OptiSurf finds the surf pockets in the 3D free surface, then the length and trajectory of each ride and the surfer's speed in time.
  - Checked against a surfer's GPS track in a 2022 field test.

## Surf Pool Patents: Peel Angle Range

- **URL:** <https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/9556633>, <https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/10207168>
- **Accessed:** 2026-12-05 (search excerpts; also the wave pool industry report's [43])
- **Relevance:** The design range a pool's peel angle is held to.
- **Key findings:**
  - The practical peel angle for surfing lies between about 30° and 70°, after Hutt et al. (2001).
  - Too small an angle makes the break run down the line too fast to surf; a larger angle lengthens the ride over a sloped floor.
