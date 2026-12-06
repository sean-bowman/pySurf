# Runup References -- Breaking Runup and Bed Friction

The sources behind the bed friction of `pysurf.sgnSolver` and the breaking-runup check in `validation/runup/` (roadmap item 14). "docs/papers" means a copy sits in `docs/papers/` (gitignored).

## Contents

- [The Runup of Solitary Waves](#the-runup-of-solitary-waves)
- [Manning's n for Lined Channels and Closed Conduits](#mannings-n-for-lined-channels-and-closed-conduits)
- [Celeris: A GPU-Accelerated Boussinesq-Type Wave Solver](#celeris-a-gpu-accelerated-boussinesq-type-wave-solver)
- [Modeling Wave Runup with Depth-Integrated Equations](#modeling-wave-runup-with-depth-integrated-equations)
- [Friction Factor of a Smooth Wide Channel](#friction-factor-of-a-smooth-wide-channel)

## The Runup of Solitary Waves

- **URL:** <https://doi.org/10.1017/S002211208700329X> (docs/papers/synolakis1987.pdf)
- **Accessed:** 2026-12-05
- **Relevance:** The reference data: table 1 lists 77 laboratory runs of solitary waves up a 1:19.85 beach, the measured counterpart of the model's breaking runup.
- **Key findings:**
  - The beach was a ramp of anodized aluminium panels "with a hydrodynamically smooth surface", 14.68 m from the wave maker, in a 37.73 m by 0.61 m tank with glass side walls; depths 6.25 to 38.32 cm.
  - H is the largest height measured a distance L = arccosh(sqrt(20)) / gamma seaward of the toe, gamma = sqrt(3 H / 4 d), so every wave travels the same relative distance from the gauge to the toe.
  - Breaking during runup occurs from H/d = 0.055 (first during the backwash from 0.044). Breaking runup: R/d = 1.109 (H/d)^0.582 from the shoreline's furthest point, 0.918 (H/d)^0.606 from its average position; table 1 matches the first.
  - The shoreline curved in plan at maximum runup, probably from side-wall effects, more for breaking waves; the shape was repeatable.
  - The runup gauge's capacitance probes had their tips 0.1 cm above the bed; it matched film of the climb within 3 percent.
  - Read against table 1, the non-breaking runs between H/d = 0.014 and 0.024 stand 16 percent under the inviscid runup law R/d = 2.831 sqrt(cot beta) (H/d)^(5/4) on average, and the two runs at H/d = 0.019 (0.078, 0.076) 12 and 15 percent under it.

## Manning's n for Lined Channels and Closed Conduits

- **URL:** <https://ponce.sdsu.edu/openchannel/open_channel_hydraulics_05_manningsntable.html>
- **Accessed:** 2026-12-05
- **Relevance:** A reproduction of Chow's (1959) table of Manning's n, for the sensitivity run with Manning's law; aluminium is not listed.
- **Key findings:**
  - Nonmetal, glass: minimum 0.009, normal 0.010, maximum 0.013; Lucite 0.008, 0.009, 0.010.
  - Brass, smooth: 0.009, 0.010, 0.013.
  - The model's sensitivity run uses glass's normal value, 0.010, as the nearest smooth surface listed.

## Celeris: A GPU-Accelerated Boussinesq-Type Wave Solver

- **URL:** <https://arxiv.org/pdf/1611.05984>
- **Accessed:** 2026-12-05 (search summary)
- **Relevance:** A Boussinesq-type model run against the same 1:19.85 beach, on whether friction matters to the runup.
- **Key findings:**
  - For non-breaking solitary waves with H/d < 0.01 the bed friction does not change the maximum runup, and the results agree with the experiments.
  - For larger, breaking waves the results for different friction coefficients diverge.
  - Celeris has no explicit breaking model.

## Modeling Wave Runup with Depth-Integrated Equations

- **URL:** <https://data-ww3.ifremer.fr/BIB/Lynett_etal_CE2002.pdf>
- **Accessed:** 2026-12-05 (search summary)
- **Relevance:** Lynett, Wu and Liu (2002) reproduced Synolakis's runs, non-breaking to breaking, with a Boussinesq-type model and an eddy-viscosity breaking closure.
- **Key findings:**
  - Non-breaking and breaking solitary-wave runup on the 1:19.85 beach predicted accurately by their model.
  - A precedent for judging a depth-integrated model's breaking runup against Synolakis's table.

## Friction Factor of a Smooth Wide Channel

No single source was read for this; the law is built from two pieces checked in the code.

- **Laminar.** A sheet of depth h with the parabolic profile of steady laminar flow puts tau_b = 3 mu u / h on the bed, u the depth-averaged velocity: f = 96 / Re with Re = 4 u h / nu on the hydraulic diameter of a wide channel. A search for the constant found sources agreeing that it depends on the channel's shape (64 for pipes, other values for narrow channels); 96 is the wide-channel limit of the same derivation.
- **Turbulent.** Haaland's (1983) explicit form, 1 / sqrt(f) = -1.8 log10(6.9 / Re) for a smooth wall, checked in `tests/testSgnSolver.py` against Colebrook's implicit law within 2 percent from Re = 1e4 to 1e7.
- **Transition.** The larger of the two crosses from one to the other near Re = 1800 on 4h (450 on h), without a jump.
