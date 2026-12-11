# References: SGN Breaking on Steep Reefs

Sources behind roadmap item 25: breaking closures for Boussinesq-type and Serre-Green-Naghdi models, and reef experiments to test them against.

## Implementation and Evaluation of Breaking Detection Criteria for a Hybrid Boussinesq Model

- **URL:** <https://arxiv.org/abs/1902.03021> (HTML v2 read: <https://arxiv.org/html/1902.03021v2>); journal version *Water Waves* (2019), doi:10.1007/s42286-019-00023-8
- **Accessed:** 2026-12-10
- **Relevance:** Compares onset criteria for the hybrid switch pySurf uses, with the formulas and parameter values, on solitary waves on slopes, Synolakis's runup, the Beji and Battjes bar and Hansen and Svendsen's slope.
- **Key findings:**
  - Hybrid criterion (after Kazolea, Delis and Synolakis 2014): onset if |η_x| ≥ tan φ (φ 14 to 33 degrees, default 30) or η_t / √(g h) > γ (0.35 to 0.65, default 0.6; 0.3 on the bar); termination when the bore Froude number falls below 1.3 (Tissier et al. 2012); roller 2.9 (H2 - H1), zone 2.5 roller lengths; no memory between steps.
  - Local criterion E = |η| / h > 0.8 (0.6 on the bar), kept to E = 0.3; fails with set-up.
  - Convective criterion u_s / c_b > Fr_scr, default 1, 0.75 to offset their model's under-shoaling.
  - On the bar only the hybrid criterion gets amplitude and phase right; intermittent flagging weakens dissipation.
  - The hybrid coupling blows up as the mesh is refined (dx 0.005 m on the bar); smoothing only delays it.

## On Wave Breaking for Boussinesq-Type Models

- **URL:** <https://hal.archives-ouvertes.fr/hal-01581954>; *Ocean Modelling* 123 (2018) 16-39, doi:10.1016/j.ocemod.2018.01.003; local copy `docs/papers/kazolea2018.pdf` (accepted manuscript)
- **Accessed:** 2026-12-10 (local PDF, read in full; every online copy refused automated access)
- **Relevance:** The turbulent kinetic energy closure item 25 builds as `breakingModel = 'turbulentKineticEnergy'`, compared in the paper with the hybrid switch pySurf already has.
- **Key findings:**
  - ν_t = C_ν √k ℓ_t with C_ν = 0.09^(1/4) ≈ 0.55 and ℓ_t = κH; (Hk)_t + (Huk)_x = Hσν_t k_xx + HB ℓ_t² |u_z^s|³ / √C_D - HC_D k^(3/2)/ℓ_t, C_D = C_ν³; for the Green-Naghdi model u_z^s = -η u_xx - (du)_xx; the momentum balance gains (ν_t H u_x)_x, taken implicitly.
  - B = 1 in breaking regions: |η_t| ≥ γ √(gH) (γ 0.3 to 0.65) or |∇η| ≥ tan φ_c (φ_c 15 to 30 degrees), flagged cells grouped and widened to the roller length, or dropped by the bore Froude number.
  - κ and σ are set per case and κ is called case dependent: GN values κ 2.8, σ 1.2 on the Beji and Battjes bar (γ 0.3); 0.75 and 0.9 on Synolakis's beach (1.5 and 15.5 with the slope criterion); 1.5 and 0.8 for a bore; 0.8 and 0.05 on Hansen and Svendsen; 0.75 and 0.8 on Roeber's Oregon State reef, 1.5 and 15.5 where a hydraulic jump is detected (γ 0.6, φ_c 30 degrees, Manning 0.012).
  - The eddy-viscosity closure converges with the mesh and the scheme's numerical dissipation plays a negligible part in it; the hybrid switch's dissipation is the scheme's own, it is sensitive to the mesh and it develops oscillations and blows up as the mesh is refined (GN on the bar below 1 cm).
  - Kennedy et al.'s (2000) eddy viscosity has trouble with stationary hydraulic jumps, which motivated the k-equation.

## Boussinesq Modeling of Wave Transformation, Breaking, and Runup. I: 1D

- **URL:** doi:10.1061/(ASCE)0733-950X(2000)126:1(39); local copy `docs/papers/kennedy2000.pdf`
- **Accessed:** 2026-12-10 (local PDF, pp. 40-43)
- **Relevance:** The eddy-viscosity breaking term item 25 builds as `breakingModel = 'eddyViscosity'`, with its published coefficients.
- **Key findings:**
  - R_b = (1/(h+η)) [ν ((h+η) u)_x]_x in 1D; ν = B δ_b² (h+η) η_t, δ_b = 1.2, results similar for 0.9 to 1.5.
  - B = 1 for η_t ≥ 2η_t*, η_t/η_t* - 1 between η_t* and 2η_t*, 0 below; η_t* falls linearly from 0.65 √(gh) at onset to 0.15 √(gh) over T* = 5 √(h/g) of the event's age.
  - ν passes a three-point filter before use.
  - "None of these quantities may be regarded as universal values": chosen for the WKGS and Nwogu equations against Hansen and Svendsen (1979) and Mase and Kirby (1992); inner surf zone heights tend to run high.

## Boussinesq-Type Model for Energetic Breaking Waves in Fringing Reef Environments

- **URL:** doi:10.1016/j.coastaleng.2012.06.001 (search record: <https://scholarspace.manoa.hawaii.edu/items/be18a6ba-4686-41f4-a230-9bb573c7e78b>)
- **Accessed:** 2026-12-10 (record only)
- **Relevance:** A shock-capturing Boussinesq model validated against the Oregon State reef experiments, the held-out case item 25 uses.
- **Key findings:**
  - Roeber and Cheung, *Coastal Engineering* 70 (2012) 1-20: steep reef slopes and abrupt transitions to shallow flats produce energetic breaking.
  - Validated with Oregon State laboratory experiments and field data from Hawaii.

## Characteristics of Monochromatic Waves Breaking over Fringing Reefs

- **URL:** doi:10.2112/JCOASTRES-D-12-00021.1
- **Accessed:** 2026-12-10 (record only)
- **Relevance:** A second fringing-reef flume with regular waves (Yao, Huang, Monismith and Lo, *J. Coastal Research* 29(1), 94-104), named in the README as a test nearer the sea's scale; not used in item 25.
- **Key findings:**
  - Idealized reef: plane fore reef (about 1:6) and a submerged horizontal flat 0.35 m above the flume floor; the fore-reef slope had little effect on breaking under their conditions.
  - Set-up over a horizontal reef is reported in Yao's 2012 NTU thesis, chapter 3.

## Low Dispersion Finite Volume/Element Discretization of the Enhanced Green-Naghdi Equations

- **URL:** <https://hal-brgm.archives-ouvertes.fr/hal-03402701v1>
- **Accessed:** 2026-12-10 (record only)
- **Relevance:** Kazolea, Filippini and Ricchiuto's Green-Naghdi model with a breaking closure tested on standard benchmarks; a later reference for the same group's closure.
- **Key findings:**
  - Hybrid finite volume/element scheme on unstructured meshes, coupled with the authors' earlier breaking closure.
