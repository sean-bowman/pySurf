# Particle Methods References -- Graphics SPH Against pySurf

Five sources from graphics SPH, set against pySurf's SPH scheme, with the DOIs of the references they lead to and of the references pySurf already cites. Every DOI below was resolved against OpenAlex or doi.org on 2026-11-21 and its title checked against the paper. "docs/papers" means a copy sits in `docs/papers/` (gitignored).

## Contents

- [Particle Methods References -- Graphics SPH Against pySurf](#particle-methods-references----graphics-sph-against-pysurf)
  - [Contents](#contents)
  - [Sources reviewed](#sources-reviewed)
    - [Smoothed Particle Hydrodynamics Techniques for the Physics Based Simulation of Fluids and Solids](#smoothed-particle-hydrodynamics-techniques-for-the-physics-based-simulation-of-fluids-and-solids)
    - [Particle-Based Fluid Simulation for Interactive Applications](#particle-based-fluid-simulation-for-interactive-applications)
    - [Particle-based Viscoelastic Fluid Simulation](#particle-based-viscoelastic-fluid-simulation)
    - [Particle Simulation using CUDA](#particle-simulation-using-cuda)
    - [SebLague/Fluid-Sim, branch Episode-01](#seblaguefluid-sim-branch-episode-01)
    - [SebLague/Fluid-Sim, main branch: rendering](#seblaguefluid-sim-main-branch-rendering)
    - [Screen Space Fluid Rendering for Games](#screen-space-fluid-rendering-for-games)
    - [Unified Spray, Foam and Bubbles for Particle-Based Fluids](#unified-spray-foam-and-bubbles-for-particle-based-fluids)
    - [Overcoming Excessive Numerical Dissipation in SPH Modeling of Water Waves](#overcoming-excessive-numerical-dissipation-in-sph-modeling-of-water-waves)
    - [Localized Kernel Gradient Correction for SPH Simulations of Water Wave Propagation](#localized-kernel-gradient-correction-for-sph-simulations-of-water-wave-propagation)
    - [Towards High-Order Consistency and Convergence of Conservative SPH Approximations](#towards-high-order-consistency-and-convergence-of-conservative-sph-approximations)
    - [An Efficient and Generalized Consistency Correction Method for Weakly-Compressible SPH](#an-efficient-and-generalized-consistency-correction-method-for-weakly-compressible-sph)
    - [A Well-Balanced Weakly Compressible SPH Formulation for Free-Surface Flows and Its GPU Implementation](#a-well-balanced-weakly-compressible-sph-formulation-for-free-surface-flows-and-its-gpu-implementation)
    - [Energy Dissipation Mechanisms in Wave Breaking Processes](#energy-dissipation-mechanisms-in-wave-breaking-processes)
    - [Bubble Entrainment and Liquid-Bubble Interaction under Unsteady Breaking Waves](#bubble-entrainment-and-liquid-bubble-interaction-under-unsteady-breaking-waves)
    - [Unified Semi-Analytical Wall Boundary Conditions for Inviscid, Laminar or Turbulent Flows in the Meshless SPH Method](#unified-semi-analytical-wall-boundary-conditions-for-inviscid-laminar-or-turbulent-flows-in-the-meshless-sph-method)
    - [Investigation of Wall Bounded Flows Using SPH and the Unified Semi-Analytical Wall Boundary Conditions](#investigation-of-wall-bounded-flows-using-sph-and-the-unified-semi-analytical-wall-boundary-conditions)
    - [Unified Semi-Analytical Wall Boundary Conditions in SPH: Analytical Extension to 3-D](#unified-semi-analytical-wall-boundary-conditions-in-sph-analytical-extension-to-3-d)
    - [Volume Maps: An Implicit Boundary Representation for SPH](#volume-maps-an-implicit-boundary-representation-for-sph)
    - [Accurate Fast Computation of Steady Two-Dimensional Surface Gravity Waves in Arbitrary Depth](#accurate-fast-computation-of-steady-two-dimensional-surface-gravity-waves-in-arbitrary-depth)
    - [Active Absorption of Multidirectional Waves](#active-absorption-of-multidirectional-waves)
    - [Enhancing Active Wave Absorption in RANS Models](#enhancing-active-wave-absorption-in-rans-models)
    - [DualSPHysics: From Fluid Dynamics to Multiphysics Problems](#dualsphysics-from-fluid-dynamics-to-multiphysics-problems)
    - [Analytical Prediction of Reflection Coefficients for Wave Absorbing Layers in Flow Simulations of Regular Free-Surface Waves](#analytical-prediction-of-reflection-coefficients-for-wave-absorbing-layers-in-flow-simulations-of-regular-free-surface-waves)
    - [Review of Multidirectional Active Wave Absorption Methods](#review-of-multidirectional-active-wave-absorption-methods)
    - [Standing Surface Waves of Finite Amplitude](#standing-surface-waves-of-finite-amplitude)
    - [Long-Crested Wave Generation and Absorption for SPH-Based DualSPHysics Model](#long-crested-wave-generation-and-absorption-for-sph-based-dualsphysics-model)
  - [References these sources lead to](#references-these-sources-lead-to)
  - [DOIs of references pySurf cites](#dois-of-references-pysurf-cites)
  - [Copies to procure](#copies-to-procure)
    - [Closed: DOIs to procure](#closed-dois-to-procure)
    - [Open copies that refuse automated download](#open-copies-that-refuse-automated-download)

## Sources reviewed

### Smoothed Particle Hydrodynamics Techniques for the Physics Based Simulation of Fluids and Solids

- **URL:** [https://doi.org/10.2312/egt.20191035](https://doi.org/10.2312/egt.20191035) (Koschier, Bender, Solenthaler & Teschner, Eurographics 2019 tutorial; docs/papers/SPH_Tutorial.pdf)
- **Accessed:** 2026-11-21
- **Relevance:** The graphics community's survey of SPH: neighbor search, pressure solvers, boundaries, viscosity, vorticity, surface tension, multiphase, solids. It locates which graphics techniques pySurf has and which it lacks.
- **Key findings:**
  - Compact hashing (Ihmsen et al. 2011) sorts occupied cells along a Z-curve and the per-particle data the same way, re-sorted every ~1000 steps, for cache hits; sorting the cells alone leaves the particle data scattered (sec. 3.1).
  - Implicit pressure solvers (PCISPH, IISPH, DFSPH) take larger steps than an equation of state but iterate per step. The gain grows with the height of the fluid column in particles; for a shallow layer the equation of state is faster. DFSPH reports the best overall performance of the three (sec. 4.11).
  - Particle boundaries need dense, uniform sampling that costs neighbors and memory, and a bumpy sampling biases trajectories. Implicit boundaries (density maps, volume maps) replace the boundary particles with a precomputed field over a signed distance function (sec. 5).
  - Vorticity confinement and the micropolar model put back vorticity that numerical dissipation removes, by adding energy through a tuned coefficient (sec. 8).
  - Surface tension (color field, cohesion) and multiphase interfaces get full treatments (secs. 7, 9).

### Particle-Based Fluid Simulation for Interactive Applications

- **URL:** [https://doi.org/10.2312/SCA03/154-159](https://doi.org/10.2312/SCA03/154-159) (Müller, Charypar & Gross, SCA 2003; docs/papers/sca03.pdf)
- **Accessed:** 2026-11-21
- **Relevance:** The paper that brought SPH into real-time graphics and the basis of the Lague simulation below.
- **Key findings:**
  - Poly6 kernel for density, spiky kernel for the pressure gradient (its gradient does not vanish at the center), a separate kernel for the viscosity Laplacian.
  - Ideal-gas pressure k(ρ - ρ0), symmetrized as the mean of the pair's pressures.
  - Surface tension from the curvature of a smoothed color field, applied where its gradient exceeds a threshold.
  - Free surface drawn by point splatting or by marching cubes on the color field; 5000 particles at interactive rates.

### Particle-based Viscoelastic Fluid Simulation

- **URL:** [https://doi.org/10.1145/1073368.1073400](https://doi.org/10.1145/1073368.1073400) (Clavet, Beaudoin & Poulin, SCA 2005; docs/papers/pvfs.pdf)
- **Accessed:** 2026-11-21
- **Relevance:** The source of the "near density" used by the Lague simulation, and an early two-way coupling of particles with rigid bodies.
- **Key findings:**
  - Prediction-relaxation: positions advance first, then position impulses relax them, with velocities taken from the displacement; stable at large steps where explicit forces are not.
  - Double density relaxation: a pressure k(ρ - ρ0) plus a repulsive near-pressure from a sharper kernel, which prevents clustering and makes surface tension emerge without a separate term.
  - Viscosity as radial impulses, linear and quadratic in the approach speed.
  - Springs with varying rest lengths give elasticity and plasticity; floating rigid bodies exchange impulses with the fluid.

### Particle Simulation using CUDA

- **URL:** NVIDIA CUDA SDK white paper, Simon Green, 2010 (no DOI; docs/papers/particles.pdf)
- **Accessed:** 2026-11-21
- **Relevance:** The uniform-grid GPU neighbor search that most GPU particle codes, Warp's hash grid among them, descend from.
- **Key findings:**
  - Hash each particle by its cell, radix sort the (hash, index) pairs, and find each cell's start in one pass over the sorted list.
  - Positions and velocities are then copied into sorted order, which makes neighbor reads coherent; a Z-order hash improves it further.
  - Interactions are spring-damper collisions (DEM), not SPH.

### SebLague/Fluid-Sim, branch Episode-01

- **URL:** [https://github.com/SebLague/Fluid-Sim/tree/Episode-01](https://github.com/SebLague/Fluid-Sim/tree/Episode-01)
- **Accessed:** 2026-11-21
- **Relevance:** A Unity compute-shader SPH in 2D and 3D, built on the Müller and Clavet papers above.
- **Key findings:**
  - Density and near density from spiky kernels of power 2 and 3; pressure (ρ - ρ_target) k; near pressure ρ_near k_near; each pair takes the mean of the two pressures.
  - Densities and forces are evaluated at positions predicted 1/120 s ahead with the current velocity, a fixed-lookahead form of Clavet's prediction.
  - Viscosity pulls each velocity toward its neighbors' with the poly6 kernel (an XSPH-like smoothing applied to the velocity itself).
  - Neighbor search: cells of one smoothing radius hashed into a table of N entries, bitonic sort of (index, hash, key), offsets per key; hash collisions are skipped by comparing hashes. Particle data stays in its original order.
  - Walls: a particle outside the box is clamped back with its normal velocity reversed and damped. Particles are drawn as instanced spheres colored by speed.

### SebLague/Fluid-Sim, main branch: rendering

- **URL:** [https://github.com/SebLague/Fluid-Sim](https://github.com/SebLague/Fluid-Sim) (commit 4717b72, 2025-10-19; scripts and shaders read from a shallow clone in `externalReferences/Fluid-Sim`)
- **Accessed:** 2026-11-24
- **Relevance:** The same simulation carried on into rendering, with four ways to draw the particles as water; it bears on roadmap item 5.
- **Key findings:**
  - Screen space (after Green 2010 and van der Laan et al. 2009): each particle is a camera-facing quad that writes a sphere's front depth, and, into a second buffer, its thickness added along the view ray. The depth is smoothed with a bilateral filter whose screen radius follows a world radius at each pixel's depth and whose weight falls with the depth difference, the thickness with a Gaussian; normals come from the smoothed depth.
  - The composite: Fresnel reflectance for water (n 1.33), the refracted ray offset by the thickness, Beer-Lambert transmission exp(-thickness x extinction) per colour channel, a sky gradient and a tiled floor as the environment, foam drawn over.
  - Density volume: the SPH density sampled on a 3D texture over the bounds every frame, then drawn either by marching cubes at an iso level or by ray marching through it, with normals from the density gradient, refraction and reflection over several bounces, and absorption from the density integral.
  - Whitewater after Ihmsen et al. (2012): each fluid particle spawns white particles at a rate set by a trapped-air potential (relative speed of converging neighbours, weighted by 1 - r/h) times a kinetic-energy factor; a white particle with few fluid neighbours is spray (gravity and drag), with many a bubble (buoyant, pulled to the fluid's velocity), otherwise foam carried at the fluid's mean velocity and dissolving over 5 to 15 s. The wave-crest potential of the paper is left out. In `FluidSim.compute` and `FluidSim.cs`: trapped-air thresholds 5 to 25 and kinetic thresholds on |v|^2 of 15 to 80, in the scene's units; spray at 5 neighbours or fewer, bubbles at 15 or more; spray drag 0.04 |v| v; bubbles accelerate toward the fluid's velocity at 3 per second and rise at (buoyancy - 1) g with buoyancy 1.5.
  - Changes to the simulation since Episode-01: the fluid's state is reordered into the spatial hash's order every step (`Reorder`, `ReorderCopyBack`), and particles with fewer than 8 neighbours feel a drag.

### Screen Space Fluid Rendering for Games

- **URL:** [https://developer.download.nvidia.com/presentations/2010/gdc/Direct3D_Effects.pdf](https://developer.download.nvidia.com/presentations/2010/gdc/Direct3D_Effects.pdf) (Green, GDC 2010, NVIDIA; docs/papers/green2010Gdc.pdf)
- **Accessed:** 2026-11-24
- **Relevance:** The screen-space pipeline the Fluid-Sim main branch follows, as given by one of van der Laan et al.'s authors.
- **Key findings:**
  - Particles as point sprites with sphere depth; the depth surface smoothed by a bilateral filter, a separable approximation standing in for van der Laan et al.'s curvature flow at a fraction of the cost.
  - Normals from the smoothed depth by finite differences, taking the smaller of the forward and backward differences so edges do not bleed.
  - Thickness from additive Gaussian splats or discs drawn without a depth test, blurred, and cheap enough at a lower resolution; Beer's law with a constant per colour channel attenuates the colour through it.
  - Shading on the smoothed surface's position and normal: wrapped diffuse, Blinn-Phong specular, and Schlick's Fresnel weighting a cubemap reflection.

### Unified Spray, Foam and Bubbles for Particle-Based Fluids

- **URL:** [https://cg.informatik.uni-freiburg.de/publications/2012_CGI_sprayFoamBubbles.pdf](https://cg.informatik.uni-freiburg.de/publications/2012_CGI_sprayFoamBubbles.pdf) (Ihmsen, Akinci, Akinci & Teschner, Computer Graphics International 2012, The Visual Computer 28; docs/papers/ihmsen2012.pdf)
- **Accessed:** 2026-11-24
- **Relevance:** The whitewater model behind Fluid-Sim's foam; for pySurf, a way to mark where a breaking wave would whiten, drawn and labelled, not validated.
- **Key findings:**
  - Three potentials, each clamped to 0 to 1 by Φ(I, τmin, τmax): trapped air from the relative velocities of converging neighbours, wave crest from the surface curvature where the velocity runs along the outward normal, and kinetic energy.
  - Diffuse particles generated per particle per step: I_k (k_ta I_ta + k_wc I_wc) Δt, sampled in a cylinder around the particle along its velocity.
  - Classified by fluid neighbour count into spray (ballistic), foam (carried by the fluid, dissolving) and bubbles (buoyant, with drag toward the fluid's velocity); advected in a post-process, so the fluid itself is unchanged.
  - Constants for all their scenes, stepped at the fluid's 50 frames per second: τ_wc 2 to 8, τ_ta 5 to 20, τ_k 5 to 50; spray under 6 fluid neighbours, bubbles over 20; the diffuse volume radius ten times under the fluid particles'. The lighthouse scene spawns up to 30 per frame from trapped air and 50 from wave crests. The particle masses behind τ_k are not given, and eq. 4 does not say how interior particles' normals enter the curvature sum.

### Overcoming Excessive Numerical Dissipation in SPH Modeling of Water Waves

- **URL:** [https://doi.org/10.1016/j.coastaleng.2021.104018](https://doi.org/10.1016/j.coastaleng.2021.104018) (Zago, Schulze, Bilotta, Almashan & Dalrymple, Coastal Eng. 170, 104018, 2021; author version from [earth-prints.org](https://www.earth-prints.org/handle/2122/15360); docs/papers/zago2021.pdf)
- **Accessed:** 2026-11-28
- **Relevance:** The first water-wave result with the kernel gradient correction in a conservative momentum equation, and a cost comparison against a wide kernel; item 10.
- **Key findings:**
  - The correction enters the momentum equation averaged per pair, B_ij = ((A_i + A_j) / 2)^-1, A_i = sum_j grad W_ij (x) (x_j - x_i) V_j, so pair forces stay equal and opposite. The per-particle average (A_i^-1 + A_j^-1) / 2 went unstable at the free surface at every resolution tried.
  - A threshold on det A turns the correction off where the support is poor, near the surface and walls, found by a parameter study.
  - Standing and progressive waves at h = 1.3 spacings (Wendland C2, 3D, GPUSPH, single precision) lose their excess decay, converging in spacing and in h.
  - Standing wave at 256 per metre in 3D on a Titan Xp: plain SPH at h = 1.3 took 153 s per 0.1 s simulated, the correction at h = 1.3 344 s (2.25 times), plain SPH at h = 3 1248 s (8.11 times).

### Localized Kernel Gradient Correction for SPH Simulations of Water Wave Propagation

- **URL:** [https://arxiv.org/abs/2511.10064](https://arxiv.org/abs/2511.10064) (Schulze, Zago, Bilotta & Dalrymple, arXiv preprint, 2025; docs/papers/schulze2025.pdf)
- **Accessed:** 2026-11-28
- **Relevance:** A threshold-free surface treatment for Zago et al.'s correction, and where in a wave the correction matters; item 10.
- **Key findings:**
  - The pair correction is weighted by the kernel sum, B_ij = (w_i + w_j)(A_i + A_j)^-1 with w_i = sum_j V_j W_ij, which scales it down where the support is incomplete, at the surface, without a parameter.
  - A deep-water standing wave at h = 1.3 keeps 0.979 of its height over 20 periods; plain SPH at the same h damps it 987 times faster than the viscous theory.
  - Correcting only the particles within half a wavelength of the surface gives the same result and saves 10 to 25 percent of the time on deep-water waves; on shallow-water waves every particle needs it.
  - Particles with a wall in their support are left uncorrected: near a bed of planes the matrix turns singular.

### Towards High-Order Consistency and Convergence of Conservative SPH Approximations

- **URL:** [https://arxiv.org/abs/2406.02576](https://arxiv.org/abs/2406.02576) (Zhang, Adams & Hu, arXiv preprint, 2024; docs/papers/zhang2024.pdf)
- **Accessed:** 2026-11-28
- **Relevance:** A conservative gradient that is first-order consistent, an alternative to the pair-averaged correction; item 10.
- **Key findings:**
  - The reverse correction, grad psi_i = -sum_j (psi_i B_j + psi_j B_i) grad W_ij V_j, keeps pair forces equal and opposite and is zero- and first-order consistent once particles are relaxed by B; the straightforward conservative correction is neither.
  - Free-surface runs are not relaxed; near the surface B is weighted toward the identity (Ren et al. 2023, alpha 0.5).
  - A 2D standing wave at h = 1.3 keeps its mechanical energy and converges with resolution; without a correction it loses energy even at h = 2, and the straightforward correction, -sum_j (psi_i B_i + psi_j B_j) grad W_ij V_j, gains it.
  - Consistency holds as h falls to 1.15 and 0.8 spacings on relaxed particles, where the other forms lose it.

### An Efficient and Generalized Consistency Correction Method for Weakly-Compressible SPH

- **URL:** [https://arxiv.org/abs/2304.14865](https://arxiv.org/abs/2304.14865) (Ren, Lin, Zhang & Hu, arXiv preprint, 2023; docs/papers/ren2023.pdf)
- **Accessed:** 2026-11-28
- **Relevance:** The surface weighting Zhang et al. use with the reverse correction; item 10.
- **Key findings:**
  - B is weighted toward the identity by its determinant, B~ = (|B|^beta B + alpha I) / (alpha + |B|^beta), alpha 0.3 and beta 2 suggested, which removes the instability of an ill-conditioned matrix without a threshold.
  - Applied to the pair-average term of a Riemann-solver momentum equation, conserving momentum, in breaking and impact flows.

### A Well-Balanced Weakly Compressible SPH Formulation for Free-Surface Flows and Its GPU Implementation

- **URL:** [https://arxiv.org/abs/2608.22269](https://arxiv.org/abs/2608.22269) (Zhang, Zhao, Gan & Xu, arXiv preprint, 2026; docs/papers/zhang2026.pdf)
- **Accessed:** 2026-11-28
- **Relevance:** Exact hydrostatic rest at the discrete level, which bears on the still tank at a narrow kernel; item 10.
- **Key findings:**
  - The pressure gradient over density becomes the gradient of an auxiliary potential, linear in position at rest, taken by a kernel-corrected Riemann gradient that reproduces linear fields; the discrete force then balances gravity exactly.
  - h = 1.5 spacings; free-surface particles found from the renormalization matrix (Marrone et al. 2010); delta-SPH, shifting and tensile control carried over.
  - A GPU implementation with a simplified correction (a 2 by 2 or 3 by 3 solve per neighbor taken outside the sum); 3D dam breaks of up to 7.6 million particles.

### Energy Dissipation Mechanisms in Wave Breaking Processes

- **URL:** [https://doi.org/10.1029/2011JC007038](https://doi.org/10.1029/2011JC007038) (Iafrati, J. Geophys. Res. 116, C07024, 2011; docs/papers/iafrati2011.pdf)
- **Accessed:** 2026-11-29
- **Relevance:** How much of a plunging breaker's loss goes through the entrained air, in 2D; item 9, where the single-phase model loses too little after the splash-up.
- **Key findings:**
  - A 2D Navier-Stokes solver for air and water with level-set interface capturing; third-order Stokes waves of 27 cm wavelength in a periodic domain, steepness raised until they plunge.
  - In the plunging cases 10 to 35 percent of the breaking dissipation is spent entraining the air cavity (10 to 15 percent at steepness 0.50, 20 to 25 at 0.60, 30 to 35 at 0.65), between Blenkinsopp and Chaplin's 6.5 to 14 and Lamarre and Melville's 30 to 50; most of it is dissipated by viscosity when the cavity collapses.
  - In the spilling case the energy above the steepest non-breaking wave gathers in the breaking region and dissipates until the wave matches that wave.
  - The author calls the grid too coarse to say whether bubbles are entrained at a spilling breaker's toe.

### Bubble Entrainment and Liquid-Bubble Interaction under Unsteady Breaking Waves

- **URL:** [https://doi.org/10.1017/jfm.2014.637](https://doi.org/10.1017/jfm.2014.637) (Derakhti & Kirby, J. Fluid Mech. 761, 464-506, 2014; docs/papers/derakhti2014.pdf)
- **Accessed:** 2026-11-29
- **Relevance:** The dissipation a breaker's bubbles carry, and what a model without them loses; item 9.
- **Key findings:**
  - 3D LES with volume-of-fluid air and water and an Eulerian polydisperse bubble phase; isolated deep-water breakers from focused wavepackets, spilling and plunging.
  - More than 80 percent of the breaking dissipation falls in the first period after breaking.
  - Bubble-induced dissipation is 51.6 to 53.7 percent of the total in the breaking region (table 6), whatever the breaker's type and intensity.
  - Rerun without the bubble phase, the air above the surface kept, the breakers dissipate 63.7 to 65.9 percent of the total with it (table 6), about 35 percent less. The cavity's breakup is not resolved and may add dissipation early in active breaking.
  - The bubbles damp the integrated turbulent kinetic energy in the breaking region by about 20 percent for a large plunger and 50 for a spilling breaker.

### Unified Semi-Analytical Wall Boundary Conditions for Inviscid, Laminar or Turbulent Flows in the Meshless SPH Method

- **URL:** [https://doi.org/10.1002/fld.3666](https://doi.org/10.1002/fld.3666) (Ferrand, Laurence, Rogers, Violeau & Kassiotis, Int. J. Numer. Methods Fluids 71, 446-472, 2013; the HAL copy, docs/papers/ferrand2013.pdf, whose text layer is garbled, so its pages were read as images)
- **Accessed:** 2026-11-29
- **Relevance:** The formulation of item 4's walls without boundary particles, built in pySurf as `sphWalls` and `SimulationConfig.wallModel = 'semiAnalytical'`.
- **Key findings:**
  - γ_a, the share of a particle's kernel inside the fluid, divides every sum; the wall is cut into segments between vertex particles, and each segment adds ∇γ_as = ∫_s w n ds to the divergence and gradient operators.
  - The vertex ("edge") particles sit on the wall, fixed, take part in the continuity and momentum sums, and hold θ/(2π) of a fluid particle's volume, θ the fluid's angle at the vertex; so the fluid lattice starts one spacing from the wall.
  - Wall values come from the fluid by a Shepard sum with the hydrostatic increment (eq. 30); a segment takes the mean of its two vertices' density and p/ρ (eq. 32); the pressure gradient is the symmetric form over γ_a less the segments' sum (eq. 28).
  - γ is integrated in time, dγ/dt = v · ∇γ, rather than computed from the geometry each step.

### Investigation of Wall Bounded Flows Using SPH and the Unified Semi-Analytical Wall Boundary Conditions

- **URL:** [https://doi.org/10.1016/j.cpc.2013.07.004](https://doi.org/10.1016/j.cpc.2013.07.004) (Mayrhofer, Rogers, Violeau & Ferrand, Comput. Phys. Commun. 184, 2515-2527, 2013; arXiv copy, docs/papers/mayrhofer2013.pdf)
- **Accessed:** 2026-11-29
- **Relevance:** The corrections Ferrand et al.'s walls need for still water under gravity; item 4's continuity equation is their eq. 54.
- **Key findings:**
  - The discrete operators are skew-adjoint only approximately, so the walls make noise, which a volume diffusion term (δ-SPH's) damps.
  - Under gravity the diffusion needs the hydrostatic part removed (eqs. 80 and 81), or the surface of still water detaches.
  - The vertex pressure must leave out variation along the wall (eq. 83), or a closed tank of still water moves an order of magnitude more (fig. 9; no rms given).
  - With the time-independent density form, γ needs blending near the free surface, or particles there repel.

### Unified Semi-Analytical Wall Boundary Conditions in SPH: Analytical Extension to 3-D

- **URL:** [https://doi.org/10.1007/s11075-014-9835-y](https://doi.org/10.1007/s11075-014-9835-y) (Mayrhofer, Ferrand, Kassiotis, Violeau & Morel, Numer. Algorithms 68, 2015; docs/papers/mayrhofer2014.pdf)
- **Accessed:** 2026-11-29
- **Relevance:** What item 4's walls would need in 3D, had the 2D prototype passed.
- **Key findings:**
  - γ and ∇γ in closed form in 3D for the Wendland kernel, each wall triangle split into integration domains by the support's intersection.

### Volume Maps: An Implicit Boundary Representation for SPH

- **URL:** [https://doi.org/10.1145/3359566.3360077](https://doi.org/10.1145/3359566.3360077) (Bender, Kugelstadt, Weiler & Koschier, Motion, Interaction and Games 2019; docs/papers/bender2019.pdf)
- **Accessed:** 2026-11-29
- **Relevance:** The fallback for item 4's walls; not built. Its boundary enters as a continuous volume beside the discrete fluid sum, as the semi-analytical walls' does.
- **Key findings:**
  - The boundary geometry's volume contribution within a particle's support is precomputed and stored on a grid, queried at run time in place of boundary particles; it builds on Koschier and Bender's (2017) density maps.
  - Derivatives are taken in the standard SPH manner, by differentiating the kernel, so the pressure forces stay smooth on coarser maps, and precomputation time and memory fall by more than two orders of magnitude against density maps.
  - The kernel is not baked into the map, so one map serves different kernels.

### Accurate Fast Computation of Steady Two-Dimensional Surface Gravity Waves in Arbitrary Depth

- **URL:** [https://doi.org/10.1017/jfm.2018.208](https://doi.org/10.1017/jfm.2018.208) (Clamond & Dutykh, J. Fluid Mech. 844, 491-518, 2018; preprint arXiv:1702.04132; docs/papers/clamond2018.pdf)
- **Accessed:** 2026-11-30
- **Relevance:** The method of `pysurf.steadyWaves` (roadmap item 17a) and its benchmarks: steady periodic waves of any height short of the highest, in any depth.
- **Key findings:**
  - A conformal map and Babenko's equation turn the steady Euler equations into one equation for the surface with operators diagonal in Fourier space, solved by Petviashvili's iterations in O(N log N); renormalising the trough to zero and the crest to the height each iteration, with sigma = c_S / c_E found by Newton on the mean-level condition and B from the equation at crest and trough (their 5.2 to 5.13).
  - It converges to about 99 % of the highest wave at every depth and wavelength (table 3), where Fenton's Fourier method stops near kH/2 = 0.36 in deep water and L/d = 30 in shallow water; KdV cnoidal waves cannot be evaluated in double precision for long waves (tables 1 and 2).
  - Table 3 gives, from Maklakov's computations guaranteed to six decimals, the steepness of the highest wave and of the Bernoulli constant's first maximum at thirteen depths; their steep cnoidal wave L/d = 71, H/d = 0.802 read as a solitary wave gives H/d_inf = 0.8236847804878956 (section 6.5).
  - Appendix B gives the integral quantities, appendix D the velocity and pressure anywhere in the water by a periodic Cauchy integral of the surface velocity.

### Active Absorption of Multidirectional Waves

- **URL:** [https://icce-ojs-tamu.tdl.org/icce/article/view/5209](https://icce-ojs-tamu.tdl.org/icce/article/view/5209) (Schäffer & Skourup, Proc. 25th Int. Conf. Coastal Engineering, 55-66, 1996; docs/papers/schaffer1996.pdf)
- **Accessed:** 2026-12-03
- **Relevance:** The linear theory of a paddle that makes and absorbs waves at once, behind roadmap item 18c and `waveMakers.absorptionReflection`.
- **Key findings:**
  - The surface at the face is the paddle's own travelling wave, its evanescent modes, the arriving wave and that wave's full reflection (their 8 to 10); the paddle position that absorbs follows from the desired and the measured surface (11).
  - The travelling wave's transfer function is real and the evanescent modes' are imaginary, so the near field stands in phase with the displacement.
  - A recursive filter fitted to the transfer function absorbs over a wide band; the long-wave law is its shallow limit.

### Enhancing Active Wave Absorption in RANS Models

- **URL:** [https://arxiv.org/abs/1810.03492](https://arxiv.org/abs/1810.03492) (Higuera, 2018; docs/papers/higuera2018.pdf)
- **Accessed:** 2026-12-03
- **Relevance:** States Schäffer and Klopman's (2000) long-wave law, which item 18c uses, and measures how it degrades in deeper water.
- **Key findings:**
  - The law is U = -sqrt(g / h) times the measured surface less the target's, uniform over the depth (his eq. 1).
  - At a fixed boundary in OpenFOAM, H = 0.05 m over 0.4 m of water, it reflects 3.2, 3.3, 2.1 and 1.8 percent at T = 2, 3, 4 and 5 s and 21 percent at T = 1 s (table 2b); higher waves reflect more.
  - With the wave's own celerity and velocity profile in the law, the reflection at T = 1 s falls to 12 percent (table 2c); it needs the wave period.

### DualSPHysics: From Fluid Dynamics to Multiphysics Problems

- **URL:** [https://doi.org/10.1007/s40571-021-00404-2](https://doi.org/10.1007/s40571-021-00404-2) (Domínguez et al., Comp. Part. Mech. 9, 867-895, 2022; docs/papers/dominguez2022.pdf)
- **Accessed:** 2026-12-03
- **Relevance:** The same law in a particle model: how its surface is read and its paddle moved (section 3.1.4, and the source file JWaveAwasZsurf.cpp of the public repository).
- **Key findings:**
  - The paddle's velocity is the signal's plus sqrt(g / d) times the target surface less the measured one (eq. 45), integrated by the trapezoidal rule (46).
  - The surface is read five spacings in front of the paddle, where the interpolated mass up a column falls under 0.4 of a particle's in 2D and 0.5 in 3D; absorption starts after the ramp, and the paddle's acceleration is held to twice the signal's largest.
  - A correction for the paddle's drift is optional and off by default.

### Analytical Prediction of Reflection Coefficients for Wave Absorbing Layers in Flow Simulations of Regular Free-Surface Waves

- **URL:** [https://doi.org/10.1016/j.oceaneng.2017.10.009](https://doi.org/10.1016/j.oceaneng.2017.10.009) (Perić & Abdel-Maksoud, Ocean Eng. 147, 132-147, 2018; preprint arXiv:1705.06940; docs/papers/peric2018.pdf)
- **Accessed:** 2026-12-03
- **Relevance:** The theory of the damping zone roadmap item 18d builds, behind `waveMakers.dampingReflection` and the zone's strength.
- **Key findings:**
  - Damping the horizontal velocity at a rate b(x) gamma turns the wave's equation into X_tt = c^2 X_xx - gamma b X_t, whose reflection follows from the zone cut into slices (section 3); the damping scales with the wave's frequency and the zone's length with its wavelength (eq. 11).
  - Simulated and predicted reflection agree across zones 0.25 to 2 wavelengths long; the predicted best strength holds in the runs (section 5).
  - Forcing the vertical velocity past the best strength draws a net flow of water into the zone, which the theory leaves out; forcing only the horizontal velocity matched it throughout.
  - The strength should be set for each wave; a default one can reflect much of it.

### Review of Multidirectional Active Wave Absorption Methods

- **URL:** [https://doi.org/10.1061/(ASCE)0733-950X(2000)126:2(88)](https://doi.org/10.1061/(ASCE)0733-950X(2000)126:2(88)) (Schäffer & Klopman, J. Waterway, Port, Coastal, Ocean Eng. 126(2), 88-97, 2000; docs/papers/schaffer2000.pdf)
- **Accessed:** 2026-12-06
- **Relevance:** The source of the long-wave absorption law the absorbing `Paddle` uses (roadmap item 18c).
- **Key findings:**
  - For a piston with a gauge on its front, long-wave absorption is U(t) = -sqrt(g / h) ζ(t), the paddle position X positive against the waves absorbed (eq. 1). Its integral, the position (eq. 2), drifts with any mean in ζ, so a working paddle is pulled back to zero on a time scale between saturation and the lowest wave it must absorb. The paper treats the piston only and gives no gain for a flap.
  - A paddle that generates and absorbs at once subtracts its expected surface, the target, from the measured one.
  - At a piston's face the evanescent modes reach about half the progressive amplitude at 0.86 Hz in 1.0 m of water (kd 2.99), which turns the phase by 27 degrees; an otherwise perfect system then absorbs "about 75%" "in terms of wave weight", a term the paper does not define. Cross-check, not validation: `waveMakers.nearField` gives 0.449 of the progressive amplitude there (24 degrees), and the balance in `absorptionReflection` sends back 24 percent of the amplitude for an evanescent share of 0.5, which matches the 75 percent read as amplitude.
  - A gauge moving with the paddle reads a nearly Lagrangian surface, so linear theory holds further; the evanescent modes matter for gauges near the paddle and for short waves.
  - Toward nonlinear absorption they propose linear absorption beside second-order generation of the bound subharmonics, since the long waves to be absorbed are free.

### Standing Surface Waves of Finite Amplitude

- **URL:** [https://doi.org/10.1017/S0022112060000724](https://doi.org/10.1017/S0022112060000724) (Tadjbakhsh & Keller, J. Fluid Mech. 8(3), 442-451, 1960; docs/papers/tadjbakhsh1960.pdf)
- **Accessed:** 2026-12-06
- **Relevance:** The finite-height period of the standing wave in `validation/waveMaker/standingWave.py` (item 18c).
- **Key findings:**
  - The frequency is ω = ω0 + ε² ω2 / 2 + O(ε³) (eq. 42) in units of sqrt(g k), with ω0² = tanh kd and ω2 = (9 ω0^-7 - 12 ω0^-3 - 3 ω0 - 2 ω0^5) / 32 (eq. 35); ε = ka, a the amplitude of the linear surface a sin t cos x (eqs. 8 and 11). `finiteHeightPeriod` is this formula.
  - ω2 vanishes at ω0 ≈ 0.89, kd ≈ 1.07 (the exact root is 1.058). In deeper water the frequency falls with height, in shallower water it rises; in deep water ω = 1 - ε² / 8 (eq. 47), Penney and Price's (1952) result.
  - The solution is not unique where a spatial harmonic's linear frequency is a whole multiple of the fundamental's, n tanh(n kd) / tanh kd = m² (eq. 10).
  - Surface, potential and pressure to third order: the profile at the instant of rest (eq. 44), its highest point (eq. 45) and the pressure on a wall (eq. 48).

### Long-Crested Wave Generation and Absorption for SPH-Based DualSPHysics Model

- **URL:** [https://doi.org/10.1016/j.coastaleng.2017.06.004](https://doi.org/10.1016/j.coastaleng.2017.06.004) (Altomare et al., Coastal Eng. 127, 37-54, 2017; docs/papers/altomare2017.pdf)
- **Accessed:** 2026-12-06
- **Relevance:** Generation and absorption at a piston in DualSPHysics, the counterpart of item 18's paddle, Madsen's stroke and damping zone.
- **Key findings:**
  - Madsen's (1971) second-order piston motion, e(t) = (S0 / 2) sin(ωt + δ) + (H² / 32d)(3 cosh kd / sinh³ kd - 2 / m1) sin(2ωt + 2δ) with m1 = H / S0 (eqs. 8 and 9), used while H L² / d³ < 8π² / 3. It equals `waveMakers.madsenStroke` (n m1 = tanh kd), under the same limit.
  - Active absorption by Schäffer and Klopman's long-wave law, the surface read 4 h from the paddle (5 to 10 h absorbed about as well), the position integrated by the trapezoidal rule (eq. 16), and a drift correction that eases the paddle back once it reaches 80 percent of its stroke. As printed, eqs. 12 to 15 (U_C = U_I - U_R, U_R = sqrt(g / d)(η_I - η_SPH)) give the correction the opposite sign to Schäffer and Klopman's eq. 1 and to Domínguez et al.'s (2022) eq. 45; pySurf follows those two.
  - The damping zone scales each particle's velocity by 1 - dt β ((x - x0) / (x1 - x0))², β = 10, over about one wavelength (after Lind et al. 2012). It reflected 12.2 and 7.9 percent of the two regular waves, a 1:10 and 1:11 beach 11.4 and 8.4 (table 3). For those settings `dampingReflection`, which damps the horizontal velocity alone where they damp the whole velocity, gives 2.5 and 5.1 percent; with the beach reading within a percent of the zone, the measurement does not separate the zone from the rest of the tank.
  - Irregular waves carry second-order bound long waves after Barthel et al. (1983); the paper names the method without its equations.
  - Resolution: H / dp above 10 recommended; the runs use H / dp 21.4 and h / dp 1.7.

## References these sources lead to

None of these is cited in pySurf yet. "Addresses" names the pySurf limit or option each bears on.

| Reference                                                                                                                                                                | DOI                                 | Addresses                                                                                                 | Copy                                              |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------- | --------------------------------------------------------------------------------------------------------- | ------------------------------------------------- |
| Ihmsen, Akinci, Becker & Teschner (2011), A parallel SPH implementation on multi-core CPUs, CGF 30(1)                                                                    | 10.1111/j.1467-8659.2010.01832.x    | Z-order sorting of particle data for cache coherence                                                      | docs/papers/ihmsen2011.pdf                        |
| Koschier & Bender (2017), Density maps for improved SPH boundary handling, SCA                                                                                           | 10.1145/3099564.3099565             | Boundary particles (a third of the shoal run's particles) replaced by a precomputed field                 | docs/papers/koschier2017.pdf                      |
| Bender, Kugelstadt, Weiler & Koschier (2019), Volume maps: an implicit boundary representation for SPH, MIG                                                              | 10.1145/3359566.3360077             | Same, with volumes in place of densities, cheaper to precompute                                           | docs/papers/bender2019.pdf                        |
| Band, Gissler, Ihmsen, Cornelis, Peer & Teschner (2018), Pressure boundaries for implicit incompressible SPH, ACM TOG 37(2)                                              | 10.1145/3180486                     | Wall pressure for single-layer boundaries                                                                 | docs/papers/band2018.pdf                          |
| Ferrand, Laurence, Rogers, Violeau & Kassiotis (2013), Unified semi-analytical wall boundary conditions in SPH, IJNMF 71                                                 | 10.1002/fld.3666                    | The marine-SPH counterpart of implicit boundaries                                                         | docs/papers/ferrand2013.pdf (HAL)                 |
| Solenthaler & Pajarola (2009), Predictive-corrective incompressible SPH, ACM TOG 28(3)                                                                                   | 10.1145/1531326.1531346             | Implicit pressure: step set by flow speed, not sound speed                                                | docs/papers/solenthaler2009.pdf                   |
| Ihmsen, Cornelis, Solenthaler, Horvath & Teschner (2014), Implicit incompressible SPH, IEEE TVCG 20(3)                                                                   | 10.1109/TVCG.2013.105               | Same                                                                                                      | docs/papers/ihmsen2014.pdf (accepted manuscript)  |
| Bender & Koschier (2017), Divergence-free SPH for incompressible and viscous fluids, IEEE TVCG 23(3)                                                                     | 10.1109/TVCG.2016.2578335           | Same; the fastest of the three in the tutorial's comparison                                               | docs/papers/bender2017.pdf                        |
| Macklin & Müller (2013), Position based fluids, ACM TOG 32(4)                                                                                                           | 10.1145/2461912.2461984             | Clavet's relaxation made a constraint solver (graphics only)                                              | docs/papers/macklin2013.pdf                       |
| Winchenbach, Hochstetter & Kolb (2017), Infinite continuous adaptivity for incompressible SPH, ACM TOG 36(4)                                                             | 10.1145/3072959.3073713             | Continuous mass redistribution in place of discrete splitting and merging                                 | docs/papers/winchenbach2017.pdf                   |
| Akinci, Ihmsen, Akinci, Solenthaler & Teschner (2012), Versatile rigid-fluid coupling for incompressible SPH, ACM TOG 31(4)                                              | 10.1145/2185520.2185558             | Two-way coupling of a rigid body (a surfboard) with the water                                             | docs/papers/akinci2012.pdf                        |
| Canelas, Crespo, Domínguez, Ferraz & Gómez-Gesteira (2016), SPH-DCDEM model for arbitrary geometries in free surface solid-fluid flows, CPC 202                        | 10.1016/j.cpc.2016.01.006           | The DualSPHysics route to the same coupling                                                               | docs/papers/canelas2016.pdf (accepted manuscript) |
| van der Laan, Green & Sainz (2009), Screen space fluid rendering with curvature flow, I3D                                                                                | 10.1145/1507149.1507164             | Rendering a smooth water surface from particles                                                           | docs/papers/vanderlaan2009.pdf                    |
| Zhu & Bridson (2005), Animating sand as a fluid, ACM TOG 24(3)                                                                                                           | 10.1145/1073204.1073298             | Implicit surface from particles for marching cubes                                                        | docs/papers/zhu2005.pdf                           |
| Yu & Turk (2013), Reconstructing surfaces of particle-based fluids using anisotropic kernels, ACM TOG 32(1)                                                              | 10.1145/2421636.2421641             | Same, sharper at thin sheets and jets                                                                     | docs/papers/yu2013.pdf                            |
| Zhang, Hu & Adams (2017), A weakly compressible SPH method based on a low-dissipation Riemann solver, JCP 335                                                            | 10.1016/j.jcp.2017.01.027           | Riemann-solver dissipation in place of artificial viscosity; not pursued, the lag follows h               | docs/papers/zhang2017.pdf (accepted manuscript)   |
| Di Mascio, Antuono, Colagrossi & Marrone (2017), SPH method from a large eddy simulation perspective, Phys. Fluids 29                                                    | 10.1063/1.4978274                   | A turbulence closure derived inside δ-SPH, for the energy kept after breaking                            | docs/papers/diMascio2017.pdf                      |
| Antuono, Marrone, Di Mascio & Colagrossi (2021), the same, generalized to a quasi-Lagrangian model, Phys. Fluids 33                                                      | 10.1063/5.0034568                   | Same, with shifting folded in (δ-LES-SPH)                                                                | docs/papers/antuono2021.pdf                       |
| Green, Vacondio & Peiró (2019), An SPH scheme with a consistent diffusion term for the continuity equation, Comput. Fluids 179                                          | 10.1016/j.compfluid.2018.11.020     | An alternative to the hydrostatic δ term                                                                 | docs/papers/green2019.pdf (accepted manuscript)   |
| Mokos, Rogers, Stansby & Domínguez (2015), Multi-phase SPH modelling of violent hydrodynamics on GPUs, CPC 196                                                          | 10.1016/j.cpc.2015.06.020           | Air in the tube; the vacuum pocket of a single-phase model                                                | docs/papers/mokos2015.pdf (accepted manuscript)   |
| Lubin & Glockner (2015), Numerical simulations of three-dimensional plunging breaking waves: aerated vortex filaments, JFM 767                                           | 10.1017/jfm.2015.62                 | A 3D reference for the flow after the jet lands                                                           | docs/papers/lubin2015.pdf                         |
| Kiger & Duncan (2012), Air-entrainment mechanisms in plunging jets and breaking waves, Annu. Rev. Fluid Mech. 44                                                         | 10.1146/annurev-fluid-122109-160724 | Same                                                                                                      | docs/papers/kiger2012.pdf                         |
| Deike, Melville & Popinet (2016), Air entrainment and bubble statistics in breaking waves, JFM 801                                                                       | 10.1017/jfm.2016.372                | Dissipation and air entrainment in 3D two-phase DNS                                                       | docs/papers/deike2016.pdf (HAL)                   |
| Mayrhofer, Rogers, Violeau & Ferrand (2013), Investigation of wall bounded flows using SPH and the unified semi-analytical wall boundary conditions, CPC 184             | 10.1016/j.cpc.2013.07.004           | Semi-analytical walls with free-surface corrections near walls                                            | docs/papers/mayrhofer2013.pdf (arXiv)             |
| Mayrhofer et al. (2015), Unified semi-analytical wall boundary conditions in SPH: analytical extension to 3-D, Numer. Algorithms 68                                      | 10.1007/s11075-014-9835-y           | The 3D form of the semi-analytical walls                                                                  | docs/papers/mayrhofer2014.pdf (online 2014)       |
| Meringolo, Marrone, Colagrossi & Liu (2019), A dynamic δ-SPH model: how to get rid of diffusive parameter tuning, Comput. Fluids 179                                    | 10.1016/j.compfluid.2018.11.012     | δ-LES-SPH on free-surface flows in 2D, and its energy budget against δ-SPH                              | docs/papers/meringolo2019.pdf                     |
| Marrone, Colagrossi, Di Mascio & Le Touzé (2016), Analysis of free-surface flows through energy considerations: single-phase versus two-phase modeling, Phys. Rev. E 93 | 10.1103/PhysRevE.93.053113          | Whether air changes the energy a δ-SPH flow dissipates                                                   | docs/papers/marrone2016.pdf                       |
| Iafrati (2011), Energy dissipation mechanisms in wave breaking processes: spilling and highly aerated plunging breaking events, JGR 116 (C7)                             | 10.1029/2011JC007038                | Air entrainment's part in a plunging breaker's dissipation (2D two-phase computations); item 9            | docs/papers/iafrati2011.pdf                       |
| Lamarre & Melville (1991), Air entrainment and dissipation in breaking waves, Nature 351                                                                                 | 10.1038/351469a0                    | The share of breaking loss spent entraining air                                                           | docs/papers/lamarre1991.pdf (scan, no text layer) |
| Sun, Colagrossi, Marrone, Antuono & Zhang (2018), Multi-resolution Delta-plus-SPH with tensile instability control, CPC 224                                              | 10.1016/j.cpc.2017.11.016           | Multi-resolution within the δ-SPH family                                                                 | docs/papers/sun2018.pdf                           |
| Michel, Oger, Le Touzé, Colagrossi & Marrone (2025), Efficient and flexible adaptive particle refinement for free-surface flows, Phys. Fluids 37, 122128                | 10.1063/5.0302483                   | Adaptive particle refinement with a free surface                                                          | open copy (AIP, below)                            |
| Muta & Ramachandran (2022), Efficient and accurate adaptive resolution for weakly-compressible SPH, CMAME 395, 115019                                                    | 10.1016/j.cma.2022.115019           | Adaptive resolution for weakly compressible SPH                                                           | docs/papers/muta2022.pdf (arXiv)                  |
| Ren, He, Dong & Wen (2015), Nonlinear simulations of wave-induced motions of a freely floating body using WCSPH method, Appl. Ocean Res. 50                              | 10.1016/j.apor.2014.12.003          | Measured heave, surge and pitch of a floating box: a gate case for a coupled board                        | docs/papers/ren2015.pdf                           |
| Antuono, Marrone, Colagrossi & Bouscasse (2015), Energy balance in the δ-SPH scheme, CMAME 289                                                                          | 10.1016/j.cma.2015.02.004           | The power each term dissipates, the elastic energy and the wall exchange: a budget for the energy failure | open copy (HAL, below)                            |
| Colagrossi, Antuono & Le Touzé (2009), Theoretical considerations on the free-surface role in the SPH model, Phys. Rev. E 79                                            | 10.1103/PhysRevE.79.056701          | The free-surface condition SPH imposes through the kernel truncation, which corrected kernels change      | docs/papers/colagrossi2009.pdf                    |

## DOIs of references pySurf cites

The SPH scheme (`sphSolver`, `sphGpu`, `sphKernels`, `sphBoundaries`, `sphPacking`, `sphRefinement`, README, gpuSph roadmap):

| Reference                                                                                                                                       | DOI                                 | Copy                                               |
| ----------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------- | -------------------------------------------------- |
| Monaghan (1989), On the problem of penetration in particle methods, JCP 82                                                                      | 10.1016/0021-9991(89)90032-6        | docs/papers/monaghan1989.pdf                       |
| Monaghan (1992), Smoothed particle hydrodynamics, ARA&A 30                                                                                      | 10.1146/annurev.aa.30.090192.002551 | docs/papers/monaghan1992.pdf                       |
| Monaghan (1994), Simulating free surface flows with SPH, JCP 110                                                                                | 10.1006/jcph.1994.1034              | docs/papers/monaghan1994.pdf (scan, no text layer) |
| Monaghan (2000), SPH without a tensile instability, JCP 159                                                                                     | 10.1006/jcph.2000.6439              | docs/papers/monaghan2000.pdf                       |
| Wendland (1995), Piecewise polynomial, positive definite and compactly supported radial functions of minimal degree, Adv. Comput. Math. 4       | 10.1007/BF02123482                  | docs/papers/wendland1995.pdf                       |
| Bonet & Lok (1999), Variational and momentum preservation aspects of SPH formulations, CMAME 180                                                | 10.1016/S0045-7825(99)00051-1       | docs/papers/bonet1999.pdf                          |
| Dalrymple & Rogers (2006), Numerical modeling of water waves with the SPH method, Coastal Eng. 53                                               | 10.1016/j.coastaleng.2005.10.004    | docs/papers/dalrymple2006.pdf                      |
| Crespo, Gómez-Gesteira & Dalrymple (2007), Boundary conditions generated by dynamic particles in SPH methods, CMC 5(3)                         | 10.3970/cmc.2007.005.173            | docs/papers/crespo2007.pdf                         |
| Lee, Moulinec, Xu, Violeau, Laurence & Stansby (2008), Comparisons of weakly compressible and truly incompressible algorithms for SPH, JCP 227  | 10.1016/j.jcp.2008.06.005           | docs/papers/lee2008.pdf                            |
| Molteni & Colagrossi (2009), A simple procedure to improve the pressure evaluation in hydrodynamic context using the SPH, CPC 180               | 10.1016/j.cpc.2008.12.004           | docs/papers/molteni2009.pdf                        |
| Antuono, Colagrossi, Marrone & Molteni (2010), Free-surface flows solved by means of SPH schemes with numerical diffusive terms, CPC 181        | 10.1016/j.cpc.2009.11.002           | docs/papers/antuono2010.pdf                        |
| Marrone, Antuono, Colagrossi, Colicchio, Le Touzé & Graziani (2011), δ-SPH model for simulating violent impact flows, CMAME 200               | 10.1016/j.cma.2010.12.016           | docs/papers/marrone2011.pdf                        |
| Lind, Xu, Stansby & Rogers (2012), Incompressible SPH for free-surface flows: a generalised diffusion-based algorithm, JCP 231                  | 10.1016/j.jcp.2011.10.027           | docs/papers/lind2012.pdf                           |
| Adami, Hu & Adams (2012), A generalized wall boundary condition for SPH, JCP 231                                                                | 10.1016/j.jcp.2012.05.005           | docs/papers/adami2012.pdf                          |
| Colagrossi, Bouscasse, Antuono & Marrone (2012), Particle packing algorithm for SPH schemes, CPC 183                                            | 10.1016/j.cpc.2012.02.032           | docs/papers/colagrossi2012.pdf                     |
| Vacondio, Rogers, Stansby, Mignosa & Feldman (2013), Variable resolution for SPH: a dynamic particle coalescing and splitting scheme, CMAME 256 | 10.1016/j.cma.2012.12.014           | docs/papers/vacondio2013.pdf                       |
| Crespo et al. (2015), DualSPHysics: open-source parallel CFD solver based on SPH, CPC 187                                                       | 10.1016/j.cpc.2014.10.004           | docs/papers/crespo2015.pdf (accepted manuscript)   |
| Frontiere, Raskin & Owen (2017), CRKSPH, JCP 332                                                                                                | 10.1016/j.jcp.2016.12.004           | docs/papers/frontiere2017.pdf (arXiv)              |
| Sun, Colagrossi, Marrone & Zhang (2017), The δplus-SPH model, CMAME 315                                                                        | 10.1016/j.cma.2016.10.028           | docs/papers/sun2017.pdf                            |
| Chiron, Oger, de Leffe & Le Touzé (2018), Analysis and improvements of Adaptive Particle Refinement, JCP 354                                   | 10.1016/j.jcp.2017.10.041           | docs/papers/chiron2018.pdf (accepted manuscript)   |
| Fourtakas, Domínguez, Vacondio & Rogers (2019), Local uniform stencil (LUST) boundary condition, Comput. Fluids 190                            | 10.1016/j.compfluid.2019.06.009     | docs/papers/fourtakas2019.pdf                      |
| Rosswog (2020), The Lagrangian hydrodynamics code MAGMA2, MNRAS 498                                                                             | 10.1093/mnras/staa2591              | docs/papers/rosswog2020.pdf (arXiv)                |
| Domínguez et al. (2022), DualSPHysics: from fluid dynamics to multiphysics problems, Comp. Part. Mech. 9                                       | 10.1007/s40571-021-00404-2          | docs/papers/dominguez2022.pdf (arXiv)              |
| English et al. (2022), Modified dynamic boundary conditions (mDBC) for general-purpose SPH, Comp. Part. Mech. 9                                 | 10.1007/s40571-021-00403-3          | docs/papers/english2022.pdf                        |
| Koshizuka & Oka (1996), Moving-particle semi-implicit method for fragmentation of incompressible fluid, Nucl. Sci. Eng. 123                     | 10.13182/NSE96-A24205               | docs/papers/koshizuka1996.pdf                      |
| Violeau & Rogers (2016), SPH for free-surface flows: past, present and future, J. Hydraul. Res. 54                                              | 10.1080/00221686.2015.1119209       | docs/papers/violeau2016.pdf                        |
| Lind, Rogers & Stansby (2020), Review of SPH: towards converged Lagrangian flow modelling, Proc. R. Soc. A 476                                  | 10.1098/rspa.2019.0801              | docs/papers/lind2020.pdf                           |

Waves, BEM, SGN and wave makers:

| Reference                                                                                                                                                             | DOI                                                                  | Copy                                                                   |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------- | ---------------------------------------------------------------------- |
| Biesel & Suquet (1951), Les appareils générateurs de houle en laboratoire, La Houille Blanche 37(2), 147-165                                                        | 10.1051/lhb/1951033                                                  | docs/papers/biesel1951.pdf                                             |
| Serre (1953), Contribution à l'étude des écoulements permanents et variables dans les canaux, La Houille Blanche 39                                                | 10.1051/lhb/1953034 (pp. 374-388); 10.1051/lhb/1953058 (pp. 830-872) | docs/papers/serre1953a.pdf (pp. 374-388), serre1953b.pdf (pp. 830-872) |
| Madsen (1971), On the generation of long waves, JGR 76                                                                                                                | 10.1029/JC076i036p08672                                              | docs/papers/madsen1971.pdf                                             |
| Battjes (1974), Surf similarity, Proc. 14th ICCE                                                                                                                      | 10.9753/icce.v14.26                                                  | docs/papers/battjes1974.pdf                                            |
| Longuet-Higgins & Cokelet (1976), The deformation of steep surface waves on water I, Proc. R. Soc. A 350                                                              | 10.1098/rspa.1976.0092                                               | docs/papers/longuetHiggins1976.pdf (scan, no text layer)               |
| Green & Naghdi (1976), A derivation of equations for wave propagation in water of variable depth, JFM 78                                                              | 10.1017/S0022112076002425                                            | docs/papers/green1976.pdf                                              |
| Keys (1981), Cubic convolution interpolation for digital image processing, IEEE TASSP 29                                                                              | 10.1109/TASSP.1981.1163711                                           | docs/papers/keys1981.pdf                                               |
| Synolakis (1987), The runup of solitary waves, JFM 185                                                                                                                | 10.1017/S002211208700329X                                            | docs/papers/synolakis1987.pdf                                          |
| Grilli, Skourup & Svendsen (1989), An efficient boundary element method for nonlinear water waves, EABE 6                                                             | 10.1016/0955-7997(89)90005-2                                         | docs/papers/grilli1989.pdf                                             |
| Dean & Dalrymple (1991), Water Wave Mechanics for Engineers and Scientists (book)                                                                                     | 10.1142/1232                                                         | closed                                                                 |
| Grilli, Subramanya, Svendsen & Veeramony (1994), Shoaling of solitary waves on plane beaches, JWPCOE 120(6)                                                           | 10.1061/(ASCE)0733-950X(1994)120:6(609)                              | docs/papers/grilli1994.pdf                                             |
| Wei, Kirby, Grilli & Subramanya (1995), A fully nonlinear Boussinesq model for surface waves, part 1, JFM 294                                                         | 10.1017/S0022112095002813                                            | docs/papers/wei1995.pdf                                                |
| Grilli, Svendsen & Subramanya (1997), Breaking criterion and characteristics for solitary waves on slopes, JWPCOE 123(3)                                              | 10.1061/(ASCE)0733-950X(1997)123:3(102)                              | docs/papers/grilli1997.pdf                                             |
| Monaghan & Kos (1999), Solitary waves on a Cretan beach, JWPCOE 125(3)                                                                                                | 10.1061/(ASCE)0733-950X(1999)125:3(145)                              | docs/papers/monaghan1999.pdf                                           |
| Wei, Kirby & Sinha (1999), Generation of waves in Boussinesq models using a source function method, Coastal Eng. 36                                                   | 10.1016/S0378-3839(99)00009-5                                        | docs/papers/wei1999.pdf                                                |
| Kennedy, Chen, Kirby & Dalrymple (2000), Boussinesq modeling of wave transformation, breaking, and runup. I: 1D, JWPCOE 126(1)                                        | 10.1061/(ASCE)0733-950X(2000)126:1(39)                               | docs/papers/kennedy2000.pdf                                            |
| Mead & Black (2001), Predicting the breaking intensity of surfing waves, J. Coastal Res. SI 29                                                                        | none registered                                                      | closed                                                                 |
| Audusse, Bouchut, Bristeau, Klein & Perthame (2004), A fast and stable well-balanced scheme with hydrostatic reconstruction, SIAM J. Sci. Comput. 25                  | 10.1137/S1064827503431090                                            | docs/papers/audusse2004.pdf                                            |
| Guyenne & Grilli (2006), Numerical study of three-dimensional overturning waves in shallow water, JFM 547                                                             | 10.1017/S0022112005007317                                            | docs/papers/guyenne2006.pdf                                            |
| Blenkinsopp & Chaplin (2008), The effect of relative crest submergence on wave breaking over submerged slopes, Coastal Eng. 55                                        | 10.1016/j.coastaleng.2008.03.004                                     | docs/papers/blenkinsopp2008.pdf                                        |
| Bonneton, Chazel, Lannes, Marche & Tissier (2011), A splitting approach for the fully nonlinear and weakly dispersive Green-Naghdi model, JCP 230                     | 10.1016/j.jcp.2010.11.015                                            | docs/papers/bonneton2011.pdf (arXiv)                                   |
| Tissier, Bonneton, Marche, Chazel & Lannes (2012), A new approach to handle wave breaking in fully non-linear Boussinesq models, Coastal Eng. 67                      | 10.1016/j.coastaleng.2012.04.004                                     | docs/papers/tissier2012.pdf                                            |
| Clamond & Dutykh (2013), Fast accurate computation of the fully nonlinear solitary surface gravity waves, Comput. Fluids 84                                           | 10.1016/j.compfluid.2013.05.010                                      | docs/papers/clamond2013.pdf (arXiv)                                    |
| Perlin, Choi & Tian (2013), Breaking waves in deep and intermediate waters, Annu. Rev. Fluid Mech. 45                                                                 | 10.1146/annurev-fluid-011212-140721                                  | docs/papers/perlin2013.pdf                                             |
| Quiroga & Cheung (2013), Laboratory study of solitary-wave transformation over bed-form roughness on fringing reefs, Coastal Eng. 80                                  | 10.1016/j.coastaleng.2013.05.002                                     | docs/papers/quiroga2013.pdf; the thesis is docs/papers/quiroga2012.pdf |
| Lim et al. (2015), Experimental study on plunging breaking waves in deep water, JGR Oceans 120                                                                        | 10.1002/2014JC010269                                                 | docs/papers/lim2015.pdf                                                |
| Senthilkumar (2016), Solitary wave shoaling and breaking in a regularized Boussinesq system, arXiv:1601.06822                                                         | none (arXiv)                                                         | docs/papers/senthilkumar2016.pdf                                       |
| Papoutsellis, Yates, Simon & Benoit (2019), Modelling of depth-induced wave breaking in a fully nonlinear free-surface potential flow model, Coastal Eng. 154, 103579 | 10.1016/j.coastaleng.2019.103579                                     | docs/papers/papoutsellis2019.pdf (arXiv)                               |
| Mostert & Deike (2020), Inertial energy dissipation in shallow-water breaking waves, JFM 890                                                                          | 10.1017/jfm.2020.83                                                  | docs/papers/mostert2020.pdf                                            |
| Derakhti & Kirby (2014), Bubble entrainment and liquid-bubble interaction under unsteady breaking waves, JFM 761, 464-506                                             | 10.1017/jfm.2014.637                                                 | docs/papers/derakhti2014.pdf                                           |
| Feddersen et al. (2023), Cross-shore wind-induced changes to field-scale overturning wave shape, JFM 958                                                              | 10.1017/jfm.2023.40                                                  | docs/papers/feddersen2023.pdf                                          |
| Feddersen, Hanson, Mostert & Fincham (2024), Modelling wind-induced changes to overturning wave shape, JFM 1000                                                       | 10.1017/jfm.2024.1012                                                | docs/papers/feddersen2024.pdf                                          |
| Pick & Feddersen (2026), Scaling the shape of shoaling and overturning solitary waves, JFM 1040                                                                       | 10.1017/jfm.2026.11869                                               | docs/papers/pick2026.pdf                                               |

Cited without a registered DOI: Goring (1978), Caltech report KH-R-38; Hanson (2023), UCSD thesis; Quiroga (2012), University of Hawaii MS thesis (docs/papers/quiroga2012.pdf); Lachaume et al. (2003), ISOPE; Xia & Wan (2017), ICCM.

## Copies to procure

Ticked entries have a copy in `docs/papers/`.

### Closed: DOIs to procure

No legal open copy of these was found when checked (2026-11-21 and 2026-11-22).

**Leads the particle methods roadmap draws on** (`planning/particleMethodsRoadmap.md`):

- [X] `10.1111/j.1467-8659.2010.01832.x`: Ihmsen et al. (2011), Z-order sorting; item 3
- [X] `10.1145/3359566.3360077`: Bender et al. (2019), volume maps; item 4
- [X] `10.1145/1073204.1073298`: Zhu & Bridson (2005), particle implicit surface; item 5
- [X] `10.1145/2421636.2421641`: Yu & Turk (2013), anisotropic kernels; item 5
- [X] `10.1016/j.jcp.2017.01.027`: Zhang, Hu & Adams (2017), low-dissipation Riemann solver; not pursued
- [X] `10.1016/j.cpc.2015.06.020`: Mokos et al. (2015), multi-phase SPH on GPUs; item 9
- [X] `10.1145/2185520.2185558`: Akinci et al. (2012), rigid-fluid coupling; item 11
- [X] `10.1016/j.cpc.2016.01.006`: Canelas et al. (2016), SPH-DCDEM; item 11
- [X] `10.1007/s11075-014-9835-y`: Mayrhofer et al. (2015), 3D semi-analytical walls; item 4
- [X] `10.1016/j.cpc.2017.11.016`: Sun et al. (2018), multi-resolution δ+-SPH; item 6
- [X] `10.1103/PhysRevE.93.053113`: Marrone et al. (2016), single-phase against two-phase energy; item 9
- [X] `10.1038/351469a0`: Lamarre & Melville (1991), air entrainment and dissipation; item 9
- [X] `10.1016/j.apor.2014.12.003`: Ren et al. (2015), floating box in waves; item 11
- [X] `10.1061/(ASCE)0733-950X(2000)126:2(88)`: Schäffer & Klopman (2000), active absorption review; item 18
- [X] `10.1016/j.coastaleng.2017.06.004`: Altomare et al. (2017), wave generation and absorption in DualSPHysics; item 18
- [X] `10.1017/S0022112060000724`: Tadjbakhsh & Keller (1960), standing waves of finite amplitude; item 18

**Other leads:**

- [X] `10.1145/3180486`: Band et al. (2018), pressure boundaries for IISPH
- [X] `10.1109/TVCG.2013.105`: Ihmsen et al. (2014), implicit incompressible SPH
- [X] `10.1145/2461912.2461984`: Macklin & Müller (2013), position based fluids
- [X] `10.1145/3072959.3073713`: Winchenbach et al. (2017), infinite continuous adaptivity
- [X] `10.1145/1507149.1507164`: van der Laan et al. (2009), screen space fluid rendering
- [X] `10.1016/j.compfluid.2018.11.020`: Green, Vacondio & Peiró (2019), consistent continuity diffusion
- [X] `10.1017/jfm.2015.62`: Lubin & Glockner (2015), 3D plunging breakers
- [X] `10.1146/annurev-fluid-122109-160724`: Kiger & Duncan (2012), air entrainment
- [X] `10.1103/PhysRevE.79.056701`: Colagrossi, Antuono & Le Touzé (2009), the free surface in SPH; item 10
- [X] `10.1029/2011JC007038`: Iafrati (2011), dissipation in spilling and aerated plunging breakers; item 9
- [X] `10.1016/j.coastaleng.2021.104018`: Zago et al. (2021), kernel gradient correction for water waves; item 10

**Cited by pySurf, SPH scheme:**

- [X] `10.1016/0021-9991(89)90032-6`: Monaghan (1989), penetration in particle methods
- [X] `10.1146/annurev.aa.30.090192.002551`: Monaghan (1992), SPH review
- [X] `10.1006/jcph.1994.1034`: Monaghan (1994), free surface flows
- [X] `10.1006/jcph.2000.6439`: Monaghan (2000), tensile instability
- [X] `10.1007/BF02123482`: Wendland (1995), compactly supported radial functions
- [X] `10.1016/S0045-7825(99)00051-1`: Bonet & Lok (1999), variational and momentum preservation
- [X] `10.1016/j.coastaleng.2005.10.004`: Dalrymple & Rogers (2006), water waves with SPH
- [X] `10.1016/j.jcp.2008.06.005`: Lee et al. (2008), WCSPH against ISPH
- [X] `10.1016/j.cpc.2008.12.004`: Molteni & Colagrossi (2009), pressure evaluation
- [X] `10.1016/j.cpc.2009.11.002`: Antuono et al. (2010), numerical diffusive terms
- [X] `10.1016/j.cma.2010.12.016`: Marrone et al. (2011), δ-SPH for violent impact
- [X] `10.1016/j.jcp.2011.10.027`: Lind et al. (2012), diffusion-based shifting
- [X] `10.1016/j.jcp.2012.05.005`: Adami, Hu & Adams (2012), generalized wall boundary
- [X] `10.1016/j.cma.2012.12.014`: Vacondio et al. (2013), coalescing and splitting
- [X] `10.1016/j.cma.2016.10.028`: Sun et al. (2017), δplus-SPH
- [X] `10.1016/j.jcp.2017.10.041`: Chiron et al. (2018), adaptive particle refinement
- [X] `10.13182/NSE96-A24205`: Koshizuka & Oka (1996), MPS
- [X] `10.1080/00221686.2015.1119209`: Violeau & Rogers (2016), SPH for free-surface flows

**Cited by pySurf, waves, BEM, SGN and wave makers:**

- [X] `10.1051/lhb/1951033`: Biesel & Suquet (1951), laboratory wave generators
- [X] `10.1051/lhb/1953034` and `10.1051/lhb/1953058`: Serre (1953), both parts
- [X] `10.1029/JC076i036p08672`: Madsen (1971), generation of long waves
- [X] `10.1098/rspa.1976.0092`: Longuet-Higgins & Cokelet (1976), steep surface waves I
- [X] `10.1017/S0022112076002425`: Green & Naghdi (1976), variable depth wave equations
- [X] `10.1109/TASSP.1981.1163711`: Keys (1981), cubic convolution interpolation
- [X] `10.1017/S002211208700329X`: Synolakis (1987), solitary wave runup
- [X] `10.1016/0955-7997(89)90005-2`: Grilli, Skourup & Svendsen (1989), BEM for nonlinear waves
- [ ] `10.1142/1232`: Dean & Dalrymple (1991), Water Wave Mechanics (book)
- [X] `10.1017/S0022112095002813`: Wei et al. (1995), fully nonlinear Boussinesq model
- [X] `10.1061/(ASCE)0733-950X(1999)125:3(145)`: Monaghan & Kos (1999), Cretan beach
- [X] `10.1016/S0378-3839(99)00009-5`: Wei, Kirby & Sinha (1999), source function wave generation
- [X] `10.1061/(ASCE)0733-950X(2000)126:1(39)`: Kennedy et al. (2000), Boussinesq breaking and runup
- [X] `10.1137/S1064827503431090`: Audusse et al. (2004), hydrostatic reconstruction
- [X] `10.1016/j.coastaleng.2012.04.004`: Tissier et al. (2012), breaking in Boussinesq models
- [X] `10.1146/annurev-fluid-011212-140721`: Perlin, Choi & Tian (2013), breaking waves review
- [X] `10.1016/j.coastaleng.2013.05.002`: Quiroga & Cheung (2013), solitary waves on fringing reefs
- [X] `10.1017/jfm.2014.637`: Derakhti & Kirby (2014), bubble entrainment under breaking waves; item 9 (validation/gpuSph)
- [X] `10.1002/2014JC010269`: Lim et al. (2015), plunging breakers in deep water
- [ ] No DOI: Mead & Black (2001), Predicting the breaking intensity of surfing waves, J. Coastal Res. SI 29

### Open copies that refuse automated download

These are legal open copies behind bot checks; a browser fetches them.

- [X] Crespo et al. 2015: [https://www.investigo.biblioteca.uvigo.es/xmlui/bitstream/11093/6338/5/2015_crespo_dualsphysics.pdf](https://www.investigo.biblioteca.uvigo.es/xmlui/bitstream/11093/6338/5/2015_crespo_dualsphysics.pdf)
- [X] Fourtakas et al. 2019 (CC BY): [https://www.sciencedirect.com/science/article/pii/S0045793019301859/pdf](https://www.sciencedirect.com/science/article/pii/S0045793019301859/pdf)
- [X] Colagrossi et al. 2012: [https://www.sciencedirect.com/science/article/pii/S0010465512001051](https://www.sciencedirect.com/science/article/pii/S0010465512001051)
- [X] Lind, Rogers & Stansby 2020: [https://pmc.ncbi.nlm.nih.gov/articles/PMC7544338/](https://pmc.ncbi.nlm.nih.gov/articles/PMC7544338/)
- [X] Grilli et al. 1994: [https://digitalcommons.uri.edu/oce_facpubs/211](https://digitalcommons.uri.edu/oce_facpubs/211)
- [X] Grilli, Svendsen & Subramanya 1997: [https://digitalcommons.uri.edu/oce_facpubs/207](https://digitalcommons.uri.edu/oce_facpubs/207)
- [X] Guyenne & Grilli 2006: [https://digitalcommons.uri.edu/oce_facpubs/167](https://digitalcommons.uri.edu/oce_facpubs/167)
- [X] Ferrand et al. 2013: [https://enpc.hal.science/hal-00691603](https://enpc.hal.science/hal-00691603)
- [X] Deike, Melville & Popinet 2016: [https://hal.science/hal-01361280](https://hal.science/hal-01361280)
- [X] Solenthaler & Pajarola 2009: [https://dl.acm.org/doi/pdf/10.1145/1531326.1531346](https://dl.acm.org/doi/pdf/10.1145/1531326.1531346)
- [X] Michel et al. 2025 (item 6): [https://doi.org/10.1063/5.0302483](https://doi.org/10.1063/5.0302483)
- [X] Antuono et al. 2015 (item 1): [https://hal.science/hal-05361908](https://hal.science/hal-05361908)
- [X] Quiroga 2012 thesis: [http://hdl.handle.net/10125/100952](http://hdl.handle.net/10125/100952)
