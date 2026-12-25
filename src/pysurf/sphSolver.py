
# -- pySurf: Weakly Compressible SPH Solver -- #

'''

Weakly compressible SPH (WCSPH) for free-surface water flows.

Water is treated as slightly compressible: pressure follows density through the Tait equation of
state, with an artificial speed of sound about ten times the fastest flow so density departs from
its reference by around one percent. That replaces the pressure Poisson equation of an
incompressible solver with an explicit update.

Each step:

    1. Pair every particle with its neighbors inside the kernel support (`pysurf.sphNeighbors`)
    2. Every `densityFilterInterval` steps, reset the fluid density with a Shepard filter
    3. Pressure from the Tait equation of state, negative pressure clamped to zero; with
       `wallPressure = 'extrapolated'` the boundary takes its pressure from the fluid around it.
       Under a pressure on the surface (`attachSurfacePressure`, `pysurf.surfacePressure`) the
       clamp sits at that pressure, and the pressure gradient below is taken over it
    4. Acceleration from the symmetric pressure gradient, Monaghan's artificial viscosity and
       gravity; with `viscosityLimiter` the viscosity sees each pair's velocity difference less
       its linear part; with `momentumCorrection` the pressure gradient takes the kernel gradient
       correction
    5. Time step from the acoustic CFL and force conditions
    6. Kick the velocity, update the density from the kicked velocity, with the delta-SPH
       diffusive term when `densityDiffusion` is set, then drift the position with the
       XSPH-smoothed velocity
    7. With `particleShifting`, shift the fluid down its concentration gradient, along the free
       surface near it, carrying density and velocity to where each particle lands
    8. Enforce the solid boundaries (`pysurf.sphBoundaries`)

The density update skips pairs of two boundary particles: a wall moving past the bed, as a piston
does, compresses no water. An optional floor keeps the fluid density from falling far below rho0
in spray, where the pressure is zero anyway.

The physics is written as functions of arrays, one per equation, and `WcsphSolver` composes them.
Each function can be called and tested on its own. For large runs the solver can instead use
`pysurf.sphCompiled` (`backend = 'compiled'`): the same equations compiled with numba, summed per
particle over a cell-linked neighbor list across threads, with no per-pair arrays held in memory.
For millions of particles it can use `pysurf.sphGpu` (`backend = 'gpu'`): the same sums on a GPU
through NVIDIA Warp, in float32 with separations from float64 positions, while the host keeps the
state in float64 and integrates it.

Density is integrated from the continuity equation, d rho_i / dt = sum_j m_j v_ij . grad W_ij,
rather than summed from positions. A summed density reads low at the free surface, where half of
a particle's kernel support is empty air; the surface layer then carries no pressure and sinks
into the water below until its deficient sum reaches the reference density, compressing the top
of the column by most of a particle spacing and launching waves from nothing. The continuity
equation starts every particle at its true density and keeps it there. Its density drifts slowly
instead, which the periodic Shepard filter resets (Dalrymple & Rogers 2006 use every 30 steps).

`initialize` sets the starting density hydrostatic beneath a given free surface, fluid and
boundary alike, so the water starts in equilibrium with gravity rather than settling.

XSPH (Monaghan 1989) moves each particle with its velocity blended toward its fluid neighbors' mean,
which keeps particles ordered without a stability-limited time step. It changes only the velocity
particles are moved with. Writing the blended velocity back into the particle velocity would
diffuse momentum by roughly epsilon h^2 / dt every step, an effective viscosity of order 0.1 m^2/s
at typical resolution, which overdamps a sloshing tank to a creep.

The artificial viscosity acts between fluid particles; between fluid and boundary particles it is
scaled by `boundaryViscosityFactor`, zero by default, which makes the walls free-slip. The artificial
viscosity is a numerical stabilizer with an effective kinematic viscosity of alpha h c0 / 8 in 2D,
around a thousand times water's. Applied against resting wall particles it grows a boundary layer
sqrt(2 nu / omega) thick, 16 mm in a 100 mm deep sloshing tank at alpha = 0.1, where real water's
is under a millimeter; free-slip walls are the closer approximation, and the one the inviscid
references assume. On a solitary wave of H/d = 0.3 crossing a flat channel at 8 particles per
depth, free-slip walls cut the crest height lost in 3 s from 0.059 d to 0.052 d.

Eleven options replace or add to parts of that scheme, and the scheme's kernel is a choice:

    densityDiffusion    the delta-SPH term of Molteni and Colagrossi (2009) in the continuity
                        equation, on the density less its hydrostatic part when 'hydrostatic', so
                        water at rest is left alone, or less the projection of the renormalized
                        density gradients when 'antuono', so any linear density field is left
                        alone up to a free surface (`densityDiffusionRate`). It replaces the
                        Shepard filter. The breaking wave scenarios use 'hydrostatic'. With
                        'antuono' the 2D gate cases in `validation/gpuSph` pass to the same
                        criteria, and the overturn's surface before impact, its lip and the energy
                        lost in active breaking read as with 'hydrostatic' (2026-11-27); the 3D
                        cases have not been run with it.
    particleShifting    Lind et al. (2012) shifting with Sun et al.'s (2017) size and a free-surface
                        treatment (`shiftingDisplacement`), which keeps the particles evenly spread
                        in place of XSPH.
    wallPressure        'extrapolated' gives each boundary particle the kernel average of the
                        fluid's pressure carried hydrostatically down to it (Adami et al. 2012,
                        `extrapolatedWallPressure`). Integrated from the continuity equation, the
                        inner wall layers barely see a passing wave: under a solitary wave of
                        H/d = 0.3 the second layer's pressure stays 0.24 rho g d, its whole excess,
                        below the bed pressure.
    continuityCorrection
                        the kernel gradient correction of Bonet and Lok (1999) in the continuity
                        equation (`correctionMatrices`). Within 2h of a free surface the plain sum
                        reads a divergence-free flow that stretches the water vertically, as under
                        a steepening crest, as compression: a quarter of the strain rate one or two
                        spacings down, over a layer as deep as the kernel is wide. With c0 ten
                        times the speed of a solitary wave of H/d = 0.3, a one percent density
                        error carries 1.3 d of head, so the layer swells and opens voids. The
                        correction makes the sum exact for a linear velocity field. Applied to the
                        continuity sum alone, it no longer pairs the pressure term's work with the
                        elastic energy: in Marrone et al.'s (2016) confined dam break the run-up jet
                        off the wall shatters and the flow loses most of its energy by t (g/H)^1/2 =
                        10, where without the correction the energy lost follows their converged
                        single-phase solution within 0.008 of the energy released at H/Δx = 200
                        (`validation/gpuSph/damBreakEnergy.py`, 2026-11-28). A long run of low,
                        non-breaking waves overturns with it: a standing wave of H/d = 0.1 at kd =
                        0.5 breaks up after 10 periods, and without it stands for 18
                        (`validation/waveMaker/standingWave.py`, 2026-12-03). Runs toward breaking
                        use it; long runs of waves that do not break leave it off.
    momentumCorrection  the kernel gradient correction in the momentum equation, in a form whose
                        pair forces stay equal and opposite (`momentumMatrices`, `pairAccelerations`):
                        'pairAverage', Zago et al.'s (2021) B_ij = ((M_i + M_j) / 2)^-1 on the
                        pressure and viscosity term, weighted by the pair's kernel sums as Schulze
                        et al. (2025) do so it fades where the support thins at the free surface;
                        or 'reverse', Zhang, Adams and Hu's (2024) -sum_j (p_i B_j + p_j B_i)
                        grad W_ij V_j on the pressure term, each B weighted toward the identity by
                        det M as Ren et al. (2023) do. Both carry water waves at h = 1.3 spacings in
                        their authors' runs (roadmap item 10). `momentumCorrectionAtWalls = False`
                        leaves the fluid particles with a boundary particle in their support
                        uncorrected, as Schulze et al. do. In pySurf's gate at h = 2 spacings
                        'pairAverage' carries the solitary wave and no setting tried keeps still
                        water at rest, so the scheme runs without it at h = 3.
    negativePressure    lets the fluid carry tension, where the scheme clamps the Tait pressure at
                        zero. The clamp suits the Shepard filter, whose free-surface densities read
                        low; with continuity density it leaves water near zero pressure, such as a
                        steep crest, with nothing to pull a gap shut.
    viscosityLimiter    reconstructs each fluid pair's velocities linearly to its midpoint from the
                        two particles' velocity gradients, under a slope limiter, and gives the
                        artificial viscosity the difference that is left (Frontiere et al. 2017;
                        Rosswog 2020; `limitedVelocityDifference`). Monaghan's term acts on any
                        approaching pair, so on a smooth flow it is a viscosity of alpha h c0 / 8
                        on the flow's own strain: under a steepening crest at 64 particles per
                        depth, 2.3e-3 m^2/s, more than half of the term's dissipation there. The
                        reconstruction removes the linear part, which leaves the term on the
                        particles' noise and on flow that varies faster than linearly across a
                        pair.
    turbulenceClosure   'deltaLes', the delta-LES-SPH closure of Meringolo et al. (2019), after Di
                        Mascio et al. (2017): each fluid particle's eddy viscosity and density
                        diffusion follow its own strain rate (`closureCoefficients`), the viscosity
                        acting on every fluid pair, approaching or not (`closureViscosity`), and the
                        diffusive term taking each pair's coefficient in place of `diffusionDelta`.
                        It adds to the artificial viscosity the configuration carries: Meringolo et
                        al.'s model sets alpha to 0 and the limiter off, and uses the 'antuono'
                        diffusive term. In that form at 64 particles per depth (2026-11-27,
                        `validation/gpuSph`) the Surf Ranch overturn's jet lands whole and four of its
                        five criteria pass, as with the scheme, and the energy lost in active breaking
                        on Mostert and Deike's beach stays at 0.156 of the wave's, against the
                        scheme's 0.155 and their DNS's 0.31: the closure changes which term removes
                        the energy, not how much. It is not validated on breaking waves.
    kinematicViscosity  a physical viscosity on every fluid pair, in the form of Marrone et al.
                        (2016, eqs. 21 and 22) and of the closure's own molecular term
                        (`closureViscosity` with the eddy coefficients zero), for runs at a set
                        Reynolds number; the walls stay free-slip without `wallFriction`. The closure
                        takes its nu from it, water's by default.
    wallFriction        no-slip walls: the physical viscosity on the pairs of fluid and wall
                        particles too, each wall particle carrying the velocity that puts the wall's
                        own at the face (Adami et al. 2012, `noSlipWallVelocities`). For a fluid
                        whose viscous layer the spacing resolves: from rest, a channel's walls take 81
                        percent of the exact momentum once sqrt(nu t) is h / 2 and 97 percent at h, and
                        the developed profile holds to 0.9 percent RMS at 20 spacings across
                        (`validation/wallPressure/channelFlow.py`).
    plateGap            the front and back walls of a tank run in 2D, that far apart: the laminar drag
                        of the two on the flow between them, from each particle's velocity and its
                        lagged copies (`plateDrag.PlateDrag`), at rest in the solver's axes
                        (`validation/wallPressure/plateFlow.py`).
    kernelType        'cubicSpline' with h = 1.3 spacings, or 'wendlandC2' with h = 2.5 to 3
                        spacings. A fluid particle sliding over a wall of particles one spacing
                        apart feels sum_w grad W ripple along the wall: by 1.3% of its normal force
                        with the cubic spline at h = 1.3 spacings and by 0.05% with the Wendland at
                        2. Under a wave that ripple drags the water next to the bed. The overlap of
                        the kernels matters more: SPH's zeroth-order error over disordered
                        particles does not shrink with resolution at fixed h / spacing, and turns a
                        wave's energy into particle noise. A solitary wave of H/d = 0.3 loses 4.6%
                        of its height over 29 depths with the Wendland at h = 2 spacings, at 32 and
                        64 particles per depth alike, and its energy with it. With the continuity
                        correction and alpha = 0.02 it loses 2.3% and 2.5% at h = 2.5 spacings,
                        and 2.1% and 1.3% at 3, where the loss is the artificial viscosity's and
                        falls with h. On the GPU the wider kernel costs little in 2D, where its
                        longer step offsets the neighbors; in 3D, h = 2.5 and 3 spacings cost about
                        3.7 and 5.3 times the cubic spline per simulated second.

`trackEnergy` keeps an energy budget (`pysurf.sphEnergy`): each step adds, term by term, the energy
the pressure, the viscosity, gravity, the continuity sum and its correction, the diffusion, the
walls and the floor move into the fluid's kinetic, potential and elastic energy, taken from the
step's own arithmetic, so the terms sum to the change of the three energies to rounding.

`sortParticles` reorders the fluid's state, between steps, in the order the GPU's hash grid visits
its cells (`cellOrderKey`), so a thread's reads land in nearby memory; the boundary keeps its
indices, and the flow changes only in the order of floating-point sums.

References:
-----------
Monaghan, J.J. (1989) -- On the problem of penetration in particle methods, J. Comput. Phys. 82
Monaghan, J.J. (1992) -- Smoothed particle hydrodynamics, Annu. Rev. Astron. Astrophys. 30
Monaghan, J.J. (1994) -- Simulating free surface flows with SPH, J. Comput. Phys. 110
Crespo, A.J.C., Gomez-Gesteira, M. & Dalrymple, R.A. (2007) -- Boundary conditions generated by
    dynamic particles in SPH methods, CMC 5(3)
Dalrymple, R.A. & Rogers, B.D. (2006) -- Numerical modeling of water waves with the SPH method,
    Coastal Engineering 53
Crespo, A.J.C. et al. (2015) -- DualSPHysics: open-source parallel CFD solver based on SPH,
    Comput. Phys. Commun. 187
Molteni, D. & Colagrossi, A. (2009) -- A simple procedure to improve the pressure evaluation in
    hydrodynamic context using the SPH, Comput. Phys. Commun. 180
Lind, S.J., Xu, R., Stansby, P.K. & Rogers, B.D. (2012) -- Incompressible smoothed particle
    hydrodynamics for free-surface flows: a generalised diffusion-based algorithm for stability
    and validations for impulsive flows and propagating waves, J. Comput. Phys. 231
Adami, S., Hu, X.Y. & Adams, N.A. (2012) -- A generalized wall boundary condition for smoothed
    particle hydrodynamics, J. Comput. Phys. 231
Sun, P.N., Colagrossi, A., Marrone, S. & Zhang, A.M. (2017) -- The delta-plus-SPH model: simple
    procedures for a further improvement of the SPH scheme, Comput. Methods Appl. Mech. Eng. 315
Bonet, J. & Lok, T.-S.L. (1999) -- Variational and momentum preservation aspects of smooth particle
    hydrodynamic formulations, Comput. Methods Appl. Mech. Eng. 180
Frontiere, N., Raskin, C.D. & Owen, J.M. (2017) -- CRKSPH: a conservative reproducing kernel
    smoothed particle hydrodynamics scheme, J. Comput. Phys. 332
Rosswog, S. (2020) -- The Lagrangian hydrodynamics code MAGMA2, Mon. Not. R. Astron. Soc. 498(3)
Di Mascio, A., Antuono, M., Colagrossi, A. & Marrone, S. (2017) -- Smoothed particle hydrodynamics
    method from a large eddy simulation perspective, Phys. Fluids 29, 035102
Meringolo, D.D., Marrone, S., Colagrossi, A. & Liu, Y. (2019) -- A dynamic delta-SPH model: how to
    get rid of diffusive parameter tuning, Comput. Fluids 179, 334-355

----------------------------------------------------------------------
                            Validation status
----------------------------------------------------------------------

The equations are unit-tested in tests/testSphSolver.py: the equation of state against its closed
form and its inverse, pair forces against Newton's third law (total momentum conserved to rounding
in a gravity-free cloud), the artificial viscosity's sign and its zero for separating pairs, XSPH
against leaving the momentum untouched, the velocity gradient against a linear flow out to a free
surface (exact to rounding), the limited viscosity against acting on none of the pairs a pure strain
closes, against still damping noise laid over that strain (at least half what the plain term takes
from the noise alone, under a tenth of what it takes from both), against conserving linear and
angular momentum, and against any pair's dissipation going negative, the continuity rate against
zero for a rigid translation, the Shepard filter against returning a uniform density unchanged, and
a still tank initialized hydrostatically against staying at rest, the cell key against the hash
grid's order, and a sorted run against the unsorted one up to the order of sums. tests/testSphEnergy.py
checks the energy budget's terms against the change of the fluid's energy over the steps (closure),
with the turbulence closure on too. tests/testTurbulenceClosure.py checks the delta-LES-SPH closure:
its coefficients against their formulas and cap, its viscous term's dissipation for a simple shear
against the continuum's mu gamma^2 (within 2 percent), against conserving linear and angular
momentum, against any pair feeding energy into the flow and against acting on a rigid rotation, the
diffusive term at each pair's coefficient against the sum written out, and a still tank at rest with
the closure alone and with the limited viscosity; tests/testClosureAPriori.py holds its terms to
those `validation/gpuSph/closureAPriori.py` integrated a priori, to rounding.

The solver is validated against the linear first-mode sloshing period of a rectangular tank in
tests/testValidationSloshing.py, and against the first-order solitary wave celerity in
tests/testValidationSolitary.py. Both are marked slow and run with `pytest -m slow`. Breaking on a
slope is validated through `pysurf.BreakingWave`.

Sean Bowman [02/05/2026]

'''

# Standard library imports
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

# Third-party imports
import numpy as np
from scipy.spatial import cKDTree

# Local imports
from pysurf import constants
from pysurf.plateDrag import PlateDrag
from pysurf.rollingTank import frameGravity, rotationTerms
from pysurf.sphEnergy import deviceTerms, elasticEnergy, elasticSlope, zeroBudget
from pysurf.sphKernels import SphKernel, createKernel
from pysurf.sphNeighbors import neighborPairs
from pysurf.sphParticles import ParticleSystem
from pysurf.sphRefinement import MergeResult, mergeParticles, splitParticles
from pysurf.surfacePressure import endWidth, stretchMasses

# Tait exponent: 7 is the standard value for water
taitExponent: float = 7.0

# Softening in the artificial viscosity denominator, as a fraction of h^2, so coincident
# particles do not divide by zero
viscositySoftening: float = 0.01

# The limited artificial viscosity fades its reconstruction out for pairs closer than this fraction
# of h_ij, as exp(-((r / h - 0.3) / 0.2)^2), so particles pressed together keep the whole term that
# stops them interpenetrating: MAGMA2's eta_crit and eta_fold (Rosswog 2020). At h = 3 spacings a
# lattice's nearest neighbors sit at 0.33 h, outside the fade
limiterCloseDistance: float = 0.3
limiterFoldWidth: float = 0.2

# Particle shifting: the anti-clumping term's weight R and power n (Sun et al. 2017), and the free
# surface. A fluid particle is on it when its position divergence falls below 1.5 in 2D or 2.4 in 3D
# (Lee et al. 2008), or when its support is lopsided, h |grad C0| above a threshold set per kernel.
# On a lattice below a flat surface, layer by layer from the top:
#
#                                       div r 2D                div r 3D                h |grad C0|
#     cubic spline, h = 1.3 spacings   1.28, 1.90, 2.02        2.03, 2.88, 2.98        0.59, 0.07, 0
#     Wendland C2,  h = 2 spacings     1.18, 1.63, 1.94, 2.00  1.87, 2.57, 2.95, 3.00  0.68, 0.28, 0.04, 0
#
# The second test catches a surface particle beside a wall, whose wall neighbors lift its div r to
# the threshold (1.52 in a 2D corner with the cubic spline, 1.48 with the Wendland) while its support
# stays one-sided (h |grad C0| of 0.47 and 0.52). The Wendland's wider support leaves the layer below
# the surface lopsided too, at 0.28, so its threshold sits between that and the corner's
antiClumpingWeight: float = 0.2
antiClumpingPower: int = 4

# The continuity equation's kernel gradient correction applies where det M >= this to the power of
# the dimensions: 0.31 at a flat free surface in 2D with the Wendland at h = 3 spacings, 0.19 in 3D;
# a spray droplet with a few neighbors falls below it and keeps the uncorrected sum
correctionFloor: float = 0.25

# The momentum equation's corrections (`momentumMatrices`). The reverse form's weighting toward the
# identity, B~ = (D^beta L + alpha I) / (alpha + D^beta) with D = det M: Ren et al. (2023) write
# the determinant as B's, which would keep the full correction where the support thins, so D is
# read here as M's, 1 at full support and falling toward 0 at a free surface; alpha is Zhang, Adams
# and Hu's (2024) for free-surface flows, beta Ren et al.'s. The pair average falls back to the
# uncorrected gradient where det((M_i + M_j) / 2) < correctionFloor^dims, a pair too thinly
# supported to invert, which Schulze et al.'s kernel-sum weight alone does not prevent
momentumCorrectionForms: tuple = ('none', 'pairAverage', 'reverse')
reverseWeighting: tuple = (0.5, 2.0)        # (alpha, beta)
freeSurfaceDivergence: dict = {2: 1.5, 3: 2.4}
freeSurfaceLopsidedness: dict = {'cubicSpline': 0.3, 'wendlandC2': 0.4}

# Next to the surface a particle whose own h |grad C| exceeds this does not shift: about half of its
# value one layer down on a lattice (0.071 in 2D, 0.058 in 3D), where the gradient is the surface's
# rather than the particles' disorder; two layers down it is zero
surfaceGradient: float = 0.03

# A in the shift's size A h |v_i| dt when each particle's speed sets it (Skillen et al. 2013)
localShiftingCoefficient: float = 2.0

# The delta-LES-SPH closure (Meringolo et al. 2019): Smagorinsky's constant, the density diffusion's
# constant (its authors' calibration), the filter width over h (the kernel's radius), and the cap on
# each particle's alpha and delta, which holds the coefficients down in impacts
closureSmagorinsky: float = 0.12
closureDiffusion: float = 1.5
closureFilterRatio: float = 2.0
closureCap: float = 0.2

#----------------------------------------------------------------------#
# -- Configuration and State -- #
#----------------------------------------------------------------------#

@dataclass
class SimulationConfig:

    '''

    Configuration for an SPH simulation. SI units throughout.

    Parameters:
    -----------
    domainMin, domainMax : np.ndarray
        Corners of the simulation domain [m]
    particleSpacing : float
        Lattice spacing of the initial particle arrangement [m]
    smoothingLengthRatio : float
        h / spacing, typically 1.2 to 1.5
    referenceDensity : float
        rho0 [kg/m^3]
    gravity : np.ndarray
        Gravity vector [m/s^2]
    endTime : float
        Simulated time to run [s]
    maxTimeStep : float
        Upper bound on the adaptive time step [s]
    outputInterval : float
        Simulated time between recorded frames [s]
    dimensions : int
        2 or 3
    kernelType : str
        'cubicSpline' or 'wendlandC2'
    speedOfSound : float | None
        Artificial speed of sound c0 [m/s]; None derives it from the domain height
    speedOfSoundFactor : float
        c0 / sqrt(g H) when c0 is derived
    alphaViscosity : float
        Monaghan artificial viscosity coefficient alpha
    boundaryViscosityFactor : float
        Multiplier on the artificial viscosity between fluid and boundary particles: 0 for free-slip
        walls, 1 to apply the full viscosity there
    xsphEpsilon : float
        XSPH blending factor epsilon, 0 to 1
    cflNumber : float
        Courant number for the adaptive time step
    densityFilterInterval : int
        Steps between Shepard density resets; 0 for none
    densityFloor : float
        Smallest fluid density, as a share of rho0; 0 for none. It keeps a spray droplet whose
        neighbors have flown apart from carrying a density near zero, which divides the artificial
        viscosity and the XSPH weight of every pair it joins. Below rho0 the pressure is zero, so
        the floor adds none while fluid spreads; fluid held at the floor F reads rho0 again once
        compressed to F of the volume it then has, however far it had spread, and presses back from
        there
    initialSurface : float | Callable | None
        Free-surface elevation the starting density is hydrostatic beneath [m], as a level or a
        function of x; None starts every particle at the reference density
    periodicWidth : float | None
        In 3D, the length of a periodic y axis on [0, periodicWidth) [m]: particles leaving one side
        come back on the other, and pairs across the seam see each other at their nearest image;
        None for no periodic axis
    densityDiffusion : str
        Diffusive term in the continuity equation (delta-SPH): 'none'; 'molteni', the term of
        Molteni and Colagrossi (2009); 'hydrostatic', the same term acting on the density less
        its hydrostatic part; or 'antuono', the same term less the projection of the two
        particles' renormalized density gradients on the pair, consistent up to a free surface
        for any density field (Antuono et al. 2010; `densityDiffusionRate`,
        `renormalizedDensityGradient`). It replaces the Shepard filter, so runs with it set
        `densityFilterInterval` to 0
    diffusionDelta : float
        The diffusive term's coefficient delta; 0.1 is the usual value
    particleShifting : bool
        Move each fluid particle a short way down its concentration gradient every step, along the
        free surface near it (`shiftingDisplacement`), so the particles stay evenly spread
    shiftingSpeed : str
        What sets the shift's size: 'reference', CFL Ma (2h)^2 for every particle (Sun et al. 2017),
        or 'local', A h |v_i| dt with A = 2 (Skillen et al. 2013), so water at rest does not shift
    shiftingMach : float
        Ma in the reference size, the flow's largest speed over c0: 0.1 when c0 is ten wave speeds
    shiftingAntiClumping : float
        R, the anti-clumping weight in grad C (`shiftingFields`): Sun et al.'s (2017) 0.2, or 0 for
        Lind et al.'s (2012) shift. With 0.2 and 'reference' shifting the gate's still tank fails at
        h = 3 and 2 spacings (rms 9.8e-3 and 3.6e-1 after 20 sqrt(d/g), the water below the surface
        shifted upward at a rate growing with depth, sinking beside the side walls); with 0 it
        passes (7.3e-4 and 1.2e-4). Why the weight drives that shift is not established
    wallPressure : str
        How boundary particles get their pressure: 'continuity', their density integrated from the
        continuity equation like the fluid's (Crespo et al. 2007); or 'extrapolated', taken each
        step from the fluid around them with the hydrostatic increment to the particle (Adami et
        al. 2012, `extrapolatedWallPressure`)
    negativePressure : bool
        Whether the fluid may carry tension. False clamps the Tait pressure at zero, as the
        Shepard-filtered scheme needs: there a free-surface particle's density reads low and its
        suction pulls particles into clumps. With the continuity density of delta-SPH the clamp
        leaves water near zero pressure, such as a steep crest, with nothing to pull a gap shut, and
        the near-surface particles drift apart. Boundary particles stay clamped either way
    continuityCorrection : bool
        Apply the kernel gradient correction (`correctionMatrices`) in the continuity equation, so
        a flow that stretches the water near a free surface, as under a steepening crest, does not
        read as compression there
    momentumCorrection : str
        'none', 'pairAverage' or 'reverse': the kernel gradient correction in the momentum
        equation, in a form that conserves momentum (`momentumMatrices`, `pairAccelerations`).
        Not on the compiled backend; the energy budget splits the uncorrected equation only. Not
        validated: at h = 2 spacings 'pairAverage' passes the gate's solitary wave (0.67 and 0.53
        percent lost at 32 and 64 particles per depth) and fails its still tank 60 times over, two
        cells growing that sink beside the side walls; 'reverse' fails both (roadmap item 10)
    wallModel : str
        'particles', walls of boundary particles in layers (Crespo et al. 2007) with
        `wallPressure`; or 'semiAnalytical', Ferrand et al.'s (2013) walls: one layer of vertex
        particles on the wall, and the wall segments' integrals of the kernel, gamma and grad gamma,
        from a boundary that carries them (`sphWalls.SemiAnalyticalTank`). The fluid's sums divide
        by gamma and the segments add their terms to the momentum and continuity equations
        (`_semiAnalyticalAccelerations`, `_semiAnalyticalDensityRate`). numpy backend, 2D, with
        the extrapolated wall pressure. Not validated: the gate's still tank at 30 particles per
        depth fails with every `wallGradient` (`validation/gpuSph/stillTank.py --walls
        semiAnalytical`, the limit rms 1e-3 sqrt(g d)), so the scheme keeps 'particles'
    wallGradient : str
        The pressure gradient beside semi-analytical walls, where gamma_a < 1: 'symmetric', Ferrand
        et al.'s eq. 28, which conserves momentum and leaves a force under uniform pressure as large
        as the discrete kernel sum's departure from grad gamma (about 0.01 / h beside a straight
        wall), so in the gate's still tank at 30 particles per depth the water circulates from the
        walls (rms 6.6e-3 sqrt(g d) at 40 sqrt(d/g), growing); 'difference', the same continuous
        gradient written on p_b - p_a and p_s - p_a,
        which gives none, and treats the empty side of a support truncated by the free surface as
        fluid at the particle's own pressure, so where a wall rises above the water the surface
        rows beside it lose a third to a half of their support and the still tank blows up within
        0.1 sqrt(d/g); or 'blended', the difference form weighted by how far the discrete kernel
        sum departs from grad gamma (`wallBlendLimits`), so the surface rows keep the symmetric form;
        in the gate's still tank at 30 particles per depth the band where the weight is partial,
        3 to 6 spacings under the surface beside a wall, drives a circulation sinking at the walls
        (rms 8.3e-3 sqrt(g d) at 5 sqrt(d/g), three times the symmetric form's)
    wallBlendLimits : tuple[float, float]
        For `wallGradient = 'blended'`: the departure |sum_b V_b grad w_ab - grad gamma_a| h below
        which a particle takes the difference form and above which the symmetric form, linear
        between. (0.02, 0.1) from the gate's still tank at rest at 30 particles per depth: at most
        0.018 beside the walls and in the corners, 0.11 the median of the second and third rows
        under the surface, 0.0005 in the interior
    momentumCorrectionAtWalls : bool
        True corrects every fluid particle. False gives each fluid particle with a boundary
        particle in its support the identity and a kernel sum of one, as the boundary takes, so
        a pair of them takes the uncorrected gradient: Schulze et al. (2025, section 3.3) set the
        matrix of "particles that have a boundary in their support" to the identity
    viscosityLimiter : bool
        Give the artificial viscosity each fluid pair's velocity difference less its linear part
        under a slope limiter (`limitedVelocityDifference`), so it damps the particles' noise and
        leaves a smooth flow's strain alone. Boundary pairs keep the whole difference
    turbulenceClosure : str
        'none', or 'deltaLes' for the delta-LES-SPH closure (Meringolo et al. 2019): an eddy
        viscosity on every fluid pair and a density diffusion coefficient per pair, both from each
        particle's strain rate (`closureCoefficients`, `closureViscosity`). It needs a diffusive
        term, whose `diffusionDelta` it replaces, and adds to `alphaViscosity`'s term
    kinematicViscosity : float | None
        The fluid's physical viscosity nu [m^2/s], carried on every fluid pair in Marrone et al.'s
        (2016) form (`closureViscosity` with zero eddy coefficients); None for none, except that the
        turbulence closure then takes water's (`constants.freshwaterKinematicViscosity`)
    wallFriction : bool
        No-slip walls: the physical viscosity between fluid and wall particles, the wall's velocity
        from `noSlipWallVelocities`. Needs a `kinematicViscosity` or the closure
    plateGap : float | None
        The distance between a tank's front and back walls [m], whose drag a 2D run then carries
        (`plateDrag.PlateDrag`); None leaves them out. Needs a `kinematicViscosity`
    backend : str
        'numpy', the array formulation of this module; 'compiled', the same equations compiled
        with numba and run across threads (`pysurf.sphCompiled`); or 'gpu', the same sums on Warp's
        preferred device, a CUDA GPU where present (`pysurf.sphGpu`). The compiled backend has the
        cubic spline kernel only

    '''

    domainMin: np.ndarray
    domainMax: np.ndarray
    particleSpacing: float = 0.005
    smoothingLengthRatio: float = 1.3
    referenceDensity: float = 1000.0
    gravity: np.ndarray = field(default_factory = lambda: np.array([0.0, -constants.gravity]))
    endTime: float = 3.0
    maxTimeStep: float = 1e-4
    outputInterval: float = 0.02
    dimensions: int = 2
    kernelType: str = 'cubicSpline'
    speedOfSound: float | None = None
    speedOfSoundFactor: float = 10.0
    alphaViscosity: float = 0.1
    boundaryViscosityFactor: float = 0.0
    xsphEpsilon: float = 0.5
    cflNumber: float = 0.25
    densityFilterInterval: int = 30
    densityFloor: float = 0.0
    initialSurface: object = None
    periodicWidth: float | None = None
    densityDiffusion: str = 'none'
    diffusionDelta: float = 0.1
    particleShifting: bool = False
    shiftingSpeed: str = 'reference'
    shiftingMach: float = 0.1
    shiftingAntiClumping: float = antiClumpingWeight
    wallPressure: str = 'continuity'
    negativePressure: bool = False
    continuityCorrection: bool = False
    wallModel: str = 'particles'
    wallGradient: str = 'symmetric'
    wallBlendLimits: tuple[float, float] = (0.02, 0.1)
    momentumCorrection: str = 'none'
    momentumCorrectionAtWalls: bool = True
    viscosityLimiter: bool = False
    turbulenceClosure: str = 'none'
    kinematicViscosity: float | None = None
    wallFriction: bool = False
    plateGap: float | None = None
    backend: str = 'numpy'

    @property
    def smoothingLength(self) -> float:
        '''Smoothing length h = ratio * spacing [m].'''
        return self.smoothingLengthRatio * self.particleSpacing

    @property
    def supportRadius(self) -> float:
        '''Kernel support radius 2h [m]; both kernels vanish beyond it.'''
        return 2.0 * self.smoothingLength

    @property
    def domainSize(self) -> np.ndarray:
        '''Domain extent along each axis [m].'''
        return np.asarray(self.domainMax) - np.asarray(self.domainMin)

    @classmethod
    def fromJson(cls, configPath: str) -> SimulationConfig:

        '''

        Load a configuration from the 'simulation', 'sph', 'fluid' and 'tank' sections of a JSON
        file.

        '''

        with open(configPath, 'r') as configFile:
            data = json.load(configFile)

        simSection = data.get('simulation', {})
        sphSection = data.get('sph', {})
        fluidSection = data.get('fluid', {})
        tankSection = data.get('tank', {})

        dimensions = simSection.get('dimensions', 2)
        gravityMagnitude = fluidSection.get('gravity', constants.gravity)
        gravityVector = np.zeros(dimensions)
        gravityVector[-1] = -gravityMagnitude

        tankWidth = tankSection.get('width', 0.5)
        tankHeight = tankSection.get('height', 0.3)
        if dimensions == 2:
            domainMax = np.array([tankWidth, tankHeight])
        else:
            domainMax = np.array([tankWidth, tankSection.get('depth', 0.2), tankHeight])

        return cls(
            domainMin = np.zeros(dimensions),
            domainMax = domainMax,
            particleSpacing = sphSection.get('particleSpacing', 0.005),
            smoothingLengthRatio = sphSection.get('smoothingLengthRatio', 1.3),
            referenceDensity = fluidSection.get('density', 1000.0),
            gravity = gravityVector,
            endTime = simSection.get('endTime', 3.0),
            maxTimeStep = sphSection.get('maxTimeStep', 1e-4),
            outputInterval = simSection.get('outputInterval', 0.02),
            dimensions = dimensions,
            kernelType = sphSection.get('kernelType', 'cubicSpline'),
        )

@dataclass
class SimulationState:

    '''

    Scalar diagnostics of one simulation instant.

    Parameters:
    -----------
    time : float
        Simulated time [s]
    step : int
        Steps taken
    dt : float
        Last time step [s]
    kineticEnergy, potentialEnergy : float
        Fluid energies [J], per unit depth [J/m] in 2D
    maxVelocity : float
        Largest fluid speed [m/s]
    maxDensityError : float
        Largest relative fluid density departure [-]; free-surface particles dominate it

    '''

    time: float
    step: int
    dt: float
    kineticEnergy: float
    potentialEnergy: float
    maxVelocity: float
    maxDensityError: float

    @property
    def totalEnergy(self) -> float:
        '''Kinetic plus potential energy [J], per unit depth [J/m] in 2D.'''
        return self.kineticEnergy + self.potentialEnergy

#----------------------------------------------------------------------#
# -- Equations -- #
#----------------------------------------------------------------------#

def speedOfSound(characteristicDepth: float, factor: float = 10.0, gravity: float = constants.gravity) -> float:

    '''

    Artificial speed of sound c0 = factor * sqrt(g H) [m/s].

    sqrt(g H) is the fastest long-wave speed a water depth H supports, and a free-surface flow's
    velocities scale with it. A factor of 10 puts the flow Mach number near 0.1, so density varies
    by about Ma^2 = 1 percent.

    '''

    return factor * math.sqrt(gravity * characteristicDepth)

def taitEquationOfState(density: np.ndarray, referenceDensity: float, soundSpeed: float,
                        exponent: float = taitExponent, clampNegative: bool = True) -> np.ndarray:

    '''

    Tait pressure p = B ((rho / rho0)^gamma - 1) with B = rho0 c0^2 / gamma [Pa].

    B is chosen so the slope dp/drho at rho0 is c0^2. Negative pressure is clamped to zero by
    default: a free-surface particle reads a low density because its kernel support is partly
    empty, and the suction that would produce pulls particles into clumps (tensile instability).

    '''

    stiffness = referenceDensity * soundSpeed**2 / exponent
    pressure = stiffness * ((np.asarray(density) / referenceDensity)**exponent - 1.0)

    return np.maximum(pressure, 0.0) if clampNegative else pressure

def taitDensity(pressure: np.ndarray, referenceDensity: float, soundSpeed: float,
                exponent: float = taitExponent) -> np.ndarray:

    '''The inverse of `taitEquationOfState`: the density that carries a pressure [kg/m^3].'''

    stiffness = referenceDensity * soundSpeed**2 / exponent

    return referenceDensity * (1.0 + np.asarray(pressure) / stiffness)**(1.0 / exponent)

def scatterAdd(target: np.ndarray, index: np.ndarray, values: np.ndarray) -> np.ndarray:

    '''

    Accumulate pair contributions into per-particle totals: target[index[k]] += values[k], with
    repeated indices summed. Returns the target, modified in place.

    Scalars go through np.add.at, which NumPy 2 runs on a fast path for 1D targets. Vectors go
    column by column through np.bincount: np.add.at into an (N, dim) array takes its slow
    general path, about seven times slower at SPH pair counts.

    '''

    if np.ndim(values) == 1:
        np.add.at(target, index, values)
    else:
        for column in range(values.shape[1]):
            target[:, column] += np.bincount(index, weights = values[:, column], minlength = target.shape[0])

    return target

def _pairMass(masses, index: np.ndarray):

    '''The mass of each pair member: an array, or the scalar itself when every particle has one mass.'''

    return masses[index] if np.ndim(masses) else masses

def summationDensity(masses: np.ndarray, i: np.ndarray, j: np.ndarray, kernelValues: np.ndarray,
                     selfKernel: float, count: int | None = None) -> np.ndarray:

    '''

    SPH density rho_i = sum_j m_j W_ij, the particle's own contribution included [kg/m^3].

    Parameters:
    -----------
    masses : np.ndarray | float
        Particle masses, or one mass shared by every particle
    i, j : np.ndarray
        Unique pair indices
    kernelValues : np.ndarray
        W for each pair
    selfKernel : float
        W(0, h), the particle's weight on itself
    count : int
        Number of particles, needed when `masses` is a scalar

    '''

    density = masses * selfKernel if np.ndim(masses) else np.full(count, masses * selfKernel)
    scatterAdd(density, i, _pairMass(masses, j) * kernelValues)
    scatterAdd(density, j, _pairMass(masses, i) * kernelValues)

    return density

def continuityRate(masses, velocities: np.ndarray, i: np.ndarray, j: np.ndarray,
                   kernelGradients: np.ndarray, count: int, active: np.ndarray | None = None,
                   corrections: np.ndarray | None = None) -> np.ndarray:

    '''

    The continuity equation in SPH form, d rho_i / dt = sum_j m_j (v_i - v_j) . grad W_ij [kg/(m^3 s)].

    v_ij . grad W_ij is the same for both members of a pair (both factors change sign), so each
    pair adds the same rate to i and j, weighted by the other's mass. A rigid translation has
    v_ij = 0 for every pair and leaves the density unchanged. Pairs outside the optional `active`
    mask add nothing: two solid particles sliding past each other, a piston past the bed, compress
    no water.

    With `corrections` (`correctionMatrices`), each member takes its own L grad W_ij, so the sum
    is exact for a linear velocity field wherever L applies, a free surface included.

    '''

    difference = velocities[i] - velocities[j]
    if corrections is None:
        rateI = rateJ = np.sum(difference * kernelGradients, axis = 1)
    else:
        rateI = np.einsum('pa,pab,pb->p', difference, corrections[i], kernelGradients)
        rateJ = np.einsum('pa,pab,pb->p', difference, corrections[j], kernelGradients)
    if active is not None:
        rateI, rateJ = np.where(active, rateI, 0.0), np.where(active, rateJ, 0.0)
    densityRate = np.zeros(count)
    scatterAdd(densityRate, i, _pairMass(masses, j) * rateI)
    scatterAdd(densityRate, j, _pairMass(masses, i) * rateJ)

    return densityRate

def correctionMatrices(masses, densities: np.ndarray, i: np.ndarray, j: np.ndarray, separation: np.ndarray,
                       kernelGradients: np.ndarray, isFluid: np.ndarray) -> np.ndarray:

    '''

    The kernel gradient correction of Bonet and Lok (1999), L_i = M_i^-1, with
    M_i = sum_j V_j (x_j - x_i) (x) grad_i W_ij and V_j = m_j / rho_j, shape (N, dim, dim).

    sum_j V_j (f_j - f_i) L_i grad_i W_ij is then exact for any linear f. M is the identity where
    the support is full. Within 2h of a free surface it loses the rows the missing neighbors would
    add, and loses more of its vertical row than its horizontal ones, so there the uncorrected
    continuity sum reads a divergence-free flow that stretches the water vertically as compression.
    L is the identity on the boundary and wherever det M falls below `correctionFloor` to the
    power of the dimensions, a particle with too few neighbors to set a gradient by.

    '''

    matrices = momentMatrices(masses, densities, i, j, separation, kernelGradients)
    dimensions = separation.shape[1]
    corrections = np.broadcast_to(np.eye(dimensions), matrices.shape).copy()
    applies = isFluid & (np.linalg.det(matrices) >= correctionFloor**dimensions)
    corrections[applies] = np.linalg.inv(matrices[applies])

    return corrections

def momentMatrices(masses, densities: np.ndarray, i: np.ndarray, j: np.ndarray, separation: np.ndarray,
                   kernelGradients: np.ndarray) -> np.ndarray:

    '''M_i = sum_j V_j (x_j - x_i) (x) grad_i W_ij, V_j = m_j / rho_j, for every particle, shape (N, dim, dim).'''

    count, dimensions = len(densities), separation.shape[1]
    volumes = (masses if np.ndim(masses) else np.full(count, float(masses))) / np.asarray(densities)
    # Both members of a pair add -(x_i - x_j) (x) grad_i W_ij, weighted by the other's volume
    outer = -separation[:, :, None] * kernelGradients[:, None, :]
    matrices = np.zeros((count, dimensions, dimensions))
    for a in range(dimensions):
        for b in range(dimensions):
            column = np.zeros(count)
            scatterAdd(column, i, volumes[j] * outer[:, a, b])
            scatterAdd(column, j, volumes[i] * outer[:, a, b])
            matrices[:, a, b] = column

    return matrices

def momentumMatrices(masses, densities: np.ndarray, i: np.ndarray, j: np.ndarray, separation: np.ndarray,
                     kernelGradients: np.ndarray, kernelValues: np.ndarray, selfValues: np.ndarray,
                     isFluid: np.ndarray, form: str, weighting: tuple = reverseWeighting,
                     atWalls: bool = True) -> tuple[np.ndarray, np.ndarray]:

    '''

    The per-particle matrices and kernel sums the corrected momentum equation takes
    (`pairAccelerations`).

    'pairAverage': each fluid particle's M_i (`momentMatrices`) and kernel sum
    w_i = sum_j V_j W_ij, its own term included, for B_ij = ((w_i + w_j) / 2) ((M_i + M_j) / 2)^-1
    (Zago et al. 2021, weighted as Schulze et al. 2025 do). w falls below one where the support
    thins, at a free surface, and fades the correction there.

    'reverse': each fluid particle's B~_i = (D^beta L_i + alpha I) / (alpha + D^beta), D = det M_i,
    L_i = M_i^-1 where D >= `correctionFloor`^dims and the identity elsewhere (`correctionMatrices`),
    for Zhang, Adams and Hu's (2024) reverse form weighted toward the identity as Ren et al.
    (2023) do (`reverseWeighting`). Where the support is full and even, B~ = L = I.

    Boundary particles take the identity and a kernel sum of one: the walls keep the uncorrected
    gradient's share of a pair. Without `atWalls`, so do the fluid particles with a boundary
    particle in their support (W_ij > 0), as Schulze et al. (2025) leave them uncorrected.

    Parameters:
    -----------
    kernelValues : np.ndarray
        W_ij for each pair
    selfValues : np.ndarray
        W(0, h_i) for each particle, its own term in w_i
    form : str
        'pairAverage' or 'reverse'
    weighting : tuple
        (alpha, beta) of the reverse form's weighting
    atWalls : bool
        Correct the fluid particles with a boundary particle in their support; False gives them
        the identity and a kernel sum of one

    Returns:
    --------
    tuple[np.ndarray, np.ndarray] : the matrices, shape (N, dim, dim), and the kernel sums, shape (N,)

    '''

    if form not in ('pairAverage', 'reverse'):
        raise ValueError(f"Momentum correction '{form}' is not 'pairAverage' or 'reverse'.")
    count, dimensions = len(densities), separation.shape[1]
    volumes = (masses if np.ndim(masses) else np.full(count, float(masses))) / np.asarray(densities)
    sums = volumes * selfValues
    scatterAdd(sums, i, volumes[j] * kernelValues)
    scatterAdd(sums, j, volumes[i] * kernelValues)
    moments = momentMatrices(masses, densities, i, j, separation, kernelGradients)
    identity = np.broadcast_to(np.eye(dimensions), moments.shape)
    corrected = np.asarray(isFluid, dtype = bool).copy()
    if not atWalls:
        # A fluid particle with a boundary particle inside its support is treated as the boundary is
        inSupport = np.asarray(kernelValues) > 0.0
        corrected[i[inSupport & ~isFluid[j]]] = False
        corrected[j[inSupport & ~isFluid[i]]] = False
    if form == 'pairAverage':
        matrices = np.where(corrected[:, None, None], moments, identity)
    else:
        alpha, beta = weighting
        determinants = np.linalg.det(moments)
        corrections = identity.copy()
        applies = corrected & (determinants >= correctionFloor**dimensions)
        corrections[applies] = np.linalg.inv(moments[applies])
        weight = np.maximum(determinants, 0.0)**beta
        matrices = (weight[:, None, None] * corrections + alpha * identity) / (alpha + weight)[:, None, None]
        matrices[~corrected] = identity[~corrected]
    sums = np.where(corrected, sums, 1.0)

    return matrices, sums

def pairMatrices(matrices: np.ndarray, sums: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray:

    '''

    The pair average's B_ij = ((w_i + w_j) / 2) ((M_i + M_j) / 2)^-1 for each pair, the identity
    where det((M_i + M_j) / 2) < `correctionFloor`^dims (`momentumMatrices`), shape (pairs, dim, dim).

    '''

    dimensions = matrices.shape[1]
    mean = 0.5 * (matrices[i] + matrices[j])
    result = np.broadcast_to(np.eye(dimensions), mean.shape).copy()
    applies = np.linalg.det(mean) >= correctionFloor**dimensions
    result[applies] = (0.5 * (sums[i] + sums[j]))[applies, None, None] * np.linalg.inv(mean[applies])

    return result

def renormalizedDensityGradient(masses, densities: np.ndarray, i: np.ndarray, j: np.ndarray, kernelGradients: np.ndarray,
                                corrections: np.ndarray, isFluid: np.ndarray) -> np.ndarray:

    '''

    Each fluid particle's density gradient corrected by its L (`correctionMatrices`),
    grad rho_i = sum_j V_j (rho_j - rho_i) L_i grad_i W_ij with V_j = m_j / rho_j, over every
    neighbor, boundary particles included [kg/m^4], shape (N, dim); zero on the boundary.

    Wherever L applies the sum is exact for a linear density field, a free surface included, since
    L is built from the same neighbors. A boundary particle whose pressure is extrapolated from the
    water (`extrapolatedWallPressure`) carries the hydrostatic density of its depth when the water
    is at rest, so the gradient stays exact beside the walls too.

    '''

    count = len(densities)
    volumes = (masses if np.ndim(masses) else np.full(count, float(masses))) / np.asarray(densities)
    difference = densities[j] - densities[i]
    gradients = np.zeros((count, kernelGradients.shape[1]))
    # grad_j W_ji = -grad_i W_ij, and rho_i - rho_j = -difference, so j's share takes the same sign
    np.add.at(gradients, i, (volumes[j] * difference)[:, None] * np.einsum('pab,pb->pa', corrections[i], kernelGradients))
    np.add.at(gradients, j, (volumes[i] * difference)[:, None] * np.einsum('pab,pb->pa', corrections[j], kernelGradients))
    gradients[~isFluid] = 0.0

    return gradients

def hydrostaticDensityDifference(verticalSeparation: np.ndarray, meanDensity: np.ndarray, referenceDensity: float,
                                 soundSpeed: float, gravity: float, exponent: float = taitExponent) -> np.ndarray:

    '''

    The density difference rho_j - rho_i that water at rest holds between two particles z_i - z_j
    apart vertically [kg/m^3].

    At rest dp/dz = -rho g, and the Tait equation's local sound speed is c^2 = dp/drho =
    c0^2 (rho / rho0)^(gamma - 1), so drho/dz = -rho g / c^2. Taken at the pair's mean density, the
    difference is rho0 (g / c0^2) (z_i - z_j) (rho_bar / rho0)^(2 - gamma), exact to second order in
    the separation.

    '''

    ratio = np.asarray(meanDensity) / referenceDensity

    return referenceDensity * gravity / soundSpeed**2 * np.asarray(verticalSeparation) * ratio**(2.0 - exponent)

def densityDiffusionRate(masses, densities: np.ndarray, i: np.ndarray, j: np.ndarray, separation: np.ndarray,
                         distance: np.ndarray, kernelGradients: np.ndarray, count: int, smoothingLength: float,
                         soundSpeed: float, delta: float | np.ndarray, referenceDensity: float, gravity: float | None = None,
                         active: np.ndarray | None = None, gradients: np.ndarray | None = None,
                         upward: np.ndarray | None = None) -> np.ndarray:

    '''

    The delta-SPH diffusive term of the continuity equation [kg/(m^3 s)]:

        D_i = delta h c0 sum_j 2 (rho_j - rho_i - rho^E_ji) (-r_ij . grad W_ij) / (r_ij^2 + 0.01 h^2) V_j

    with r_ij = r_i - r_j and V_j = m_j / rho_j. -r_ij . grad W_ij = -r dW/dr is positive, so each
    pair moves the two densities toward each other: a Laplacian of the density, which damps the
    high-wavenumber pressure noise of weakly compressible SPH (Molteni & Colagrossi 2009).
    rho^E_ji is the part of the pair's difference the term leaves alone:

        none        rho^E_ji = 0, Molteni and Colagrossi's term. It is not consistent with water at
                    rest: next to the free surface and the bed the kernel support is incomplete,
                    its Laplacian of the hydrostatic density is not zero, and it drives a flow in
                    still water (Antuono et al. 2010).
        gravity     the hydrostatic part of the difference (`hydrostaticDensityDifference`), the
                    subtraction of Fourtakas et al. (2019) taken at the local sound speed. Water at
                    rest is left alone; any other density field near a free surface is not, and the
                    form's Laplacian still grows like 1/h there.
        gradients   1/2 (grad rho_i + grad rho_j) . (r_j - r_i), from the renormalized gradients
                    (`renormalizedDensityGradient`): Antuono et al.'s (2010) eq. 22, the term of
                    delta-SPH (Marrone et al. 2011). Any linear density field is left alone wherever
                    the gradients are exact, a free surface included, and the term converges to
                    the Laplacian up to it.

    Parameters:
    -----------
    masses : np.ndarray | float
        Particle masses, or one shared mass [kg]
    densities : np.ndarray
        Particle densities [kg/m^3]
    i, j : np.ndarray
        Unique pair indices
    separation, distance : np.ndarray
        r_i - r_j and its length for each pair [m]
    kernelGradients : np.ndarray
        grad W_ij for each pair, shape (pairs, dim)
    count : int
        Number of particles
    smoothingLength : float | np.ndarray
        h [m], or each pair's h_ij
    soundSpeed, referenceDensity : float
        c0 [m/s] and rho0 [kg/m^3]
    delta : float | np.ndarray
        The coefficient delta, or each pair's (the delta-LES-SPH closure's delta_ij)
    gravity : float | None
        Gravity's magnitude along the last axis [m/s^2] for the hydrostatic subtraction; None for
        Molteni and Colagrossi's term
    active : np.ndarray | None
        Pairs that diffuse; the solver passes fluid-fluid pairs
    gradients : np.ndarray | None
        Each particle's renormalized density gradient (N, dim) [kg/m^4] for Antuono et al.'s
        subtraction; not with `gravity`
    upward : np.ndarray | None
        The unit vector against gravity, shape (dim,), that the hydrostatic subtraction measures
        height along, for a rolling tank (`pysurf.rollingTank`); None for the last axis

    '''

    if gravity is not None and gradients is not None:
        raise ValueError('The hydrostatic and the gradient subtractions are alternatives; give one.')
    if active is not None:
        i, j = i[active], j[active]
        separation, distance, kernelGradients = separation[active], distance[active], kernelGradients[active]
        if np.ndim(smoothingLength):
            smoothingLength = smoothingLength[active]
        if np.ndim(delta):
            delta = delta[active]
    difference = densities[j] - densities[i]
    if gravity is not None:
        height = separation[:, -1] if upward is None else separation @ np.asarray(upward, dtype = float)
        difference = difference - hydrostaticDensityDifference(height, 0.5 * (densities[i] + densities[j]),
                                                               referenceDensity, soundSpeed, gravity)
    elif gradients is not None:
        # r_j - r_i = -separation
        difference = difference + 0.5 * np.sum((gradients[i] + gradients[j]) * separation, axis = 1)
    outward = -np.sum(separation * kernelGradients, axis = 1)
    weight = 2.0 * delta * smoothingLength * soundSpeed * difference * outward \
        / (distance**2 + viscositySoftening * smoothingLength**2)
    volumes = (masses if np.ndim(masses) else np.full(count, masses)) / densities
    rate = np.zeros(count)
    scatterAdd(rate, i, volumes[j] * weight)
    scatterAdd(rate, j, -volumes[i] * weight)

    return rate

def shiftingFields(masses, densities: np.ndarray, i: np.ndarray, j: np.ndarray, separation: np.ndarray,
                   kernelValues: np.ndarray, kernelGradients: np.ndarray, count: int, spacingKernel: float,
                   antiClumping: float = antiClumpingWeight) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:

    '''

    The particle concentration's gradient, with and without the anti-clumping weight, the position
    divergence and the density gradient, over every pair, boundary particles included so a wall is
    not a surface.

        grad C_i    = sum_j V_j [1 + R (W_ij / W(dx))^n] grad W_ij      (R = 0.2 by default, n = 4)
        grad C0_i   = sum_j V_j grad W_ij
        div r_i     = -sum_j V_j r_ij . grad W_ij
        grad rho_i  = sum_j (rho_j - rho_i) V_j grad W_ij

    The anti-clumping weight (Monaghan 2000; Sun et al. 2017) grows as two particles close on each
    other, so the shift parts pairs before they clump. grad C0 points into the water at a free
    surface, and -grad C0 / |grad C0| is the surface's outward normal. div r is the dimension
    inside the water and falls toward half of it on a free surface. The density gradient carries
    each particle's density with its shift (`shiftingDisplacement`).

    Parameters:
    -----------
    masses : np.ndarray | float
        Particle masses, or one shared mass [kg]
    densities : np.ndarray
        Particle densities [kg/m^3]
    i, j : np.ndarray
        Unique pair indices
    separation : np.ndarray
        r_i - r_j for each pair [m]
    kernelValues, kernelGradients : np.ndarray
        W and grad W_ij for each pair
    count : int
        Number of particles
    spacingKernel : float
        W at the particle spacing, W(dx)
    antiClumping : float
        R, the anti-clumping weight: Sun et al.'s 0.2, or 0 for Lind et al.'s shift
        (`SimulationConfig.shiftingAntiClumping`)

    Returns:
    --------
    tuple : grad C and grad C0, shape (count, dim) [1/m], div r, shape (count,) [-], and grad rho,
        shape (count, dim) [kg/m^4]

    '''

    volumes = (masses if np.ndim(masses) else np.full(count, masses)) / densities
    weight = 1.0 + antiClumping * (kernelValues / spacingKernel)**antiClumpingPower
    dimensions = separation.shape[1]
    gradient, plain = np.zeros((count, dimensions)), np.zeros((count, dimensions))
    scatterAdd(gradient, i, (volumes[j] * weight)[:, None] * kernelGradients)
    scatterAdd(gradient, j, -(volumes[i] * weight)[:, None] * kernelGradients)
    scatterAdd(plain, i, volumes[j][:, None] * kernelGradients)
    scatterAdd(plain, j, -volumes[i][:, None] * kernelGradients)
    term = -np.sum(separation * kernelGradients, axis = 1)
    divergence = np.zeros(count)
    scatterAdd(divergence, i, volumes[j] * term)
    scatterAdd(divergence, j, volumes[i] * term)
    # (rho_j - rho_i) grad_i W_ij for i, and (rho_i - rho_j) grad_j W_ji = the same for j
    difference = (densities[j] - densities[i])[:, None] * kernelGradients
    densityGradient = np.zeros((count, dimensions))
    scatterAdd(densityGradient, i, volumes[j][:, None] * difference)
    scatterAdd(densityGradient, j, volumes[i][:, None] * difference)

    return gradient, plain, divergence, densityGradient

def freeSurface(plain: np.ndarray, divergence: np.ndarray, isFluid: np.ndarray, smoothingLength: float,
                kernelType: str = 'cubicSpline') -> np.ndarray:

    '''

    The fluid particles on the free surface: div r below 1.5 in 2D or 2.4 in 3D, or a lopsided
    support, h |grad C0| above the kernel's threshold, 0.3 for the cubic spline and 0.4 for the
    Wendland C2 (see `freeSurfaceLopsidedness`).

    '''

    lopsided = smoothingLength * np.linalg.norm(plain, axis = 1) > freeSurfaceLopsidedness[kernelType]

    return isFluid & ((divergence < freeSurfaceDivergence[plain.shape[1]]) | lopsided)

def shiftingDisplacement(gradient: np.ndarray, plain: np.ndarray, divergence: np.ndarray, densityGradient: np.ndarray,
                         i: np.ndarray, j: np.ndarray, kernelValues: np.ndarray, isFluid: np.ndarray, size: float,
                         smoothingLength: float, kernelType: str = 'cubicSpline') -> tuple[np.ndarray, np.ndarray]:

    '''

    The shift of each particle this step, after Lind et al. (2012) [m]: delta r_i = -size grad C_i,
    and the density change that carries with it. The size is CFL Ma (2h)^2, CFL the step's acoustic
    Courant number c0 dt / h, the same for every particle (Sun et al. 2017), or A h |v_i| dt with
    A = 2, each particle's own (Skillen et al. 2013).

    Down the concentration gradient particles move from crowded to sparse regions. At a free surface
    that gradient points into the water, and the shift would carry particles out of it, so:

        on the free surface (`freeSurface`)                         no shift
        with a surface particle within the support and a
            strong gradient, h |grad C| above 0.03                  no shift
        with a surface particle within the support otherwise        the shift along the surface,
                                                                    (I - n n) delta r
        elsewhere                                                   the full shift

    The surface's outward normal at a surface particle is -grad C0 / |grad C0|, and next to it n is
    the kernel-weighted mean of the surface normals within the support. A particle's own gradient
    would not do there: two layers down it is the particles' disorder, and a projection across it
    drops a random component of the shift. One layer down the gradient is the surface's, strong
    (`surfaceGradient`) and outward, a shift of 0.009 spacings a step in a 15 ppd tank, so any error
    in n leaks it along the surface: the dry wall particles above a tank's waterline tilt n by a
    few degrees at the corner, and a tilt of 2.6 degrees moves those particles toward the wall by
    4e-4 of a spacing every step. Those particles do not shift.

    Boundary particles do not shift. A shifted particle takes the density at its new position,
    rho_i + delta r_i . grad rho_i, the first-order Taylor correction of Lind et al. (2012) and
    Skillen et al. (2013), and the velocity there (`shiftedVelocityChange`).

    Parameters:
    -----------
    gradient, plain, divergence, densityGradient : np.ndarray
        grad C, grad C0, div r and grad rho (`shiftingFields`)
    i, j : np.ndarray
        Unique pair indices
    kernelValues : np.ndarray
        W for each pair
    isFluid : np.ndarray
        True for fluid particles
    size : float | np.ndarray
        The shift's size, one for every particle or each particle's own [m^2]
    smoothingLength : float
        h [m]
    kernelType : str
        'cubicSpline' or 'wendlandC2', for the free surface's lopsidedness threshold

    Returns:
    --------
    tuple : the shifts, shape (count, dim) [m], and the density changes, shape (count,) [kg/m^3]

    '''

    surface = freeSurface(plain, divergence, isFluid, smoothingLength, kernelType)
    length = np.linalg.norm(plain, axis = 1)
    surfaceNormal = np.zeros_like(plain)
    surfaceNormal[surface] = -plain[surface] / length[surface, None]
    # Each particle's kernel-weighted sum of its surface neighbors' normals
    normal = np.zeros_like(plain)
    scatterAdd(normal, i, kernelValues[:, None] * surfaceNormal[j])
    scatterAdd(normal, j, kernelValues[:, None] * surfaceNormal[i])
    vicinity = np.zeros(len(isFluid), dtype = bool)
    vicinity[i[surface[j]]] = True
    vicinity[j[surface[i]]] = True
    weight = np.linalg.norm(normal, axis = 1)
    normal = np.divide(normal, weight[:, None], out = np.zeros_like(normal), where = weight[:, None] > 0.0)
    shift = -np.reshape(size, (-1, 1)) * gradient
    shift[vicinity] -= np.sum(shift[vicinity] * normal[vicinity], axis = 1)[:, None] * normal[vicinity]
    strong = vicinity & (smoothingLength * np.linalg.norm(gradient, axis = 1) > surfaceGradient)
    shift[surface | strong | ~isFluid] = 0.0

    return shift, np.sum(shift * densityGradient, axis = 1)

def shiftedVelocityChange(masses, densities: np.ndarray, velocities: np.ndarray, i: np.ndarray, j: np.ndarray,
                          kernelGradients: np.ndarray, shift: np.ndarray, active: np.ndarray) -> np.ndarray:

    '''

    The velocity a shifted particle takes at its new position, to first order [m/s]:

        delta v_i = (delta r_i . grad) v_i = sum_j V_j (v_j - v_i) (grad W_ij . delta r_i)

    over fluid pairs, so a wall's resting particles do not drag the velocity there. A shift moves a
    particle across the flow; without this it carries its old velocity to where the flow is
    different, which diffuses momentum: in the GPU roadmap's phase 1, before the 'deltaSph' scheme
    settled and with Sun et al.'s anti-clumping weight, the reference-sized shift without it took
    26 percent off a solitary wave's height over 30 depths at 32 particles per depth, against 10
    percent with no shifting.

    Parameters:
    -----------
    masses : np.ndarray | float
        Particle masses, or one shared mass [kg]
    densities, velocities : np.ndarray
        Particle densities [kg/m^3] and velocities [m/s]
    i, j : np.ndarray
        Unique pair indices
    kernelGradients : np.ndarray
        grad W_ij for each pair
    shift : np.ndarray
        This step's shifts, shape (count, dim) [m]
    active : np.ndarray
        Pairs that carry velocity: the solver passes fluid-fluid pairs

    '''

    count = len(densities)
    i, j, gradients = i[active], j[active], kernelGradients[active]
    volumes = (masses if np.ndim(masses) else np.full(count, masses)) / densities
    difference = velocities[j] - velocities[i]
    change = np.zeros_like(velocities)
    scatterAdd(change, i, (volumes[j] * np.sum(gradients * shift[i], axis = 1))[:, None] * difference)
    scatterAdd(change, j, (volumes[i] * np.sum(gradients * shift[j], axis = 1))[:, None] * difference)

    return change

def shepardDensity(masses, densities: np.ndarray, i: np.ndarray, j: np.ndarray, kernelValues: np.ndarray,
                   selfKernel: float) -> np.ndarray:

    '''

    The Shepard-filtered density rho_i = sum_j m_j W_ij / sum_j (m_j / rho_j) W_ij [kg/m^3].

    The denominator is the SPH interpolant of one, so the ratio is a kernel average of the density
    corrected for an incomplete support: a uniform density comes back unchanged, at the free
    surface as well as inside the fluid.

    '''

    count = len(densities)
    numerator = summationDensity(masses, i, j, kernelValues, selfKernel, count)
    volume = (masses if np.ndim(masses) else np.full(count, masses)) / densities
    denominator = volume * selfKernel
    scatterAdd(denominator, i, volume[j] * kernelValues)
    scatterAdd(denominator, j, volume[i] * kernelValues)

    return numerator / denominator

def extrapolatedWallPressure(densities: np.ndarray, pressures: np.ndarray, i: np.ndarray, j: np.ndarray,
                             separation: np.ndarray, kernelValues: np.ndarray, isFluid: np.ndarray,
                             gravity: np.ndarray, floor: np.ndarray | None = None) -> np.ndarray:

    '''

    Each boundary particle's pressure from the fluid around it (Adami et al. 2012, eq. 27) [Pa]:

        p_w = (sum_f p_f W_wf + g . sum_f rho_f r_wf W_wf) / sum_f W_wf,   r_wf = r_w - r_f

    The first sum is the kernel average of the fluid's pressure; the second carries each fluid
    particle's pressure down to the wall particle through the hydrostatic increment, so a fluid at
    rest gives every wall particle its own hydrostatic pressure, however one-sided its support.
    Integrated from the continuity equation instead, a wall particle's density sees only the fluid
    on one side of it and never the flow's compensating vertical divergence: under a passing wave
    the inner layers keep the still-water pressure, and the fluid next to the bed loses the
    horizontal pressure gradient that drives it. Negative pressures are clamped to zero, as the
    fluid's are, and a boundary particle with no fluid neighbor gets zero. The fluid entries are
    returned as given.

    Parameters:
    -----------
    densities, pressures : np.ndarray
        Every particle's density [kg/m^3] and pressure [Pa], shape (N,)
    i, j : np.ndarray
        Pair indices, each pair once
    separation : np.ndarray
        r_i - r_j for each pair, shape (P, dim) [m]
    kernelValues : np.ndarray
        W_ij for each pair, shape (P,) [1/m^dim]
    isFluid : np.ndarray
        Fluid mask, shape (N,)
    gravity : np.ndarray
        Body acceleration less the wall's own acceleration, shape (dim,), or each particle's, shape
        (N, dim), as a rolling tank's walls take it (`pysurf.rollingTank`) [m/s^2]
    floor : np.ndarray, optional
        The pressure on the surface above each particle, shape (N,) [Pa], which takes zero's place as
        the least a wall carries (`pysurf.surfacePressure`)

    Returns:
    --------
    np.ndarray : the pressures with the boundary entries replaced, shape (N,) [Pa]

    '''

    count = len(pressures)
    # Pairs of a wall particle and a fluid particle, oriented wall first
    wallFirst = ~isFluid[i] & isFluid[j]
    fluidFirst = isFluid[i] & ~isFluid[j]
    wall = np.concatenate([i[wallFirst], j[fluidFirst]])
    water = np.concatenate([j[wallFirst], i[fluidFirst]])
    toWall = np.concatenate([separation[wallFirst], -separation[fluidFirst]])
    weights = np.concatenate([kernelValues[wallFirst], kernelValues[fluidFirst]])

    gravity = np.asarray(gravity, dtype = float)
    along = toWall @ gravity if gravity.ndim == 1 else np.sum(toWall * gravity[wall], axis = 1)
    weight = np.zeros(count)
    total = np.zeros(count)
    scatterAdd(weight, wall, weights)
    scatterAdd(total, wall, weights * (pressures[water] + densities[water] * along))

    result = pressures.copy()
    boundary = ~isFluid
    reached = boundary & (weight > 0.0)
    result[boundary] = 0.0
    result[reached] = np.maximum(total[reached] / weight[reached], 0.0 if floor is None else floor[reached])

    return result

def noSlipWallVelocities(velocities: np.ndarray, i: np.ndarray, j: np.ndarray, kernelValues: np.ndarray,
                         isFluid: np.ndarray) -> np.ndarray:

    '''

    Each boundary particle's velocity for the viscous term of a no-slip wall (Adami et al. 2012,
    eqs. 22 and 23) [m/s]:

        v_w = 2 v_wall - sum_f v_f W_wf / sum_f W_wf

    the reflection of the fluid's kernel average about the wall's own velocity, so that the two meet
    near it at the face. A boundary particle with no fluid neighbor keeps the wall's velocity. The
    fluid entries are returned as given; the continuity equation keeps the wall's own velocity.

    Parameters:
    -----------
    velocities : np.ndarray
        Every particle's velocity, the boundary's being the wall's own, shape (N, dim) [m/s]
    i, j : np.ndarray
        Pair indices, each pair once
    kernelValues : np.ndarray
        W_ij for each pair, shape (P,) [1/m^dim]
    isFluid : np.ndarray
        Fluid mask, shape (N,)

    '''

    wallFirst = ~isFluid[i] & isFluid[j]
    fluidFirst = isFluid[i] & ~isFluid[j]
    wall = np.concatenate([i[wallFirst], j[fluidFirst]])
    water = np.concatenate([j[wallFirst], i[fluidFirst]])
    weights = np.concatenate([kernelValues[wallFirst], kernelValues[fluidFirst]])
    weight = np.zeros(len(velocities))
    total = np.zeros_like(velocities, dtype = float)
    scatterAdd(weight, wall, weights)
    scatterAdd(total, wall, weights[:, None] * velocities[water])

    result = np.array(velocities, dtype = float)
    reached = ~isFluid & (weight > 0.0)
    result[reached] = 2.0 * velocities[reached] - total[reached] / weight[reached, None]

    return result

def probedWallPressure(points: np.ndarray, positions: np.ndarray, densities: np.ndarray, pressures: np.ndarray,
                       masses: np.ndarray | float, isFluid: np.ndarray, kernel: SphKernel, smoothingLength: float,
                       body: np.ndarray) -> tuple[np.ndarray, np.ndarray]:

    '''

    The pressure at points on a wall's face, read from the fluid as the extrapolated wall pressure
    is (`extrapolatedWallPressure`), and how much fluid each point's support holds:

        p(x) = sum_f (p_f + rho_f g . (x - r_f)) W(x - r_f) / sum_f W(x - r_f),   V(x) = sum_f (m_f / rho_f) W(x - r_f)

    V is about 1/2 at a point on a flat wall under water and falls to zero as the water leaves, so
    a reader can tell a wet probe from one that a stray particle reaches. A point no fluid reaches
    reads zero pressure; negative pressures are kept, as a reading.

    Parameters:
    -----------
    points : np.ndarray
        The probe points, shape (M, dim) [m]
    positions, densities, pressures : np.ndarray
        Every particle's position (N, dim) [m], density [kg/m^3] and pressure [Pa]
    masses : np.ndarray | float
        Every particle's mass, or one shared mass [kg]
    isFluid : np.ndarray
        Fluid mask, shape (N,)
    kernel : SphKernel
        The run's kernel
    smoothingLength : float
        h [m]
    body : np.ndarray
        The body force the walls feel at each point, shape (M, dim), or one for all, shape (dim,)
        [m/s^2]

    Returns:
    --------
    tuple : pressures (M,) [Pa], fluid volume sums V (M,) [-]

    '''

    points = np.atleast_2d(np.asarray(points, dtype = float))
    fluid = np.flatnonzero(isFluid)
    tree = cKDTree(positions[fluid])
    body = np.broadcast_to(np.asarray(body, dtype = float), points.shape)
    masses = np.broadcast_to(np.asarray(masses, dtype = float), (len(positions),))
    result, volumes = np.zeros(len(points)), np.zeros(len(points))
    for index, (point, force) in enumerate(zip(points, body)):
        found = fluid[tree.query_ball_point(point, 2.0 * smoothingLength)]
        if found.size == 0:
            continue
        toPoint = point - positions[found]
        weights = kernel.evaluateBatch(np.linalg.norm(toPoint, axis = 1), smoothingLength)
        weight = float(np.sum(weights))
        volumes[index] = float(np.sum(weights * masses[found] / densities[found]))
        if weight > 0.0:
            result[index] = float(np.sum(weights * (pressures[found] + densities[found] * (toPoint @ force)))) / weight

    return result, volumes

def hydrostaticDensity(depthBelowSurface: np.ndarray, referenceDensity: float, soundSpeed: float,
                       gravity: float = constants.gravity) -> np.ndarray:

    '''

    The density that carries hydrostatic pressure rho0 g z at a depth z below the free surface,
    through the inverse Tait equation [kg/m^3]. Depths above the surface give the reference density.

    '''

    pressure = referenceDensity * gravity * np.maximum(np.asarray(depthBelowSurface, dtype = float), 0.0)

    return taitDensity(pressure, referenceDensity, soundSpeed)

def artificialViscosity(relativeVelocity: np.ndarray, separation: np.ndarray, distance: np.ndarray,
                        meanDensity: np.ndarray, smoothingLength: float, soundSpeed: float,
                        alpha: float, reconstructed: np.ndarray | None = None) -> np.ndarray:

    '''

    Monaghan's artificial viscosity term Pi_ij for each pair [m^5/(kg s^2)].

    Pi_ij = -alpha c0 mu_ij / rho_bar for approaching pairs (v_ij . r_ij < 0) and zero for
    separating ones, with mu_ij = h v_ij . r_ij / (r_ij^2 + 0.01 h^2). It is positive when
    particles approach, so it adds a repulsion that damps the approach, and it conserves linear
    and angular momentum because it acts along r_ij.

    With `reconstructed`, each pair's velocity difference less its linear part
    (`limitedVelocityDifference`), mu_ij takes that difference, and the term acts where both it and
    v_ij approach. Requiring both keeps every pair's dissipation, Pi_ij v_ij . grad W_ij, from
    going negative: the term never feeds energy into the flow.

    '''

    approach = np.sum(relativeVelocity * separation, axis = 1)
    acting = approach < 0.0
    if reconstructed is not None:
        approach = np.sum(reconstructed * separation, axis = 1)
        acting &= approach < 0.0
    mu = smoothingLength * approach / (distance**2 + viscositySoftening * smoothingLength**2)

    return np.where(acting, -alpha * soundSpeed * mu / meanDensity, 0.0)

def velocityGradients(masses, densities: np.ndarray, velocities: np.ndarray, i: np.ndarray, j: np.ndarray,
                      separation: np.ndarray, kernelGradients: np.ndarray, isFluid: np.ndarray) -> np.ndarray:

    '''

    Each fluid particle's velocity gradient G_i, G_ab = dv_a / dx_b, from its fluid neighbors
    [1/s], shape (N, dim, dim).

    G_i = S_i M_i^-1, with S_i = sum_j V_j (v_j - v_i) (x) grad_i W_ij and M_i = sum_j V_j
    (x_j - x_i) (x) grad_i W_ij, V_j = m_j / rho_j: for a linear field v = G x, S_i = G M_i, so the
    gradient is exact wherever M can be inverted, beside a free surface too. Only fluid neighbors
    count, so a resting wall does not read as shear next to it. G is zero on the boundary and
    wherever det M falls below `correctionFloor` to the power of the dimensions.

    '''

    count, dimensions = len(densities), separation.shape[1]
    volumes = (masses if np.ndim(masses) else np.full(count, float(masses))) / np.asarray(densities)
    fluidPairs = isFluid[i] & isFluid[j]
    i, j = i[fluidPairs], j[fluidPairs]
    gradient = kernelGradients[fluidPairs]
    # Both members of a pair add the same outer products, each weighted by the other's volume:
    # (v_i - v_j) (x) grad_j W_ji = (v_j - v_i) (x) grad_i W_ij, and likewise for the separation
    rise = (velocities[j] - velocities[i])[:, :, None] * gradient[:, None, :]
    offset = -separation[fluidPairs][:, :, None] * gradient[:, None, :]
    sums = np.zeros((count, dimensions, dimensions))
    matrices = np.zeros((count, dimensions, dimensions))
    for a in range(dimensions):
        for b in range(dimensions):
            for target, outer in ((sums, rise), (matrices, offset)):
                column = np.zeros(count)
                scatterAdd(column, i, volumes[j] * outer[:, a, b])
                scatterAdd(column, j, volumes[i] * outer[:, a, b])
                target[:, a, b] = column

    gradients = np.zeros((count, dimensions, dimensions))
    applies = isFluid & (np.linalg.det(matrices) >= correctionFloor**dimensions)
    gradients[applies] = sums[applies] @ np.linalg.inv(matrices[applies])

    return gradients

def limitedVelocityDifference(relativeVelocity: np.ndarray, separation: np.ndarray, distance: np.ndarray,
                              smoothingLength, gradientsI: np.ndarray, gradientsJ: np.ndarray) -> np.ndarray:

    '''

    Each pair's velocity difference less its linear part under a slope limiter [m/s]: v_ij -
    (phi_ij / 2) (G_i + G_j) r_ij, the difference of the two particles' velocities reconstructed
    to the pair's midpoint (Frontiere et al. 2017; Rosswog 2020).

    phi_ij = max(0, min(1, 4 A / (1 + A)^2)), A = (r . G_i r) / (r . G_j r), MAGMA2's limiter: one
    where the two gradients agree along the pair, falling to zero as they part and where they
    disagree in sign, as at a crest where the strain turns over, so there the term sees the whole
    v_ij. It is symmetric in i and j (A becomes 1 / A), so the term stays antisymmetric and
    conserves momentum. Pairs closer than `limiterCloseDistance` h fade the reconstruction out.

    Parameters:
    -----------
    relativeVelocity, separation : np.ndarray
        v_i - v_j and x_i - x_j for each pair, shape (pairs, dim)
    distance : np.ndarray
        |x_i - x_j| for each pair [m]
    smoothingLength : float | np.ndarray
        h, or each pair's h_ij [m]
    gradientsI, gradientsJ : np.ndarray
        Each pair's two velocity gradients (`velocityGradients`), shape (pairs, dim, dim) [1/s]

    '''

    rampI = np.einsum('pab,pb->pa', gradientsI, separation)
    rampJ = np.einsum('pab,pb->pa', gradientsJ, separation)
    slopeI = np.sum(separation * rampI, axis = 1)
    slopeJ = np.sum(separation * rampJ, axis = 1)
    agree = slopeI * slopeJ > 0.0
    ratio = np.divide(slopeI, slopeJ, out = np.zeros_like(slopeI), where = agree)
    limiter = np.where(agree, np.minimum(1.0, 4.0 * ratio / (1.0 + ratio)**2), 0.0)
    eta = distance / smoothingLength
    limiter *= np.where(eta < limiterCloseDistance, np.exp(-((eta - limiterCloseDistance) / limiterFoldWidth)**2), 1.0)

    return relativeVelocity - 0.5 * limiter[:, None] * (rampI + rampJ)

def closureCoefficients(gradients: np.ndarray, isFluid: np.ndarray, smoothingLength,
                        soundSpeed: float) -> tuple[np.ndarray, np.ndarray]:

    '''

    Each particle's delta-LES-SPH coefficients alpha_i and delta_i (Meringolo et al. 2019), from its
    velocity gradient:

        ||D|| = sqrt(2 D:D), D = (G + G^T) / 2
        nu_T = (C_S l)^2 ||D||,  nu_delta = (C_delta l)^2 ||D||,  l = 2h
        alpha_i = K nu_T / (c0 h), K = 2 (n + 2);  delta_i = nu_delta / (c0 h)

    each at most `closureCap`, zero on the boundary. alpha_i is the eddy viscosity in the artificial
    viscosity's units: K nu / (c0 h) is the alpha whose term carries the viscosity nu.

    Parameters:
    -----------
    gradients : np.ndarray
        Each particle's velocity gradient (`velocityGradients`), shape (N, dim, dim) [1/s]
    isFluid : np.ndarray
        True for fluid particles, shape (N,)
    smoothingLength : float | np.ndarray
        h, or each particle's [m]
    soundSpeed : float
        c0 [m/s]

    Returns:
    --------
    tuple[np.ndarray, np.ndarray] : alpha_i and delta_i, shape (N,)

    '''

    dimensions = gradients.shape[1]
    strain = 0.5 * (gradients + np.swapaxes(gradients, 1, 2))
    norms = np.sqrt(2.0 * np.sum(strain * strain, axis = (1, 2)))
    h = np.broadcast_to(np.asarray(smoothingLength, dtype = float), norms.shape)
    width = closureFilterRatio * h
    alphas = np.minimum(2.0 * (dimensions + 2) * (closureSmagorinsky * width)**2 * norms / (soundSpeed * h), closureCap)
    deltas = np.minimum((closureDiffusion * width)**2 * norms / (soundSpeed * h), closureCap)
    alphas[~isFluid] = 0.0
    deltas[~isFluid] = 0.0

    return alphas, deltas

def harmonicMean(a: np.ndarray, b: np.ndarray) -> np.ndarray:

    '''2 a b / (a + b), zero where both are zero.'''

    total = a + b
    return np.divide(2.0 * a * b, total, out = np.zeros_like(total, dtype = float), where = total > 0.0)

def closureViscosity(relativeVelocity: np.ndarray, separation: np.ndarray, distance: np.ndarray,
                     densitiesI: np.ndarray, densitiesJ: np.ndarray, smoothingLength, soundSpeed: float,
                     referenceDensity: float, alphasI: np.ndarray, alphasJ: np.ndarray,
                     kinematicViscosity: float = constants.freshwaterKinematicViscosity) -> np.ndarray:

    '''

    The delta-LES-SPH viscous term as each fluid pair's Pi_ij [m^5/(kg s^2)], for `pairAccelerations`:

        Pi_ij = -alpha_ij c0 h rho0 (v_ij . r_ij) / (r_ij^2 rho_i rho_j)
        alpha_ij = K nu / (c0 h) + 2 alpha_i alpha_j / (alpha_i + alpha_j)

    so that a_i = (rho0 / rho_i) h c0 sum_j alpha_ij pi_ij grad_i W_ij V_j, pi_ij = (u_j - u_i) .
    (r_j - r_i) / r^2: Meringolo et al.'s (2019) viscous term, with nu water's own viscosity. Unlike
    Monaghan's term it acts on every pair, approaching or not, as a viscosity does; it acts along
    r_ij, so it conserves linear and angular momentum, and each pair's power, Pi_ij v_ij . grad W_ij
    times the two masses, is never positive. A rigid rotation, v_ij perpendicular to r_ij, feels
    none of it.

    Parameters:
    -----------
    relativeVelocity, separation : np.ndarray
        v_i - v_j and x_i - x_j for each pair, shape (pairs, dim)
    distance : np.ndarray
        |x_i - x_j| for each pair [m]
    densitiesI, densitiesJ : np.ndarray
        The pair's two densities [kg/m^3]
    smoothingLength : float | np.ndarray
        h, or each pair's h_ij [m]
    soundSpeed, referenceDensity : float
        c0 [m/s] and rho0 [kg/m^3]
    alphasI, alphasJ : np.ndarray
        The pair's two coefficients (`closureCoefficients`)
    kinematicViscosity : float
        The fluid's own viscosity nu [m^2/s]

    '''

    dimensions = separation.shape[1]
    pairAlpha = 2.0 * (dimensions + 2) * kinematicViscosity / (soundSpeed * smoothingLength) + harmonicMean(alphasI, alphasJ)
    approach = np.sum(relativeVelocity * separation, axis = 1)
    squared = np.where(distance > 1e-12, distance**2, np.inf)

    return -pairAlpha * soundSpeed * smoothingLength * referenceDensity * approach / (squared * densitiesI * densitiesJ)

def pairAccelerations(masses: np.ndarray, densities: np.ndarray, pressures: np.ndarray, i: np.ndarray,
                      j: np.ndarray, kernelGradients: np.ndarray, viscosity: np.ndarray,
                      count: int, momentum: tuple | None = None, above: np.ndarray | None = None) -> np.ndarray:

    '''

    Accelerations from the symmetric pressure gradient and the artificial viscosity [m/s^2].

    a_i = -sum_j m_j (p_i / rho_i^2 + p_j / rho_j^2 + Pi_ij) grad W_ij, with grad W_ij the
    gradient with respect to particle i. With `momentum` = (form, matrices, sums) from
    `momentumMatrices`, the gradient takes the kernel gradient correction:

        'pairAverage'   a_i = -sum_j m_j (p_i / rho_i^2 + p_j / rho_j^2 + Pi_ij) B_ij grad W_ij,
                        B_ij from `pairMatrices`
        'reverse'       a_i = -sum_j m_j [(p_i / rho_i^2) B~_j + (p_j / rho_j^2) B~_i] grad W_ij
                              - sum_j m_j Pi_ij grad W_ij

    In every form a pair applies equal and opposite forces m_i a_i and m_j a_j, so total momentum
    is conserved to rounding.

    Parameters:
    -----------
    kernelGradients : np.ndarray
        grad W_ij for each pair, shape (pairs, dim)
    viscosity : np.ndarray
        Pi_ij for each pair
    count : int
        Number of particles
    momentum : tuple | None
        (form, matrices, sums) for the corrected forms; None for the uncorrected one
    above : np.ndarray | None
        The pressure on the surface above each particle, shape (N,) [Pa], which each particle takes off
        both pressures of its pairs (`pysurf.surfacePressure`), uncorrected form only; None for none

    '''

    own, other = pressures[i] / densities[i]**2, pressures[j] / densities[j]**2
    if momentum is None:
        # Each pair's force on i per unit m_i m_j; j takes its negative
        force = -(own + other + viscosity)[:, None] * kernelGradients
    else:
        form, matrices, sums = momentum
        if form == 'pairAverage':
            corrected = np.einsum('pab,pb->pa', pairMatrices(matrices, sums, i, j), kernelGradients)
            force = -(own + other + viscosity)[:, None] * corrected
        elif form == 'reverse':
            weighted = own[:, None, None] * matrices[j] + other[:, None, None] * matrices[i]
            force = -np.einsum('pab,pb->pa', weighted, kernelGradients) - viscosity[:, None] * kernelGradients
        else:
            raise ValueError(f"Momentum correction '{form}' is not 'pairAverage' or 'reverse'.")
    accelerations = np.zeros((count, kernelGradients.shape[1]))
    scatterAdd(accelerations, i, np.reshape(_pairMass(masses, j), (-1, 1)) * force)
    scatterAdd(accelerations, j, -np.reshape(_pairMass(masses, i), (-1, 1)) * force)
    if above is not None:
        if momentum is not None:
            raise ValueError('A pressure on the surface goes with the uncorrected pressure gradient.')
        # Each particle's own P_i over both members of the pair, so the two sides are summed apart
        weights = (1.0 / densities[i]**2 + 1.0 / densities[j]**2)[:, None] * kernelGradients
        scatterAdd(accelerations, i, np.reshape(above[i] * _pairMass(masses, j), (-1, 1)) * weights)
        scatterAdd(accelerations, j, -np.reshape(above[j] * _pairMass(masses, i), (-1, 1)) * weights)

    return accelerations

def xsphVelocity(velocities: np.ndarray, masses: np.ndarray, densities: np.ndarray, i: np.ndarray,
                 j: np.ndarray, kernelValues: np.ndarray, epsilon: float) -> np.ndarray:

    '''

    The XSPH transport velocity: v_i + epsilon sum_j (m_j / rho_bar_ij) (v_j - v_i) W_ij [m/s].

    The pairs passed in should be fluid-fluid pairs: a resting wall particle in the sum would drag
    the fluid's transport velocity toward zero at the wall. The result moves positions only; the
    particle velocities are not touched.

    '''

    weight = kernelValues / (0.5 * (densities[i] + densities[j]))
    difference = velocities[j] - velocities[i]
    correction = np.zeros_like(velocities)
    scatterAdd(correction, i, (_pairMass(masses, j) * weight)[:, None] * difference)
    scatterAdd(correction, j, -(_pairMass(masses, i) * weight)[:, None] * difference)

    return velocities + epsilon * correction

def cellOrderKey(positions: np.ndarray, cellWidth: float, shape: tuple) -> np.ndarray:

    '''

    Each position's cell index in the order a Warp hash grid sorts its points by: cells `cellWidth`
    wide from the origin, wrapped onto the grid's `shape` (cells along x, y and z), x fastest, then
    y, then z. Sorting the particles' state by it puts memory in the order the GPU's threads visit
    the particles (`WcsphSolver.sortParticles`).

    Parameters:
    -----------
    positions : np.ndarray
        Particle positions, shape (N, 2) or (N, 3) [m]
    cellWidth : float
        The grid's cell width, one support [m]
    shape : tuple
        The grid's cell counts along x, y and z; z is 1 in 2D

    Returns:
    --------
    np.ndarray : each position's cell index, int64

    '''

    cells = np.floor(np.asarray(positions, dtype = float) / cellWidth).astype(np.int64)
    nx, ny, nz = (int(count) for count in shape)
    x, y = np.mod(cells[:, 0], nx), np.mod(cells[:, 1], ny)
    z = np.mod(cells[:, 2], nz) if cells.shape[1] == 3 else np.zeros_like(x)

    return (z * ny + y) * nx + x

def cflTimeStep(smoothingLength: float, soundSpeed: float, maxSpeed: float, maxAcceleration: float,
                cflNumber: float, maxTimeStep: float) -> float:

    '''

    The adaptive time step: the smaller of the acoustic limit CFL h / (c0 + |v|max) and the force
    limit CFL sqrt(h / |a|max), and never more than maxTimeStep [s].

    '''

    timeStep = cflNumber * smoothingLength / (soundSpeed + maxSpeed)
    if maxAcceleration > 1e-12:
        timeStep = min(timeStep, cflNumber * math.sqrt(smoothingLength / maxAcceleration))

    return min(timeStep, maxTimeStep)

#----------------------------------------------------------------------#
# -- Solver -- #
#----------------------------------------------------------------------#

class WcsphSolver:

    '''

    The WCSPH time-stepping loop.

    Boundary particles take part in density and pressure but are never integrated; a wave maker
    may move them between steps by writing their positions and velocities directly, and a paddle
    attached with `attachPaddle` and bodies attached with `attachBody` are placed within each step.
    The surface is at p = 0, or under the pressure `attachSurfacePressure` puts on it.

    Parameters:
    -----------
    config : SimulationConfig
        Domain, resolution and numerical parameters
    kernel : SphKernel | None
        Smoothing kernel; the configured kernel type by default
    boundary : ContainerBoundary | BedBoundary | None
        Anything with an `enforce(particles)` method, called after each integration

    '''

    def __init__(self, config: SimulationConfig, kernel: SphKernel | None = None, boundary = None) -> None:

        self._config = config
        self._kernel = kernel or createKernel(config.kernelType, config.dimensions)
        self._boundary = boundary
        self._paddle = None                                            # a `waveMakers.Paddle` driving the offshore wall
        self._bodies: list = []                                        # `waveMakers.TowedBody`s
        self._damping: list = []                                       # `waveMakers.DampingZone`s
        self._surface = None                                           # the pressure on the surface (`surfacePressure`)
        self._surfaceNodes: np.ndarray | None = None                   # [m], where each step reads it
        self._surfaceValues: np.ndarray | None = None                  # [Pa], this step's
        self._stretches = np.zeros((0, 3))                             # [m], (start, end, step width) it wants weighed
        self._roll = None                                              # a `rollingTank.RollMotion` turning the tank
        self._rollPivot: np.ndarray | None = None                      # [m], the roll axis's point
        self._rollState = (0.0, 0.0, 0.0)                              # this step's theta [rad], theta' [rad/s], theta''
        self._probePoints: np.ndarray | None = None                    # [m], points on the walls read every step
        self._probeRows: list = []                                     # (time [s], pressures [Pa], volume sums) per step

        self._particles: ParticleSystem | None = None
        self._time: float = 0.0
        self._step: int = 0
        self._dt: float = config.maxTimeStep
        self._pairs = (np.array([], dtype = np.intp), np.array([], dtype = np.intp))
        self._pairLength: float | np.ndarray = config.smoothingLength  # [m], one, or each pair's h_ij
        self._gravity = abs(float(np.asarray(config.gravity)[-1]))     # [m/s^2]
        self._energy: dict | None = None                               # [J] per term while `trackEnergy` is on

        # Pairs across the seam count one image only: a particle must not reach two images of
        # another, which needs the period longer than twice the kernel's support
        if config.periodicWidth is not None and config.periodicWidth <= 2.0 * config.supportRadius:
            raise ValueError(f'The periodic width {config.periodicWidth} m must exceed twice the kernel support, '
                             f'{2.0 * config.supportRadius} m.')
        if config.backend not in ('numpy', 'compiled', 'gpu'):
            raise ValueError(f"Backend '{config.backend}' is not 'numpy', 'compiled' or 'gpu'.")
        if config.backend == 'compiled' and config.kernelType != 'cubicSpline':
            raise ValueError('The compiled backend has the cubic spline kernel only.')
        if config.shiftingSpeed not in ('reference', 'local'):
            raise ValueError(f"Shifting speed '{config.shiftingSpeed}' is not 'reference' or 'local'.")
        if config.shiftingAntiClumping < 0.0:
            raise ValueError(f'The anti-clumping weight {config.shiftingAntiClumping} is negative.')
        if config.densityDiffusion not in ('none', 'molteni', 'hydrostatic', 'antuono'):
            raise ValueError(f"Density diffusion '{config.densityDiffusion}' is not 'none', 'molteni', 'hydrostatic' "
                             "or 'antuono'.")
        if config.wallPressure not in ('continuity', 'extrapolated'):
            raise ValueError(f"Wall pressure '{config.wallPressure}' is not 'continuity' or 'extrapolated'.")
        if config.turbulenceClosure not in ('none', 'deltaLes'):
            raise ValueError(f"Turbulence closure '{config.turbulenceClosure}' is not 'none' or 'deltaLes'.")
        if config.momentumCorrection not in momentumCorrectionForms:
            raise ValueError(f"Momentum correction '{config.momentumCorrection}' is not one of {momentumCorrectionForms}.")
        if config.wallModel not in ('particles', 'semiAnalytical'):
            raise ValueError(f"Wall model '{config.wallModel}' is not 'particles' or 'semiAnalytical'.")
        if config.wallGradient not in ('symmetric', 'difference', 'blended'):
            raise ValueError(f"Wall gradient '{config.wallGradient}' is not 'symmetric', 'difference' or 'blended'.")
        blendLow, blendHigh = config.wallBlendLimits
        if not 0.0 <= blendLow < blendHigh:
            raise ValueError(f'The wall blend limits {config.wallBlendLimits} do not rise from zero or more.')
        self._semiAnalytical = config.wallModel == 'semiAnalytical'
        if self._semiAnalytical:
            if config.backend != 'numpy' or config.dimensions != 2:
                raise ValueError('The semi-analytical walls run on the numpy backend in 2D.')
            if config.wallPressure != 'extrapolated':
                raise ValueError("The semi-analytical walls take their vertices' pressure from the fluid; "
                                 "set wallPressure = 'extrapolated'.")
            if config.particleShifting or config.momentumCorrection != 'none':
                raise ValueError('The semi-analytical walls are built without particle shifting or a momentum correction.')
            if not hasattr(boundary, 'geometry') or not hasattr(boundary, 'segmentVertices'):
                raise ValueError('The semi-analytical walls need a boundary that carries their geometry '
                                 '(sphWalls.SemiAnalyticalTank).')
        self._closure = config.turbulenceClosure == 'deltaLes'
        if self._closure and config.densityDiffusion == 'none':
            raise ValueError('The delta-LES-SPH closure sets the diffusive term\'s coefficient; it needs a densityDiffusion.')
        if config.kinematicViscosity is not None and config.kinematicViscosity < 0.0:
            raise ValueError(f'The kinematic viscosity {config.kinematicViscosity} m^2/s is negative.')
        # The physical viscosity every fluid pair carries: the configured one, or water's under the closure
        if config.kinematicViscosity is not None:
            self._kinematicViscosity = float(config.kinematicViscosity)
        else:
            self._kinematicViscosity = constants.freshwaterKinematicViscosity if self._closure else 0.0
        self._pairViscosity = self._closure or self._kinematicViscosity > 0.0
        if config.wallFriction:
            if self._kinematicViscosity <= 0.0:
                raise ValueError('Wall friction is the physical viscosity at the walls; set a kinematicViscosity.')
            if self._semiAnalytical or config.momentumCorrection != 'none':
                raise ValueError('Wall friction is built for particle walls without a momentum correction.')
        self._plates = None                                            # a `plateDrag.PlateDrag`
        self._lagged: np.ndarray | None = None                         # [m/s], the velocities' lagged copies it needs
        if config.plateGap is not None:
            if config.dimensions != 2:
                raise ValueError('A plate gap gives a 2D run its front and back walls; in 3D the walls are particles.')
            if config.kinematicViscosity is None or config.kinematicViscosity <= 0.0:
                raise ValueError('The plates drag by the physical viscosity; set a kinematicViscosity.')
            self._plates = PlateDrag(config.plateGap, config.kinematicViscosity)
        if (config.densityDiffusion != 'none' or config.particleShifting or config.wallPressure != 'continuity'
                or config.negativePressure or config.continuityCorrection or config.momentumCorrection != 'none'
                or config.viscosityLimiter or self._pairViscosity) and config.backend == 'compiled':
            raise ValueError('The compiled backend has no density diffusion, particle shifting, extrapolated wall '
                             'pressure, negative pressure, continuity or momentum correction, viscosity limiter, '
                             'turbulence closure or physical viscosity; use the numpy or gpu backend.')
        self._compiled = config.backend == 'compiled'
        self._gpu = None
        if self._compiled:
            from pysurf import sphCompiled
            self._sph = sphCompiled
            self._sigma = sphCompiled.cubicSplineNormalization(config.smoothingLength, config.dimensions)
            self._period = config.periodicWidth or 0.0
        elif config.backend == 'gpu':
            from pysurf import sphGpu
            self._gpu = sphGpu.PairSums(config.dimensions, config.smoothingLength, config.domainMin, config.domainMax,
                                        config.periodicWidth or 0.0, kernelType = config.kernelType)

        if config.speedOfSound is not None:
            self._speedOfSound = float(config.speedOfSound)
        else:
            self._speedOfSound = speedOfSound(float(config.domainSize[-1]), config.speedOfSoundFactor, self._gravity)
        if self._gpu is not None:
            self._gpu.setDiffusion(config.densityDiffusion, config.diffusionDelta, self._speedOfSound,
                                   config.referenceDensity, self._gravity)
            self._gpu.setShifting(config.particleShifting, config.shiftingMach, config.particleSpacing,
                                  self._speedOfSound, config.shiftingSpeed == 'local', config.shiftingAntiClumping)
            self._gpu.setWallPressure(config.wallPressure == 'extrapolated')
            self._gpu.setNegativePressure(config.negativePressure)
            self._gpu.setContinuityCorrection(config.continuityCorrection)
            self._gpu.setMomentumCorrection(config.momentumCorrection, config.momentumCorrectionAtWalls)
            self._gpu.setViscosityLimiter(config.viscosityLimiter)
            self._gpu.setClosure(self._closure, self._speedOfSound, config.referenceDensity, self._kinematicViscosity)
            self._gpu.setWallFriction(self._kinematicViscosity if config.wallFriction else 0.0, config.referenceDensity)
            self._gpu.setPlates(self._plates)

    # -- Private Helper Methods -- #
    def _updatePairs(self) -> None:

        '''Pair the particles at their current positions, with each pair's separation, distance and W.'''

        p = self._particles
        period = self._config.periodicWidth
        if self._gpu is not None:
            self._gpu.update(p.positions, p.masses, p.isFluid, p.lengths)
            return
        if self._compiled:
            self._offsets, self._neighbors = self._sph.neighborList(p.positions, self._config.supportRadius,
                                                                    self._period)
            return
        lengths = p.lengths
        reach = self._config.supportRadius if lengths is None else 2.0 * float(lengths.max())
        self._pairs = neighborPairs(p.positions, reach, period)
        i, j = self._pairs
        self._separation = p.positions[i] - p.positions[j]
        if period is not None:
            # The nearest image across the periodic seam
            self._separation[:, 1] -= period * np.round(self._separation[:, 1] / period)
        self._distance = np.linalg.norm(self._separation, axis = 1)
        if lengths is None:
            self._pairLength = self._config.smoothingLength
        else:
            # Particles of different sizes pair at the mean of their lengths, within its support
            pairLength = 0.5 * (lengths[i] + lengths[j])
            keep = self._distance < 2.0 * pairLength
            self._pairs = (i[keep], j[keep])
            i, j = self._pairs
            self._separation, self._distance, self._pairLength = self._separation[keep], self._distance[keep], pairLength[keep]
        self._kernelValues = self._kernel.evaluateBatch(self._distance, self._pairLength)
        self._boundaryPairs = ~(p.isFluid[i] & p.isFluid[j])
        self._fluidTouching = p.isFluid[i] | p.isFluid[j]

    def _filterDensity(self) -> None:

        '''Reset the fluid density to its Shepard-filtered value; the boundary keeps its own.'''

        p = self._particles
        if self._gpu is not None:
            filtered = self._gpu.shepardDensity(p.densities)
        elif self._compiled:
            filtered = self._sph.shepardDensity(p.positions, p.densities, p.masses, self._offsets, self._neighbors,
                                                self._config.smoothingLength, self._sigma, self._period)
        else:
            selfKernel = (self._kernel.evaluate(0.0, self._config.smoothingLength) if p.lengths is None
                          else self._kernel.evaluateBatch(np.zeros(p.nParticles), p.lengths))
            filtered = shepardDensity(self._masses, p.densities, *self._pairs, self._kernelValues, selfKernel)
        p.densities[p.isFluid] = filtered[p.isFluid]

    def _pressure(self, densities: np.ndarray, isFluid: np.ndarray) -> np.ndarray:

        '''

        Tait pressure, held at zero or over on the boundary and, unless `negativePressure`, in the fluid
        [Pa]; under a pressure on the surface, at that pressure or over.

        '''

        config = self._config
        above = self._pressureAbove()
        pressures = taitEquationOfState(densities, config.referenceDensity, self._speedOfSound,
                                        clampNegative = not config.negativePressure and above is None)
        if above is not None:
            held = ~isFluid if config.negativePressure else slice(None)
            pressures[held] = np.maximum(pressures[held], above[held])
        elif config.negativePressure:
            pressures[~isFluid] = np.maximum(pressures[~isFluid], 0.0)

        return pressures

    def _pressureAbove(self) -> np.ndarray | None:
        '''This step's pressure on the surface above each particle, shape (N,) [Pa]; None with none attached.'''
        if self._surfaceValues is None:
            return None
        return np.interp(self._particles.positions[:, 0], self._surfaceNodes, self._surfaceValues)

    def _readSurfacePressure(self) -> None:
        '''Take the pressure on the surface at the step's start, for the host's sums and the device's.'''
        self._surfaceValues = np.array(self._surface.pressure(self._surfaceNodes, self._time), dtype = float)
        if self._gpu is not None:
            self._gpu.setSurfacePressure(self._surfaceValues, self._surfaceNodes[0], self._config.particleSpacing)

    def _frameGravity(self) -> np.ndarray:

        '''Gravity as the water feels it: the configured vector, or gravity in a rolling tank's axes [m/s^2].'''

        if self._roll is None:
            return np.asarray(self._config.gravity, dtype = float)

        return frameGravity(self._rollState[0], self._config.dimensions, self._gravity)

    def _upward(self) -> np.ndarray | None:

        '''In a rolling tank, the unit vector against gravity in its axes; None for the last axis.'''

        if self._roll is None or self._gravity == 0.0:
            return None

        return -self._frameGravity() / self._gravity

    def _setRoll(self, time: float) -> None:

        '''A rolling tank's angle, rate and acceleration at `time` [s], given to the device too.'''

        self._rollState = self._roll.state(time)
        if self._gpu is not None:
            _, rate, acceleration = self._rollState
            self._gpu.setFrame(self._frameGravity(), self._rollPivot, rate, acceleration)

    def _computeRates(self) -> None:

        '''Pressure from the current density, then the acceleration of the fluid; zero on the boundary.'''

        p, config = self._particles, self._config

        p.pressures = self._pressure(p.densities, p.isFluid)
        gravity = self._frameGravity()
        if config.wallPressure == 'extrapolated':
            boundary = ~p.isFluid
            if self._gpu is not None:
                p.pressures = self._gpu.wallPressure(p.densities, p.pressures, gravity, config.referenceDensity,
                                                     self._speedOfSound)
            else:
                # A rolling tank's wall feels the frame's Euler and centrifugal terms where it stands
                wallBody = gravity
                if self._roll is not None:
                    _, rate, acceleration = self._rollState
                    wallBody = gravity + rotationTerms(p.positions, self._rollPivot, rate, acceleration)
                p.pressures = extrapolatedWallPressure(p.densities, p.pressures, *self._pairs, self._separation,
                                                       self._kernelValues, p.isFluid, wallBody, self._pressureAbove())
            # The boundary carries the density of its pressure, which the pressure term divides by
            p.densities[boundary] = taitDensity(p.pressures[boundary], config.referenceDensity, self._speedOfSound)
        if self._gpu is not None:
            p.accelerations = self._gpu.pairAccelerations(p.velocities, p.densities, p.pressures, self._speedOfSound,
                                                          config.alphaViscosity, config.boundaryViscosityFactor, gravity)
            if self._roll is not None:
                fluid = p.isFluid
                _, rate, acceleration = self._rollState
                p.accelerations[fluid] += rotationTerms(p.positions[fluid], self._rollPivot, rate, acceleration,
                                                        p.velocities[fluid])
            if self._plates is not None:
                p.accelerations[p.isFluid] += self._plates.acceleration(p.velocities[p.isFluid], self._lagged[p.isFluid])
            if self._standsOff():
                p.accelerations += self._boundary.standoffAccelerations(p.positions, p.isFluid, self._speedOfSound)
            return
        if self._compiled:
            p.accelerations = self._sph.pairAccelerations(
                p.positions, p.velocities, p.densities, p.pressures, p.masses, p.isFluid, self._offsets,
                self._neighbors, config.smoothingLength, self._sigma, self._speedOfSound, config.alphaViscosity,
                config.boundaryViscosityFactor, np.asarray(config.gravity, dtype = float), self._period)
            if self._standsOff():
                p.accelerations += self._boundary.standoffAccelerations(p.positions, p.isFluid, self._speedOfSound)
            return
        i, j = self._pairs

        # Every pair is evaluated, boundary-boundary ones included: they are a few percent of the
        # total, and masking them out copies every pair array, which costs more than it saves
        gradients = self._kernel.gradientBatch(self._separation, self._distance, self._pairLength)
        relativeVelocity = p.velocities[i] - p.velocities[j]
        reconstructed = None
        if config.viscosityLimiter or self._closure:
            velocityGradient = velocityGradients(self._masses, p.densities, p.velocities, i, j, self._separation,
                                                 gradients, p.isFluid)
        if config.viscosityLimiter:
            reconstructed = limitedVelocityDifference(relativeVelocity, self._separation, self._distance,
                                                      self._pairLength, velocityGradient[i], velocityGradient[j])
            reconstructed[self._boundaryPairs] = relativeVelocity[self._boundaryPairs]
        viscosity = artificialViscosity(relativeVelocity, self._separation, self._distance,
                                        0.5 * (p.densities[i] + p.densities[j]),
                                        self._pairLength, self._speedOfSound, config.alphaViscosity, reconstructed)
        if config.boundaryViscosityFactor != 1.0:
            viscosity[self._boundaryPairs] *= config.boundaryViscosityFactor
        if self._pairViscosity:
            if self._closure:
                # The coefficients come from the step's starting velocities; the diffusion reuses them
                alphas, self._closureDeltas = closureCoefficients(velocityGradient, p.isFluid,
                                                                  config.smoothingLength if p.lengths is None else p.lengths,
                                                                  self._speedOfSound)
            else:
                alphas = np.zeros(p.nParticles)
            fluidPairs = ~self._boundaryPairs
            pairLength = self._pairLength[fluidPairs] if np.ndim(self._pairLength) else self._pairLength
            fi, fj = i[fluidPairs], j[fluidPairs]
            viscosity[fluidPairs] += closureViscosity(relativeVelocity[fluidPairs], self._separation[fluidPairs],
                                                      self._distance[fluidPairs], p.densities[fi], p.densities[fj],
                                                      pairLength, self._speedOfSound, config.referenceDensity,
                                                      alphas[fi], alphas[fj], self._kinematicViscosity)
        if config.wallFriction:
            # The fluid's own viscosity alone: no eddy coefficient reaches the wall pairs
            wallPairs = self._boundaryPairs
            pairLength = self._pairLength[wallPairs] if np.ndim(self._pairLength) else self._pairLength
            wi, wj = i[wallPairs], j[wallPairs]
            slipFree = noSlipWallVelocities(p.velocities, i, j, self._kernelValues, p.isFluid)
            none = np.zeros(len(wi))
            viscosity[wallPairs] += closureViscosity(slipFree[wi] - slipFree[wj], self._separation[wallPairs],
                                                     self._distance[wallPairs], p.densities[wi], p.densities[wj],
                                                     pairLength, self._speedOfSound, config.referenceDensity,
                                                     none, none, self._kinematicViscosity)

        momentum = None
        if config.momentumCorrection != 'none':
            # From the densities the pressures came from, the boundary's set by its pressure above
            lengths = config.smoothingLength if p.lengths is None else p.lengths
            selfValues = self._kernel.evaluateBatch(np.zeros(p.nParticles), lengths)
            momentum = (config.momentumCorrection,
                        *momentumMatrices(self._masses, p.densities, i, j, self._separation, gradients,
                                          self._kernelValues, selfValues, p.isFluid, config.momentumCorrection,
                                          atWalls = config.momentumCorrectionAtWalls))
        accelerations = pairAccelerations(self._masses, p.densities, p.pressures, i, j, gradients,
                                          viscosity, p.nParticles, momentum, self._pressureAbove())
        if self._semiAnalytical:
            accelerations = self._semiAnalyticalAccelerations(accelerations, gradients, viscosity)
        accelerations[p.isFluid] += gravity
        if self._roll is not None:
            _, rate, acceleration = self._rollState
            accelerations[p.isFluid] += rotationTerms(p.positions[p.isFluid], self._rollPivot, rate, acceleration,
                                                      p.velocities[p.isFluid])
        if self._plates is not None:
            accelerations[p.isFluid] += self._plates.acceleration(p.velocities[p.isFluid], self._lagged[p.isFluid])
        if self._standsOff():
            accelerations += self._boundary.standoffAccelerations(p.positions, p.isFluid, self._speedOfSound)
        accelerations[~p.isFluid] = 0.0
        p.accelerations = accelerations
        self._kernelGradients = gradients
        if self._energy is not None:
            self._accelerationParts = self._splitAccelerations(gradients, viscosity)
            if self._roll is not None:
                _, rate, acceleration = self._rollState
                self._accelerationParts['frameWork'] = (gravity - np.asarray(config.gravity, dtype = float) + rotationTerms(
                    p.positions, self._rollPivot, rate, acceleration, p.velocities))
            if self._standsOff():
                self._accelerationParts['standoffWork'] = self._boundary.standoffAccelerations(
                    p.positions, p.isFluid, self._speedOfSound)

    def _semiAnalyticalAccelerations(self, accelerations: np.ndarray, gradients: np.ndarray,
                                     viscosity: np.ndarray) -> np.ndarray:

        '''

        The momentum equation beside semi-analytical walls, before gravity. Keeps this step's gamma
        and grad gamma for the continuity equation.

        'symmetric' (`wallGradient`), Ferrand et al.'s (2013) eq. 28: each fluid particle's pair sum
        over gamma_a, then each wall segment within its support adds

            (p_a / rho_a^2 + p_s / rho_s^2) rho_s grad gamma_as / gamma_a,

        the segment taking the mean of its two vertices' density and p / rho (their eq. 32); a
        segment that only closes the solid takes the particle's own. On uniform pressure the
        segments' push cancels the pair sum's pull toward the wall only as far as the discrete sum
        of the kernel gradient over the fluid and the vertices equals grad gamma_a.

        'difference': where gamma_a < 1 the pressure part becomes

            -(1 / (rho_a gamma_a)) [sum_b V_b (p_b - p_a) grad_a w_ab - sum_s (p_s - p_a) grad gamma_as],

        the same continuous gradient less p_a times a sum that is zero, so a uniform pressure gives
        no force; the viscosity keeps its pair sum over gamma_a.

        'blended': where gamma_a < 1, the weight lambda_a times the difference form plus 1 - lambda_a
        times the symmetric form, lambda_a falling linearly from 1 to 0 as the departure
        |sum_b V_b grad_a w_ab - grad gamma_a| h rises through `wallBlendLimits`. Beside a wall the
        departure is the discrete sum's error, about 0.01; where the free surface truncates the
        support it is ten to fifty times that, and the symmetric form stays. Keeps each particle's
        weight in `_wallBlend`.

        '''

        p = self._particles
        fluid = np.nonzero(p.isFluid)[0]
        boundaryIndex = np.nonzero(~p.isFluid)[0]
        gamma, gradient, (particle, segment, pairGradients) = self._boundary.geometry.evaluate(p.positions[fluid])
        self._wallGamma = np.ones(p.nParticles)
        self._wallGamma[fluid] = gamma
        self._wallGradient = np.zeros_like(p.positions)
        self._wallGradient[fluid] = gradient
        accelerations[fluid] /= gamma[:, None]
        owner = fluid[particle]
        ownDensity = p.densities[owner]
        ownRatio = p.pressures[owner] / ownDensity
        segmentDensity, segmentRatio = ownDensity.copy(), ownRatio.copy()
        vertices = self._boundary.segmentVertices[segment]
        backed = vertices[:, 0] >= 0
        first, second = boundaryIndex[vertices[backed, 0]], boundaryIndex[vertices[backed, 1]]
        segmentDensity[backed] = 0.5 * (p.densities[first] + p.densities[second])
        segmentRatio[backed] = 0.5 * (p.pressures[first] / p.densities[first] + p.pressures[second] / p.densities[second])
        form = self._config.wallGradient
        if form != 'difference':
            symmetric = accelerations if form == 'symmetric' else accelerations.copy()
            coefficient = (ownRatio / ownDensity + segmentRatio / segmentDensity) * segmentDensity / self._wallGamma[owner]
            np.add.at(symmetric, owner, coefficient[:, None] * pairGradients)
            if form == 'symmetric':
                return accelerations
        # The difference form beside the walls: the viscosity's pair sum over gamma, then the pressure's
        near = p.isFluid & (self._wallGamma < 1.0)
        i, j = self._pairs
        viscous = pairAccelerations(self._masses, p.densities, np.zeros(p.nParticles), i, j, gradients, viscosity,
                                    p.nParticles)
        volumes = (p.masses if np.ndim(self._masses) else np.full(p.nParticles, float(self._masses))) / p.densities
        jump = p.pressures[j] - p.pressures[i]
        pressure = np.zeros_like(accelerations)
        # grad_i w_ij is the pair's gradient; grad_j w_ji is its negative
        np.add.at(pressure, i, (volumes[j] * jump)[:, None] * gradients)
        np.add.at(pressure, j, (volumes[i] * jump)[:, None] * gradients)
        segmentJump = segmentDensity * segmentRatio - p.pressures[owner]
        np.add.at(pressure, owner, -segmentJump[:, None] * pairGradients)
        scale = 1.0 / (p.densities[near] * self._wallGamma[near])
        difference = viscous[near] / self._wallGamma[near, None] - scale[:, None] * pressure[near]
        if form == 'difference':
            accelerations[near] = difference
            return accelerations
        # Blended: the difference form where the kernel sum departs from grad gamma only by its discrete
        # error, the symmetric form where the free surface truncates the support
        kernelSum = np.zeros_like(accelerations)
        np.add.at(kernelSum, i, volumes[j][:, None] * gradients)
        np.add.at(kernelSum, j, -volumes[i][:, None] * gradients)
        departure = np.linalg.norm(kernelSum[near] - self._wallGradient[near], axis = 1) * self._boundary.geometry.smoothingLength
        low, high = self._config.wallBlendLimits
        weight = np.clip((high - departure) / (high - low), 0.0, 1.0)
        self._wallBlend = np.zeros(p.nParticles)
        self._wallBlend[near] = weight
        symmetric[near] = weight[:, None] * difference + (1.0 - weight[:, None]) * symmetric[near]
        return symmetric

    def _semiAnalyticalDensityRate(self, rate: np.ndarray, plain: np.ndarray) -> np.ndarray:

        '''

        Mayrhofer et al.'s (2013) continuity equation beside fixed semi-analytical walls (their
        eq. 54 without its diffusion, which the caller adds over gamma): where gamma_a < 1, the
        uncorrected sum over gamma_a less rho_a v_a . grad gamma_a / gamma_a, in place of the rate
        with the kernel gradient correction, whose matrix would correct the same truncated support
        again. Away from the walls the rate is left as it is.

        '''

        p = self._particles
        near = p.isFluid & (self._wallGamma < 1.0)
        gamma = self._wallGamma[near]
        wall = p.densities[near] * np.sum(p.velocities[near] * self._wallGradient[near], axis = 1)
        rate = rate.copy()
        rate[near] = (plain[near] - wall) / gamma
        return rate

    def _splitAccelerations(self, gradients: np.ndarray, viscosity: np.ndarray) -> dict:

        '''

        The pair accelerations split for the energy budget (`pysurf.sphEnergy`): pressure and
        viscosity, each from fluid and from boundary neighbors, without gravity [m/s^2]. On the
        fluid they add up to the accelerations less gravity; boundary-boundary pairs move nothing.

        '''

        p = self._particles
        i, j = self._pairs
        count = p.nParticles
        noPressure, noViscosity = np.zeros(count), np.zeros(len(i))
        parts = {}
        for neighbor, pairs in (('Fluid', ~self._boundaryPairs), ('Wall', self._boundaryPairs & self._fluidTouching)):
            parts['pressure' + neighbor] = pairAccelerations(self._masses, p.densities, p.pressures, i[pairs], j[pairs],
                                                             gradients[pairs], noViscosity[pairs], count)
            parts['viscosity' + neighbor] = pairAccelerations(self._masses, p.densities, noPressure, i[pairs], j[pairs],
                                                              gradients[pairs], viscosity[pairs], count)

        return parts

    def _integrate(self, timeStep: float) -> None:

        '''

        Kick the fluid velocity, update every particle's density from the kicked velocity, then
        drift the fluid with the XSPH transport velocity.

        The density rate must see the kicked velocity. Pressure drives velocity and velocity
        divergence drives density, which is an acoustic oscillator; advancing both from old values
        is forward Euler on that oscillator, which grows without bound however small the step.
        Using the new velocity makes the pair symplectic Euler, which is stable under the acoustic
        CFL limit.

        '''

        p, config = self._particles, self._config
        fluid = p.isFluid
        energy = self._energy
        if energy is not None:
            startVelocities = p.velocities[fluid].copy()
        p.velocities[fluid] += p.accelerations[fluid] * timeStep
        if self._plates is not None:
            self._plates.follow(self._lagged, p.velocities, timeStep)
        if energy is not None:
            self._addKineticParts(startVelocities, timeStep)
        if self._compiled or self._gpu is not None:
            gpu, h = self._gpu, config.smoothingLength
            if gpu is not None:
                rate = gpu.continuityRate(p.velocities, p.densities)
            else:
                rate = self._sph.continuityRate(p.positions, p.velocities, p.masses, fluid, self._offsets,
                                                self._neighbors, h, self._sigma, self._period)
            p.densities += rate * timeStep
            if config.densityFloor > 0.0:
                p.densities[fluid] = np.maximum(p.densities[fluid], config.densityFloor * config.referenceDensity)
            transport = p.velocities
            if config.xsphEpsilon > 0.0 and gpu is not None:
                transport = gpu.xsphVelocity(p.velocities, p.densities, config.xsphEpsilon)
            elif config.xsphEpsilon > 0.0:
                transport = self._sph.xsphVelocity(p.positions, p.velocities, p.densities, p.masses, fluid,
                                                   self._offsets, self._neighbors, h, self._sigma, config.xsphEpsilon,
                                                   self._period)
            p.positions[fluid] += transport[fluid] * timeStep
            if config.particleShifting:
                shift, densityChange, velocityChange = gpu.shiftingDisplacement(p.densities, timeStep, p.velocities)
                p.positions[fluid] += shift[fluid]
                p.densities[fluid] += densityChange[fluid]
                p.velocities[fluid] += velocityChange[fluid]
            if config.periodicWidth is not None:
                p.positions[fluid, 1] = np.mod(p.positions[fluid, 1], config.periodicWidth)
            return
        i, j = self._pairs
        renormalized = config.densityDiffusion == 'antuono'
        corrections = (correctionMatrices(self._masses, p.densities, i, j, self._separation, self._kernelGradients,
                                          fluid) if config.continuityCorrection or renormalized else None)
        rate = continuityRate(self._masses, p.velocities, i, j, self._kernelGradients, p.nParticles,
                              self._fluidTouching, corrections if config.continuityCorrection else None)
        if self._semiAnalytical:
            plain = (continuityRate(self._masses, p.velocities, i, j, self._kernelGradients, p.nParticles,
                                    self._fluidTouching) if config.continuityCorrection else rate)
            rate = self._semiAnalyticalDensityRate(rate, plain)
        if energy is not None:
            rateParts = self._splitContinuity(rate)
        if config.densityDiffusion != 'none':
            # The diffusion sees the densities the pressures came from, before this step's update
            gradients = (renormalizedDensityGradient(self._masses, p.densities, i, j, self._kernelGradients, corrections,
                                                     fluid) if renormalized else None)
            delta = (harmonicMean(self._closureDeltas[i], self._closureDeltas[j]) if self._closure
                     else config.diffusionDelta)
            diffusion = densityDiffusionRate(self._masses, p.densities, i, j, self._separation, self._distance,
                                             self._kernelGradients, p.nParticles, self._pairLength,
                                             self._speedOfSound, delta, config.referenceDensity,
                                             self._gravity if config.densityDiffusion == 'hydrostatic' else None,
                                             ~self._boundaryPairs, gradients, self._upward())
            if self._semiAnalytical:
                # Over the fluid alone, renormalized as the rest of the sum is (Mayrhofer et al. 2013, eq. 54)
                diffusion = diffusion / self._wallGamma
            rate += diffusion
            if energy is not None:
                rateParts['diffusion'] = diffusion
        if energy is not None:
            startDensities = p.densities[fluid].copy()
        p.densities += rate * timeStep
        if energy is not None:
            unfloored = p.densities[fluid].copy()
        if config.densityFloor > 0.0:
            p.densities[fluid] = np.maximum(p.densities[fluid], config.densityFloor * config.referenceDensity)
        if energy is not None:
            self._addElasticParts(startDensities, unfloored, rateParts, timeStep)

        transport = p.velocities
        if config.xsphEpsilon > 0.0:
            i, j = self._pairs
            fluidPairs = fluid[i] & fluid[j]
            transport = xsphVelocity(p.velocities, self._masses, p.densities, i[fluidPairs], j[fluidPairs],
                                     self._kernelValues[fluidPairs], config.xsphEpsilon)
        if energy is not None:
            startHeights = p.positions[fluid, -1].copy()
        p.positions[fluid] += transport[fluid] * timeStep
        if energy is not None:
            energy['drift'] += self._gravity * float(np.sum(p.masses[fluid] * (p.positions[fluid, -1] - startHeights)))
            startEnergy = self._fluidEnergy() if config.particleShifting else 0.0
        if config.particleShifting:
            fields = shiftingFields(self._masses, p.densities, i, j, self._separation, self._kernelValues,
                                    self._kernelGradients, p.nParticles,
                                    self._kernel.evaluate(config.particleSpacing, config.smoothingLength),
                                    config.shiftingAntiClumping)
            shift, densityChange = shiftingDisplacement(*fields, i, j, self._kernelValues, fluid,
                                                        self._shiftingSize(timeStep), config.smoothingLength,
                                                        config.kernelType)
            velocityChange = shiftedVelocityChange(self._masses, p.densities, p.velocities, i, j,
                                                   self._kernelGradients, shift, ~self._boundaryPairs)
            p.positions[fluid] += shift[fluid]
            p.densities[fluid] += densityChange[fluid]
            p.velocities[fluid] += velocityChange[fluid]
            if energy is not None:
                energy['shifting'] += self._fluidEnergy() - startEnergy
        if config.periodicWidth is not None:
            p.positions[fluid, 1] = np.mod(p.positions[fluid, 1], config.periodicWidth)

    def _splitContinuity(self, rate: np.ndarray) -> dict:

        '''

        The continuity rate split for the energy budget: the plain sum over fluid neighbors and over
        boundary neighbors, and the kernel gradient correction's part, what the corrected sum
        adds to the plain one [kg/(m^3 s)].

        '''

        p = self._particles
        i, j = self._pairs
        plain = {}
        for name, pairs in (('continuityFluid', ~self._boundaryPairs),
                            ('continuityWall', self._boundaryPairs & self._fluidTouching)):
            plain[name] = continuityRate(self._masses, p.velocities, i[pairs], j[pairs], self._kernelGradients[pairs],
                                         p.nParticles)
        plain['correction'] = rate - plain['continuityFluid'] - plain['continuityWall']
        plain['diffusion'] = np.zeros_like(rate)

        return plain

    def _addKineticParts(self, startVelocities: np.ndarray, timeStep: float) -> None:

        '''

        Each part of the acceleration's work this step, sum_i m_i a_i . (v_i + v_i') / 2 dt over the
        fluid, into the energy budget: the parts add up to the step's change of kinetic energy.

        '''

        p, energy = self._particles, self._energy
        fluid = p.isFluid
        masses = p.masses[fluid]
        meanVelocities = 0.5 * (startVelocities + p.velocities[fluid])
        for name, accelerations in self._accelerationParts.items():
            energy[name] += timeStep * float(np.sum(masses * np.sum(accelerations[fluid] * meanVelocities, axis = 1)))
        energy['gravityWork'] += timeStep * float(np.sum(masses * (meanVelocities @ np.asarray(self._config.gravity))))

    def _addElasticParts(self, startDensities: np.ndarray, unfloored: np.ndarray, rateParts: dict,
                         timeStep: float) -> None:

        '''

        Each part of the density rate's change of the fluid's elastic energy this step, over the
        secant slope of e between the start and updated densities, and the floor's change after it,
        into the energy budget.

        '''

        p, config, energy = self._particles, self._config, self._energy
        fluid = p.isFluid
        masses = p.masses[fluid]
        rho0, c0, tension = config.referenceDensity, self._speedOfSound, config.negativePressure
        slope = elasticSlope(startDensities, unfloored, rho0, c0, tension)
        for name, part in rateParts.items():
            energy[name] += timeStep * float(np.sum(masses * slope * part[fluid]))
        energy['floor'] += float(np.sum(masses * (elasticEnergy(p.densities[fluid], rho0, c0, tension)
                                                  - elasticEnergy(unfloored, rho0, c0, tension))))

    def _fluidEnergy(self) -> float:

        '''The fluid's kinetic, potential and elastic energy together [J], per unit depth [J/m] in 2D.'''

        p = self._particles

        return p.kineticEnergy() + p.potentialEnergy(self._gravity) + self.elasticEnergy

    def _shiftingSize(self, timeStep: float) -> float | np.ndarray:

        '''

        The shift's size this step [m^2]: CFL Ma (2h)^2 with CFL = c0 dt / h, or each particle's
        A h |v_i| dt.

        '''

        h = self._config.smoothingLength
        if self._config.shiftingSpeed == 'local':
            return localShiftingCoefficient * h * np.linalg.norm(self._particles.velocities, axis = 1) * timeStep
        return (self._speedOfSound * timeStep / h) * self._config.shiftingMach * (2.0 * h)**2

    # -- Public Methods -- #
    def initialize(self, particles: ParticleSystem) -> None:

        '''

        Take a particle system and set its starting density: hydrostatic beneath the configured
        initial surface, fluid and boundary alike, or the reference density without one.

        '''

        self._particles = particles
        self._time = 0.0
        self._step = 0

        # One shared mass, the usual case for a lattice-seeded run, lets every pair sum skip
        # gathering two mass arrays
        uniform = particles.masses.size > 0 and bool(np.all(particles.masses == particles.masses[0]))
        self._masses = float(particles.masses[0]) if uniform else particles.masses

        surface = self._config.initialSurface
        if surface is None:
            particles.densities = np.full(particles.nParticles, self._config.referenceDensity)
        else:
            x = particles.positions[:, 0]
            surfaceElevation = surface(x) if callable(surface) else np.full_like(x, float(surface))
            particles.densities = hydrostaticDensity(surfaceElevation - particles.positions[:, -1],
                                                     self._config.referenceDensity, self._speedOfSound, self._gravity)

        particles.pressures = self._pressure(particles.densities, particles.isFluid)
        if self._plates is not None:
            # Rest before the first step: a fluid seeded with a velocity starts as if struck into motion
            self._lagged = np.zeros((particles.nParticles, self._plates.terms, self._config.dimensions))
        self._updatePairs()

    def step(self) -> SimulationState:

        '''

        Advance one adaptive time step.

        Returns:
        --------
        SimulationState : Diagnostics after the step

        '''

        p, config, energy, paddle = self._particles, self._config, self._energy, self._paddle
        if energy is not None and (self._compiled or self._gpu is not None):
            raise ValueError('The energy budget runs on the numpy backend, or on the gpu backend through advance with '
                             'a boundary the device can enforce.')

        if paddle is not None and paddle.time != self._time:
            paddle.place(p, self._time)
        for body in self._bodies:
            if body.time != self._time:
                body.place(p, self._time)
        if self._surface is not None:
            self._readSurfacePressure()
        if self._roll is not None:
            self._setRoll(self._time)
        self._updatePairs()
        if config.densityFilterInterval and self._step > 0 and self._step % config.densityFilterInterval == 0:
            startEnergy = self.elasticEnergy if energy is not None else 0.0
            self._filterDensity()
            if energy is not None:
                energy['filter'] += self.elasticEnergy - startEnergy
        self._computeRates()
        if self._probePoints is not None:
            self._readProbes()

        fluidAccelerations = p.accelerations[p.isFluid]
        maxAcceleration = float(np.max(np.linalg.norm(fluidAccelerations, axis = 1))) if len(fluidAccelerations) else 0.0
        self._dt = cflTimeStep(self.shortestLength, self._speedOfSound, p.maxSpeed(), maxAcceleration,
                               config.cflNumber, config.maxTimeStep)

        if paddle is not None and paddle.absorbing:
            paddle.absorb(self._time, self._dt, paddle.columnMass(p))
        self._integrate(self._dt)
        for zone in self._damping:
            zone.damp(p, self._dt)
        if paddle is not None:
            paddle.place(p, self._time + self._dt)
        for body in self._bodies:
            body.place(p, self._time + self._dt)
        if self._boundary is not None:
            startEnergy = self._fluidEnergy() if energy is not None else 0.0
            self._boundary.enforce(p)
            if energy is not None:
                energy['clamp'] += self._fluidEnergy() - startEnergy

        self._time += self._dt
        self._step += 1
        if len(self._stretches):
            self._surface.stepped(self._time, self._dt, stretchMasses(p.positions[p.isFluid, 0], p.masses[p.isFluid],
                                                                      self._stretches))

        return self.currentState

    def advance(self, untilTime: float, maxSteps: int | None = None) -> SimulationState:

        '''

        Step until the simulated time reaches `untilTime`, or `maxSteps` steps.

        On the GPU backend, with a boundary the device can enforce (`sphGpu.PairSums.canEnforce`),
        every step runs on the device: the state goes up once, the steps run there, and the state
        comes back once, so the particle arrays hold the state at `untilTime` and nothing between.
        A paddle (`attachPaddle`) and towed bodies (`attachBody`) move on the device at every step,
        and a pressure on the surface (`attachSurfacePressure`) is read at every step's start.
        Anything else that changes the
        particles between steps (a wall moved from the host, particles added) needs `step`; a
        piston (`BedBoundary.movePiston`) holds its position and speed through the call. Otherwise
        this is `step` in a loop.

        Parameters:
        -----------
        untilTime : float
            Simulated time to stop at or just past [s]
        maxSteps : int | None
            Most steps to take; None for no limit

        Returns:
        --------
        SimulationState : Diagnostics at the end

        '''

        p, config, gpu = self._particles, self._config, self._gpu
        lastStep = self._step + maxSteps if maxSteps is not None else None
        if gpu is None or not gpu.canEnforce(self._boundary):
            while self._time < untilTime and (lastStep is None or self._step < lastStep):
                self.step()
            return self.currentState

        gpu.setPhysics(config.referenceDensity, self._speedOfSound, config.alphaViscosity,
                       config.boundaryViscosityFactor, np.asarray(config.gravity, dtype = float), config.xsphEpsilon,
                       config.densityFloor * config.referenceDensity)
        paddle, bodies = self._paddle, self._bodies
        if paddle is not None and paddle.time != self._time:
            paddle.place(p, self._time)
        for body in bodies:
            if body.time != self._time:
                body.place(p, self._time)
        gpu.push(p)
        if self._plates is not None:
            gpu.pushLagged(self._lagged)
        gpu.setBoundary(self._boundary, p)
        gpu.setDamping(self._damping)
        if paddle is not None:
            gpu.setPaddle(paddle.indices, paddle.restPositions, paddle.turning, (paddle.hingeX, paddle.hingeZ))
        gpu.setBodies([(body.indices, body.restPositions, body.axis) for body in bodies])
        if len(self._stretches):
            gpu.setStretches(self._stretches, self._stretchUnit(p))
        interval = config.densityFilterInterval
        while self._time < untilTime and (lastStep is None or self._step < lastStep):
            if self._surface is not None:
                self._readSurfacePressure()
            if self._roll is not None:
                self._setRoll(self._time)
            maxSpeed, maxAcceleration = gpu.residentRates(bool(interval) and self._step > 0 and self._step % interval == 0)
            if self._probePoints is not None:
                self._readProbes()
            self._dt = cflTimeStep(self.shortestLength, self._speedOfSound, maxSpeed, maxAcceleration,
                                   config.cflNumber, config.maxTimeStep)
            if paddle is not None and paddle.absorbing:
                paddle.absorb(self._time, self._dt, gpu.columnMass(paddle.wallState(self._time), paddle.knotSpacing,
                                                                  paddle.massUnit, paddle.columnBits))
            gpu.residentIntegrate(self._dt, paddle.wallState(self._time + self._dt) if paddle is not None else None,
                                  [body.state(self._time + self._dt) for body in bodies])
            self._time += self._dt
            self._step += 1
            if len(self._stretches):
                self._surface.stepped(self._time, self._dt, gpu.stretchMasses())
        if self._energy is not None:
            for name, value in zip(deviceTerms, gpu.energySums()):
                self._energy[name] += value
        gpu.pull(p)
        if self._plates is not None:
            self._lagged = gpu.pullLagged()
        if paddle is not None:
            paddle.markPlaced(self._time)
        for body in bodies:
            body.markPlaced(self._time)

        return self.currentState

    def attachPaddle(self, paddle) -> None:

        '''

        Drive the boundary's offshore wall as a wave maker's paddle (`waveMakers.Paddle`): every
        step, from the host or on the device, places the paddle where its signal puts it at the
        step's end, before the boundary is enforced. An absorbing paddle reads the surface at its
        face first, at the step's start. The paddle's particles keep their indices
        through `refine`, `merge` and `sortParticles`, which leave the boundary's in place. Attach
        after `initialize` or `restore`; a checkpoint takes the paddle up through
        `Paddle.state` and `Paddle.fromState`.

        Raises:
        -------
        ValueError : If the paddle drives another boundary than the solver's.

        '''

        if paddle.boundary is not self._boundary:
            raise ValueError("The paddle drives another boundary than the solver's.")
        self._paddle = paddle

    def attachBody(self, body) -> None:

        '''

        Tow a body of boundary particles along the channel, or lift it (`waveMakers.TowedBody`): every
        step, from the host or on the device, places it where its tow puts it at the step's end, before
        the boundary is enforced. Bodies add to any attached before. Attach after `initialize` or
        `restore`; a checkpoint does not hold them, and a body's place depends only on the time, so
        attach them again after a restore.

        Raises:
        -------
        ValueError : If one of the body's particles is fluid in the solver's particles.

        '''

        if self._particles is not None and np.any(self._particles.isFluid[body.indices]):
            raise ValueError("The body's particles must be boundary particles of the solver's.")
        self._bodies.append(body)

    def attachSurfacePressure(self, source) -> None:

        '''

        Put a pressure on the water's surface (`pysurf.surfacePressure`), from the host or on the device.
        Each step reads `source.pressure(x, time)` at the step's start, at nodes a particle spacing apart
        along the domain, linear between them, and holds it through the step; a source with `stretches`
        is told the water's mass in each at the step's end. It replaces any attached before; None takes it
        off. Attach after `initialize` or `restore`; a checkpoint does not hold it.

        Parameters:
        -----------
        source : object | None
            `surfacePressure.PrescribedPressure`, `particleGenerator.ParticleGenerator`, or any object
            with their `pressure`, `stretches` and `stepped`

        Raises:
        -------
        ValueError : On the compiled backend; with the energy budget on, whose terms do not hold the
            pressure's work; with the semi-analytical walls or a momentum correction, whose sums do not
            take it.

        '''

        config = self._config
        if source is None:
            self._surface, self._surfaceNodes, self._surfaceValues, self._stretches = None, None, None, np.zeros((0, 3))
            if self._gpu is not None:
                self._gpu.setSurfacePressure(None)
            return
        if self._compiled or self._semiAnalytical or config.momentumCorrection != 'none':
            raise ValueError('A pressure on the surface runs on the numpy or gpu backend, with particle walls and the '
                             'uncorrected pressure gradient.')
        if self._energy is not None:
            raise ValueError("The energy budget does not hold the surface pressure's work; stop it first.")
        low, high = float(config.domainMin[0]), float(config.domainMax[0])
        self._surface = source
        self._surfaceNodes = low + config.particleSpacing * np.arange(math.ceil((high - low) / config.particleSpacing) + 1)
        self._stretches = np.array([(start, end, endWidth * config.particleSpacing) for start, end in source.stretches],
                                   dtype = float).reshape(-1, 3)

    def attachRoll(self, motion, pivot: np.ndarray) -> None:

        '''

        Roll the tank about a horizontal axis through `pivot`, in the tank's own axes
        (`pysurf.rollingTank`): the walls stay put, and each step the water feels gravity turned
        through the step's angle and the rotating frame's Euler, centrifugal and Coriolis terms,
        the walls' extrapolated pressure the same body force without the Coriolis term, and the
        hydrostatic density diffusion its height along the turned gravity. The angle, rate and
        acceleration are read at each step's start and held through it. The configured gravity
        sets the magnitude, which must lie along the last axis. It replaces any roll attached
        before; None takes it off.

        Parameters:
        -----------
        motion : rollingTank.RollMotion | None
            The roll in time
        pivot : np.ndarray
            A point on the roll axis, shape (dim,) [m]; in 3D the axis runs along y

        Raises:
        -------
        ValueError : On the compiled backend, with the semi-analytical walls or a periodic axis, or
            with gravity off the last axis.

        '''

        config = self._config
        if motion is None:
            if self._roll is None:
                return
            self._roll, self._rollPivot, self._rollState = None, None, (0.0, 0.0, 0.0)
            if self._gpu is not None:
                self._gpu.setFrame(np.asarray(config.gravity, dtype = float), np.zeros(config.dimensions), 0.0, 0.0)
            return
        if self._compiled or self._semiAnalytical or config.periodicWidth is not None:
            raise ValueError('A rolling tank runs on the numpy or gpu backend, with particle walls and no periodic axis.')
        gravity = np.asarray(config.gravity, dtype = float)
        if np.any(gravity[:-1] != 0.0):
            raise ValueError('A rolling tank takes gravity along the last axis.')
        pivot = np.asarray(pivot, dtype = float)
        if pivot.shape != (config.dimensions,):
            raise ValueError(f'The roll pivot must have {config.dimensions} coordinates.')
        self._roll, self._rollPivot = motion, pivot.copy()
        self._setRoll(self._time)

    def attachProbes(self, points: np.ndarray | None) -> None:

        '''

        Read the pressure at points on the walls' faces at every step's start, after the step's
        pressures (`probedWallPressure`; on the device, `sphGpu.probeKernel`), with the body force
        the walls feel there, a rolling tank's frame included. Each step adds a row to
        `probeRecord`. It replaces any probes attached before and clears the record; None takes
        them off. The host reads with the run's smoothing length throughout.

        Parameters:
        -----------
        points : np.ndarray | None
            The probe points, shape (M, dim) [m]

        Raises:
        -------
        ValueError : For points of another dimension, or within the kernel's support of a periodic
            axis's ends, whose fluid across the seam the probes do not see.

        '''

        config = self._config
        probes = None if points is None or len(points) == 0 else np.atleast_2d(np.asarray(points, dtype = float)).copy()
        if probes is not None:
            if probes.shape[1] != config.dimensions:
                raise ValueError(f'Probe points need {config.dimensions} coordinates.')
            width, support = config.periodicWidth, config.supportRadius
            if width is not None and np.any(np.abs(probes[:, 1] - 0.5 * width) > 0.5 * width - support):
                raise ValueError(f'Probes do not see across a periodic seam; keep them {support} m from its ends.')
        self._probePoints, self._probeRows = probes, []
        if self._gpu is not None:
            self._gpu.setProbes(self._probePoints)

    def _readProbes(self) -> None:

        '''Add this step's probe row, from the pressures just computed.'''

        gravity = self._frameGravity()
        if self._gpu is not None:
            pressures, volumes = self._gpu.probe(gravity)
        else:
            p, body = self._particles, gravity
            if self._roll is not None:
                _, rate, acceleration = self._rollState
                body = gravity + rotationTerms(self._probePoints, self._rollPivot, rate, acceleration)
            pressures, volumes = probedWallPressure(self._probePoints, p.positions, p.densities, p.pressures, p.masses,
                                                    p.isFluid, self._kernel, self._config.smoothingLength, body)
        self._probeRows.append((self._time, pressures, volumes))

    @property
    def probeRecord(self) -> dict:

        '''

        The probes' record: 'points' (M, dim) [m], and for each step since `attachProbes` its start
        'times' (K,) [s], 'pressures' (K, M) [Pa] and fluid 'volumes' (K, M) [-]
        (`probedWallPressure`).

        '''

        count = 0 if self._probePoints is None else len(self._probePoints)
        rows = self._probeRows

        return {'points': self._probePoints, 'times': np.array([row[0] for row in rows]),
                'pressures': np.array([row[1] for row in rows]).reshape(-1, count),
                'volumes': np.array([row[2] for row in rows]).reshape(-1, count)}

    def weighStretches(self) -> np.ndarray:
        '''The water's mass in each stretch the attached pressure asks for, as its steps read it [kg], or [kg/m] in 2D.'''
        p = self._particles
        if self._gpu is None or not self._gpu.canEnforce(self._boundary):
            return stretchMasses(p.positions[p.isFluid, 0], p.masses[p.isFluid], self._stretches)
        self._gpu.update(p.positions, p.masses, p.isFluid, p.lengths)
        self._gpu.setStretches(self._stretches, self._stretchUnit(p))
        return self._gpu.stretchMasses()

    @staticmethod
    def _stretchUnit(particles: ParticleSystem) -> float:
        '''The unit the device sums the stretches in [kg]: 2^-62 of twice the fluid's mass, so no sum can overflow.'''
        return 2.0 * float(np.sum(particles.masses[particles.isFluid])) / 2.0**62

    def attachDamping(self, *zones) -> None:

        '''

        Damp the horizontal velocity of the fluid in `zones` (`waveMakers.DampingZone`) after each
        step's move, from the host or on the device, so the waves that reach them do not come back.
        They replace any attached before. A checkpoint does not hold them; attach them again.

        Raises:
        -------
        ValueError : With the energy budget on, which does not hold what the zones take out; or for a
            zone across the channel (axis 1) in 2D, where that axis is the vertical.

        '''

        if zones and self._energy is not None:
            raise ValueError("The energy budget does not hold a damping zone's loss; stop it first.")
        if any(getattr(zone, 'axis', 0) >= self._config.dimensions - 1 for zone in zones):
            raise ValueError('A damping zone across the channel needs a 3D solver.')
        self._damping = list(zones)

    def refine(self, mask: np.ndarray, lengthRatio: float = 1.0) -> int:

        '''

        Split the fluid particles `mask` selects, each into 2^dim daughters of half the spacing
        (`sphRefinement.splitParticles`), between steps. The boundary keeps
        its particles and their indices; a piston's mask grows with the particle arrays, and the
        boundary is enforced on the daughters.

        Parameters:
        -----------
        mask : np.ndarray
            Particles to split, shape (N,); boundary particles in it are left alone
        lengthRatio : float
            A daughter's smoothing length over its mother's: 1 keeps h, 0.5 keeps h / s

        Returns:
        --------
        int : How many particles split

        Raises:
        -------
        ValueError : On the compiled backend, or with particle shifting, which take one smoothing
            length throughout, or with a plate gap, whose lagged velocities do not split or merge.

        '''

        config, p = self._config, self._particles
        if self._compiled:
            raise ValueError('The compiled backend takes one smoothing length throughout; refine on numpy or gpu.')
        if self._plates is not None:
            raise ValueError("The plates' lagged velocities follow a fixed set of particles; set plateGap to None.")
        if config.particleShifting:
            raise ValueError('Particle shifting takes one smoothing length throughout.')
        before = p.nParticles
        startEnergy = self._fluidEnergy() if self._energy is not None else 0.0
        count = splitParticles(p, mask, config.referenceDensity, config.smoothingLength, lengthRatio)
        if count == 0:
            return 0
        self._masses = p.masses
        pistonMask = getattr(self._boundary, '_pistonMask', None)
        if pistonMask is not None:
            self._boundary._pistonMask = np.concatenate([pistonMask, np.zeros(p.nParticles - before, dtype = bool)])
        if self._boundary is not None:
            self._boundary.enforce(p)
        if self._energy is not None:
            self._energy['refinement'] += self._fluidEnergy() - startEnergy
        self._updatePairs()

        return count

    def merge(self, mask: np.ndarray, referenceMass: float, lengthRatio: float = 1.0) -> MergeResult:

        '''

        Merge the split fluid particles `mask` selects, 2^dim of one level into one particle of the
        level above (`sphRefinement.mergeParticles`), between steps. The boundary keeps its
        particles and their indices, and a piston's mask follows the particle arrays.

        Parameters:
        -----------
        mask : np.ndarray
            Particles that may merge, shape (N,); boundary particles and particles that have not
            split are left alone
        referenceMass : float
            The mass of a fluid particle that has not split [kg]
        lengthRatio : float
            The ratio the daughters' smoothing length took at their split

        Returns:
        --------
        MergeResult : The groups merged and the kinetic energy removed

        Raises:
        -------
        ValueError : On the compiled backend, or with particle shifting, which take one smoothing
            length throughout, or with a plate gap, whose lagged velocities do not split or merge.

        '''

        config, p = self._config, self._particles
        if self._compiled:
            raise ValueError('The compiled backend takes one smoothing length throughout; merge on numpy or gpu.')
        if self._plates is not None:
            raise ValueError("The plates' lagged velocities follow a fixed set of particles; set plateGap to None.")
        if config.particleShifting:
            raise ValueError('Particle shifting takes one smoothing length throughout.')
        startEnergy = self._fluidEnergy() if self._energy is not None else 0.0
        result = mergeParticles(p, mask, config.referenceDensity, referenceMass, config.smoothingLength, lengthRatio)
        if result.groups == 0:
            return result
        self._masses = p.masses
        pistonMask = getattr(self._boundary, '_pistonMask', None)
        if pistonMask is not None:
            self._boundary._pistonMask = pistonMask[result.source]
        if self._boundary is not None:
            self._boundary.enforce(p)
        if self._energy is not None:
            self._energy['refinement'] += self._fluidEnergy() - startEnergy
        self._updatePairs()

        return result

    def sortParticles(self) -> np.ndarray:

        '''

        Reorder the fluid particles' state among the fluid slots in the order the GPU's hash grid
        visits its cells (`cellOrderKey`), between steps, so a thread's own reads and its neighbors'
        land in nearby memory. Splitting appends daughters to the end of the arrays and merging
        fills gaps from the end, so a refined crest is otherwise the least ordered water in a run.
        The boundary keeps its particles and their indices; the flow changes only in the order of
        floating-point sums.

        Returns:
        --------
        np.ndarray : the permutation applied: slot k now holds what slot order[k] held

        '''

        p, config = self._particles, self._config
        fluid = np.flatnonzero(p.isFluid)
        if self._gpu is not None:
            cellWidth, shape = 2.0 * self._gpu.smoothingLength, self._gpu.gridShape
        else:
            cellWidth = config.supportRadius
            extent = np.zeros(3)
            extent[:config.dimensions] = config.domainSize
            shape = tuple(int(count) for count in np.maximum(np.ceil(extent / cellWidth).astype(int) + 3, 1))
        key = cellOrderKey(p.positions[fluid], cellWidth, shape)
        order = np.arange(p.nParticles)
        order[fluid] = fluid[np.argsort(key, kind = 'stable')]
        p.permute(order)
        if self._plates is not None:
            self._lagged = self._lagged[order]
        if np.ndim(self._masses):
            self._masses = p.masses

        return order

    def _standsOff(self) -> bool:
        '''Whether the boundary is a container with a standoff force (`ContainerBoundary.standoffAccelerations`).'''
        return getattr(self._boundary, 'standoffStrength', 0.0) != 0.0

    def trackEnergy(self, enabled: bool = True) -> None:

        '''

        Start or stop the energy budget (`pysurf.sphEnergy`): from this call, every step adds to
        each term the energy it moves into the fluid's kinetic, potential and elastic energy, read
        through `energyBudget`. Starting resets every term to zero. The budget runs on the numpy
        backend, and on the gpu backend through `advance` with a boundary the device can enforce;
        there it takes 216 bytes of device memory a particle more. In a rolling tank K and P are taken
        in the tank's axes, and the frame's work is a term of its own.

        Raises:
        -------
        ValueError : On the compiled backend, or with a momentum correction, whose pressure work
            the budget's terms do not split.

        '''

        if enabled and self._compiled:
            raise ValueError('The compiled backend has no energy budget; use the numpy or gpu backend.')
        if enabled and self._config.momentumCorrection != 'none':
            raise ValueError('The energy budget splits the uncorrected momentum equation; '
                             f"momentumCorrection is '{self._config.momentumCorrection}'.")
        if enabled and self._semiAnalytical:
            raise ValueError("The energy budget splits the particle walls' terms; wallModel is 'semiAnalytical'.")
        if enabled and self._damping:
            raise ValueError("The energy budget does not hold a damping zone's loss; detach the zones first.")
        if enabled and self._surface is not None:
            raise ValueError("The energy budget does not hold the surface pressure's work; detach it first.")
        if enabled and self._config.wallFriction:
            raise ValueError("The energy budget does not hold the walls' friction; turn wallFriction off.")
        if enabled and self._plates is not None:
            raise ValueError("The energy budget does not hold the plates' drag; set plateGap to None.")
        self._energy = zeroBudget() if enabled else None
        if self._gpu is not None:
            self._gpu.setEnergyBudget(enabled)

    @property
    def energyBudget(self) -> dict | None:
        '''Each term's energy since `trackEnergy` [J], per unit depth [J/m] in 2D; None while the budget is off.'''
        return dict(self._energy) if self._energy is not None else None

    @property
    def elasticEnergy(self) -> float:
        '''The fluid's elastic energy, sum of m e(rho) (`sphEnergy.elasticEnergy`) [J], per unit depth [J/m] in 2D.'''
        p, config = self._particles, self._config
        fluid = p.isFluid
        return float(np.sum(p.masses[fluid] * elasticEnergy(p.densities[fluid], config.referenceDensity,
                                                            self._speedOfSound, config.negativePressure)))

    def restore(self, particles: ParticleSystem, time: float, step: int, timeStep: float) -> None:

        '''

        Take up a saved state in place of `initialize`: the particles as they stood between two
        calls to `advance` or `step`, densities and pressures included, and the solver's clock
        (`clock`). The next call continues the saved run. On the GPU backend `advance` takes the
        whole state from the host at every call, so the host arrays are the whole state.

        Parameters:
        -----------
        particles : ParticleSystem
            The saved particles, boundary included, in their saved order
        time : float
            Simulated time [s]
        step : int
            Steps taken
        timeStep : float
            The last step's size [s]

        Raises:
        -------
        ValueError : If the boundary has a piston, whose mask follows the particle arrays and is
            not part of the saved state, or with a plate gap, whose lagged velocities are not.

        '''

        if getattr(self._boundary, '_pistonMask', None) is not None:
            raise ValueError('A boundary with a piston cannot take up a saved state; its mask is not saved.')
        if self._plates is not None:
            raise ValueError("A run with a plate gap cannot take up a saved state; its lagged velocities are not saved.")
        self._particles = particles
        self._time, self._step, self._dt = float(time), int(step), float(timeStep)
        uniform = particles.masses.size > 0 and bool(np.all(particles.masses == particles.masses[0]))
        self._masses = float(particles.masses[0]) if uniform else particles.masses
        self._updatePairs()

    @property
    def clock(self) -> dict:
        '''The simulated time [s], the steps taken and the last step's size [s], as `restore` takes them.'''
        return {'time': self._time, 'step': self._step, 'timeStep': self._dt}

    @property
    def shortestLength(self) -> float:
        '''The shortest smoothing length among the particles, which sets the time step [m].'''
        p = self._particles
        if p is None or p.lengths is None:
            return self._config.smoothingLength
        return float(p.lengths.min())

    @property
    def currentState(self) -> SimulationState:
        '''Diagnostics of the current instant.'''
        p = self._particles
        return SimulationState(
            time            = self._time,
            step            = self._step,
            dt              = self._dt,
            kineticEnergy   = p.kineticEnergy(),
            potentialEnergy = p.potentialEnergy(self._gravity),
            maxVelocity     = p.maxSpeed(),
            maxDensityError = p.maxDensityError(self._config.referenceDensity),
        )

    @property
    def particles(self) -> ParticleSystem:
        '''The particle system being advanced.'''
        return self._particles

    @property
    def config(self) -> SimulationConfig:
        '''The simulation configuration.'''
        return self._config

    @property
    def time(self) -> float:
        '''Simulated time [s].'''
        return self._time

    @property
    def speedOfSound(self) -> float:
        '''Artificial speed of sound c0 [m/s].'''
        return self._speedOfSound

    @property
    def eosStiffness(self) -> float:
        '''Tait stiffness B = rho0 c0^2 / gamma [Pa].'''
        return self._config.referenceDensity * self._speedOfSound**2 / taitExponent
