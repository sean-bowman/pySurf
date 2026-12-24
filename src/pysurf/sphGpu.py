
# -- pySurf: GPU SPH Kernels -- #

'''

The SPH sums and time step of `pysurf.sphSolver` on a GPU, written in NVIDIA Warp, for runs of
millions of particles: the sums of the array formulation, term for term, with the cubic spline or
the Wendland C2 kernel.

    PairSums            device copies of the particle state, a hash grid over the particles, the
                        sums (pair accelerations, the continuity rate with its optional diffusive
                        term, the XSPH transport velocity, the Shepard-filtered density, the
                        extrapolated wall pressure and the particle shift), and the
                        device-resident time step

The solver uses the device in one of two ways:

    step        the host keeps the state and does the time step, the integration and the
                boundaries; each step `update` copies the positions, masses and fluid flags up and
                rebuilds the hash grid, and each sum copies up the fields it reads and copies its
                result back. Every model runs this way, whatever it changes between steps.
    advance     the state goes up once (`push`), every step runs on the device (`residentRates`,
                then `residentIntegrate` with the time step the host computes from the two maxima
                they return), and the state comes back once (`pull`). The boundary must be one the
                device can enforce (`canEnforce`): a container; a bed, whose piston then holds its
                position and speed until the state comes back, and whose paddle
                (`waveMakers.Paddle`) a device kernel places at each step's end (`placePaddle`),
                an absorbing one reading the water in front of it first (`columnMass`);
                under a pressure on the surface read at each step's start (`setSurfacePressure`);
                or a height-field bed in its tank. Towed bodies (`waveMakers.TowedBody`) are
                placed at each step's end by another (`placeBodies`).

The state is float64 on the device as on the host: positions, velocities and densities are
integrated in float64, and the pair sums run in float32. A float32 coordinate 30 m from the
origin rounds to 2e-6 m, 6e-5 of a 3 cm separation, and the pressure terms of a pair are a hundred
times gravity and cancel to it; so each float64 position is split into a float32 point and a float32
remainder, and a separation is the difference of the points, exact in float32 for two nearby
points (Sterbenz's lemma), plus the difference of the remainders: as accurate as a float64
difference rounded to float32, with no float64 arithmetic, which runs at 1/32 of the float32 rate
on consumer GPUs (`separationPrecision = 'float64'`). `separationPrecision = 'float32'` takes
separations from the points alone, for comparison. A density change of one step can be smaller
than a float32 density's rounding at 1000 kg/m^3, 6e-5, and would be lost every step, so the
integration stays float64.

Every particle sums over its own neighbors, as in `pysurf.sphCompiled`: each pair is evaluated
from both sides, and no two threads write to the same particle. Threads visit particles in the
hash grid's cell order, so neighboring threads read neighboring particles, and each candidate is
first tested on its float32 distance, so the precise separation is taken for neighbors only. The
grid's cells are one support across, and its dimensions cover the domain the solver is given, so
no two occupied cells share a hash; particles outside that domain are still found, at the cost of
extra candidates.

A periodic axis is y in 3D, on [0, period): a particle within a support of the seam searches a
second time from its image across it. The period must exceed twice the support, as the solver
requires, so no neighbor is reached from both.

Each particle carries its own smoothing length, none longer than the one the sums are made with,
which sizes the grid's cells: a particle searches out to its own h plus the longest, and each pair
takes the mean of its two lengths, h_ij = (h_i + h_j) / 2, with the kernel's normalization at h_ij
(`pysurf.sphRefinement`). With one length throughout the sums are the uniform ones. Particle
shifting takes one length throughout.

----------------------------------------------------------------------
                            Validation status
----------------------------------------------------------------------

Nothing here is a new model. tests/testSphGpu.py checks every sum against its array counterpart in
`pysurf.sphSolver` on random particle clouds in 2D and 3D, with and without a periodic axis, to
float32 rounding, on Warp's CPU device and on CUDA where present, the velocity gradients, the
limited artificial viscosity and the delta-LES-SPH closure's coefficients, viscosity and diffusion
among them, with device steps against host steps and the array solver with the closure on, and
tests/testSphRefinement.py
the sums the deltaSph scheme uses on clouds of mixed smoothing lengths; the bed enforcement against
`BedBoundary.enforce` to 1e-12 in 2D and 3D (tests/testPaddle.py: with a flap's tilted face too,
the paddle's placement bit for bit with the host's over 1000 steps, and the water column in front of it
within 1e-7), and the height-field enforcement against
`HeightFieldBoundary.enforce` to 1e-12; a solver run on this backend against the compiled
backend; the device-resident steps against the host steps in a tank and over a bed; and a still
tank at rest. tests/testValidationGpuBackend.py repeats the CPU backends' validation cases on it.
tests/testSphEnergy.py checks the device steps' energy budget against the change of the fluid's
energy (closure), against the array solver's budget, and the device step against changing when the
budget is on.

Sean Bowman [11/05/2026]

'''

# Standard library imports
from __future__ import annotations

import math

# Third-party imports
import numpy as np
import warp as wp

# Local imports
from pysurf.sphBoundaries import BedBoundary, ContainerBoundary, HeightFieldBoundary
from pysurf.sphEnergy import deviceTerms, secantThreshold
from pysurf.sphSolver import (antiClumpingPower, antiClumpingWeight, closureCap, closureDiffusion, closureFilterRatio,
                              closureSmagorinsky, correctionFloor, freeSurfaceDivergence, freeSurfaceLopsidedness,
                              limiterCloseDistance, limiterFoldWidth, localShiftingCoefficient, momentumCorrectionForms,
                              reverseWeighting, surfaceGradient)

wp.config.quiet = True

viscositySoftening = wp.constant(0.01)          # [-] as in sphSolver: mu_ij's denominator r^2 + 0.01 h^2
closeDistance = wp.constant(limiterCloseDistance)   # [-] of h_ij, where the limited viscosity's reconstruction fades
foldWidth = wp.constant(limiterFoldWidth)           # [-] of h_ij, the fade's width
candidateMargin = wp.constant(1.0001)           # [-] on r^2: float32 distances near 30 m are good to 1e-4 of a support
# The delta-LES-SPH closure's constants, as in sphSolver: (C_S l / h)^2 and (C_delta l / h)^2, l = 2h, and the cap
smagorinskySquared = wp.constant((closureSmagorinsky * closureFilterRatio)**2)
diffusionSquared = wp.constant((closureDiffusion * closureFilterRatio)**2)
coefficientCap = wp.constant(closureCap)
elasticThreshold = wp.constant(wp.float64(secantThreshold))  # [-] of rho0, as in sphEnergy.elasticSlope
taitExponent = 7.0                              # as in sphSolver
maxGridCells = 2**25                            # cap on the hash grid's cells, 256 MB of cell ranges

# The device arrays of a particle system, about 141 bytes a particle: the float64 state, its float32
# copies for the pair sums, and their results
layout = {'positions': wp.vec3d, 'velocities64': wp.vec3d, 'densities64': wp.float64, 'points': wp.vec3,
          'lows': wp.vec3, 'velocities': wp.vec3, 'densities': float, 'deviations': float, 'pressures': float,
          'masses': float, 'lengths': float, 'fluid': wp.uint8, 'accelerations': wp.vec3, 'vector': wp.vec3,
          'scalar': float}
# The shifting fields, about 68 bytes a particle more, made only for a run that shifts. grad C has its
# own name: 'gradients' holds the velocity gradients (mat33) of the viscosity limiter and the closure
shiftingLayout = {'concentrationGradients': wp.vec3, 'normals': wp.vec3, 'divergence': float, 'densityGradients': wp.vec3,
                  'shifts': wp.vec3, 'densityChanges': float, 'velocityChanges': wp.vec3}
diffusionModes = {'none': 0, 'molteni': 1, 'hydrostatic': 2, 'antuono': 3}
momentumModes = {form: mode for mode, form in enumerate(momentumCorrectionForms)}   # none 0, pairAverage 1, reverse 2

def budgetLayout(capacity: int) -> dict:

    '''

    The energy budget's device arrays for `capacity` particles, 216 bytes a particle, made only for
    a run that tracks it: each fluid particle's acceleration parts and density-rate parts of the
    step, and its running total of each term in `sphEnergy.deviceTerms`.

    '''

    return {'accelerationParts': ((capacity, 6), wp.vec3), 'rateParts': ((capacity, 4), float),
            'energies': ((capacity, len(deviceTerms)), wp.float64)}

#----------------------------------------------------------------------#
# -- Device Functions -- #
#----------------------------------------------------------------------#

@wp.func
def cubicValue(r: float, h: float, sigma: float) -> float:

    '''The cubic spline W(r).'''

    q = r / h
    if q < 1.0:
        return sigma * (1.0 - 1.5 * q * q + 0.75 * q * q * q)
    if q < 2.0:
        rest = 2.0 - q
        return sigma * 0.25 * rest * rest * rest
    return 0.0

@wp.func
def cubicSlope(r: float, h: float, sigma: float) -> float:

    '''The cubic spline dW/dr.'''

    q = r / h
    if q < 1.0:
        return sigma * (-3.0 * q + 2.25 * q * q) / h
    if q < 2.0:
        rest = 2.0 - q
        return sigma * (-0.75 * rest * rest) / h
    return 0.0

@wp.func
def wendlandValue(r: float, h: float, sigma: float) -> float:

    '''The Wendland C2 W(r) = sigma (1 - q/2)^4 (2q + 1), q = r / h < 2.'''

    q = r / h
    if q < 2.0:
        rest = 1.0 - 0.5 * q
        square = rest * rest
        return sigma * square * square * (2.0 * q + 1.0)
    return 0.0

@wp.func
def wendlandSlope(r: float, h: float, sigma: float) -> float:

    '''The Wendland C2 dW/dr = -5 sigma q (1 - q/2)^3 / h.'''

    q = r / h
    if q < 2.0:
        rest = 1.0 - 0.5 * q
        return -5.0 * sigma * q * rest * rest * rest / h
    return 0.0

@wp.func
def kernelValue(r: float, h: float, sigma: float, kind: int) -> float:

    '''W(r) of the kernel `kind` names: 0 the cubic spline, 1 the Wendland C2.'''

    if kind == 1:
        return wendlandValue(r, h, sigma)
    return cubicValue(r, h, sigma)

@wp.func
def kernelSlope(r: float, h: float, sigma: float, kind: int) -> float:

    '''dW/dr of the kernel `kind` names: 0 the cubic spline, 1 the Wendland C2.'''

    if kind == 1:
        return wendlandSlope(r, h, sigma)
    return cubicSlope(r, h, sigma)

@wp.func
def imageCount(point: wp.vec3, period: float, support: float) -> int:

    '''Searches a particle makes: one, or two within a support of the periodic seam.'''

    if period > 0.0:
        if point[1] < support or point[1] > period - support:
            return 2
    return 1

@wp.func
def imageShift(point: wp.vec3, period: float, image: int) -> float:

    '''The y shift of a search: none for the first, across the seam for the second [m].'''

    if image == 0:
        return 0.0
    if point[1] < 0.5 * period:
        return period
    return -period

@wp.func
def separation(coarse: wp.vec3, pointI: wp.vec3, pointJ: wp.vec3, lowI: wp.vec3, lowJ: wp.vec3, offset: wp.vec3,
               precise: int) -> wp.vec3:

    '''

    r_i - r_j, r_i shifted by `offset`. Precise, from each float64 position split into a float32
    point and a float32 remainder: two nearby points differ exactly in float32 (Sterbenz), so the
    separation keeps the float64 positions' digits. Otherwise the float32 `coarse` separation of the
    points.

    '''

    if precise != 0:
        return (pointI - pointJ) + offset + (lowI - lowJ)
    return coarse

@wp.func
def single(value: wp.vec3d) -> wp.vec3:

    '''A float64 vector as float32.'''

    return wp.vec3(wp.float32(value[0]), wp.float32(value[1]), wp.float32(value[2]))

@wp.func
def double(value: wp.vec3) -> wp.vec3d:

    '''A float32 vector as float64.'''

    return wp.vec3d(wp.float64(value[0]), wp.float64(value[1]), wp.float64(value[2]))

@wp.func
def normalization(unit: float, h: float, dims: int) -> float:

    '''The kernel's sigma at smoothing length h: its sigma at h = 1 over h^dims.'''

    if dims == 2:
        return unit / (h * h)
    return unit / (h * h * h)

#----------------------------------------------------------------------#
# -- Pair Sums -- #
#----------------------------------------------------------------------#

@wp.func
def elasticEnergy(density: wp.float64, referenceDensity: wp.float64, scale: wp.float64, tension: int) -> wp.float64:

    '''`sphEnergy.elasticEnergy`, e(rho) per unit mass, with `scale` = c0^2 / 7.'''

    x = density / referenceDensity - wp.float64(1.0)
    polynomial = wp.float64(21.0) + x * (wp.float64(35.0) + x * (wp.float64(35.0) + x * (wp.float64(21.0)
                                         + x * (wp.float64(7.0) + x))))
    energy = scale * x * x * polynomial / (wp.float64(6.0) * (wp.float64(1.0) + x))
    if tension == 0 and x < wp.float64(0.0):
        energy = wp.float64(0.0)
    return energy

@wp.func
def elasticSlope(before: wp.float64, after: wp.float64, referenceDensity: wp.float64, scale: wp.float64,
                 tension: int) -> wp.float64:

    '''`sphEnergy.elasticSlope`: the secant of e, or p / rho^2 at the midpoint for a change under 1e-10 rho0.'''

    change = after - before
    middle = wp.float64(0.5) * (before + after)
    ratio = middle / referenceDensity
    square = ratio * ratio
    pressure = scale * referenceDensity * (square * square * square * ratio - wp.float64(1.0))
    if tension == 0:
        pressure = wp.max(pressure, wp.float64(0.0))
    slope = pressure / (middle * middle)
    if wp.abs(change) > elasticThreshold * referenceDensity:
        slope = (elasticEnergy(after, referenceDensity, scale, tension)
                 - elasticEnergy(before, referenceDensity, scale, tension)) / change
    return slope

@wp.func
def pressureAbove(x: float, table: wp.array(dtype = float), start: float, spacing: float, pressed: int) -> float:

    '''

    The pressure on the surface above x [Pa], linear between the table's nodes and its end value past
    them; 0 without `pressed` (`WcsphSolver.attachSurfacePressure`).

    '''

    if pressed == 0:
        return 0.0
    last = table.shape[0] - 1
    place = wp.clamp((x - start) / spacing, 0.0, float(last))
    node = wp.min(int(place), last - 1)
    share = place - float(node)
    return (1.0 - share) * table[node] + share * table[node + 1]

@wp.kernel
def accelerationKernel(grid: wp.uint64, points: wp.array(dtype = wp.vec3), lows: wp.array(dtype = wp.vec3),
                       precise: int, period: float, kind: int, velocities: wp.array(dtype = wp.vec3),
                       densities: wp.array(dtype = float), pressures: wp.array(dtype = float),
                       masses: wp.array(dtype = float), fluid: wp.array(dtype = wp.uint8),
                       lengths: wp.array(dtype = float), maxLength: float, sigmaUnit: float, dims: int,
                       soundSpeed: float, alpha: float, boundaryFactor: float, gravity: wp.vec3,
                       gradients: wp.array(dtype = wp.mat33), limited: int, closure: int,
                       eddyAlphas: wp.array(dtype = float), referenceDensity: float, waterTerm: float,
                       momentum: int, momentumMatrices: wp.array(dtype = wp.mat33), kernelSums: wp.array(dtype = float),
                       pairFloor: float, surfaceTable: wp.array(dtype = float), tableStart: float, tableSpacing: float,
                       pressed: int, result: wp.array(dtype = wp.vec3), budget: int,
                       parts: wp.array2d(dtype = wp.vec3)):

    '''

    a_i = -sum_j m_j (p_i / rho_i^2 + p_j / rho_j^2 + Pi_ij) grad W_ij + g on the fluid, zero on the
    boundary, each pair at h_ij = (h_i + h_j) / 2. With `momentum` 1 or 2 the gradient takes the
    pair average or the reverse form of the kernel gradient correction, from `momentumMatrices` and
    `kernelSums` (`momentumMatrixKernel`; `sphSolver.pairAccelerations`), the pair average falling
    back to grad W_ij where det((M_i + M_j) / 2) < `pairFloor`. With `pressed`, both pressures of a
    pair are taken over the pressure on the surface above i (`pressureAbove`). With `limited`, a fluid pair's Pi_ij takes its
    velocity difference less its linear part from the velocity `gradients`
    (`sphSolver.limitedVelocityDifference`) and acts where both differences approach. With `closure`
    1, every fluid pair's Pi_ij adds the physical viscosity's term (`sphSolver.closureViscosity` with
    zero eddy coefficients), `waterTerm` being K nu / c0; with 2, the delta-LES-SPH term, which adds
    the particles' `eddyAlphas` (`closureKernel`). With `budget`, each fluid
    particle's `parts` row takes its acceleration from the pressure and the viscosity of fluid and
    of boundary neighbors, in `sphEnergy.deviceTerms` order, for the energy budget.

    '''

    i = wp.hash_grid_point_id(grid, wp.tid())
    if fluid[i] == wp.uint8(0):
        result[i] = wp.vec3(0.0, 0.0, 0.0)
        return
    lengthI = lengths[i]
    reach = lengthI + maxLength
    limit = candidateMargin * reach * reach
    pointI = points[i]
    lowI = lows[i]
    velocityI = velocities[i]
    densityI = densities[i]
    above = pressureAbove(pointI[0], surfaceTable, tableStart, tableSpacing, pressed)
    own = (pressures[i] - above) / (densityI * densityI)
    gradientI = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    if limited != 0:
        gradientI = gradients[i]
    alphaI = float(0.0)
    if closure == 2:
        alphaI = eddyAlphas[i]
    identity = wp.identity(n = 3, dtype = float)
    matrixI = identity
    sumI = float(1.0)
    if momentum != 0:
        matrixI = momentumMatrices[i]
        sumI = kernelSums[i]
    total = wp.vec3(0.0, 0.0, 0.0)
    pressureFluid = wp.vec3(0.0, 0.0, 0.0)
    viscosityFluid = wp.vec3(0.0, 0.0, 0.0)
    pressureWall = wp.vec3(0.0, 0.0, 0.0)
    viscosityWall = wp.vec3(0.0, 0.0, 0.0)
    for image in range(imageCount(pointI, period, reach)):
        offset = wp.vec3(0.0, imageShift(pointI, period, image), 0.0)
        origin = pointI + offset
        query = wp.hash_grid_query(grid, origin, reach)
        j = int(0)
        while wp.hash_grid_query_next(query, j):
            pointJ = points[j]
            coarse = origin - pointJ
            if wp.dot(coarse, coarse) >= limit or j == i:
                continue
            d = separation(coarse, pointI, pointJ, lowI, lows[j], offset, precise)
            r = wp.length(d)
            h = 0.5 * (lengthI + lengths[j])
            if r >= 2.0 * h or r < 1.0e-12:
                continue
            densityJ = densities[j]
            approach = wp.dot(velocityI - velocities[j], d)
            plain = approach
            viscosity = float(0.0)
            if approach < 0.0 and limited != 0 and fluid[j] != wp.uint8(0):
                rampI = gradientI * d
                rampJ = gradients[j] * d
                slopeI = wp.dot(d, rampI)
                slopeJ = wp.dot(d, rampJ)
                limiter = float(0.0)
                if slopeI * slopeJ > 0.0:
                    ratio = slopeI / slopeJ
                    limiter = wp.min(1.0, 4.0 * ratio / ((1.0 + ratio) * (1.0 + ratio)))
                    eta = r / h
                    if eta < closeDistance:
                        fade = (eta - closeDistance) / foldWidth
                        limiter = limiter * wp.exp(-fade * fade)
                approach = wp.dot(velocityI - velocities[j] - (0.5 * limiter) * (rampI + rampJ), d)
            if approach < 0.0:
                mu = h * approach / (r * r + viscositySoftening * h * h)
                viscosity = -alpha * soundSpeed * mu / (0.5 * (densityI + densityJ))
                if fluid[j] == wp.uint8(0):
                    viscosity = viscosity * boundaryFactor
            if closure != 0 and fluid[j] != wp.uint8(0):
                # alpha_ij = K nu / (c0 h_ij) + the harmonic mean of the two eddy alphas, on every pair
                mean = float(0.0)
                if closure == 2:
                    alphaJ = eddyAlphas[j]
                    both = alphaI + alphaJ
                    if both > 0.0:
                        mean = 2.0 * alphaI * alphaJ / both
                viscosity += -(waterTerm / h + mean) * soundSpeed * h * referenceDensity * plain \
                    / (r * r * densityI * densityJ)
            slope = kernelSlope(r, h, normalization(sigmaUnit, h, dims), kind)
            # The uncorrected sum keeps its own arithmetic, so its float32 rounding is unchanged
            pressureJ = pressures[j] - above
            pressurePart = -(own + pressureJ / (densityJ * densityJ)) * masses[j] * slope / r * d
            viscousPart = -viscosity * masses[j] * slope / r * d
            if momentum == 0:
                coefficient = -(own + pressureJ / (densityJ * densityJ) + viscosity) * masses[j]
                total += coefficient * slope / r * d
            else:
                if momentum == 1:
                    meanMatrix = 0.5 * (matrixI + momentumMatrices[j])
                    if wp.determinant(meanMatrix) >= pairFloor:
                        pairMatrix = (0.5 * (sumI + kernelSums[j])) * wp.inverse(meanMatrix)
                        pressurePart = pairMatrix * pressurePart
                        viscousPart = pairMatrix * viscousPart
                else:
                    other = pressureJ / (densityJ * densityJ)
                    pressurePart = -masses[j] * ((own * momentumMatrices[j] + other * matrixI) * (slope / r * d))
                total += pressurePart + viscousPart
            if budget != 0:
                if fluid[j] != wp.uint8(0):
                    pressureFluid += pressurePart
                    viscosityFluid += viscousPart
                else:
                    pressureWall += pressurePart
                    viscosityWall += viscousPart
    result[i] = total + gravity
    if budget != 0:
        parts[i, 0] = pressureFluid
        parts[i, 1] = viscosityFluid
        parts[i, 2] = pressureWall
        parts[i, 3] = viscosityWall
        # The rolling frame's and the standoff force's, which their kernels fill when they run
        parts[i, 4] = wp.vec3(0.0, 0.0, 0.0)
        parts[i, 5] = wp.vec3(0.0, 0.0, 0.0)

@wp.func
def hydrostaticDifference(vertical: float, meanDeviation: float, referenceDensity: float, gravityOverSound: float) -> float:

    '''

    `sphSolver.hydrostaticDensityDifference`: rho0 (g / c0^2) (z_i - z_j) (rho_bar / rho0)^(2 - gamma),
    gamma = 7, with rho_bar / rho0 = 1 + the mean deviation over rho0.

    '''

    ratio = 1.0 + meanDeviation / referenceDensity
    square = ratio * ratio
    return referenceDensity * gravityOverSound * vertical / (square * square * ratio)

@wp.kernel
def continuityKernel(grid: wp.uint64, points: wp.array(dtype = wp.vec3), lows: wp.array(dtype = wp.vec3),
                     precise: int, period: float, kind: int, velocities: wp.array(dtype = wp.vec3),
                     masses: wp.array(dtype = float), fluid: wp.array(dtype = wp.uint8),
                     lengths: wp.array(dtype = float), maxLength: float, sigmaUnit: float, dims: int,
                     diffusion: int, diffusionFactor: float, densities: wp.array(dtype = float),
                     deviations: wp.array(dtype = float), referenceDensity: float, gravityOverSound: float,
                     upward: wp.vec3, corrections: wp.array(dtype = wp.mat33), corrected: int,
                     densityGradients: wp.array(dtype = wp.vec3), closure: int, eddyDeltas: wp.array(dtype = float),
                     twiceSound: float, result: wp.array(dtype = float), budget: int,
                     rateParts: wp.array2d(dtype = float)):

    '''

    d rho_i / dt = sum_j m_j (v_i - v_j) . grad W_ij over pairs with a fluid member, and with
    `diffusion` the delta-SPH term over fluid pairs (`sphSolver.densityDiffusionRate`): 1 for
    Molteni and Colagrossi's, 2 with the hydrostatic part subtracted, 3 with the projection of the
    renormalized `densityGradients` subtracted (`densityGradientKernel`). `diffusionFactor` is
    2 delta c0, which each pair takes times its h_ij; with `closure` each pair takes 2 c0 (that is,
    `twiceSound`) times the harmonic mean of the two particles' `eddyDeltas` instead (`closureKernel`).
    `deviations` are rho - rho0, so neighbors' differences keep their digits. With `corrected`,
    grad W_ij becomes L_i grad W_ij
    (`correctionKernel`). Each pair is taken at h_ij = (h_i + h_j) / 2. With `budget`, each fluid
    particle's `rateParts` row takes the plain sum over fluid and over boundary neighbors, the
    correction's part and the diffusion, for the energy budget.

    '''

    i = wp.hash_grid_point_id(grid, wp.tid())
    lengthI = lengths[i]
    reach = lengthI + maxLength
    limit = candidateMargin * reach * reach
    pointI = points[i]
    lowI = lows[i]
    velocityI = velocities[i]
    boundaryI = fluid[i] == wp.uint8(0)
    diffuses = diffusion != 0 and not boundaryI
    deviationI = float(0.0)
    gradientI = wp.vec3(0.0, 0.0, 0.0)
    deltaI = float(0.0)
    if diffuses:
        deviationI = deviations[i]
        if diffusion == 3:
            gradientI = densityGradients[i]
        if closure != 0:
            deltaI = eddyDeltas[i]
    correction = wp.identity(n = 3, dtype = float)
    if corrected != 0:
        correction = corrections[i]
    tracked = budget != 0 and not boundaryI
    total = float(0.0)
    continuity = float(0.0)
    plainFluid = float(0.0)
    plainWall = float(0.0)
    diffusive = float(0.0)
    for image in range(imageCount(pointI, period, reach)):
        offset = wp.vec3(0.0, imageShift(pointI, period, image), 0.0)
        origin = pointI + offset
        query = wp.hash_grid_query(grid, origin, reach)
        j = int(0)
        while wp.hash_grid_query_next(query, j):
            pointJ = points[j]
            coarse = origin - pointJ
            if wp.dot(coarse, coarse) >= limit or j == i:
                continue
            if boundaryI and fluid[j] == wp.uint8(0):
                continue
            d = separation(coarse, pointI, pointJ, lowI, lows[j], offset, precise)
            r = wp.length(d)
            h = 0.5 * (lengthI + lengths[j])
            if r >= 2.0 * h or r < 1.0e-12:
                continue
            slope = kernelSlope(r, h, normalization(sigmaUnit, h, dims), kind)
            increment = float(0.0)
            if corrected != 0:
                increment = masses[j] * wp.dot(velocityI - velocities[j], correction * d) * slope / r
            else:
                increment = masses[j] * wp.dot(velocityI - velocities[j], d) * slope / r
            total += increment
            if tracked:
                continuity += increment
                plain = masses[j] * wp.dot(velocityI - velocities[j], d) * slope / r
                if fluid[j] != wp.uint8(0):
                    plainFluid += plain
                else:
                    plainWall += plain
            if diffuses and fluid[j] != wp.uint8(0):
                deviationJ = deviations[j]
                difference = deviationJ - deviationI
                if diffusion == 2:
                    difference -= hydrostaticDifference(wp.dot(d, upward), 0.5 * (deviationI + deviationJ), referenceDensity,
                                                        gravityOverSound)
                elif diffusion == 3:
                    # less 1/2 (grad rho_i + grad rho_j) . (r_j - r_i), with d = r_i - r_j
                    difference += 0.5 * wp.dot(gradientI + densityGradients[j], d)
                factor = diffusionFactor
                if closure != 0:
                    deltaJ = eddyDeltas[j]
                    both = deltaI + deltaJ
                    factor = float(0.0)
                    if both > 0.0:
                        factor = twiceSound * 2.0 * deltaI * deltaJ / both
                increment = factor * h * masses[j] / densities[j] * difference * (-slope * r) \
                    / (r * r + viscositySoftening * h * h)
                total += increment
                if tracked:
                    diffusive += increment
    result[i] = total
    if tracked:
        rateParts[i, 0] = plainFluid
        rateParts[i, 1] = plainWall
        corrective = float(0.0)
        if corrected != 0:
            corrective = continuity - plainFluid - plainWall
        rateParts[i, 2] = corrective
        rateParts[i, 3] = diffusive

@wp.kernel
def densityGradientKernel(grid: wp.uint64, points: wp.array(dtype = wp.vec3), lows: wp.array(dtype = wp.vec3),
                          precise: int, period: float, kind: int, masses: wp.array(dtype = float),
                          densities: wp.array(dtype = float), deviations: wp.array(dtype = float),
                          fluid: wp.array(dtype = wp.uint8), lengths: wp.array(dtype = float), maxLength: float,
                          sigmaUnit: float, dims: int, corrections: wp.array(dtype = wp.mat33),
                          result: wp.array(dtype = wp.vec3)):

    '''

    `sphSolver.renormalizedDensityGradient`: grad rho_i = sum_j V_j (rho_j - rho_i) L_i grad_i W_ij over
    every neighbor, boundary particles included, from the `deviations` rho - rho0 so the differences
    keep their digits; zero on the boundary. Each pair is taken at h_ij = (h_i + h_j) / 2.

    '''

    i = wp.hash_grid_point_id(grid, wp.tid())
    if fluid[i] == wp.uint8(0):
        result[i] = wp.vec3(0.0, 0.0, 0.0)
        return
    lengthI = lengths[i]
    reach = lengthI + maxLength
    limit = candidateMargin * reach * reach
    pointI = points[i]
    lowI = lows[i]
    deviationI = deviations[i]
    total = wp.vec3(0.0, 0.0, 0.0)
    for image in range(imageCount(pointI, period, reach)):
        offset = wp.vec3(0.0, imageShift(pointI, period, image), 0.0)
        origin = pointI + offset
        query = wp.hash_grid_query(grid, origin, reach)
        j = int(0)
        while wp.hash_grid_query_next(query, j):
            pointJ = points[j]
            coarse = origin - pointJ
            if wp.dot(coarse, coarse) >= limit or j == i:
                continue
            d = separation(coarse, pointI, pointJ, lowI, lows[j], offset, precise)
            r = wp.length(d)
            h = 0.5 * (lengthI + lengths[j])
            if r >= 2.0 * h or r < 1.0e-12:
                continue
            slope = kernelSlope(r, h, normalization(sigmaUnit, h, dims), kind)
            total += (masses[j] / densities[j] * (deviations[j] - deviationI) * slope / r) * d
    result[i] = corrections[i] * total

@wp.kernel
def correctionKernel(grid: wp.uint64, points: wp.array(dtype = wp.vec3), lows: wp.array(dtype = wp.vec3),
                     precise: int, period: float, kind: int, masses: wp.array(dtype = float),
                     densities: wp.array(dtype = float), fluid: wp.array(dtype = wp.uint8),
                     lengths: wp.array(dtype = float), maxLength: float, sigmaUnit: float, dims: int,
                     planar: int, floor: float, result: wp.array(dtype = wp.mat33)):

    '''

    `sphSolver.correctionMatrices`: L_i = M_i^-1, M_i = sum_j V_j (x_j - x_i) (x) grad_i W_ij, the
    identity on the boundary and where det M < `floor`. In 2D (`planar`) the unused third axis
    carries a one on M's diagonal. Each pair is taken at h_ij = (h_i + h_j) / 2.

    '''

    i = wp.hash_grid_point_id(grid, wp.tid())
    identity = wp.identity(n = 3, dtype = float)
    if fluid[i] == wp.uint8(0):
        result[i] = identity
        return
    lengthI = lengths[i]
    reach = lengthI + maxLength
    limit = candidateMargin * reach * reach
    pointI = points[i]
    lowI = lows[i]
    total = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    for image in range(imageCount(pointI, period, reach)):
        offset = wp.vec3(0.0, imageShift(pointI, period, image), 0.0)
        origin = pointI + offset
        query = wp.hash_grid_query(grid, origin, reach)
        j = int(0)
        while wp.hash_grid_query_next(query, j):
            pointJ = points[j]
            coarse = origin - pointJ
            if wp.dot(coarse, coarse) >= limit or j == i:
                continue
            d = separation(coarse, pointI, pointJ, lowI, lows[j], offset, precise)
            r = wp.length(d)
            h = 0.5 * (lengthI + lengths[j])
            if r >= 2.0 * h or r < 1.0e-12:
                continue
            slope = kernelSlope(r, h, normalization(sigmaUnit, h, dims), kind)
            total += (-masses[j] / densities[j] * slope / r) * wp.outer(d, d)
    if planar != 0:
        total += wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    if wp.determinant(total) >= floor:
        result[i] = wp.inverse(total)
    else:
        result[i] = identity

@wp.kernel
def momentumMatrixKernel(grid: wp.uint64, points: wp.array(dtype = wp.vec3), lows: wp.array(dtype = wp.vec3),
                         precise: int, period: float, kind: int, masses: wp.array(dtype = float),
                         densities: wp.array(dtype = float), fluid: wp.array(dtype = wp.uint8),
                         lengths: wp.array(dtype = float), maxLength: float, sigmaUnit: float, dims: int,
                         planar: int, floor: float, mode: int, atWalls: int, alpha: float, beta: float,
                         matrices: wp.array(dtype = wp.mat33), sums: wp.array(dtype = float)):

    '''

    `sphSolver.momentumMatrices`: with `mode` 1, each fluid particle's M_i and kernel sum
    w_i = sum_j V_j W_ij, its own term included; with 2, B~_i = (D^beta L_i + alpha I) / (alpha + D^beta),
    D = det M_i, L_i = M_i^-1 where D >= `floor` and the identity elsewhere. The boundary takes the
    identity and a sum of one, and with `atWalls` 0 so does a fluid particle with a boundary particle
    in its support. In 2D (`planar`) M's unused third axis carries a one.

    '''

    i = wp.hash_grid_point_id(grid, wp.tid())
    identity = wp.identity(n = 3, dtype = float)
    if fluid[i] == wp.uint8(0):
        matrices[i] = identity
        sums[i] = 1.0
        return
    lengthI = lengths[i]
    reach = lengthI + maxLength
    limit = candidateMargin * reach * reach
    pointI = points[i]
    lowI = lows[i]
    total = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    kernelSum = masses[i] / densities[i] * kernelValue(0.0, lengthI, normalization(sigmaUnit, lengthI, dims), kind)
    besideWall = int(0)
    for image in range(imageCount(pointI, period, reach)):
        offset = wp.vec3(0.0, imageShift(pointI, period, image), 0.0)
        origin = pointI + offset
        query = wp.hash_grid_query(grid, origin, reach)
        j = int(0)
        while wp.hash_grid_query_next(query, j):
            pointJ = points[j]
            coarse = origin - pointJ
            if wp.dot(coarse, coarse) >= limit or j == i:
                continue
            d = separation(coarse, pointI, pointJ, lowI, lows[j], offset, precise)
            r = wp.length(d)
            h = 0.5 * (lengthI + lengths[j])
            if r >= 2.0 * h or r < 1.0e-12:
                continue
            if fluid[j] == wp.uint8(0):
                besideWall = 1
            sigma = normalization(sigmaUnit, h, dims)
            volume = masses[j] / densities[j]
            total += (-volume * kernelSlope(r, h, sigma, kind) / r) * wp.outer(d, d)
            kernelSum += volume * kernelValue(r, h, sigma, kind)
    if atWalls == 0 and besideWall != 0:
        matrices[i] = identity
        sums[i] = 1.0
        return
    if planar != 0:
        total += wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    sums[i] = kernelSum
    if mode == 1:
        matrices[i] = total
    else:
        determinant = wp.determinant(total)
        correction = identity
        if determinant >= floor:
            correction = wp.inverse(total)
        weight = wp.pow(wp.max(determinant, 0.0), beta)
        matrices[i] = (weight * correction + alpha * identity) / (alpha + weight)

@wp.kernel
def velocityGradientKernel(grid: wp.uint64, points: wp.array(dtype = wp.vec3), lows: wp.array(dtype = wp.vec3),
                           precise: int, period: float, kind: int, velocities: wp.array(dtype = wp.vec3),
                           masses: wp.array(dtype = float), densities: wp.array(dtype = float),
                           fluid: wp.array(dtype = wp.uint8), lengths: wp.array(dtype = float), maxLength: float,
                           sigmaUnit: float, dims: int, planar: int, floor: float,
                           result: wp.array(dtype = wp.mat33)):

    '''

    `sphSolver.velocityGradients`: G_i = S_i M_i^-1 over fluid neighbors, S_i = sum_j V_j
    (v_j - v_i) (x) grad_i W_ij and M_i = sum_j V_j (x_j - x_i) (x) grad_i W_ij; zero on the
    boundary and where det M < `floor`. In 2D (`planar`) the unused third axis carries a one on M's
    diagonal. Each pair is taken at h_ij = (h_i + h_j) / 2.

    '''

    i = wp.hash_grid_point_id(grid, wp.tid())
    zero = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    if fluid[i] == wp.uint8(0):
        result[i] = zero
        return
    lengthI = lengths[i]
    reach = lengthI + maxLength
    limit = candidateMargin * reach * reach
    pointI = points[i]
    lowI = lows[i]
    velocityI = velocities[i]
    rises = zero
    offsets = zero
    for image in range(imageCount(pointI, period, reach)):
        offset = wp.vec3(0.0, imageShift(pointI, period, image), 0.0)
        origin = pointI + offset
        query = wp.hash_grid_query(grid, origin, reach)
        j = int(0)
        while wp.hash_grid_query_next(query, j):
            pointJ = points[j]
            coarse = origin - pointJ
            if wp.dot(coarse, coarse) >= limit or j == i or fluid[j] == wp.uint8(0):
                continue
            d = separation(coarse, pointI, pointJ, lowI, lows[j], offset, precise)
            r = wp.length(d)
            h = 0.5 * (lengthI + lengths[j])
            if r >= 2.0 * h or r < 1.0e-12:
                continue
            weight = masses[j] / densities[j] * kernelSlope(r, h, normalization(sigmaUnit, h, dims), kind) / r
            # grad_i W_ij = slope d / r, and x_j - x_i = -d
            rises += weight * wp.outer(velocities[j] - velocityI, d)
            offsets += -weight * wp.outer(d, d)
    if planar != 0:
        offsets += wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    if wp.determinant(offsets) >= floor:
        result[i] = rises * wp.inverse(offsets)
    else:
        result[i] = zero

@wp.kernel
def closureKernel(gradients: wp.array(dtype = wp.mat33), fluid: wp.array(dtype = wp.uint8),
                  lengths: wp.array(dtype = float), soundSpeed: float, factorK: float,
                  alphas: wp.array(dtype = float), deltas: wp.array(dtype = float)):

    '''

    `sphSolver.closureCoefficients`: alpha_i = K (C_S l)^2 ||D|| / (c0 h) and delta_i =
    (C_delta l)^2 ||D|| / (c0 h), l = 2h, ||D|| = sqrt(2 D:D) of the velocity `gradients`, each at
    most the cap; zero on the boundary.

    '''

    i = wp.tid()
    if fluid[i] == wp.uint8(0):
        alphas[i] = 0.0
        deltas[i] = 0.0
        return
    gradient = gradients[i]
    strain = 0.5 * (gradient + wp.transpose(gradient))
    norm = wp.sqrt(2.0 * wp.ddot(strain, strain))
    # (C l)^2 ||D|| / (c0 h) = (C l / h)^2 h ||D|| / c0
    scale = lengths[i] * norm / soundSpeed
    alphas[i] = wp.min(factorK * smagorinskySquared * scale, coefficientCap)
    deltas[i] = wp.min(diffusionSquared * scale, coefficientCap)

@wp.kernel
def xsphKernel(grid: wp.uint64, points: wp.array(dtype = wp.vec3), lows: wp.array(dtype = wp.vec3),
               precise: int, period: float, kind: int, velocities: wp.array(dtype = wp.vec3), densities: wp.array(dtype = float),
               masses: wp.array(dtype = float), fluid: wp.array(dtype = wp.uint8),
               lengths: wp.array(dtype = float), maxLength: float, sigmaUnit: float, dims: int,
               epsilon: float, result: wp.array(dtype = wp.vec3)):

    '''v_i + epsilon sum_j (m_j / rho_bar_ij) (v_j - v_i) W_ij over fluid pairs; boundary rows unchanged.'''

    i = wp.hash_grid_point_id(grid, wp.tid())
    velocityI = velocities[i]
    if fluid[i] == wp.uint8(0):
        result[i] = velocityI
        return
    lengthI = lengths[i]
    reach = lengthI + maxLength
    limit = candidateMargin * reach * reach
    pointI = points[i]
    lowI = lows[i]
    densityI = densities[i]
    correction = wp.vec3(0.0, 0.0, 0.0)
    for image in range(imageCount(pointI, period, reach)):
        offset = wp.vec3(0.0, imageShift(pointI, period, image), 0.0)
        origin = pointI + offset
        query = wp.hash_grid_query(grid, origin, reach)
        j = int(0)
        while wp.hash_grid_query_next(query, j):
            pointJ = points[j]
            coarse = origin - pointJ
            if wp.dot(coarse, coarse) >= limit or j == i:
                continue
            if fluid[j] == wp.uint8(0):
                continue
            d = separation(coarse, pointI, pointJ, lowI, lows[j], offset, precise)
            r = wp.length(d)
            h = 0.5 * (lengthI + lengths[j])
            if r >= 2.0 * h:
                continue
            value = kernelValue(r, h, normalization(sigmaUnit, h, dims), kind)
            weight = masses[j] * value / (0.5 * (densityI + densities[j]))
            correction += weight * (velocities[j] - velocityI)
    result[i] = velocityI + epsilon * correction

@wp.kernel
def shepardKernel(grid: wp.uint64, points: wp.array(dtype = wp.vec3), lows: wp.array(dtype = wp.vec3),
                  precise: int, period: float, kind: int, densities: wp.array(dtype = float), masses: wp.array(dtype = float),
                  lengths: wp.array(dtype = float), maxLength: float, sigmaUnit: float, dims: int, result: wp.array(dtype = float)):

    '''rho_i = sum_j m_j W_ij / sum_j (m_j / rho_j) W_ij, the particle itself included, at h_ij = (h_i + h_j) / 2.'''

    i = wp.hash_grid_point_id(grid, wp.tid())
    lengthI = lengths[i]
    reach = lengthI + maxLength
    limit = candidateMargin * reach * reach
    pointI = points[i]
    lowI = lows[i]
    own = normalization(sigmaUnit, lengthI, dims)
    numerator = masses[i] * own
    denominator = masses[i] / densities[i] * own
    for image in range(imageCount(pointI, period, reach)):
        offset = wp.vec3(0.0, imageShift(pointI, period, image), 0.0)
        origin = pointI + offset
        query = wp.hash_grid_query(grid, origin, reach)
        j = int(0)
        while wp.hash_grid_query_next(query, j):
            pointJ = points[j]
            coarse = origin - pointJ
            if wp.dot(coarse, coarse) >= limit or j == i:
                continue
            d = separation(coarse, pointI, pointJ, lowI, lows[j], offset, precise)
            r = wp.length(d)
            h = 0.5 * (lengthI + lengths[j])
            if r >= 2.0 * h:
                continue
            value = kernelValue(r, h, normalization(sigmaUnit, h, dims), kind)
            numerator += masses[j] * value
            denominator += masses[j] / densities[j] * value
    result[i] = numerator / denominator

@wp.func
def frameBody(gravity: wp.vec3, offset: wp.vec3, rateSquared: float, angular: float, dims: int) -> wp.vec3:

    '''

    `gravity` plus a rolling tank's Euler and centrifugal terms at `offset` from its pivot,
    -theta'' J(r) + theta'^2 r in the roll plane of x and the last axis (`rollingTank.rotationTerms`).

    '''

    if dims == 2:
        return gravity + wp.vec3(angular * offset[1] + rateSquared * offset[0],
                                 -angular * offset[0] + rateSquared * offset[1], 0.0)
    return gravity + wp.vec3(angular * offset[2] + rateSquared * offset[0], 0.0,
                             -angular * offset[0] + rateSquared * offset[2])

@wp.kernel
def rotationKernel(points: wp.array(dtype = wp.vec3), velocities: wp.array(dtype = wp.vec3),
                   fluid: wp.array(dtype = wp.uint8), pivot: wp.vec3, rate: float, angular: float, dims: int,
                   accelerations: wp.array(dtype = wp.vec3), budget: int, turn: wp.vec3,
                   parts: wp.array2d(dtype = wp.vec3)):

    '''A rolling tank's Euler, centrifugal and Coriolis terms added to each fluid particle's acceleration.
    With `budget` they go to `parts` column 4 with `turn`, the turned gravity less gravity at rest.'''

    i = wp.tid()
    if fluid[i] == wp.uint8(0):
        return
    v = velocities[i]
    # -2 theta' J(v), J(v) = (-v_vertical, v_x), the vertical z in 3D and y in 2D
    coriolis = wp.vec3(2.0 * rate * v[2], 0.0, -2.0 * rate * v[0])
    if dims == 2:
        coriolis = wp.vec3(2.0 * rate * v[1], -2.0 * rate * v[0], 0.0)
    frame = frameBody(coriolis, points[i] - pivot, rate * rate, angular, dims)
    accelerations[i] = accelerations[i] + frame
    if budget != 0:
        parts[i, 4] = turn + frame

@wp.kernel
def wallPressureKernel(grid: wp.uint64, points: wp.array(dtype = wp.vec3), lows: wp.array(dtype = wp.vec3),
                       precise: int, period: float, kind: int, fluid: wp.array(dtype = wp.uint8),
                       densities: wp.array(dtype = float), pressures: wp.array(dtype = float),
                       lengths: wp.array(dtype = float), maxLength: float, sigmaUnit: float, dims: int, gravity: wp.vec3, referenceDensity: wp.float64, stiffness: wp.float64,
                       densities64: wp.array(dtype = wp.float64), surfaceTable: wp.array(dtype = float),
                       tableStart: float, tableSpacing: float, pressed: int, pivot: wp.vec3, rateSquared: float,
                       angular: float):

    '''

    `sphSolver.extrapolatedWallPressure` on each boundary particle, with the density that carries
    the pressure, held at the pressure on the surface above it (`pressureAbove`) or over. Only
    boundary entries are written and only fluid entries read. In a rolling tank `gravity` is the
    turned gravity, and each wall particle adds the frame's Euler and centrifugal terms where it
    stands (`frameBody`; zero rates leave gravity as it is).

    '''

    i = wp.hash_grid_point_id(grid, wp.tid())
    if fluid[i] != wp.uint8(0):
        return
    lengthI = lengths[i]
    reach = lengthI + maxLength
    limit = candidateMargin * reach * reach
    pointI = points[i]
    lowI = lows[i]
    body = frameBody(gravity, pointI - pivot, rateSquared, angular, dims)
    weight = float(0.0)
    total = float(0.0)
    for image in range(imageCount(pointI, period, reach)):
        offset = wp.vec3(0.0, imageShift(pointI, period, image), 0.0)
        origin = pointI + offset
        query = wp.hash_grid_query(grid, origin, reach)
        j = int(0)
        while wp.hash_grid_query_next(query, j):
            if fluid[j] == wp.uint8(0):
                continue
            pointJ = points[j]
            coarse = origin - pointJ
            if wp.dot(coarse, coarse) >= limit:
                continue
            d = separation(coarse, pointI, pointJ, lowI, lows[j], offset, precise)
            r = wp.length(d)
            h = 0.5 * (lengthI + lengths[j])
            if r >= 2.0 * h:
                continue
            value = kernelValue(r, h, normalization(sigmaUnit, h, dims), kind)
            weight += value
            total += value * (pressures[j] + densities[j] * wp.dot(body, d))
    pressure = float(0.0)
    if weight > 0.0:
        pressure = wp.max(total / weight, pressureAbove(pointI[0], surfaceTable, tableStart, tableSpacing, pressed))
    pressures[i] = pressure
    density = referenceDensity * wp.pow(wp.float64(1.0) + wp.float64(pressure) / stiffness, wp.float64(1.0 / 7.0))
    densities64[i] = density
    densities[i] = wp.float32(density)

@wp.kernel
def wallVelocityKernel(grid: wp.uint64, points: wp.array(dtype = wp.vec3), lows: wp.array(dtype = wp.vec3),
                       precise: int, period: float, kind: int, fluid: wp.array(dtype = wp.uint8),
                       velocities: wp.array(dtype = wp.vec3), lengths: wp.array(dtype = float), maxLength: float,
                       sigmaUnit: float, dims: int, result: wp.array(dtype = wp.vec3)):

    '''`sphSolver.noSlipWallVelocities` on each boundary particle; the fluid's entries are not written.'''

    i = wp.hash_grid_point_id(grid, wp.tid())
    if fluid[i] != wp.uint8(0):
        return
    lengthI = lengths[i]
    reach = lengthI + maxLength
    limit = candidateMargin * reach * reach
    pointI = points[i]
    lowI = lows[i]
    weight = float(0.0)
    total = wp.vec3(0.0, 0.0, 0.0)
    for image in range(imageCount(pointI, period, reach)):
        offset = wp.vec3(0.0, imageShift(pointI, period, image), 0.0)
        origin = pointI + offset
        query = wp.hash_grid_query(grid, origin, reach)
        j = int(0)
        while wp.hash_grid_query_next(query, j):
            if fluid[j] == wp.uint8(0):
                continue
            pointJ = points[j]
            coarse = origin - pointJ
            if wp.dot(coarse, coarse) >= limit:
                continue
            r = wp.length(separation(coarse, pointI, pointJ, lowI, lows[j], offset, precise))
            h = 0.5 * (lengthI + lengths[j])
            if r >= 2.0 * h:
                continue
            value = kernelValue(r, h, normalization(sigmaUnit, h, dims), kind)
            weight += value
            total += value * velocities[j]
    result[i] = velocities[i]
    if weight > 0.0:
        result[i] = 2.0 * velocities[i] - total / weight

@wp.kernel
def wallFrictionKernel(grid: wp.uint64, points: wp.array(dtype = wp.vec3), lows: wp.array(dtype = wp.vec3),
                       precise: int, period: float, kind: int, fluid: wp.array(dtype = wp.uint8),
                       velocities: wp.array(dtype = wp.vec3), wallVelocities: wp.array(dtype = wp.vec3),
                       densities: wp.array(dtype = float), masses: wp.array(dtype = float),
                       lengths: wp.array(dtype = float), maxLength: float, sigmaUnit: float, dims: int,
                       strength: float, accelerations: wp.array(dtype = wp.vec3)):

    '''

    The physical viscosity between each fluid particle and the wall particles around it, added to
    its acceleration: `sphSolver.closureViscosity` with zero eddy coefficients, against the walls'
    `wallVelocities` (`wallVelocityKernel`). `strength` is K nu rho0, K = 2 (dims + 2).

    '''

    i = wp.hash_grid_point_id(grid, wp.tid())
    if fluid[i] == wp.uint8(0):
        return
    lengthI = lengths[i]
    reach = lengthI + maxLength
    limit = candidateMargin * reach * reach
    pointI = points[i]
    lowI = lows[i]
    velocityI = velocities[i]
    total = wp.vec3(0.0, 0.0, 0.0)
    for image in range(imageCount(pointI, period, reach)):
        offset = wp.vec3(0.0, imageShift(pointI, period, image), 0.0)
        origin = pointI + offset
        query = wp.hash_grid_query(grid, origin, reach)
        j = int(0)
        while wp.hash_grid_query_next(query, j):
            if fluid[j] != wp.uint8(0):
                continue
            pointJ = points[j]
            coarse = origin - pointJ
            if wp.dot(coarse, coarse) >= limit:
                continue
            d = separation(coarse, pointI, pointJ, lowI, lows[j], offset, precise)
            r = wp.length(d)
            h = 0.5 * (lengthI + lengths[j])
            if r >= 2.0 * h or r < 1.0e-12:
                continue
            approach = wp.dot(velocityI - wallVelocities[j], d)
            slope = kernelSlope(r, h, normalization(sigmaUnit, h, dims), kind)
            total += (strength * approach / (r * r * densities[i] * densities[j]) * masses[j] * slope / r) * d
    accelerations[i] = accelerations[i] + total

@wp.kernel
def plateDragKernel(velocities: wp.array(dtype = wp.vec3d), fluid: wp.array(dtype = wp.uint8),
                    lagged: wp.array2d(dtype = wp.vec2d), weights: wp.array(dtype = wp.float64), total: wp.float64,
                    accelerations: wp.array(dtype = wp.vec3)):

    '''`plateDrag.PlateDrag.acceleration` added to each fluid particle's: sum_n w_n y_n less `total` v.'''

    i = wp.tid()
    if fluid[i] == wp.uint8(0):
        return
    v = velocities[i]
    drag = wp.vec2d(-total * v[0], -total * v[1])
    for n in range(weights.shape[0]):
        drag = drag + weights[n] * lagged[i, n]
    accelerations[i] = accelerations[i] + wp.vec3(wp.float32(drag[0]), wp.float32(drag[1]), 0.0)

@wp.kernel
def followKernel(velocities: wp.array(dtype = wp.vec3d), shares: wp.array(dtype = wp.float64),
                 lagged: wp.array2d(dtype = wp.vec2d)):

    '''`plateDrag.PlateDrag.follow`: each lagged copy closes its share of the way to the velocity.'''

    i, n = wp.tid()
    v = velocities[i]
    lagged[i, n] = lagged[i, n] + shares[n] * (wp.vec2d(v[0], v[1]) - lagged[i, n])

@wp.kernel
def probeKernel(grid: wp.uint64, points: wp.array(dtype = wp.vec3), kind: int, fluid: wp.array(dtype = wp.uint8),
                densities: wp.array(dtype = float), pressures: wp.array(dtype = float), masses: wp.array(dtype = float),
                lengths: wp.array(dtype = float), maxLength: float, sigmaUnit: float, dims: int,
                probes: wp.array(dtype = wp.vec3), probeLength: float, gravity: wp.vec3, pivot: wp.vec3,
                rateSquared: float, angular: float, result: wp.array(dtype = float), volumes: wp.array(dtype = float)):

    '''

    `sphSolver.probedWallPressure` at each probe point: the fluid's pressure carried to the point
    with the walls' body force (`frameBody`), and the fluid volume its support holds. Separations
    come from the float32 points alone, good to about 1e-7 of the distance from the origin.

    '''

    k = wp.tid()
    point = probes[k]
    reach = probeLength + maxLength
    body = frameBody(gravity, point - pivot, rateSquared, angular, dims)
    weight = float(0.0)
    total = float(0.0)
    volume = float(0.0)
    query = wp.hash_grid_query(grid, point, reach)
    j = int(0)
    while wp.hash_grid_query_next(query, j):
        if fluid[j] == wp.uint8(0):
            continue
        d = point - points[j]
        r = wp.length(d)
        h = 0.5 * (probeLength + lengths[j])
        if r >= 2.0 * h:
            continue
        value = kernelValue(r, h, normalization(sigmaUnit, h, dims), kind)
        weight += value
        volume += value * masses[j] / densities[j]
        total += value * (pressures[j] + densities[j] * wp.dot(body, d))
    pressure = float(0.0)
    if weight > 0.0:
        pressure = total / weight
    result[k] = pressure
    volumes[k] = volume

@wp.kernel
def shiftingFieldsKernel(grid: wp.uint64, points: wp.array(dtype = wp.vec3), lows: wp.array(dtype = wp.vec3),
                         precise: int, period: float, kind: int, densities: wp.array(dtype = float),
                         deviations: wp.array(dtype = float), masses: wp.array(dtype = float),
                         fluid: wp.array(dtype = wp.uint8), h: float, sigma: float, spacingKernel: float,
                         antiClumping: float, lopsidedness: float, gradients: wp.array(dtype = wp.vec3),
                         normals: wp.array(dtype = wp.vec3), divergence: wp.array(dtype = float),
                         densityGradients: wp.array(dtype = wp.vec3)):

    '''

    `sphSolver.shiftingFields` on the fluid, over every neighbor: grad C with the anti-clumping
    weight, grad C0 without it, div r and grad rho, its differences from the deviations rho - rho0.
    div r marks the free surface for `shiftKernel`: a lopsided support (`sphSolver.freeSurface`)
    sets it to -1, and a boundary particle's is set high, so no boundary particle reads as one.

    '''

    i = wp.hash_grid_point_id(grid, wp.tid())
    zero = wp.vec3(0.0, 0.0, 0.0)
    if fluid[i] == wp.uint8(0):
        gradients[i] = zero
        normals[i] = zero
        divergence[i] = 1.0e6
        densityGradients[i] = zero
        return
    support = 2.0 * h
    limit = candidateMargin * support * support
    pointI = points[i]
    lowI = lows[i]
    deviationI = deviations[i]
    gradient = zero
    plain = zero
    densityGradient = zero
    total = float(0.0)
    for image in range(imageCount(pointI, period, support)):
        offset = wp.vec3(0.0, imageShift(pointI, period, image), 0.0)
        origin = pointI + offset
        query = wp.hash_grid_query(grid, origin, support)
        j = int(0)
        while wp.hash_grid_query_next(query, j):
            pointJ = points[j]
            coarse = origin - pointJ
            if wp.dot(coarse, coarse) >= limit or j == i:
                continue
            d = separation(coarse, pointI, pointJ, lowI, lows[j], offset, precise)
            r = wp.length(d)
            if r >= support or r < 1.0e-12:
                continue
            volume = masses[j] / densities[j]
            slope = kernelSlope(r, h, sigma, kind)
            ratio = kernelValue(r, h, sigma, kind) / spacingKernel
            square = ratio * ratio
            weighted = volume * slope / r * d
            plain += weighted
            gradient += (1.0 + antiClumping * square * square) * weighted
            densityGradient += (deviations[j] - deviationI) * weighted
            total -= volume * slope * r
    gradients[i] = gradient
    normals[i] = plain
    if h * wp.length(plain) > lopsidedness:
        total = -1.0
    divergence[i] = total
    densityGradients[i] = densityGradient

@wp.kernel
def shiftKernel(grid: wp.uint64, points: wp.array(dtype = wp.vec3), lows: wp.array(dtype = wp.vec3), precise: int,
                period: float, kind: int, fluid: wp.array(dtype = wp.uint8), divergence: wp.array(dtype = float),
                gradients: wp.array(dtype = wp.vec3), normals: wp.array(dtype = wp.vec3),
                densityGradients: wp.array(dtype = wp.vec3), velocities: wp.array(dtype = wp.vec3),
                densities: wp.array(dtype = float), masses: wp.array(dtype = float), h: float, sigma: float,
                threshold: float, surfaceGradient: float, size: float, local: int, shifts: wp.array(dtype = wp.vec3),
                densityChanges: wp.array(dtype = float), velocityChanges: wp.array(dtype = wp.vec3)):

    '''

    `sphSolver.shiftingDisplacement`: no shift on the free surface or the boundary, the shift along
    the surface with a surface particle within the support, across the normal of
    `sphSolver.shiftingDisplacement`, the full shift elsewhere, and the density and velocity changes
    that go with it (`sphSolver.shiftedVelocityChange`).

    '''

    i = wp.hash_grid_point_id(grid, wp.tid())
    zero = wp.vec3(0.0, 0.0, 0.0)
    if fluid[i] == wp.uint8(0) or divergence[i] < threshold:
        shifts[i] = zero
        densityChanges[i] = 0.0
        velocityChanges[i] = zero
        return
    support = 2.0 * h
    limit = candidateMargin * support * support
    pointI = points[i]
    lowI = lows[i]
    vicinity = int(0)
    normal = zero
    for image in range(imageCount(pointI, period, support)):
        offset = wp.vec3(0.0, imageShift(pointI, period, image), 0.0)
        origin = pointI + offset
        query = wp.hash_grid_query(grid, origin, support)
        j = int(0)
        while wp.hash_grid_query_next(query, j):
            pointJ = points[j]
            coarse = origin - pointJ
            if wp.dot(coarse, coarse) >= limit or j == i or divergence[j] >= threshold:
                continue
            d = separation(coarse, pointI, pointJ, lowI, lows[j], offset, precise)
            r = wp.length(d)
            if r < support:
                vicinity = 1
                plain = normals[j]
                length = wp.length(plain)
                if length > 0.0:
                    normal -= kernelValue(r, h, sigma, kind) / length * plain
    scale = size
    if local != 0:
        scale = size * wp.length(velocities[i])
    shift = -scale * gradients[i]
    if vicinity != 0:
        if h * wp.length(gradients[i]) > surfaceGradient:
            shift = zero
        weight = wp.length(normal)
        if weight > 0.0:
            normal = normal / weight
            shift = shift - wp.dot(shift, normal) * normal
    shifts[i] = shift
    densityChanges[i] = wp.dot(shift, densityGradients[i])

    # The velocity at the new position: sum_j V_j (v_j - v_i) (grad W_ij . delta r_i) over fluid neighbors
    velocityI = velocities[i]
    change = zero
    if wp.length(shift) > 0.0:
        for image in range(imageCount(pointI, period, support)):
            offset = wp.vec3(0.0, imageShift(pointI, period, image), 0.0)
            origin = pointI + offset
            query = wp.hash_grid_query(grid, origin, support)
            j = int(0)
            while wp.hash_grid_query_next(query, j):
                pointJ = points[j]
                coarse = origin - pointJ
                if wp.dot(coarse, coarse) >= limit or j == i or fluid[j] == wp.uint8(0):
                    continue
                d = separation(coarse, pointI, pointJ, lowI, lows[j], offset, precise)
                r = wp.length(d)
                if r >= support or r < 1.0e-12:
                    continue
                slope = kernelSlope(r, h, sigma, kind)
                change += masses[j] / densities[j] * slope / r * wp.dot(d, shift) * (velocities[j] - velocityI)
    velocityChanges[i] = change

#----------------------------------------------------------------------#
# -- Device-Resident Step -- #
#----------------------------------------------------------------------#

@wp.kernel
def toPoints(positions: wp.array(dtype = wp.vec3d), points: wp.array(dtype = wp.vec3),
             lows: wp.array(dtype = wp.vec3)):

    '''Each float64 position as a float32 point, for the hash grid, and the float32 remainder.'''

    i = wp.tid()
    point = single(positions[i])
    points[i] = point
    lows[i] = single(positions[i] - double(point))

@wp.kernel
def toSingle(velocities: wp.array(dtype = wp.vec3d), densities: wp.array(dtype = wp.float64),
             velocities32: wp.array(dtype = wp.vec3), densities32: wp.array(dtype = float)):

    '''Float32 copies of the velocities and densities, for the pair sums.'''

    i = wp.tid()
    velocities32[i] = single(velocities[i])
    densities32[i] = wp.float32(densities[i])

@wp.kernel
def toDeviation(densities: wp.array(dtype = wp.float64), referenceDensity: wp.float64,
                deviations: wp.array(dtype = float)):

    '''rho - rho0 in float32, taken in float64, for the diffusive term's differences.'''

    i = wp.tid()
    deviations[i] = wp.float32(densities[i] - referenceDensity)

@wp.kernel
def applyShepard(filtered: wp.array(dtype = float), fluid: wp.array(dtype = wp.uint8),
                 densities: wp.array(dtype = wp.float64), densities32: wp.array(dtype = float), budget: int,
                 masses: wp.array(dtype = float), referenceDensity: wp.float64, scale: wp.float64, tension: int,
                 energies: wp.array2d(dtype = wp.float64)):

    '''The fluid takes its Shepard-filtered density; the boundary keeps its own. With `budget` the change of elastic energy goes to `energies`.'''

    i = wp.tid()
    if fluid[i] != wp.uint8(0):
        before = densities[i]
        densities[i] = wp.float64(filtered[i])
        densities32[i] = filtered[i]
        if budget != 0:
            energies[i, 13] = energies[i, 13] + wp.float64(masses[i]) * (
                elasticEnergy(densities[i], referenceDensity, scale, tension)
                - elasticEnergy(before, referenceDensity, scale, tension))

@wp.kernel
def equationOfState(densities: wp.array(dtype = wp.float64), referenceDensity: wp.float64, stiffness: wp.float64,
                    fluid: wp.array(dtype = wp.uint8), tension: int, pressures: wp.array(dtype = float),
                    points: wp.array(dtype = wp.vec3), surfaceTable: wp.array(dtype = float), tableStart: float,
                    tableSpacing: float, pressed: int):

    '''

    Tait pressure B ((rho / rho0)^7 - 1), held at zero, or at the pressure on the surface above it
    (`pressureAbove`), or over, except in the fluid with `tension`.

    '''

    i = wp.tid()
    ratio = densities[i] / referenceDensity
    square = ratio * ratio
    pressure = stiffness * (square * square * square * ratio - wp.float64(1.0))
    if tension == 0 or fluid[i] == wp.uint8(0):
        pressure = wp.max(pressure, wp.float64(pressureAbove(points[i][0], surfaceTable, tableStart, tableSpacing, pressed)))
    pressures[i] = wp.float32(pressure)

@wp.kernel
def fluidMaxima(velocities: wp.array(dtype = wp.vec3d), accelerations: wp.array(dtype = wp.vec3),
                fluid: wp.array(dtype = wp.uint8), maxima: wp.array(dtype = wp.float64)):

    '''The largest fluid speed and acceleration, into maxima[0] and maxima[1].'''

    i = wp.tid()
    if fluid[i] == wp.uint8(0):
        return
    wp.atomic_max(maxima, 0, wp.length(velocities[i]))
    wp.atomic_max(maxima, 1, wp.float64(wp.length(accelerations[i])))

@wp.kernel
def kick(velocities: wp.array(dtype = wp.vec3d), accelerations: wp.array(dtype = wp.vec3),
         fluid: wp.array(dtype = wp.uint8), timeStep: wp.float64, velocities32: wp.array(dtype = wp.vec3),
         budget: int, parts: wp.array2d(dtype = wp.vec3), masses: wp.array(dtype = float), gravity: wp.vec3,
         energies: wp.array2d(dtype = wp.float64)):

    '''

    v += a dt on the fluid. With `budget`, each part of a (`accelerationKernel`) and gravity at rest
    add their work m a . (v + v') / 2 dt to `energies`, columns 0 to 4, and the rolling frame's part
    and the standoff force's to columns 14 and 15.

    '''

    i = wp.tid()
    velocity = velocities[i]
    if fluid[i] != wp.uint8(0):
        start = velocity
        velocity = velocity + double(accelerations[i]) * timeStep
        velocities[i] = velocity
        if budget != 0:
            mean = wp.float64(0.5) * (start + velocity)
            mass = wp.float64(masses[i])
            for part in range(4):
                energies[i, part] = energies[i, part] + mass * wp.dot(double(parts[i, part]), mean) * timeStep
            energies[i, 4] = energies[i, 4] + mass * wp.dot(double(gravity), mean) * timeStep
            for part in range(2):
                energies[i, 14 + part] = energies[i, 14 + part] + mass * wp.dot(double(parts[i, 4 + part]), mean) * timeStep
    velocities32[i] = single(velocity)

@wp.kernel
def advanceDensity(densities: wp.array(dtype = wp.float64), rates: wp.array(dtype = float),
                   fluid: wp.array(dtype = wp.uint8), timeStep: wp.float64, floor: wp.float64,
                   densities32: wp.array(dtype = float), budget: int, rateParts: wp.array2d(dtype = float),
                   masses: wp.array(dtype = float), referenceDensity: wp.float64, scale: wp.float64, tension: int,
                   energies: wp.array2d(dtype = wp.float64)):

    '''

    rho += d rho / dt dt for every particle, the fluid's held at the floor when one is set. With
    `budget`, each part of the rate (`continuityKernel`) adds m e' d rho dt to `energies`, columns 5
    to 8, e' the secant slope of the elastic energy over the step, and the floor its change, column 9.

    '''

    i = wp.tid()
    start = densities[i]
    density = densities[i] + wp.float64(rates[i]) * timeStep
    unfloored = density
    if floor > wp.float64(0.0) and fluid[i] != wp.uint8(0):
        density = wp.max(density, floor)
    densities[i] = density
    densities32[i] = wp.float32(density)
    if budget != 0 and fluid[i] != wp.uint8(0):
        mass = wp.float64(masses[i])
        slope = elasticSlope(start, unfloored, referenceDensity, scale, tension)
        for part in range(4):
            energies[i, 5 + part] = energies[i, 5 + part] + mass * slope * wp.float64(rateParts[i, part]) * timeStep
        energies[i, 9] = energies[i, 9] + mass * (elasticEnergy(density, referenceDensity, scale, tension)
                                                  - elasticEnergy(unfloored, referenceDensity, scale, tension))

@wp.kernel
def drift(positions: wp.array(dtype = wp.vec3d), transport: wp.array(dtype = wp.vec3),
          velocities: wp.array(dtype = wp.vec3d), useTransport: int, shifts: wp.array(dtype = wp.vec3),
          densityChanges: wp.array(dtype = float), velocityChanges: wp.array(dtype = wp.vec3), useShifts: int,
          densities: wp.array(dtype = wp.float64), fluid: wp.array(dtype = wp.uint8), timeStep: wp.float64,
          period: wp.float64, budget: int, masses: wp.array(dtype = float), gravity: wp.vec3d,
          referenceDensity: wp.float64, scale: wp.float64, tension: int, energies: wp.array2d(dtype = wp.float64)):

    '''

    x += u dt on the fluid, u the XSPH transport velocity or the velocity, plus the shift and its
    density and velocity changes when shifting; y wrapped onto the period. With `budget`, the
    drift's change of potential energy goes to `energies` column 10, and the shift's change of
    kinetic, potential and elastic energy to column 12.

    '''

    i = wp.tid()
    if fluid[i] == wp.uint8(0):
        return
    mass = wp.float64(masses[i])
    velocity = velocities[i]
    if useTransport != 0:
        velocity = double(transport[i])
    start = positions[i]
    x = positions[i] + velocity * timeStep
    if budget != 0:
        # From the displacement as stored, not v dt again: a shared v dt would stop the position's fused multiply-add
        energies[i, 10] = energies[i, 10] - mass * wp.dot(gravity, x - start)
    if useShifts != 0:
        startDensity = densities[i]
        startVelocity = velocities[i]
        shift = double(shifts[i])
        x = x + shift
        densities[i] = densities[i] + wp.float64(densityChanges[i])
        velocities[i] = velocities[i] + double(velocityChanges[i])
        if budget != 0:
            endVelocity = velocities[i]
            energies[i, 12] = energies[i, 12] + mass * (
                wp.float64(0.5) * (wp.dot(endVelocity, endVelocity) - wp.dot(startVelocity, startVelocity))
                + elasticEnergy(densities[i], referenceDensity, scale, tension)
                - elasticEnergy(startDensity, referenceDensity, scale, tension) - wp.dot(gravity, shift))
    if period > wp.float64(0.0):
        x = wp.vec3d(x[0], x[1] - period * wp.floor(x[1] / period), x[2])
    positions[i] = x

@wp.func
def clampEnergy(mass: wp.float64, startPosition: wp.vec3d, startVelocity: wp.vec3d, position: wp.vec3d,
                velocity: wp.vec3d, gravity: wp.vec3d) -> wp.float64:

    '''The change of kinetic and potential energy a boundary's enforcement makes to one particle [J].'''

    return mass * (wp.float64(0.5) * (wp.dot(velocity, velocity) - wp.dot(startVelocity, startVelocity))
                   - wp.dot(gravity, position - startPosition))

@wp.kernel
def standoffKernel(points: wp.array(dtype = wp.vec3), fluid: wp.array(dtype = wp.uint8), lower: wp.vec3, upper: wp.vec3,
                   dims: int, openTop: int, standoff: float, scale: float, accelerations: wp.array(dtype = wp.vec3),
                   budget: int, parts: wp.array2d(dtype = wp.vec3)):

    '''`ContainerBoundary.standoffAccelerations` added to each fluid particle's acceleration: scale (1 - d / r0)^2
    along each face's inward normal within r0 = `standoff` of it, d the distance from the face, zero past it.
    With `budget` it goes to `parts` column 5.'''

    i = wp.tid()
    if fluid[i] == wp.uint8(0):
        return
    x = points[i]
    a = wp.vec3(0.0, 0.0, 0.0)
    for axis in range(dims):
        below = wp.max(x[axis] - lower[axis], 0.0)
        if below < standoff:
            gap = 1.0 - below / standoff
            a[axis] = a[axis] + scale * gap * gap
        if axis < dims - 1 or openTop == 0:
            above = wp.max(upper[axis] - x[axis], 0.0)
            if above < standoff:
                gap = 1.0 - above / standoff
                a[axis] = a[axis] - scale * gap * gap
    accelerations[i] = accelerations[i] + a
    if budget != 0:
        parts[i, 5] = a

@wp.kernel
def enforceContainer(positions: wp.array(dtype = wp.vec3d), velocities: wp.array(dtype = wp.vec3d),
                     fluid: wp.array(dtype = wp.uint8), lower: wp.vec3d, upper: wp.vec3d, dimensions: int,
                     openTop: int, budget: int, masses: wp.array(dtype = float), gravity: wp.vec3d,
                     energies: wp.array2d(dtype = wp.float64)):

    '''

    `ContainerBoundary.enforce`: fluid outside the box returns to its face, with no velocity through
    it. With `budget` the change of energy goes to `energies` column 11.

    '''

    i = wp.tid()
    if fluid[i] == wp.uint8(0):
        return
    x = positions[i]
    v = velocities[i]
    startPosition = positions[i]
    startVelocity = velocities[i]
    zero = wp.float64(0.0)
    for axis in range(dimensions):
        if x[axis] < lower[axis]:
            x[axis] = lower[axis]
            v[axis] = wp.max(v[axis], zero)
        if axis < dimensions - 1 or openTop == 0:
            if x[axis] > upper[axis]:
                x[axis] = upper[axis]
                v[axis] = wp.min(v[axis], zero)
    positions[i] = x
    velocities[i] = v
    if budget != 0:
        energies[i, 11] = energies[i, 11] + clampEnergy(wp.float64(masses[i]), startPosition, startVelocity, x, v, gravity)

@wp.func
def bedSegment(x: wp.float64, bedX: wp.array(dtype = wp.float64)) -> int:

    '''The bed segment k holding x, bedX[k] <= x < bedX[k + 1], clipped to the first and last.'''

    low = int(0)
    high = bedX.shape[0] - 1
    while high - low > 1:
        middle = (low + high) // 2
        if bedX[middle] <= x:
            low = middle
        else:
            high = middle
    return low

@wp.kernel
def enforceBed(positions: wp.array(dtype = wp.vec3d), velocities: wp.array(dtype = wp.vec3d),
               fluid: wp.array(dtype = wp.uint8), bedX: wp.array(dtype = wp.float64),
               bedZ: wp.array(dtype = wp.float64), vertical: int, clearance: wp.float64, sideWalls: int,
               width: wp.float64, offshoreWall: int, wallX: wp.float64, wallSpeed: wp.float64,
               wallCos: wp.float64, wallSin: wp.float64, hingeZ: wp.float64, turnRate: wp.float64,
               endLimit: wp.float64, budget: int, masses: wp.array(dtype = float), gravity: wp.vec3d,
               energies: wp.array2d(dtype = wp.float64)):

    '''

    `BedBoundary.enforce`: fluid below the bed returns to a quarter spacing above it with no
    velocity into it; fluid past a side wall, the offshore wall's face or the shoreward end
    returns to it. The face passes through (wallX, hingeZ), tilted from the vertical by the angle
    whose cosine and sine are given, moving at `wallSpeed` and turning at `turnRate`. With
    `budget` the change of energy goes to `energies` column 11.

    '''

    i = wp.tid()
    if fluid[i] == wp.uint8(0):
        return
    x = positions[i]
    v = velocities[i]
    startPosition = positions[i]
    startVelocity = velocities[i]
    zero = wp.float64(0.0)
    one = wp.float64(1.0)

    # Bed, as np.interp and the segment slope give it
    k = bedSegment(x[0], bedX)
    run = bedX[k + 1] - bedX[k]
    rise = bedZ[k + 1] - bedZ[k]
    share = wp.clamp((x[0] - bedX[k]) / run, zero, one)
    bed = bedZ[k] + share * rise
    if x[vertical] < bed + clearance:
        x[vertical] = bed + clearance
        slope = rise / run
        length = wp.sqrt(one + slope * slope)
        normalX = -slope / length
        normalZ = one / length
        inward = v[0] * normalX + v[vertical] * normalZ
        if inward < zero:
            v[0] = v[0] - inward * normalX
            v[vertical] = v[vertical] - inward * normalZ

    # Side walls of a 3D channel
    if sideWalls != 0:
        if x[1] < clearance:
            x[1] = clearance
            v[1] = wp.max(v[1], zero)
        if x[1] > width - clearance:
            x[1] = width - clearance
            v[1] = wp.min(v[1], zero)

    # Offshore wall, at the piston's or paddle's position and speed, and the shoreward end
    if offshoreWall != 0:
        if wallSin == zero:
            if x[0] < wallX + clearance:
                x[0] = wallX + clearance
                v[0] = wp.max(v[0], wallSpeed)
        else:
            # A tilted face: the normal speed at the particle's height is U cos + omega l
            faceX = wallX + (x[vertical] - hingeZ) * wallSin / wallCos
            reach = clearance / wallCos
            if x[0] < faceX + reach:
                x[0] = faceX + reach
                along = (x[vertical] - hingeZ) / wallCos
                normalSpeed = wallSpeed * wallCos + turnRate * along
                inward = v[0] * wallCos - v[vertical] * wallSin
                deficit = wp.max(normalSpeed - inward, zero)
                v[0] = v[0] + deficit * wallCos
                v[vertical] = v[vertical] - deficit * wallSin
    if x[0] > endLimit:
        x[0] = endLimit
        v[0] = wp.min(v[0], zero)

    positions[i] = x
    velocities[i] = v
    if budget != 0:
        energies[i, 11] = energies[i, 11] + clampEnergy(wp.float64(masses[i]), startPosition, startVelocity, x, v, gravity)

@wp.kernel
def placePaddle(positions: wp.array(dtype = wp.vec3d), velocities: wp.array(dtype = wp.vec3d),
                indices: wp.array(dtype = wp.int32), rest: wp.array(dtype = wp.vec3d),
                turning: wp.array(dtype = wp.uint8), vertical: int, hingeX: wp.float64, hingeZ: wp.float64,
                shift: wp.float64, speed: wp.float64, cosine: wp.float64, sine: wp.float64,
                turnRate: wp.float64):

    '''

    `waveMakers.Paddle.place`: each paddle particle at its rest place, turned about the hinge by
    the angle whose cosine and sine are given if it turns, then moved `shift` along the channel;
    its velocity the turn's, omega (z', -x') about the hinge, plus `speed` along the channel.

    '''

    k = wp.tid()
    i = indices[k]
    x = rest[k]
    v = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
    if turning[k] != wp.uint8(0):
        rx = x[0] - hingeX
        rz = x[vertical] - hingeZ
        dx = (cosine - wp.float64(1.0)) * rx + sine * rz
        dz = (cosine - wp.float64(1.0)) * rz - sine * rx
        x[0] = x[0] + dx
        x[vertical] = x[vertical] + dz
        v[0] = turnRate * (rz + dz)
        v[vertical] = -turnRate * (rx + dx)
    x[0] = x[0] + shift
    v[0] = v[0] + speed
    positions[i] = x
    velocities[i] = v

@wp.kernel
def placeBodies(positions: wp.array(dtype = wp.vec3d), velocities: wp.array(dtype = wp.vec3d),
                indices: wp.array(dtype = wp.int32), rest: wp.array(dtype = wp.vec3d), owner: wp.array(dtype = wp.int32),
                shifts: wp.array(dtype = wp.float64), speeds: wp.array(dtype = wp.float64), axes: wp.array(dtype = wp.int32)):

    '''

    `waveMakers.TowedBody.place` for every body at once: each body particle at its rest place moved
    its body's shift along its body's axis, with its body's speed along it.

    '''

    k = wp.tid()
    b = owner[k]
    x = rest[k]
    v = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
    x[axes[b]] = x[axes[b]] + shifts[b]
    v[axes[b]] = speeds[b]
    positions[indices[k]] = x
    velocities[indices[k]] = v

@wp.kernel
def dampHorizontal(positions: wp.array(dtype = wp.vec3d), velocities: wp.array(dtype = wp.vec3d),
                   fluid: wp.array(dtype = wp.uint8), vertical: int, axis: int, startX: wp.float64, span: wp.float64,
                   rate: wp.float64, timeStep: wp.float64):

    '''`waveMakers.DampingZone.damp`: the fluid's horizontal velocity damped over a step inside a zone.'''

    i = wp.tid()
    if fluid[i] == wp.uint8(0):
        return
    share = wp.clamp((positions[i][axis] - startX) / span, wp.float64(0.0), wp.float64(1.0))
    if share <= wp.float64(0.0):
        return
    factor = wp.exp(-timeStep * rate * share * share)
    v = velocities[i]
    v[0] = v[0] * factor
    if vertical == 2:
        v[1] = v[1] * factor
    velocities[i] = v

@wp.kernel
def sumColumn(positions: wp.array(dtype = wp.vec3d), masses: wp.array(dtype = float), fluid: wp.array(dtype = wp.uint8),
              vertical: int, wallX: wp.float64, hingeZ: wp.float64, lean: wp.float64, knotSpacing: wp.float64,
              scale: wp.float64, total: wp.array(dtype = wp.int64)):

    '''
    `waveMakers.Paddle.columnMass`: the fluid's mass in front of the paddle's face through the
    cubic B-spline window, summed in integers so the order of the sum does not change it.
    '''

    i = wp.tid()
    if fluid[i] == wp.uint8(0):
        return
    x = positions[i]
    two = wp.float64(2.0)
    away = wp.abs((x[0] - wallX - (x[vertical] - hingeZ) * lean) / knotSpacing - two)
    if away >= two:
        return
    weight = (two - away) * (two - away) * (two - away) / wp.float64(6.0)
    if away < wp.float64(1.0):
        weight = two / wp.float64(3.0) - away * away + wp.float64(0.5) * away * away * away
    wp.atomic_add(total, 0, wp.int64(wp.rint(weight * wp.float64(masses[i]) * scale)))

@wp.kernel
def sumStretches(positions: wp.array(dtype = wp.vec3d), masses: wp.array(dtype = float), fluid: wp.array(dtype = wp.uint8),
                 stretches: wp.array(dtype = wp.vec3d), scale: wp.float64, totals: wp.array(dtype = wp.int64)):

    '''

    `surfacePressure.stretchMasses`: the fluid's mass between each stretch's two ends, each end a
    smooth step, summed in integers so the order of the sum does not change it.

    '''

    i = wp.tid()
    if fluid[i] == wp.uint8(0):
        return
    x = positions[i][0]
    for k in range(stretches.shape[0]):
        stretch = stretches[k]
        rise = wp.clamp((x - stretch[0]) / stretch[2] + wp.float64(0.5), wp.float64(0.0), wp.float64(1.0))
        fall = wp.clamp((stretch[1] - x) / stretch[2] + wp.float64(0.5), wp.float64(0.0), wp.float64(1.0))
        weight = rise * rise * (wp.float64(3.0) - wp.float64(2.0) * rise) \
            * fall * fall * (wp.float64(3.0) - wp.float64(2.0) * fall)
        if weight > wp.float64(0.0):
            wp.atomic_add(totals, k, wp.int64(wp.rint(weight * wp.float64(masses[i]) * scale)))

@wp.func
def convolutionWeights(u: wp.float64) -> wp.vec4d:

    '''`bathymetry.convolutionWeights`: cubic convolution's four weights a fraction u past the second point.'''

    half = wp.float64(0.5)
    u2 = u * u
    u3 = u2 * u
    return wp.vec4d(-half * u3 + u2 - half * u, wp.float64(1.5) * u3 - wp.float64(2.5) * u2 + wp.float64(1.0),
                    wp.float64(-1.5) * u3 + wp.float64(2.0) * u2 + half * u, half * u3 - half * u2)

@wp.func
def convolutionSlopeWeights(u: wp.float64) -> wp.vec4d:

    '''`bathymetry.convolutionSlopeWeights`: the weights' derivatives with respect to u.'''

    u2 = u * u
    return wp.vec4d(wp.float64(-1.5) * u2 + wp.float64(2.0) * u - wp.float64(0.5), wp.float64(4.5) * u2 - wp.float64(5.0) * u,
                    wp.float64(-4.5) * u2 + wp.float64(4.0) * u + wp.float64(0.5), wp.float64(1.5) * u2 - u)

@wp.kernel
def enforceHeightField(positions: wp.array(dtype = wp.vec3d), velocities: wp.array(dtype = wp.vec3d),
                       fluid: wp.array(dtype = wp.uint8), table: wp.array2d(dtype = wp.float64), originX: wp.float64,
                       originY: wp.float64, stepX: wp.float64, stepY: wp.float64, clearance: wp.float64,
                       lowY: wp.float64, highY: wp.float64, offshoreWall: int, lowX: wp.float64, highX: wp.float64,
                       budget: int, masses: wp.array(dtype = float), gravity: wp.vec3d,
                       energies: wp.array2d(dtype = wp.float64)):

    '''

    `HeightFieldBoundary.enforce`: fluid below the bed rises to a quarter spacing above it and
    loses its velocity into it along the bed's normal; fluid past a wall returns to it. With
    `budget` the change of energy goes to `energies` column 11.

    '''

    i = wp.tid()
    if fluid[i] == wp.uint8(0):
        return
    x = positions[i]
    v = velocities[i]
    startPosition = positions[i]
    startVelocity = velocities[i]
    zero = wp.float64(0.0)
    one = wp.float64(1.0)

    # The bed and its gradient, as `HeightField` interpolates them
    ny = table.shape[0]
    nx = table.shape[1]
    rawX = (x[0] - originX) / stepX
    rawY = (x[1] - originY) / stepY
    fx = wp.clamp(rawX, zero, wp.float64(nx - 1))
    fy = wp.clamp(rawY, zero, wp.float64(ny - 1))
    ix = int(wp.floor(fx))
    iy = int(wp.floor(fy))
    wx = convolutionWeights(fx - wp.float64(ix))
    wy = convolutionWeights(fy - wp.float64(iy))
    sx = convolutionSlopeWeights(fx - wp.float64(ix))
    sy = convolutionSlopeWeights(fy - wp.float64(iy))
    bed = zero
    slopeX = zero
    slopeY = zero
    for a in range(4):
        row = wp.clamp(iy - 1 + a, 0, ny - 1)
        along = zero
        alongSlope = zero
        for b in range(4):
            value = table[row, wp.clamp(ix - 1 + b, 0, nx - 1)]
            along += wx[b] * value
            alongSlope += sx[b] * value
        bed += wy[a] * along
        slopeX += wy[a] * alongSlope
        slopeY += sy[a] * along
    slopeX = slopeX / stepX
    slopeY = slopeY / stepY
    if rawX < zero or rawX > wp.float64(nx - 1):
        slopeX = zero
    if rawY < zero or rawY > wp.float64(ny - 1):
        slopeY = zero
    if x[2] < bed + clearance:
        x[2] = bed + clearance
        length = wp.sqrt(slopeX * slopeX + slopeY * slopeY + one)
        normal = wp.vec3d(-slopeX / length, -slopeY / length, one / length)
        inward = wp.dot(v, normal)
        if inward < zero:
            v = v - inward * normal

    # Side walls
    if x[1] < lowY:
        x[1] = lowY
        v[1] = wp.max(v[1], zero)
    if x[1] > highY:
        x[1] = highY
        v[1] = wp.min(v[1], zero)

    # Offshore and shoreward walls
    if offshoreWall != 0:
        if x[0] < lowX:
            x[0] = lowX
            v[0] = wp.max(v[0], zero)
    if x[0] > highX:
        x[0] = highX
        v[0] = wp.min(v[0], zero)

    positions[i] = x
    velocities[i] = v
    if budget != 0:
        energies[i, 11] = energies[i, 11] + clampEnergy(wp.float64(masses[i]), startPosition, startVelocity, x, v, gravity)

#----------------------------------------------------------------------#
# -- Host Interface -- #
#----------------------------------------------------------------------#

def cubicSplineNormalization(smoothingLength: float, dimensions: int) -> float:

    '''The cubic spline's sigma: 10 / (7 pi h^2) in 2D, 1 / (pi h^3) in 3D.'''

    h = smoothingLength
    return 10.0 / (7.0 * math.pi * h * h) if dimensions == 2 else 1.0 / (math.pi * h * h * h)

def wendlandNormalization(smoothingLength: float, dimensions: int) -> float:

    '''The Wendland C2's sigma: 7 / (4 pi h^2) in 2D, 21 / (16 pi h^3) in 3D.'''

    h = smoothingLength
    return 7.0 / (4.0 * math.pi * h * h) if dimensions == 2 else 21.0 / (16.0 * math.pi * h * h * h)

def kernelNormalization(kernelType: str, smoothingLength: float, dimensions: int) -> float:

    '''The sigma of 'cubicSpline' or 'wendlandC2'.'''

    if kernelType == 'wendlandC2':
        return wendlandNormalization(smoothingLength, dimensions)
    return cubicSplineNormalization(smoothingLength, dimensions)

def hostKernelValue(kernelType: str, r: float, smoothingLength: float, dimensions: int) -> float:

    '''W(r) on the host, as `kernelValue` gives it on the device.'''

    if kernelType == 'wendlandC2':
        q = r / smoothingLength
        return wendlandNormalization(smoothingLength, dimensions) * max(1.0 - 0.5 * q, 0.0)**4 * (2.0 * q + 1.0)
    return cubicSplineValue(r, smoothingLength, dimensions)

def cubicSplineValue(r: float, smoothingLength: float, dimensions: int) -> float:

    '''The cubic spline W(r) on the host, as `cubicValue` gives it on the device.'''

    q = r / smoothingLength
    sigma = cubicSplineNormalization(smoothingLength, dimensions)
    if q < 1.0:
        return sigma * (1.0 - 1.5 * q * q + 0.75 * q**3)
    return sigma * 0.25 * max(2.0 - q, 0.0)**3

def gridDimensions(domainMin: np.ndarray, domainMax: np.ndarray, cellSize: float, dimensions: int) -> tuple:

    '''Hash grid cells along x, y and z covering the domain, one support across, capped at `maxGridCells`.'''

    extent = np.zeros(3)
    extent[:dimensions] = np.asarray(domainMax, dtype = float) - np.asarray(domainMin, dtype = float)
    cells = np.maximum(np.ceil(extent / cellSize).astype(int) + 3, 1)
    if dimensions == 2:
        cells[2] = 1
    while int(np.prod(cells)) > maxGridCells:
        cells = np.maximum((cells * 0.8).astype(int), 1)

    return tuple(int(count) for count in cells)

def padded(values: np.ndarray) -> np.ndarray:

    '''Vectors of 2 or 3 components as 3, the third zero for 2.'''

    values = np.asarray(values, dtype = float)
    if values.shape[1] == 3:
        return np.ascontiguousarray(values)
    result = np.zeros((len(values), 3))
    result[:, :values.shape[1]] = values

    return result

class PairSums:

    '''

    The SPH pair sums and the time step of one particle system on a Warp device.

    For host steps, call `update` once per step, after the positions move, then any of the sums:
    every sum takes host arrays and returns a host array, float64, shaped as the compiled
    backend's. For device steps, set the physics (`setPhysics`), copy the state up (`push`), set
    the boundary (`setBoundary`), call `residentRates` and `residentIntegrate` each step, and copy
    the state back (`pull`).

    Parameters:
    -----------
    dimensions : int
        2 or 3
    smoothingLength : float
        h [m]; the support is 2h
    domainMin, domainMax : np.ndarray
        Corners of the region the particles occupy [m], which sizes the hash grid
    period : float
        Length of a periodic y axis in 3D [m]; 0 for none
    separationPrecision : str
        'float64' to take pair separations from the float64 positions' point and remainder,
        'float32' from the float32 points alone
    kernelType : str
        'cubicSpline' or 'wendlandC2', both supported on 2h
    device : str | None
        Warp device, 'cuda:0' or 'cpu'; None for Warp's preferred device

    '''

    def __init__(self, dimensions: int, smoothingLength: float, domainMin: np.ndarray, domainMax: np.ndarray,
                 period: float = 0.0, separationPrecision: str = 'float64', device: str | None = None,
                 kernelType: str = 'cubicSpline') -> None:

        if separationPrecision not in ('float64', 'float32'):
            raise ValueError(f"Separation precision '{separationPrecision}' is not 'float64' or 'float32'.")
        if kernelType not in ('cubicSpline', 'wendlandC2'):
            raise ValueError(f"Kernel '{kernelType}' is not 'cubicSpline' or 'wendlandC2'.")
        if period > 0.0 and dimensions != 3:
            raise ValueError('A periodic axis needs three dimensions: it is y.')
        self.dimensions = dimensions
        self.smoothingLength = float(smoothingLength)                    # [m]
        self.kernelType = kernelType
        self.kind = 1 if kernelType == 'wendlandC2' else 0
        self.sigma = kernelNormalization(kernelType, smoothingLength, dimensions)
        self.sigmaUnit = kernelNormalization(kernelType, 1.0, dimensions)    # sigma h^dims
        self.maxLength = self.smoothingLength                            # [m], sizes the grid's cells
        self.minLength = self.smoothingLength                            # [m], sets the time step
        self.uniformLengths = True
        self.period = float(period)                                      # [m]
        self.precise = 1 if separationPrecision == 'float64' else 0
        self.device = wp.get_device(device)
        self.gridShape = gridDimensions(domainMin, domainMax, 2.0 * smoothingLength, dimensions)   # cells along x, y, z
        self.grid = wp.HashGrid(*self.gridShape, device = self.device)
        self.count = 0
        self.physics: dict = {}
        self.diffusion = {'mode': 0, 'factor': 0.0, 'referenceDensity': 1000.0, 'gravityOverSound': 0.0}
        self.shifting = {'enabled': False, 'mach': 0.0, 'spacingKernel': 1.0, 'soundSpeed': 1.0,
                         'threshold': freeSurfaceDivergence[dimensions], 'local': False}
        self.extrapolateWalls = False
        self.negativePressure = False
        self.correctContinuity = False
        self.momentumMode = 0                                            # momentumModes
        self.momentumAtWalls = True                                      # correct beside the walls too
        self.limitViscosity = False
        self.closure = {'enabled': False, 'mode': 0, 'soundSpeed': 1.0, 'referenceDensity': 1000.0, 'waterTerm': 0.0}
        self.trackEnergy = False
        self._noCorrections = wp.zeros(1, dtype = wp.mat33, device = self.device)
        self._noGradients = wp.zeros(1, dtype = wp.vec3, device = self.device)
        self._noScalars = wp.zeros(1, dtype = float, device = self.device)
        # Stand-ins for the energy budget's arrays while it is off
        self._noBudget = {name: wp.zeros(shape, dtype = dtype, device = self.device)
                          for name, (shape, dtype) in budgetLayout(1).items()}
        self._enforcement: tuple | None = None
        self._standoff: list | None = None                               # the container's standoff force
        self.wallFriction = 0.0                                          # K nu rho0 at no-slip walls [kg/(m s)]
        self._plates: dict | None = None                                 # the front and back walls' drag (`setPlates`)
        self._wallSlot = 0                                               # where the offshore wall's inputs start
        self._paddle: dict | None = None
        self._bodies: dict | None = None
        self._capacity = 0
        self._device: dict[str, wp.array] = {}
        self._staging: dict[str, wp.array] = {}
        self._maxima = wp.zeros(2, dtype = wp.float64, device = self.device)
        self._column = wp.zeros(1, dtype = wp.int64, device = self.device)
        self._dampers: list[tuple[float, float, float]] = []             # (start, span, rate) of each damping zone
        self._pressureTable: tuple | None = None                         # (values, start, spacing) of the surface pressure
        self._stretches: tuple | None = None                             # (stretches, totals, unit)
        # A rolling tank's frame (`setFrame`): its pivot [m], theta' [rad/s] and theta'' [rad/s^2], and
        # the unit vector against its turned gravity that the hydrostatic diffusion measures height along
        self._frame = {'pivot': wp.vec3(0.0, 0.0, 0.0), 'rate': 0.0, 'angular': 0.0, 'rolling': False,
                       'turned': False}
        self._probes: tuple | None = None                                # (points, pressures, volumes) of `setProbes`
        upward = np.zeros(3)
        upward[dimensions - 1] = 1.0
        self._upward = wp.vec3(*upward)

    # -- Private Helper Methods -- #
    def _reserve(self, count: int) -> None:

        '''Device arrays for at least `count` particles; staging arrays are made again when first used.'''

        if count <= self._capacity:
            return
        capacity = max(count, int(1.25 * self._capacity))
        fields = {**layout, **shiftingLayout} if self.shifting['enabled'] else dict(layout)
        if self.needsCorrections:
            fields['corrections'] = wp.mat33
        if self.momentumMode:
            fields['momentumMatrices'] = wp.mat33
            fields['kernelSums'] = float
        if self.renormalizedDiffusion:
            fields['densityGradients'] = wp.vec3
        if self.needsVelocityGradients:
            fields['gradients'] = wp.mat33
        if self.closure['enabled']:
            fields['eddyAlphas'] = float
            fields['eddyDeltas'] = float
        if self.wallFriction > 0.0:
            fields['wallVelocities'] = wp.vec3
        self._device ={name: wp.zeros(capacity, dtype = dtype, device = self.device) for name, dtype in fields.items()}
        if self.trackEnergy:
            self._device.update({name: wp.zeros(shape, dtype = dtype, device = self.device)
                                 for name, (shape, dtype) in budgetLayout(capacity).items()})
        self._staging = {}
        self._capacity = capacity

    def _stage(self, name: str) -> wp.array:

        '''The pinned host array a field passes through, made on first use: only host steps need them.'''

        if name not in self._staging:
            dtype = layout[name] if name in layout else shiftingLayout[name]
            self._staging[name] = wp.zeros(self._capacity, dtype = dtype, device = 'cpu', pinned = self.device.is_cuda)
        return self._staging[name]

    def _upload(self, name: str, values: np.ndarray) -> wp.array:

        '''Copy a host field into its device array through the staging array; returns the device array.'''

        count = self.count
        staging = self._stage(name)
        view = staging.numpy()
        if view.ndim == 2:
            view[:count, :self.dimensions] = values
        else:
            view[:count] = values
        wp.copy(self._device[name], staging, count = count)

        return self._device[name]

    def _download(self, name: str) -> np.ndarray:

        '''Copy a device result back to the host as float64, shape (N, dim) or (N,).'''

        staging = self._stage(name)
        wp.copy(staging, self._device[name], count = self.count)
        wp.synchronize_device(self.device)
        values = staging.numpy()[:self.count]

        return values[:, :self.dimensions].astype(float) if values.ndim == 2 else values.astype(float)

    def _launch(self, kernel, inputs: list) -> None:

        wp.launch(kernel, dim = self.count, inputs = inputs, device = self.device)

    def _rebuild(self) -> None:

        '''Float32 points from the float64 positions, and the hash grid over them.'''

        d = self._device
        self._launch(toPoints, [d['positions'], d['points'], d['lows']])
        self.grid.build(d['points'][:self.count], 2.0 * self.smoothingLength)

    @property
    def _geometry(self) -> list:
        '''The pair kernels' leading arguments: grid, points, remainders, precision flag, period, kernel.'''
        d = self._device
        return [self.grid.id, d['points'], d['lows'], self.precise, self.period, self.kind]

    @property
    def _lengthInputs(self) -> list:
        '''The converted pair kernels' smoothing-length arguments: each particle's h, the largest, sigma h^dims, dims.'''
        return [self._device['lengths'], self.maxLength, self.sigmaUnit, self.dimensions]

    @property
    def renormalizedDiffusion(self) -> bool:
        '''Whether the diffusive term subtracts the renormalized density gradients (Antuono et al. 2010).'''
        return self.diffusion['mode'] == diffusionModes['antuono']

    @property
    def needsCorrections(self) -> bool:
        '''Whether a step builds the correction matrices: for the continuity sum or for the density gradients.'''
        return self.correctContinuity or self.renormalizedDiffusion

    @property
    def needsVelocityGradients(self) -> bool:
        '''Whether a step builds the velocity gradients: for the viscosity limiter or for the closure.'''
        return self.limitViscosity or self.closure['enabled']

    @property
    def _diffusionInputs(self) -> list:
        '''The continuity kernel's diffusion, correction and closure arguments, after the kernel constants.'''
        d, diffusion, closure = self._device, self.diffusion, self.closure
        corrections = d['corrections'] if self.correctContinuity else self._noCorrections
        gradients = d['densityGradients'] if self.renormalizedDiffusion else self._noGradients
        deltas = d['eddyDeltas'] if closure['enabled'] else self._noScalars
        return [diffusion['mode'], diffusion['factor'], d['densities'], d['deviations'], diffusion['referenceDensity'],
                diffusion['gravityOverSound'], self._upward, corrections, int(self.correctContinuity), gradients,
                int(closure['enabled']), deltas, 2.0 * closure['soundSpeed']]

    def _correct(self) -> None:

        '''This step's correction matrices into 'corrections', from the float32 densities on the device.'''

        d = self._device
        self._launch(correctionKernel, self._geometry + [d['masses'], d['densities'], d['fluid']] + self._lengthInputs
                     + [1 if self.dimensions == 2 else 0, correctionFloor**self.dimensions, d['corrections']])

    def _densityGradients(self) -> None:

        '''This step's renormalized density gradients into 'densityGradients', after `_correct` and the deviations.'''

        d = self._device
        self._launch(densityGradientKernel, self._geometry + [d['masses'], d['densities'], d['deviations'], d['fluid']]
                     + self._lengthInputs + [d['corrections'], d['densityGradients']])

    def _allocate(self, name: str, dtype) -> None:
        '''A per-particle device array made on its feature's first use, once the arrays exist.'''
        if self._capacity and name not in self._device:
            self._device[name] = wp.zeros(self._capacity, dtype = dtype, device = self.device)

    def setContinuityCorrection(self, enabled: bool) -> None:

        '''Whether the continuity sum takes the kernel gradient correction (`sphSolver.correctionMatrices`).'''

        self.correctContinuity = bool(enabled)
        if enabled:
            self._allocate('corrections', wp.mat33)

    def setMomentumCorrection(self, form: str, atWalls: bool = True) -> None:

        '''
        The momentum equation's kernel gradient correction: 'none', 'pairAverage' or 'reverse' (`sphSolver.pairAccelerations`);
        without `atWalls` the fluid particles with a boundary particle in their support stay uncorrected
        (`sphSolver.SimulationConfig.momentumCorrectionAtWalls`).
        '''

        if form not in momentumModes:
            raise ValueError(f"Momentum correction '{form}' is not one of {tuple(momentumModes)}.")
        self.momentumMode = momentumModes[form]
        self.momentumAtWalls = bool(atWalls)
        if self.momentumMode:
            self._allocate('momentumMatrices', wp.mat33)
            self._allocate('kernelSums', float)

    def _momentumMatrices(self) -> None:

        '''This step's momentum matrices and kernel sums, from the float32 densities on the device, if the correction is on.'''

        if not self.momentumMode:
            return
        d = self._device
        alpha, beta = reverseWeighting
        self._launch(momentumMatrixKernel, self._geometry + [d['masses'], d['densities'], d['fluid']] + self._lengthInputs
                     + [1 if self.dimensions == 2 else 0, correctionFloor**self.dimensions, self.momentumMode,
                        1 if self.momentumAtWalls else 0, alpha, beta, d['momentumMatrices'], d['kernelSums']])

    @property
    def _momentumInputs(self) -> list:
        '''The acceleration kernel's momentum correction arguments.'''
        d = self._device
        if not self.momentumMode:
            return [0, self._noCorrections, self._noScalars, 0.0]
        return [self.momentumMode, d['momentumMatrices'], d['kernelSums'], correctionFloor**self.dimensions]

    def momentumMatrices(self, densities: np.ndarray) -> tuple[np.ndarray, np.ndarray]:

        '''The momentum matrices and kernel sums at the current positions (`sphSolver.momentumMatrices`), shapes (N, dim, dim) and (N,).'''

        if not self.momentumMode:
            raise ValueError('The momentum correction is off.')
        self._upload('densities', densities)
        self._momentumMatrices()
        dim = self.dimensions
        return (self._device['momentumMatrices'].numpy()[:self.count, :dim, :dim].astype(float),
                self._device['kernelSums'].numpy()[:self.count].astype(float))

    def _velocityGradients(self) -> None:

        '''This step's velocity gradients into 'gradients', from the float32 velocities and densities on the device.'''

        d = self._device
        self._launch(velocityGradientKernel, self._geometry + [d['velocities'], d['masses'], d['densities'], d['fluid']]
                     + self._lengthInputs + [1 if self.dimensions == 2 else 0, correctionFloor**self.dimensions,
                                             d['gradients']])

    def _closureCoefficients(self) -> None:

        '''This step's eddy alphas and deltas into 'eddyAlphas' and 'eddyDeltas', after `_velocityGradients`.'''

        d, closure = self._device, self.closure
        self._launch(closureKernel, [d['gradients'], d['fluid'], d['lengths'], closure['soundSpeed'],
                                     2.0 * (self.dimensions + 2), d['eddyAlphas'], d['eddyDeltas']])

    def _viscousGradients(self) -> None:

        '''The velocity gradients and the closure's coefficients a step's accelerations need, if any.'''

        if self.needsVelocityGradients:
            self._velocityGradients()
        if self.closure['enabled']:
            self._closureCoefficients()

    @property
    def _viscosityInputs(self) -> list:
        '''The acceleration kernel's limiter and closure arguments.'''
        d, closure = self._device, self.closure
        gradients = d['gradients'] if self.limitViscosity else self._noCorrections
        alphas = d['eddyAlphas'] if closure['enabled'] else self._noScalars
        return [gradients, int(self.limitViscosity), closure['mode'], alphas, closure['referenceDensity'],
                closure['waterTerm']]

    def setViscosityLimiter(self, enabled: bool) -> None:

        '''Whether the artificial viscosity takes the limited velocity difference (`sphSolver.limitedVelocityDifference`).'''

        self.limitViscosity = bool(enabled)
        if enabled:
            self._allocate('gradients', wp.mat33)

    def setClosure(self, enabled: bool, soundSpeed: float, referenceDensity: float, kinematicViscosity: float) -> None:

        '''

        Whether the accelerations and the diffusive term carry the delta-LES-SPH closure
        (`sphSolver.closureCoefficients`, `sphSolver.closureViscosity`), and the physical viscosity
        every fluid pair carries with it or alone.

        Parameters:
        -----------
        enabled : bool
            The closure's eddy viscosity and diffusion on or off
        soundSpeed : float
            c0 [m/s]
        referenceDensity : float
            rho0 [kg/m^3]
        kinematicViscosity : float
            The fluid's own viscosity nu [m^2/s], which every fluid pair's alpha_ij carries; with the
            closure off and nu above zero, the pairs carry the physical viscosity alone

        '''

        mode = 2 if enabled else (1 if kinematicViscosity > 0.0 else 0)
        self.closure = {'enabled': bool(enabled), 'mode': mode, 'soundSpeed': float(soundSpeed),
                        'referenceDensity': float(referenceDensity),
                        'waterTerm': 2.0 * (self.dimensions + 2) * float(kinematicViscosity) / float(soundSpeed)}
        if enabled:
            self._allocate('gradients', wp.mat33)
            self._allocate('eddyAlphas', float)
            self._allocate('eddyDeltas', float)

    def setEnergyBudget(self, enabled: bool) -> None:

        '''

        Whether the device steps keep the energy budget (`pysurf.sphEnergy`): each fluid particle's
        running total of every term in `sphEnergy.deviceTerms`, from `push` to `energySums`.

        '''

        self.trackEnergy = bool(enabled)
        if enabled and self._capacity and 'energies' not in self._device:
            for name, (shape, dtype) in budgetLayout(self._capacity).items():
                self._device[name] = wp.zeros(shape, dtype = dtype, device = self.device)

    @property
    def _budget(self) -> dict:
        '''The energy budget's arrays, or their stand-ins while it is off.'''
        return self._device if self.trackEnergy else self._noBudget

    @property
    def _energyInputs(self) -> list:
        '''The elastic energy's arguments: rho0, c0^2 / 7 and whether the fluid carries tension.'''
        physics = self.physics
        return [physics['referenceDensity'], physics['stiffness'] / physics['referenceDensity'], int(self.negativePressure)]

    def energySums(self) -> np.ndarray:

        '''

        Each term's energy over the device steps since `push` [J], summed over the particles, in
        `sphEnergy.deviceTerms` order.

        Raises:
        -------
        ValueError : While the budget is off.

        '''

        if not self.trackEnergy:
            raise ValueError('The energy budget is off; see setEnergyBudget.')
        if self.count == 0:
            return np.zeros(len(deviceTerms))
        # Summed down each column; Warp keeps the summed axis, as a row
        sums = wp.utils.array_sum(self._device['energies'][:self.count], axis = 0)

        return np.asarray(sums.numpy(), dtype = float).ravel()

    def velocityGradients(self, velocities: np.ndarray, densities: np.ndarray) -> np.ndarray:

        '''G for every particle at the current positions, shape (N, dim, dim) (`sphSolver.velocityGradients`).'''

        if not self.needsVelocityGradients:
            raise ValueError('Neither the viscosity limiter nor the closure is on; see setViscosityLimiter, setClosure.')
        self._upload('velocities', velocities)
        self._upload('densities', densities)
        self._velocityGradients()
        wp.synchronize_device(self.device)
        dim = self.dimensions

        return self._device['gradients'].numpy()[:self.count, :dim, :dim].astype(float)

    def closureCoefficients(self, velocities: np.ndarray, densities: np.ndarray) -> tuple[np.ndarray, np.ndarray]:

        '''Each particle's alpha_i and delta_i at the current positions (`sphSolver.closureCoefficients`).'''

        if not self.closure['enabled']:
            raise ValueError('The closure is off; see setClosure.')
        self._upload('velocities', velocities)
        self._upload('densities', densities)
        self._viscousGradients()
        wp.synchronize_device(self.device)
        d, count = self._device, self.count

        return d['eddyAlphas'].numpy()[:count].astype(float), d['eddyDeltas'].numpy()[:count].astype(float)

    def correctionMatrices(self, densities: np.ndarray) -> np.ndarray:

        '''L for every particle at the current positions, shape (N, dim, dim) (`sphSolver.correctionMatrices`).'''

        if not self.needsCorrections:
            raise ValueError('Neither the continuity correction nor the renormalized diffusion is on.')
        self._upload('densities', densities)
        self._correct()
        wp.synchronize_device(self.device)
        dim = self.dimensions

        return self._device['corrections'].numpy()[:self.count, :dim, :dim].astype(float)

    def densityGradients(self, densities: np.ndarray) -> np.ndarray:

        '''Each particle's renormalized density gradient, shape (N, dim) (`sphSolver.renormalizedDensityGradient`).'''

        if not self.renormalizedDiffusion:
            raise ValueError("The diffusive term is not 'antuono'; see setDiffusion.")
        self._upload('densities', densities)
        self._upload('deviations', np.asarray(densities, dtype = float) - self.diffusion['referenceDensity'])
        self._correct()
        self._densityGradients()
        wp.synchronize_device(self.device)

        return self._device['densityGradients'].numpy()[:self.count, :self.dimensions].astype(float)

    def setDiffusion(self, mode: str, delta: float, soundSpeed: float, referenceDensity: float, gravity: float) -> None:

        '''

        The delta-SPH term the continuity sum carries (`sphSolver.densityDiffusionRate`).

        Parameters:
        -----------
        mode : str
            'none', 'molteni', 'hydrostatic' or 'antuono'
        delta : float
            The coefficient delta
        soundSpeed : float
            c0 [m/s]
        referenceDensity : float
            rho0 [kg/m^3]
        gravity : float
            Gravity's magnitude along the last axis [m/s^2]

        '''

        # Each pair takes the factor times its own h_ij
        self.diffusion = {'mode': diffusionModes[mode], 'factor': 2.0 * delta * soundSpeed,
                          'referenceDensity': float(referenceDensity), 'gravityOverSound': gravity / soundSpeed**2}
        if self.renormalizedDiffusion:
            self._allocate('corrections', wp.mat33)
            self._allocate('densityGradients', wp.vec3)

    def setWallFriction(self, kinematicViscosity: float, referenceDensity: float) -> None:

        '''

        No-slip walls (`SimulationConfig.wallFriction`): the physical viscosity between fluid and
        wall particles, on the host's sums and the device steps alike.

        Parameters:
        -----------
        kinematicViscosity : float
            nu [m^2/s]; 0 leaves the walls free-slip
        referenceDensity : float
            rho0 [kg/m^3]

        '''

        self.wallFriction = 2.0 * (self.dimensions + 2) * float(kinematicViscosity) * float(referenceDensity)
        if self.wallFriction > 0.0:
            self._allocate('wallVelocities', wp.vec3)

    def _addWallFriction(self, accelerations: wp.array) -> None:

        '''Add the no-slip walls' friction to the fluid's accelerations, from the velocities and densities on the device.'''

        if self.wallFriction == 0.0:
            return
        d = self._device
        self._launch(wallVelocityKernel, self._geometry + [d['fluid'], d['velocities']] + self._lengthInputs
                     + [d['wallVelocities']])
        self._launch(wallFrictionKernel, self._geometry + [d['fluid'], d['velocities'], d['wallVelocities'],
                                                           d['densities'], d['masses']] + self._lengthInputs
                     + [self.wallFriction, accelerations])

    def setPlates(self, plates) -> None:

        '''

        The drag of a 2D tank's front and back walls on the device steps (`SimulationConfig.plateGap`).
        Host-driven steps add it on the host.

        Parameters:
        -----------
        plates : plateDrag.PlateDrag | None
            The drag; None for none

        '''

        if plates is None:
            self._plates = None
            return
        self._plates = {'drag': plates, 'total': plates.steady + float(plates.weights.sum()), 'lagged': None,
                        'weights': wp.array(plates.weights, dtype = wp.float64, device = self.device),
                        'shares': wp.zeros(plates.terms, dtype = wp.float64, device = self.device)}

    def pushLagged(self, lagged: np.ndarray) -> None:

        '''Copy the velocities' lagged copies to the device, shape (N, terms, 2) [m/s].'''

        self._plates['lagged'] = wp.array(np.ascontiguousarray(lagged, dtype = float), dtype = wp.vec2d, device = self.device)

    def pullLagged(self) -> np.ndarray:

        '''The lagged copies back from the device, shape (N, terms, 2) [m/s].'''

        return self._plates['lagged'].numpy().copy()

    def setWallPressure(self, extrapolated: bool) -> None:

        '''

        Whether the device steps take each boundary particle's pressure from the fluid around it
        (`sphSolver.extrapolatedWallPressure`) rather than from its integrated density.

        '''

        self.extrapolateWalls = bool(extrapolated)

    def setNegativePressure(self, enabled: bool) -> None:

        '''Whether the device steps let the fluid carry negative pressure (`SimulationConfig.negativePressure`).'''

        self.negativePressure = bool(enabled)

    def setShifting(self, enabled: bool, mach: float, spacing: float, soundSpeed: float, local: bool = False,
                    antiClumping: float = antiClumpingWeight) -> None:

        '''

        Particle shifting (`sphSolver.shiftingDisplacement`) for every step that follows.

        Parameters:
        -----------
        enabled : bool
            Whether the fluid shifts
        mach : float
            Ma in the shift's size CFL Ma (2h)^2
        spacing : float
            Particle spacing dx, for the anti-clumping weight's W(dx) [m]
        soundSpeed : float
            c0, for the step's Courant number c0 dt / h [m/s]
        local : bool
            Size each particle's shift by its own speed, A h |v_i| dt, rather than CFL Ma (2h)^2
        antiClumping : float
            R, the anti-clumping weight in grad C: Sun et al.'s 0.2, or 0 for Lind et al.'s shift

        '''

        self.shifting = {'enabled': bool(enabled), 'mach': float(mach), 'antiClumping': float(antiClumping),
                         'spacingKernel': hostKernelValue(self.kernelType, spacing, self.smoothingLength,
                                                          self.dimensions),
                         'soundSpeed': float(soundSpeed), 'threshold': freeSurfaceDivergence[self.dimensions],
                         'local': bool(local)}
        if enabled and not self.uniformLengths:
            raise ValueError('Particle shifting needs one smoothing length for every particle.')
        if enabled and self._capacity and 'shifts' not in self._device:
            for name, dtype in shiftingLayout.items():
                self._device[name] = wp.zeros(self._capacity, dtype = dtype, device = self.device)

    def _shift(self, timeStep: float) -> None:

        '''This step's shifts into the 'shifts' array, from the positions of the last grid build.'''

        d, shifting, h = self._device, self.shifting, self.smoothingLength
        if shifting['local']:
            size = localShiftingCoefficient * h * timeStep
        else:
            size = (shifting['soundSpeed'] * timeStep / h) * shifting['mach'] * (2.0 * h)**2
        if antiClumpingPower != 4:
            raise ValueError('The device anti-clumping weight is written for the power 4.')
        self._launch(shiftingFieldsKernel, self._geometry + [
            d['densities'], d['deviations'], d['masses'], d['fluid'], h, self.sigma, shifting['spacingKernel'],
            shifting['antiClumping'], freeSurfaceLopsidedness[self.kernelType], d['concentrationGradients'], d['normals'],
            d['divergence'], d['densityGradients']])
        self._launch(shiftKernel, self._geometry + [d['fluid'], d['divergence'], d['concentrationGradients'], d['normals'],
                                                    d['densityGradients'], d['velocities'], d['densities'],
                                                    d['masses'], h, self.sigma, shifting['threshold'], surfaceGradient,
                                                    size, 1 if shifting['local'] else 0, d['shifts'],
                                                    d['densityChanges'], d['velocityChanges']])

    def shiftingDisplacement(self, densities: np.ndarray, timeStep: float,
                             velocities: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

        '''

        This step's shift of every particle, zero on the boundary and the free surface [m], and the
        density [kg/m^3] and velocity [m/s] changes that go with it.

        '''

        self._upload('velocities', velocities)
        self._upload('densities', densities)
        self._upload('deviations', np.asarray(densities, dtype = float) - self.diffusion['referenceDensity'])
        self._shift(timeStep)

        return self._download('shifts'), self._download('densityChanges'), self._download('velocityChanges')

    # -- Host Steps -- #
    def update(self, positions: np.ndarray, masses: np.ndarray, isFluid: np.ndarray,
               lengths: np.ndarray | None = None) -> None:

        '''

        Copy the positions, masses, fluid flags and smoothing lengths to the device and rebuild the
        hash grid.

        Parameters:
        -----------
        positions : np.ndarray
            Particle positions, shape (N, dim) [m]
        masses : np.ndarray
            Particle masses, shape (N,) [kg]
        isFluid : np.ndarray
            True for fluid particles, shape (N,)
        lengths : np.ndarray | None
            Each particle's smoothing length h, shape (N,) [m], none longer than the one the sums
            were made with, which sizes the grid's cells; None for that one throughout

        Raises:
        -------
        ValueError : If a smoothing length exceeds the grid's, or lengths differ while shifting.

        '''

        self.count = len(positions)
        self._reserve(self.count)
        if self.count == 0:
            return
        if lengths is None:
            lengths = np.full(self.count, self.smoothingLength)
        lengths = np.asarray(lengths, dtype = float)
        if lengths.max() > self.maxLength * (1.0 + 1e-9):
            raise ValueError(f'A smoothing length of {lengths.max()} m exceeds the {self.maxLength} m the hash grid '
                             f'is built for.')
        self.minLength = float(lengths.min())
        self.uniformLengths = bool(np.all(lengths == lengths[0]))
        if self.shifting['enabled'] and not self.uniformLengths:
            raise ValueError('Particle shifting needs one smoothing length for every particle.')
        self._upload('positions', positions)
        self._upload('masses', masses)
        self._upload('lengths', lengths)
        self._upload('fluid', np.asarray(isFluid).view(np.uint8))
        self._rebuild()

    def pairAccelerations(self, velocities: np.ndarray, densities: np.ndarray, pressures: np.ndarray,
                          soundSpeed: float, alpha: float, boundaryViscosityFactor: float,
                          gravity: np.ndarray) -> np.ndarray:

        '''Pressure gradient, artificial viscosity and gravity on the fluid, zero on the boundary [m/s^2].'''

        g = np.zeros(3)
        g[:self.dimensions] = gravity
        uploaded = [self._upload('velocities', velocities), self._upload('densities', densities),
                    self._upload('pressures', pressures)]
        self._viscousGradients()
        self._momentumMatrices()
        self._launch(accelerationKernel, self._geometry + uploaded + [self._device['masses'], self._device['fluid']]
                     + self._lengthInputs + [soundSpeed, alpha, boundaryViscosityFactor, wp.vec3(*g)]
                     + self._viscosityInputs + self._momentumInputs + self._surfaceInputs
                     + [self._device['vector'], 0, self._noBudget['accelerationParts']])
        self._addWallFriction(self._device['vector'])

        return self._download('vector')

    def continuityRate(self, velocities: np.ndarray, densities: np.ndarray | None = None) -> np.ndarray:

        '''d rho / dt for every particle, with the diffusive term `setDiffusion` set [kg/(m^3 s)].'''

        if self.diffusion['mode'] != 0 or self.correctContinuity:
            if densities is None:
                raise ValueError('The diffusive term and the correction need the densities.')
            self._upload('densities', densities)
            self._upload('deviations', np.asarray(densities, dtype = float) - self.diffusion['referenceDensity'])
        if self.needsCorrections:
            self._correct()
        if self.renormalizedDiffusion:
            self._densityGradients()
        self._launch(continuityKernel, self._geometry + [
            self._upload('velocities', velocities), self._device['masses'], self._device['fluid']]
            + self._lengthInputs + self._diffusionInputs + [self._device['scalar'], 0, self._noBudget['rateParts']])

        return self._download('scalar')

    def xsphVelocity(self, velocities: np.ndarray, densities: np.ndarray, epsilon: float) -> np.ndarray:

        '''The XSPH transport velocity of the fluid; boundary rows unchanged [m/s].'''

        self._launch(xsphKernel, self._geometry + [
            self._upload('velocities', velocities), self._upload('densities', densities), self._device['masses'],
            self._device['fluid']] + self._lengthInputs + [epsilon, self._device['vector']])

        return self._download('vector')

    def wallPressure(self, densities: np.ndarray, pressures: np.ndarray, gravity: np.ndarray, referenceDensity: float,
                     soundSpeed: float) -> np.ndarray:

        '''Every pressure with the boundary's taken from the fluid (`sphSolver.extrapolatedWallPressure`) [Pa].'''

        g = np.zeros(3)
        g[:self.dimensions] = gravity
        self._launch(wallPressureKernel, self._geometry + [
            self._device['fluid'], self._upload('densities', densities), self._upload('pressures', pressures)]
            + self._lengthInputs + [wp.vec3(*g), float(referenceDensity),
            float(referenceDensity * soundSpeed**2 / taitExponent), self._device['densities64']] + self._surfaceInputs
            + self._frameInputs)

        return self._download('pressures')

    @property
    def _frameInputs(self) -> list:
        '''The wall pressure kernel's rolling-frame arguments: pivot, theta'^2 and theta''.'''
        frame = self._frame
        return [frame['pivot'], frame['rate']**2, frame['angular']]

    def setFrame(self, gravity: np.ndarray, pivot: np.ndarray, rate: float, acceleration: float) -> None:

        '''

        A rolling tank's frame for the steps that follow (`rollingTank`): gravity in the tank's
        axes, which the accelerations and the walls' pressure take, the pivot, theta' and theta''
        for the frame's other terms, and the hydrostatic diffusion's height along the turned
        gravity. Zero rates with the configured gravity take the frame off.

        Parameters:
        -----------
        gravity : np.ndarray
            Gravity in the tank's axes, shape (dim,) [m/s^2]
        pivot : np.ndarray
            A point on the roll axis, shape (dim,) [m]
        rate, acceleration : float
            theta' [rad/s] and theta'' [rad/s^2]

        '''

        g, center = np.zeros(3), np.zeros(3)
        g[:self.dimensions] = gravity
        center[:self.dimensions] = pivot
        magnitude = float(np.linalg.norm(g))
        upward = np.zeros(3)
        upward[self.dimensions - 1] = 1.0
        if magnitude > 0.0:
            upward = -g / magnitude
        self._upward = wp.vec3(*upward)
        self._frame = {'pivot': wp.vec3(*center), 'rate': float(rate), 'angular': float(acceleration),
                       'rolling': rate != 0.0 or acceleration != 0.0, 'turned': bool(np.any(g[:self.dimensions - 1] != 0.0))}
        if self.physics:
            # gravity64 stays the configured gravity, which the energy budget's heights are taken along
            self.physics['gravity'] = wp.vec3(*g)

    def setProbes(self, points: np.ndarray | None) -> None:

        '''Points on the walls that `probe` reads, shape (M, dim) [m]; None for none.'''

        if points is None or len(points) == 0:
            self._probes = None
            return
        points = np.atleast_2d(np.asarray(points, dtype = float))
        padded3 = np.zeros((len(points), 3))
        padded3[:, :self.dimensions] = points
        self._probes = (wp.array(padded3, dtype = wp.vec3, device = self.device),
                        wp.zeros(len(points), dtype = float, device = self.device),
                        wp.zeros(len(points), dtype = float, device = self.device))

    def probe(self, gravity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:

        '''

        The pressure at each point `setProbes` set, from the device's densities and pressures as they
        stand (`probeKernel`), with `gravity` and the frame `setFrame` set.

        Returns:
        --------
        tuple : pressures (M,) [Pa], fluid volume sums (M,) [-]

        '''

        points, result, volumes = self._probes
        g = np.zeros(3)
        g[:self.dimensions] = gravity
        d = self._device
        wp.launch(probeKernel, dim = len(result), inputs = [
            self.grid.id, d['points'], self.kind, d['fluid'], d['densities'], d['pressures'], d['masses']]
            + self._lengthInputs + [points, self.smoothingLength, wp.vec3(*g)] + self._frameInputs + [result, volumes],
            device = self.device)

        return result.numpy().astype(float), volumes.numpy().astype(float)

    def addRotation(self, accelerations: wp.array, velocities: wp.array) -> None:

        '''Add the frame's Euler, centrifugal and Coriolis terms to the fluid's device accelerations.'''

        frame = self._frame
        turn = np.zeros(3)
        turn[:self.dimensions] = np.array(self.physics['gravity'])[:self.dimensions] - self.physics['gravity64']
        self._launch(rotationKernel, [self._device['points'], velocities, self._device['fluid'], frame['pivot'],
                                      frame['rate'], frame['angular'], self.dimensions, accelerations,
                                      int(self.trackEnergy), wp.vec3(*turn), self._budget['accelerationParts']])

    def shepardDensity(self, densities: np.ndarray) -> np.ndarray:

        '''The Shepard-filtered density of every particle [kg/m^3].'''

        self._launch(shepardKernel, self._geometry + [
            self._upload('densities', densities), self._device['masses']] + self._lengthInputs + [
            self._device['scalar']])

        return self._download('scalar')

    # -- Device Steps -- #
    def canEnforce(self, boundary) -> bool:

        '''Whether the device can enforce this boundary: none, a `ContainerBoundary`, a `BedBoundary` or a `HeightFieldBoundary`.'''

        return boundary is None or isinstance(boundary, (ContainerBoundary, BedBoundary, HeightFieldBoundary))

    def setBoundary(self, boundary, particles) -> None:

        '''

        The boundary the device steps enforce, as it stands: a piston holds its position and speed
        until the state comes back to the host; a paddle set by `setPaddle` moves the offshore
        wall's face with each `movePaddle`.

        Parameters:
        -----------
        boundary : ContainerBoundary | BedBoundary | HeightFieldBoundary | None
            The solver's boundary
        particles : ParticleSystem
            The particle state

        '''

        d = self._device
        # The energy budget's arguments, which every enforcement takes last
        g = np.zeros(3)
        g[:self.dimensions] = self.physics['gravity64'] if self.physics else 0.0
        budget = [int(self.trackEnergy), d['masses'], wp.vec3d(*g), self._budget['energies']]
        self._standoff = None
        if boundary is None:
            self._enforcement = None
        elif isinstance(boundary, ContainerBoundary):
            lower, upper = np.zeros(3), np.zeros(3)
            lower[:self.dimensions] = boundary.containerMin
            upper[:self.dimensions] = boundary.containerMax
            if boundary.standoffStrength != 0.0:
                # beta / r0, which each launch takes times c0^2
                self._standoff = [wp.vec3(*lower), wp.vec3(*upper), boundary.dimensions, 1 if boundary.openTop else 0,
                                  float(boundary.standoff), float(boundary.standoffStrength / boundary.standoff)]
            self._enforcement = (enforceContainer, [d['positions'], d['velocities64'], d['fluid'], wp.vec3d(*lower),
                                                    wp.vec3d(*upper), boundary.dimensions,
                                                    1 if boundary.openTop else 0] + budget)
        elif isinstance(boundary, BedBoundary):
            bed, clearance = boundary.bathymetry, 0.25 * boundary.spacing
            sideWalls = boundary.width is not None and not boundary.periodic
            endLimit = bed.endX - clearance if boundary.endWallTop is not None else bed.endX
            inputs = [d['positions'], d['velocities64'], d['fluid'], wp.array(bed.x, dtype = wp.float64, device = self.device),
                      wp.array(bed.z, dtype = wp.float64, device = self.device), self.dimensions - 1, clearance,
                      1 if sideWalls else 0, float(boundary.width or 0.0), 1 if boundary.wallTop is not None else 0]
            self._wallSlot = len(inputs)
            inputs += [float(boundary.wallX), float(boundary.wallSpeed), math.cos(boundary.wallTilt),
                       math.sin(boundary.wallTilt), float(boundary.hingeZ), float(boundary.wallTurnRate),
                       float(endLimit)] + budget
            self._enforcement = (enforceBed, inputs)
        elif isinstance(boundary, HeightFieldBoundary):
            field, clearance = boundary.field, 0.25 * boundary.spacing
            startX, endX, startY, endY = field.bounds
            self._enforcement = (enforceHeightField, [
                d['positions'], d['velocities64'], d['fluid'], wp.array(field.z, dtype = wp.float64, device = self.device),
                float(field.x[0]), float(field.y[0]), field.spacingX, field.spacingY, clearance, startY + clearance,
                endY - clearance, 1 if boundary.offshoreWall else 0, startX + clearance,
                endX - clearance if boundary.endWall else endX] + budget)
        else:
            raise ValueError(f'The device cannot enforce a {type(boundary).__name__}; step from the host.')

    def setPaddle(self, indices: np.ndarray, restPositions: np.ndarray, turning: np.ndarray,
                  hinge: tuple[float, float]) -> None:

        '''

        The paddle `movePaddle` places (`waveMakers.Paddle`): its particles, their rest places and
        which of them turn about the hinge.

        Parameters:
        -----------
        indices : np.ndarray
            The paddle's particles, shape (M,)
        restPositions : np.ndarray
            Their rest places, shape (M, dim) [m]
        turning : np.ndarray
            Which of them turn about the hinge, shape (M,)
        hinge : tuple[float, float]
            The hinge's place along the channel and its height [m]

        '''

        self._paddle = {'indices': wp.array(np.asarray(indices, dtype = np.int32), dtype = wp.int32, device = self.device),
                        'rest': wp.array(padded(restPositions), dtype = wp.vec3d, device = self.device),
                        'turning': wp.array(np.asarray(turning, dtype = np.uint8), dtype = wp.uint8, device = self.device),
                        'hinge': (float(hinge[0]), float(hinge[1])), 'count': int(len(indices))}

    def setBodies(self, bodies: list) -> None:

        '''

        The bodies `moveBodies` places (`waveMakers.TowedBody`), as (indices, restPositions, axis) for
        each, shapes (M,) and (M, dim) [m] and the axis it moves along; an empty list for none.

        '''

        if not bodies:
            self._bodies = None
            return
        indices = np.concatenate([np.asarray(index, dtype = np.int32) for index, _, _ in bodies])
        rest = np.concatenate([np.asarray(places, dtype = float) for _, places, _ in bodies])
        owner = np.concatenate([np.full(len(index), number, dtype = np.int32) for number, (index, _, _) in enumerate(bodies)])
        self._bodies = {'indices': wp.array(indices, dtype = wp.int32, device = self.device),
                        'rest': wp.array(padded(rest), dtype = wp.vec3d, device = self.device),
                        'owner': wp.array(owner, dtype = wp.int32, device = self.device),
                        'axes': wp.array(np.array([axis for _, _, axis in bodies], dtype = np.int32), dtype = wp.int32,
                                         device = self.device),
                        'count': int(indices.size), 'bodies': len(bodies)}

    def moveBodies(self, states: list) -> None:

        '''Place the bodies `setBodies` gave, each at (shift [m], speed [m/s]) along its axis.'''

        bodies, d = self._bodies, self._device
        if bodies is None or not bodies['count']:
            return
        shifts = wp.array(np.array([shift for shift, _ in states], dtype = np.float64), dtype = wp.float64, device = self.device)
        speeds = wp.array(np.array([speed for _, speed in states], dtype = np.float64), dtype = wp.float64, device = self.device)
        wp.launch(placeBodies, dim = bodies['count'], inputs = [d['positions'], d['velocities64'], bodies['indices'],
                                                               bodies['rest'], bodies['owner'], shifts, speeds,
                                                               bodies['axes']],
                  device = self.device)

    def movePaddle(self, wall: dict) -> None:

        '''

        Place the paddle `setPaddle` gave, and move the offshore wall's face that the enforcement
        `setBoundary` set reads.

        Parameters:
        -----------
        wall : dict
            The face's state as `waveMakers.Paddle.wallState` gives it: wallX, shift, speed, tilt,
            turnRate

        '''

        paddle, d = self._paddle, self._device
        cosine, sine = math.cos(wall['tilt']), math.sin(wall['tilt'])
        if paddle['count']:
            wp.launch(placePaddle, dim = paddle['count'], inputs = [
                d['positions'], d['velocities64'], paddle['indices'], paddle['rest'], paddle['turning'],
                self.dimensions - 1, paddle['hinge'][0], paddle['hinge'][1], float(wall['shift']), float(wall['speed']),
                cosine, sine, float(wall['turnRate'])], device = self.device)
        if self._enforcement is not None and self._enforcement[0] is enforceBed:
            slot = self._wallSlot
            self._enforcement[1][slot:slot + 6] = [float(wall['wallX']), float(wall['speed']), cosine, sine,
                                                   paddle['hinge'][1], float(wall['turnRate'])]

    # -- Surface Pressure -- #
    def setSurfacePressure(self, values: np.ndarray | None, start: float = 0.0, spacing: float = 1.0) -> None:

        '''

        The pressure on the surface for the sums that follow, from its values at nodes along the
        channel (`WcsphSolver.attachSurfacePressure`).

        Parameters:
        -----------
        values : np.ndarray | None
            The pressure at each node, shape (K,), K at least 2 [Pa]; None for none
        start, spacing : float
            The first node's place and the nodes' spacing [m]

        '''

        if values is None:
            self._pressureTable = None
            return
        values = np.asarray(values, dtype = np.float32)
        if self._pressureTable is None or self._pressureTable[0].shape[0] != values.size:
            table = wp.array(values, dtype = float, device = self.device)
        else:
            table = self._pressureTable[0]
            table.assign(values)
        self._pressureTable = (table, float(start), float(spacing))

    @property
    def _surfaceInputs(self) -> list:
        '''The kernels' surface pressure arguments: the table, its start and spacing, and whether there is one.'''
        if self._pressureTable is None:
            return [self._noScalars, 0.0, 1.0, 0]
        return [*self._pressureTable, 1]

    def setStretches(self, stretches: np.ndarray | None, unit: float = 1.0) -> None:

        '''

        The stretches of the channel `stretchMasses` weighs, as (start, end, width of the step at each
        end), shape (K, 3) [m], their masses summed in units of `unit` [kg]; None for none.

        '''

        if stretches is None or len(stretches) == 0:
            self._stretches = None
            return
        stretches = np.asarray(stretches, dtype = float).reshape(-1, 3)
        self._stretches = (wp.array(stretches, dtype = wp.vec3d, device = self.device),
                           wp.zeros(len(stretches), dtype = wp.int64, device = self.device), float(unit))

    def stretchMasses(self) -> np.ndarray:

        '''The fluid's mass in each stretch `setStretches` gave (`surfacePressure.stretchMasses`) [kg].'''

        stretches, totals, unit = self._stretches
        d = self._device
        totals.zero_()
        self._launch(sumStretches, [d['positions'], d['masses'], d['fluid'], stretches, 1.0 / unit, totals])

        return totals.numpy().astype(float) * unit

    def setDamping(self, zones: list) -> None:
        '''The damping zones (`waveMakers.DampingZone`) `residentIntegrate` applies; none clears them.'''
        self._dampers = [(float(zone.startX), float(zone.endX - zone.startX), float(zone.rate), int(zone.axis)) for zone in zones]

    def columnMass(self, wall: dict, knotSpacing: float, unit: float, bits: int) -> float:

        '''

        The water column in front of the paddle's face, as `waveMakers.Paddle.columnMass` reads it.

        Parameters:
        -----------
        wall : dict
            The face's state as `waveMakers.Paddle.wallState` gives it, where the paddle stands
        knotSpacing : float
            A quarter of the window's width [m]
        unit, bits : float, int
            The sum is taken in units of `unit` / 2^`bits` [kg]

        Returns:
        --------
        float : [kg]

        '''

        d = self._device
        lean = math.tan(wall['tilt']) if wall['tilt'] else 0.0
        self._column.zero_()
        self._launch(sumColumn, [d['positions'], d['masses'], d['fluid'], self.dimensions - 1, float(wall['wallX']),
                                 self._paddle['hinge'][1], lean, knotSpacing, 2.0**bits / unit, self._column])

        return int(self._column.numpy()[0]) * unit / 2.0**bits

    def setPhysics(self, referenceDensity: float, soundSpeed: float, alpha: float, boundaryViscosityFactor: float,
                   gravity: np.ndarray, xsphEpsilon: float, densityFloor: float) -> None:

        '''

        The constants of the device step.

        Parameters:
        -----------
        referenceDensity : float
            rho0 [kg/m^3]
        soundSpeed : float
            c0 [m/s]
        alpha : float
            Artificial viscosity coefficient
        boundaryViscosityFactor : float
            Multiplier on the artificial viscosity between fluid and boundary particles
        gravity : np.ndarray
            Gravity vector, shape (dim,) [m/s^2]
        xsphEpsilon : float
            XSPH blending factor; 0 moves the fluid with its velocity
        densityFloor : float
            Smallest fluid density [kg/m^3]; 0 for none

        '''

        g = np.zeros(3)
        g[:self.dimensions] = gravity
        self.physics = {'referenceDensity': float(referenceDensity), 'soundSpeed': float(soundSpeed),
                        'stiffness': float(referenceDensity * soundSpeed**2 / taitExponent), 'alpha': float(alpha),
                        'boundaryViscosityFactor': float(boundaryViscosityFactor), 'gravity': wp.vec3(*g),
                        'gravity64': np.asarray(gravity, dtype = float), 'xsphEpsilon': float(xsphEpsilon),
                        'densityFloor': float(densityFloor)}

    def push(self, particles) -> None:

        '''Copy a particle system's state to the device.'''

        self.update(particles.positions, particles.masses, particles.isFluid, particles.lengths)
        if self.count == 0:
            return
        d = self._device
        wp.copy(d['velocities64'], wp.array(padded(particles.velocities), dtype = wp.vec3d, device = 'cpu'),
                count = self.count)
        wp.copy(d['densities64'], wp.array(np.asarray(particles.densities, dtype = float), dtype = wp.float64,
                                           device = 'cpu'), count = self.count)
        if self.trackEnergy:
            d['energies'].zero_()
        wp.synchronize_device(self.device)

    def pull(self, particles) -> None:

        '''Copy the device state back into a particle system, in place.'''

        if self.count == 0:
            return
        d, dim, count = self._device, self.dimensions, self.count
        wp.synchronize_device(self.device)
        particles.positions[:] = d['positions'].numpy()[:count, :dim]
        particles.velocities[:] = d['velocities64'].numpy()[:count, :dim]
        particles.densities[:] = d['densities64'].numpy()[:count]
        particles.pressures[:] = d['pressures'].numpy()[:count]
        particles.accelerations[:] = d['accelerations'].numpy()[:count, :dim]

    def residentRates(self, filterDensity: bool) -> tuple[float, float]:

        '''

        The first half of a device step: rebuild the grid, filter the density if due, then the
        pressure and the accelerations.

        Returns:
        --------
        tuple[float, float] : the largest fluid speed [m/s] and acceleration [m/s^2]

        '''

        d, physics, budget = self._device, self.physics, self._budget
        self._rebuild()
        self._launch(toSingle, [d['velocities64'], d['densities64'], d['velocities'], d['densities']])
        if filterDensity:
            self._launch(shepardKernel, self._geometry + [d['densities'], d['masses']] + self._lengthInputs
                         + [d['scalar']])
            self._launch(applyShepard, [d['scalar'], d['fluid'], d['densities64'], d['densities'], int(self.trackEnergy),
                                        d['masses']] + self._energyInputs + [budget['energies']])
        self._launch(equationOfState, [d['densities64'], physics['referenceDensity'], physics['stiffness'], d['fluid'],
                                       int(self.negativePressure), d['pressures'], d['points']] + self._surfaceInputs)
        if self.extrapolateWalls:
            self._launch(wallPressureKernel, self._geometry + [d['fluid'], d['densities'], d['pressures']]
                         + self._lengthInputs + [physics['gravity'], physics['referenceDensity'], physics['stiffness'],
                                                 d['densities64']] + self._surfaceInputs + self._frameInputs)
        self._viscousGradients()
        self._momentumMatrices()
        self._launch(accelerationKernel, self._geometry + [d['velocities'], d['densities'], d['pressures'], d['masses'],
                                                           d['fluid']] + self._lengthInputs + [
            physics['soundSpeed'], physics['alpha'], physics['boundaryViscosityFactor'], physics['gravity']]
                     + self._viscosityInputs + self._momentumInputs + self._surfaceInputs
                     + [d['accelerations'], int(self.trackEnergy), budget['accelerationParts']])
        self._addWallFriction(d['accelerations'])
        # A tank held at an angle turns gravity without a rate, which only the budget needs to see
        if self._frame['rolling'] or (self.trackEnergy and self._frame['turned']):
            self.addRotation(d['accelerations'], d['velocities'])
        if self._plates is not None:
            self._launch(plateDragKernel, [d['velocities64'], d['fluid'], self._plates['lagged'], self._plates['weights'],
                                           self._plates['total'], d['accelerations']])
        if self._standoff is not None:
            *geometry, perSound = self._standoff
            self._launch(standoffKernel, [d['points'], d['fluid']] + geometry
                         + [perSound * physics['soundSpeed']**2, d['accelerations'], int(self.trackEnergy),
                            budget['accelerationParts']])
        self._maxima.zero_()
        self._launch(fluidMaxima, [d['velocities64'], d['accelerations'], d['fluid'], self._maxima])
        maxima = self._maxima.numpy()

        return float(maxima[0]), float(maxima[1])

    def residentIntegrate(self, timeStep: float, paddleWall: dict | None = None, bodyStates: list | None = None) -> None:

        '''

        The second half of a device step: kick the fluid velocity, advance every density with the
        kicked velocity, drift the fluid with the XSPH transport velocity, damp it in the zones
        `setDamping` set, place the paddle at the step's end (`movePaddle`, given `paddleWall`) and
        the towed bodies (`moveBodies`, given `bodyStates`), and enforce the boundary set by
        `setBoundary`.

        '''

        d, physics, budget = self._device, self.physics, self._budget
        tracked = int(self.trackEnergy)
        epsilon = physics['xsphEpsilon']
        g = np.zeros(3)
        g[:self.dimensions] = physics['gravity64']
        self._launch(kick, [d['velocities64'], d['accelerations'], d['fluid'], timeStep, d['velocities'], tracked,
                            budget['accelerationParts'], d['masses'], wp.vec3(*g), budget['energies']])
        if self._plates is not None:
            plates = self._plates
            plates['shares'].assign(plates['drag'].followed(timeStep))
            wp.launch(followKernel, dim = (self.count, plates['drag'].terms),
                      inputs = [d['velocities64'], plates['shares'], plates['lagged']], device = self.device)
        if self.diffusion['mode'] != 0:
            self._launch(toDeviation, [d['densities64'], self.diffusion['referenceDensity'], d['deviations']])
        if self.needsCorrections:
            self._correct()
        if self.renormalizedDiffusion:
            self._densityGradients()
        self._launch(continuityKernel, self._geometry + [d['velocities'], d['masses'], d['fluid']] + self._lengthInputs
                     + self._diffusionInputs + [d['scalar'], tracked, budget['rateParts']])
        self._launch(advanceDensity, [d['densities64'], d['scalar'], d['fluid'], timeStep, physics['densityFloor'],
                                      d['densities'], tracked, budget['rateParts'], d['masses']] + self._energyInputs
                     + [budget['energies']])
        if epsilon > 0.0:
            self._launch(xsphKernel, self._geometry + [d['velocities'], d['densities'], d['masses'], d['fluid']]
                         + self._lengthInputs + [epsilon, d['vector']])
        shifting = self.shifting['enabled']
        if shifting:
            self._launch(toDeviation, [d['densities64'], self.diffusion['referenceDensity'], d['deviations']])
            self._shift(timeStep)
        self._launch(drift, [d['positions'], d['vector'], d['velocities64'], 1 if epsilon > 0.0 else 0,
                             d['shifts'] if shifting else d['vector'], d['densityChanges'] if shifting else d['scalar'],
                             d['velocityChanges'] if shifting else d['vector'], 1 if shifting else 0,
                             d['densities64'], d['fluid'], timeStep, self.period, tracked, d['masses'],
                             wp.vec3d(*g)] + self._energyInputs + [budget['energies']])
        for startX, span, rate, axis in self._dampers:
            self._launch(dampHorizontal, [d['positions'], d['velocities64'], d['fluid'], self.dimensions - 1, axis, startX,
                                          span, rate, timeStep])
        if paddleWall is not None:
            self.movePaddle(paddleWall)
        if bodyStates:
            self.moveBodies(bodyStates)
        self.enforceBoundary()

    def enforceBoundary(self) -> None:

        '''Enforce the boundary set by `setBoundary` on the device state.'''

        if self._enforcement is not None:
            kernel, inputs = self._enforcement
            self._launch(kernel, inputs)
