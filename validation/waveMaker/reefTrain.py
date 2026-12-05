# -- Item 18, check 9: a regular train breaking over a reef -- #

'''

Blenkinsopp and Chaplin's (2008) flume in 2D: regular waves from an absorbing paddle run up a 1:10 reef
face, break near its crest and go on into the deep water behind. Waves of 0.6 Hz, 75.5 mm high in deep
water (H0/L0 = 0.0174), in 0.700 m of water with 82 mm over the crest, the water level of their breaker
index tests. Lengths are in the flume's depth d, which the tank makes 1 m.

The tank is the flume's: the reef's toe 3.8 m from the paddle, the reef 0.618 m high, its back vertical.
A piston with Madsen's stroke stands in for the flume's flap, and a damping zone 1.5 wavelengths long,
2.2 m behind the crest, for its foam. The paddle aims at the height a wave of H0 has at the flume's depth
by linear theory, 68.9 mm. The scheme is the breaking runs' δ-SPH, on the GPU, with the continuity
correction: a run that both lasts and breaks keeps it. 12 periods T.

Reference: reference/blenkinsopp2008Hc82.json, from the paper's text and figures.

Readings:

    incident height H_i     from the first harmonic at three gauges 2.0, 2.5 and 3.0 m from the paddle's
                            rest face, the last four periods (`seaStates.reflectionAnalysis`)
    break point             of every wave: the start of the face's last vertical run before its jet lands
                            (`waveBreaking.BreakingTracker`), read 200 times a period, the face's slope
                            over the kernel's support, six spacings; H_b from the trough ahead to the crest,
                            h_b the still water depth under the vertical face, or over the crest for a
                            face past it, where the bed drops away

Criteria, set before any run (2026-12-04), on the last five waves to break and land by 12 T, at 256
particles per depth (30 spacings over the crest):

    H_i within 5 percent of the flume's 68.4 mm
    H_b / h_b within 20 percent of 0.85
    H_b / H_0 within 20 percent of 1.124

The bounds are those `pysurf.ReefOverturn` was held to against the same flume. The readings count only if
the water stays in order: the roughness of the surface from the paddle to the toe, against its own average
over 0.28 d, stays under 0.004 d, the measure that caught the standing wave's break-up (`standingWave.py`).

Reported, not judged: the reflection and transmission coefficients and the cavity under the jet (after
breaking the model dissipates too little, a known limit), 128 particles per depth, and the run without the
continuity correction.

Result (2026-12-05): fails. At 256 particles per depth H_i reads 68.4 mm (-0.0 percent, passes), H_b / h_b
1.103 (+29.7 percent) and H_b / H_0 1.540 (+37.0 percent), both failing; the water stays in order (largest
roughness 0.0003 d). 128 particles per depth reads +31 and +34 percent, and +28 and +26 percent without the
continuity correction, inside the wave-to-wave scatter. The waves turn vertical over about the flume's
depth, but the troughs ahead stand 0.047 to 0.056 d below still water and make the excess height.

    python reefTrain.py [--perDepth 256] [--periods 12] [--noCorrection] [--reread]

Writes results/reefTrain_<perDepth>[_noCorrection].json. The surface through the run and the particles
around the crest go to temp/item18/reefTrain_<...>/, from which `--reread` writes the record again.

Sean Bowman [12/04/2026]

'''

import argparse
import json
import math
import time as timeModule

import numpy as np

from common import columnWeights, constants, depth, fieldsDir, here, layers, restX, waveScheme, writeRecord
from pysurf import waveTheory
from pysurf.bathymetry import Bathymetry
from pysurf.BreakingWave import touchdownJet
from pysurf.seaStates import reflectionAnalysis
from pysurf.sphBoundaries import BedBoundary
from pysurf.sphParticles import ParticleSystem, bedFittedPoints, latticePoints
from pysurf.sphSolver import WcsphSolver
from pysurf.waveBreaking import BreakingTracker
from pysurf.waveMakers import DampingZone, Paddle, RegularPaddleMotion

flumeDepth, crestDepth, reefHeight = 0.700, 0.082, 0.618     # [m], in the flume
toeDistance, faceSlope = 3.8, 0.1                            # [m] from the paddle, [-]
frequency, deepWaterHeight = 0.6, 0.0755                     # [Hz], [m]
gaugeDistances = (2.0, 2.5, 3.0)                             # [m] from the paddle's rest face
behindGauges = (0.5, 1.0, 1.5, 2.0)                          # [m] behind the reef's crest
zoneStart, zoneWavelengths = 2.2, 1.5                        # [m] behind the crest, [wavelengths]
surfacesPerPeriod, framesPerPeriod = 40, 200
readPeriods, readWaves, faceArc = 4, 5, 6.0                  # [periods], [waves], [spacings]
cloudFrom = 4.0                                              # [periods], when the first waves near the crest
cloudBehind, cloudAhead, cloudBelow = 1.7, 0.9, 0.35         # [d] seaward and shoreward of the crest, and below still water
roughnessBound, roughnessWidth = 0.004, 0.28                 # [d]
period = 1.0 / frequency / math.sqrt(flumeDepth / depth)     # [s], in a tank whose depth is 1 m

def incidentHeight() -> tuple[float, float]:

    '''The height a wave of the deep-water height has at the flume's depth by linear theory, and its wavelength [m].'''

    omega = 2.0 * math.pi / period
    k = float(waveTheory.dispersionWavenumber(omega, depth))
    groupSpeed = 0.5 * omega / k * (1.0 + 2.0 * k * depth / math.sinh(2.0 * k * depth))
    shoaling = math.sqrt(0.5 * constants.gravity / omega / groupSpeed)

    return shoaling * deepWaterHeight / flumeDepth * depth, 2.0 * math.pi / k

class ReefBoundary(BedBoundary):

    '''

    The flume's bed: flat, a face rising to a crest, a vertical back and a flat floor behind it.

    A bed profile is a function of x, so the enforcement's has its drop one spacing seaward of the
    reef's back: water against the back is held by the reef's particles alone, and only a particle that
    had come a whole spacing into the reef would be lifted out over the crest. `floor` is the bed itself,
    with the drop at the crest, for the still water and the readings.

    Parameters:
    -----------
    toeX, crestX, endX, top : float
        The face's toe and crest, the tank's end, and the crest's height over the floor [m]
    spacing : float
        Particle spacing [m]

    '''

    def __init__(self, toeX: float, crestX: float, endX: float, top: float, spacing: float) -> None:

        slope, sliver = top / (crestX - toeX), 1e-6 * spacing
        back = crestX - spacing
        enforced = Bathymetry([0.0, toeX, back, back + sliver, endX], [0.0, 0.0, top - slope * spacing, 0.0, 0.0], stillWaterLevel = depth)
        super().__init__(enforced, spacing, nLayers = layers, wallTop = 2.0 * depth, endWallTop = 2.0 * depth)
        self.floor = Bathymetry([0.0, toeX, crestX, crestX + sliver, endX], [0.0, 0.0, top, 0.0, 0.0], stillWaterLevel = depth)
        self.face = Bathymetry([0.0, toeX, crestX], [0.0, 0.0, top], stillWaterLevel = depth)

    def _profilePositions(self) -> np.ndarray:

        '''The flat bed and the face in layers along their normals, the reef's back in columns, the floor behind, and the end walls.'''

        s, depthBelow = self.spacing, (np.arange(self.nLayers) + 0.5) * self.spacing
        faceX, faceZ = (values[:-1] for values in self.face.sample(s))
        normal = self.face.normal(faceX)
        pieces = [np.column_stack([faceX, faceZ]) - offset * normal for offset in depthBelow]

        crestX, endX, below = self.face.endX, self.bathymetry.endX, -self.nLayers * s
        for offset in depthBelow:
            # The column starts where the face's layers end
            top = float(self.face.elevation(crestX - offset)) - (self.nLayers + 0.5) * s
            heights = np.arange(top, below, -s)
            pieces.append(np.column_stack([np.full_like(heights, crestX - offset), heights]))
            behind = np.arange(crestX + 0.5 * s, endX, s)
            pieces.append(np.column_stack([behind, np.full_like(behind, -offset)]))
            walls = np.arange(below + 0.5 * s, 2.0 * depth, s)
            pieces += [np.column_stack([np.full_like(walls, x), walls]) for x in (-offset, endX + offset)]

        return np.vstack(pieces)

def tank(perDepth: int) -> dict:

    '''The tank's places along x and the reef's height [m], the crest and the end on the lattice.'''

    s = depth / perDepth
    unit = depth / flumeDepth
    wavelength = incidentHeight()[1]
    top = reefHeight * unit
    crestX = restX + round((toeDistance * unit + top / faceSlope) / s) * s
    zoneX = crestX + round(zoneStart * unit / s) * s
    endX = zoneX + round(zoneWavelengths * wavelength / s) * s

    return {'spacing': s, 'toeX': crestX - top / faceSlope, 'crestX': crestX, 'zoneX': zoneX, 'endX': endX, 'top': top}

def run(perDepth: int, periods: float, correction: bool, name: str) -> None:

    '''Run the train and save the surface over the tank and the particles around the crest, a period at a time.'''

    place = tank(perDepth)
    s, crestX, endX = place['spacing'], place['crestX'], place['endX']
    height, wavelength = incidentHeight()
    folder = fieldsDir / name
    folder.mkdir(parents = True, exist_ok = True)
    for old in folder.glob('*.npz'):
        old.unlink()

    boundary = ReefBoundary(place['toeX'], crestX, endX, place['top'], s)
    fluid = np.vstack([bedFittedPoints([restX, 0.0], [crestX, depth], s, boundary.face.elevation),
                       latticePoints([crestX, 0.0], [endX, depth], s)])
    particles = ParticleSystem.assemble(fluid, boundary.positions(), s, constants.freshwaterDensity)
    motion = RegularPaddleMotion(height, period, depth, rampTime = 2.0 * period)
    paddle = Paddle(boundary, particles, motion, 'piston', restX = restX, absorbing = True)
    solver = WcsphSolver(waveScheme(endX, s, continuityCorrection = correction), boundary = boundary)
    solver.initialize(particles)
    solver.attachPaddle(paddle)
    solver.attachDamping(DampingZone.forWave(place['zoneX'], endX, period, depth))

    mask = particles.isFluid
    masses = particles.masses[mask]
    nodes = np.arange(math.floor((restX - 0.5 * depth) / s), round(endX / s) + 1) * s
    # The surface is read against the still water's depth through the same window. The starting columns would
    # not do for the zero: over the face their tops step by a spacing, and the water soon levels the steps
    fine = np.arange(restX + 0.0625 * s, endX, 0.125 * s)
    still = columnWeights(fine, constants.freshwaterDensity * 0.125 * s * boundary.floor.depth(fine), nodes, s)
    perSurface = constants.freshwaterDensity * s                             # [kg/m], a column's mass per metre of water
    print(f'{name}: {int(mask.sum())} fluid particles, {int((~mask).sum())} boundary, tank {endX:.2f} d, crest {crestX:.2f} d, '
          f'H_i {height * flumeDepth * 1000.0:.1f} mm, L {wavelength:.3f} d', flush = True)

    times, surfaces, faces, speeds = [], [], [], []
    cloud = {'times': [], 'counts': [], 'points': [], 'speeds': []}
    every = framesPerPeriod // surfacesPerPeriod
    started = timeModule.perf_counter()
    for index in range(int(round(periods * framesPerPeriod)) + 1):
        solver.advance(index * period / framesPerPeriod)
        x, z = particles.positions[:, 0], particles.positions[:, 1]
        if index % every == 0:
            column = columnWeights(x[mask], masses, nodes, s)
            times.append(solver.time)
            surfaces.append(((column - still) / perSurface).astype(np.float32))
            faces.append((boundary.wallX - restX, float(motion.displacement(solver.time)), paddle.measured, paddle.target))
            speeds.append(float(np.sqrt(np.max(np.sum(particles.velocities[mask]**2, axis = 1)))))
        if index >= cloudFrom * framesPerPeriod:
            near = np.flatnonzero(mask & (x > crestX - cloudBehind) & (x < crestX + cloudAhead) & (z > depth - cloudBelow))
            cloud['times'].append(solver.time)
            cloud['counts'].append(near.size)
            cloud['points'].append(particles.positions[near].astype(np.float32))
            cloud['speeds'].append(np.hypot(*particles.velocities[near].T).astype(np.float16))
        if index and index % framesPerPeriod == 0:
            number = index // framesPerPeriod
            np.savez_compressed(folder / 'surface.npz', times = np.array(times), nodes = nodes, surfaces = np.array(surfaces),
                                faces = np.array(faces), speeds = np.array(speeds), period = period, perDepth = perDepth,
                                steps = solver.clock['step'], fluidParticles = int(mask.sum()), correction = correction,
                                wallTime = timeModule.perf_counter() - started, **place)
            if cloud['times']:
                np.savez(folder / f'cloud_{number:02d}.npz', times = np.array(cloud['times']), counts = np.array(cloud['counts']),
                         points = np.vstack(cloud['points']), speeds = np.concatenate(cloud['speeds']))
                cloud = {key: [] for key in cloud}
            print(f'{name}: t {solver.time / period:5.2f} T, face {(boundary.wallX - restX) / depth:+.4f} d, fastest {speeds[-1]:.2f} m/s, '
                  f'{timeModule.perf_counter() - started:.0f} s', flush = True)
    np.savez_compressed(folder / 'state.npz', positions = particles.positions[mask].astype(np.float32),
                        velocities = particles.velocities[mask].astype(np.float32), densities = particles.densities[mask].astype(np.float32),
                        time = solver.time)

def clouds(folder) -> list[tuple[float, np.ndarray, np.ndarray]]:

    '''Every saved instant around the crest: its time [s], the particles (N, 2) [m] and their speeds [m/s].'''

    frames = []
    for path in sorted(folder.glob('cloud_*.npz')):
        with np.load(path) as data:
            times, ends, points, speeds = data['times'], np.cumsum(data['counts']), data['points'], data['speeds']
        starts = np.concatenate([[0], ends[:-1]])
        frames += [(float(time), points[a:b], speeds[a:b]) for time, a, b in zip(times, starts, ends)]

    return frames

def breakingWaves(folder, place: dict, surface: dict, arc: float = faceArc) -> list[dict]:

    '''

    Each wave that breaks over the reef, followed from 1.2 d seaward of the crest until its jet lands: the
    break point and the cavity, as the flume read them. A window that moves with the wave keeps the
    others out of its reading.

    '''

    s, crestX = place['spacing'], place['crestX']
    boundary = ReefBoundary(place['toeX'], crestX, place['endX'], place['top'], s)
    low, high = crestX - cloudBehind, crestX + cloudAhead
    reefX = np.array([low, crestX, crestX + 1e-6 * s, high])
    bed = Bathymetry(reefX, boundary.floor.elevation(reefX), stillWaterLevel = depth)
    frames = clouds(folder)
    frameTimes = np.array([frame[0] for frame in frames])

    # When each crest passes the place where it is taken up
    gateX = crestX - 1.2 * depth
    record = surface['surfaces'][:, int(np.argmin(np.abs(surface['nodes'] - gateX)))]
    smooth = np.convolve(record, np.ones(3) / 3.0, 'same')
    peaks = [i for i in range(1, smooth.size - 1) if smooth[i] == smooth[max(0, i - surfacesPerPeriod // 3):i + surfacesPerPeriod // 3 + 1].max()
             and smooth[i] > 0.02 * depth]
    waves = []
    for peak in peaks:
        start = surface['times'][peak]
        if start < frameTimes[0]:
            continue
        tracker = BreakingTracker(bed, s, faceReach = 0.3 * depth, faceMeasure = 'contour', windowDepth = 0.03 * depth, faceArc = arc)
        waveX, last = gateX, start
        for index in np.flatnonzero((frameTimes >= start) & (frameTimes < start + 0.9 * period)):
            time, points, _ = frames[index]
            waveX += (time - last) * math.sqrt(constants.gravity * 0.2 * depth)
            near = np.abs(points[:, 0] - waveX - 0.15 * depth) < 0.5 * depth
            if near.sum() < 100 or waveX > high - 0.3 * depth:
                break
            tracker.update(time, points[near].astype(float))
            waveX, last = tracker.crestX[-1], time
            if tracker.breakingFinal:
                break
        point = tracker.breakingPoint
        if point is None:
            continue
        faceDepth = point.faceDepth if point.faceX < crestX else depth - place['top']
        wave = {'time': point.time / period, 'landed': tracker.touchdownSurface is not None, 'crestX': (point.crestX - crestX) / depth,
                'faceX': (point.faceX - crestX) / depth, 'crestHeight': point.crestHeight / depth, 'troughHeight': point.troughHeight / depth,
                'breakingHeight': point.waveHeight / depth, 'breakingDepth': faceDepth / depth,
                'breakerDepthIndex': point.waveHeight / faceDepth,
                'breakerHeightIndex': point.waveHeight / depth * flumeDepth / deepWaterHeight}
        if wave['landed']:
            jet = touchdownJet(tracker.touchdownSurface, s, 0.25 * depth)
            wave['landingTime'] = tracker.touchdownTime / period
            if jet is not None:
                fitted = 2.0 * math.sqrt(3.0) / 5.0 * jet.overturnLength * jet.overturnWidth
                wave.update(cavityRatio = jet.overturnLength / jet.overturnWidth, impactX = (float(jet.impactPoint[0]) - crestX) / depth,
                            cavityAreaOverBreakingHeightSquared = fitted / point.waveHeight**2,
                            enclosedAreaOverBreakingHeightSquared = jet.cavityArea / point.waveHeight**2)
        waves.append(wave)

    return waves

def summarize(name: str) -> dict:

    '''The readings of a saved run against the flume's, written to results/<name>.json.'''

    folder = fieldsDir / name
    with np.load(folder / 'surface.npz') as data:
        surface = {key: data[key] for key in data.files}
    place = {key: float(surface[key]) for key in ('spacing', 'toeX', 'crestX', 'zoneX', 'endX', 'top')}
    flume = json.loads((here / 'reference' / 'blenkinsopp2008Hc82.json').read_text(encoding = 'utf-8'))
    nodes, surfaces, unit = surface['nodes'], surface['surfaces'].astype(float), depth / flumeDepth

    # The incident and reflected waves ahead of the reef, and the height behind it, over the last whole periods
    count = readPeriods * surfacesPerPeriod
    gauges = restX + np.array(gaugeDistances) * unit
    def gauged(places: np.ndarray) -> np.ndarray:
        return np.array([np.interp(places, nodes, row) for row in surfaces[-count:]]).T
    separated = reflectionAnalysis(gauged(gauges), gauges, period / surfacesPerPeriod, depth)
    incident = 2.0 * float(separated['incident'][readPeriods]) * flumeDepth / depth
    reflection = float(separated['reflected'][readPeriods] / separated['incident'][readPeriods])
    behind = gauged(place['crestX'] + np.array(behindGauges) * unit).reshape(len(behindGauges), readPeriods, surfacesPerPeriod)
    transmission = float(np.mean(np.ptp(behind, axis = 2))) * flumeDepth / depth / incident

    # The order of the water from the paddle to the toe
    ahead = (nodes > restX + 0.5 * depth) & (nodes < place['toeX'])
    width = 2 * round(0.5 * roughnessWidth * depth / place['spacing']) + 1
    smooth = np.apply_along_axis(lambda row: np.convolve(row, np.ones(width) / width, 'same'), 1, surfaces)
    roughness = np.sqrt(np.mean((surfaces - smooth)[:, ahead]**2, axis = 1)) / depth

    waves = breakingWaves(folder, place, surface)
    read = [wave for wave in waves if wave['landed']][-readWaves:]
    def mean(key: str) -> float:
        values = [wave[key] for wave in read if key in wave]
        return float(np.mean(values)) if values else math.nan
    rows = {'incidentHeight': (incident, 0.05), 'breakerDepthIndex': (mean('breakerDepthIndex'), 0.20),
            'breakerHeightIndex': (mean('breakerHeightIndex'), 0.20), 'reflectionCoefficient': (reflection, None),
            'transmissionCoefficient': (transmission, None), 'cavityRatio': (mean('cavityRatio'), None),
            'cavityAreaOverBreakingHeightSquared': (mean('cavityAreaOverBreakingHeightSquared'), None)}
    readings = {key: {'model': value, 'flume': flume[key], 'error': value / flume[key] - 1.0, 'bound': bound,
                      'passes': bool(abs(value / flume[key] - 1.0) <= bound) if bound is not None else None}
                for key, (value, bound) in rows.items()}
    ordered = bool(roughness.max() < roughnessBound)
    record = {'perDepth': int(surface['perDepth']), 'continuityCorrection': bool(surface['correction']), 'periods': float(surface['times'][-1] / period),
              'steps': int(surface['steps']), 'fluidParticles': int(surface['fluidParticles']), 'wallTime': float(surface['wallTime']),
              'largestRoughness': float(roughness.max()), 'waterInOrder': ordered, 'wavesRead': len(read), 'readings': readings,
              'passes': bool(ordered and len(read) == readWaves and all(row['passes'] for row in readings.values() if row['bound'] is not None)),
              'waves': waves,
              'wavesOnTwoSpacings': [{key: wave[key] for key in ('time', 'breakerDepthIndex', 'breakerHeightIndex')}
                                     for wave in breakingWaves(folder, place, surface, 2.0)]}
    writeRecord(name, record)
    print(f'{name}: {len(waves)} waves broke, {len(read)} read; roughness {roughness.max():.4f} d ({"in order" if ordered else "OUT OF ORDER"})')
    for key, row in readings.items():
        verdict = '' if row['passes'] is None else ('  passes' if row['passes'] else '  FAILS')
        print(f'    {key:38s} {row["model"]:8.4f}   flume {row["flume"]:7.4f}   {100.0 * row["error"]:+6.1f} %{verdict}')
    for wave in waves:
        print(f'    wave at {wave["time"]:5.2f} T: Hb {wave["breakingHeight"]:.4f} d, hb {wave["breakingDepth"]:.4f} d, face {wave["faceX"]:+.3f} d '
              f'from the crest, Hb/hb {wave["breakerDepthIndex"]:.3f}, {"landed" if wave["landed"] else "no landing"}', flush = True)

    return record

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'A regular train breaking over a reef.')
    parser.add_argument('--perDepth', type = int, default = 256)
    parser.add_argument('--periods', type = float, default = 12.0)
    parser.add_argument('--noCorrection', action = 'store_true', help = 'without the continuity correction')
    parser.add_argument('--reread', action = 'store_true', help = 'write the record from a saved run')
    arguments = parser.parse_args()
    runName = f'reefTrain_{arguments.perDepth}' + ('_noCorrection' if arguments.noCorrection else '')
    if not arguments.reread:
        run(arguments.perDepth, arguments.periods, not arguments.noCorrection, runName)
    summarize(runName)
