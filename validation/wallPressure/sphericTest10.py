# -- SPHERIC test 10: the data package and its reference readings -- #

'''

SPHERIC's sloshing wave impact benchmark (test 10; Souto-Iglesias and Botia-Vera, UPM): the data
package fetched from SPHERIC's site, and the readings the wall pressure runs are judged against.

The package states no terms of use, so it is not kept in the repository: `fetch` downloads it
(236 MB) into cache/ beside this file, which git ignores, and keeps its four records, four
repeatability files and four videos of the full tank, which `surfaceVideo.py` reads.
`reference/sphericTest10.json` holds what the criteria need from the first two: each case's fill, sensor, measured roll period, the representative run's impacts, and the statistics of
the first four peaks over the 102 runs.

    case            fill        period              sensor
    lateralWater    93 mm       0.85 T1             1 (left wall, 93 mm)
    lateralOil      93 mm       0.80 T1             1
    roofWater       355.6 mm    T1                  3 (roof, 25 mm from the left wall)
    roofOil         355.6 mm    T1                  3

An impact is a run of the pressure above 0.7 times the 5th percentile of the 102 runs' first peak,
its peak the largest sample in it; impacts stand at least half a roll period apart. The records
sample every 50 microseconds (20 kHz). Each record's roll is the smoothing spline the package gives
(degrees, its rate and acceleration); its period is read from the angle's zero up-crossings.

    python sphericTest10.py fetch           download the package into cache/
    python sphericTest10.py reference       write reference/sphericTest10.json from cache/

Sean Bowman [12/22/2026]

'''

import argparse
import json
import math
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
cacheDir = here / 'cache'
referencePath = here / 'reference' / 'sphericTest10.json'
packageUrl = 'https://9449af45-2363-44f6-8b03-03b6b7c2aee5.usrfiles.com/archives/9449af_05f4aa0eaa1d4164a1024d07c562592a.zip'
pageUrl = 'https://spheric-sph.org/tests/test-10'
cases = {'lateralWater': {'record': 'lateral_water_1x.txt', 'peaks': 'Water_4first_peak_lateral_impact_tto_0_85_H93_B1X.txt',
                          'fluid': 'water', 'fill': 0.093, 'sensor': 1, 'periodRatio': 0.85},
         'lateralOil': {'record': 'lateral_oil_1x.txt', 'peaks': 'Oil_4first_peak_lateral_impact_tto_0_8_H93_B1X.txt',
                        'fluid': 'oil', 'fill': 0.093, 'sensor': 1, 'periodRatio': 0.80},
         'roofWater': {'record': 'roof_water_1x.txt', 'peaks': 'Water_4first_peak_roof_impact_tto_1_H355_5_B1X.txt',
                       'fluid': 'water', 'fill': 0.3556, 'sensor': 3, 'periodRatio': 1.0},
         'roofOil': {'record': 'roof_oil_1x.txt', 'peaks': 'Oil_4first_peak_roof_impact_tto_1_H355_5_B1X.txt',
                     'fluid': 'oil', 'fill': 0.3556, 'sensor': 3, 'periodRatio': 1.0}}
# The full tank at 300 frames a second, stored for playing at 30
videos = {'lateralWater': 'lateral_impact_water_1x_full_300fps.avi', 'lateralOil': 'lateral_impact_oil_1x_full_300fps.avi',
          'roofWater': 'roof_impact_water_1x_full_300fps.avi', 'roofOil': 'roof_impact_oil_1x_full_300fps.avi'}
# The package's table 1, SI units: density [kg/m^3], kinematic viscosity [m^2/s], surface tension [N/m]. The table
# lists the oil at 990 kg/m^3, but its own mu / nu = 0.045 / 5e-5 gives 900, and Part 0's table 1 (Souto-Iglesias et
# al. 2011) gives 900; the water and glycerin rows satisfy mu / nu = rho. The oil is taken at 900.
fluids = {'water': {'density': 998.0, 'kinematicViscosity': 8.96e-7, 'surfaceTension': 0.0728},
          'oil': {'density': 900.0, 'kinematicViscosity': 5e-5, 'surfaceTension': 0.033}}
thresholdShare, separationShare = 0.7, 0.5
percentiles = (5, 10, 25, 50, 75, 90, 95)

def fetch() -> None:

    '''Download the package and keep its records, repeatability files and full-tank videos in cache/.'''

    cacheDir.mkdir(parents = True, exist_ok = True)
    archive = cacheDir / 'SPHERIC_TestCase10.zip'
    if not archive.exists():
        request = urllib.request.Request(packageUrl, headers = {'User-Agent': 'pySurf validation'})
        with urllib.request.urlopen(request) as response, open(archive, 'wb') as out:
            while chunk := response.read(1 << 20):
                out.write(chunk)
    wanted = {spec['record'] for spec in cases.values()} | {spec['peaks'] for spec in cases.values()} | set(videos.values())
    with zipfile.ZipFile(archive) as package:
        for member in package.infolist():
            name = Path(member.filename).name
            if name in wanted:
                (cacheDir / name).write_bytes(package.read(member))
    archive.unlink()
    print(f'kept {len(wanted)} files in {cacheDir}')

def loadRecord(case: str) -> dict:

    '''A case's representative record: time [s], pressure [Pa], and the smoothed roll angle, rate and acceleration [rad].'''

    data = np.loadtxt(cacheDir / cases[case]['record'], skiprows = 1)
    degree = math.pi / 180.0

    return {'times': data[:, 0], 'pressures': data[:, 1] * 100.0, 'angles': data[:, 2] * degree,
            'rates': data[:, 3] * degree, 'accelerations': data[:, 4] * degree, 'measuredAngles': data[:, 5] * degree}

def impacts(times: np.ndarray, pressures: np.ndarray, threshold: float, separation: float) -> list[tuple[float, float]]:

    '''(time [s], peak [Pa]) of each run of the pressure above `threshold` [Pa], runs closer than `separation` [s] merged.'''

    above = np.flatnonzero(pressures > threshold)
    events = []
    for index in above:
        if events and times[index] - times[events[-1][-1]] < separation:
            events[-1].append(index)
        else:
            events.append([index])
    found = []
    for event in events:
        peak = event[int(np.argmax(pressures[event]))]
        found.append((float(times[peak]), float(pressures[peak])))

    return found

def rollPeriod(times: np.ndarray, angles: np.ndarray) -> float:

    '''The roll's period from its angle's zero up-crossings [s].'''

    ups = np.flatnonzero((angles[:-1] < 0.0) & (angles[1:] >= 0.0))
    crossings = times[ups] - angles[ups] * (times[ups + 1] - times[ups]) / (angles[ups + 1] - angles[ups])

    return float(np.mean(np.diff(crossings)))

def reference() -> dict:

    '''Each case's readings from the cached package, written to reference/sphericTest10.json.'''

    result = {'source': pageUrl, 'package': 'SPHERIC_TestCase10.zip', 'units': 'Pa, s, m', 'fluids': fluids,
              'impactRule': f'pressure above {thresholdShare} x the 102 runs\' 5th percentile first peak; '
                            f'impacts at least {separationShare} roll period apart', 'cases': {}}
    for case, spec in cases.items():
        record = loadRecord(case)
        period = rollPeriod(record['times'], record['angles'])
        runs = np.loadtxt(cacheDir / spec['peaks'], skiprows = 2) * 100.0
        statistics = []
        for column in range(runs.shape[1]):
            values = runs[:, column]
            statistics.append({'mean': float(values.mean()), 'sd': float(values.std(ddof = 1)),
                               'cv': float(values.std(ddof = 1) / values.mean()), 'min': float(values.min()),
                               'max': float(values.max()),
                               **{f'p{q}': float(np.percentile(values, q)) for q in percentiles}})
        threshold = thresholdShare * statistics[0]['p5']
        found = impacts(record['times'], record['pressures'], threshold, separationShare * period)
        result['cases'][case] = {**spec, 'period': period, 'runs': int(runs.shape[0]), 'threshold': threshold,
                                 'impactTimes': [t for t, _ in found[:4]], 'impactPeaks': [p for _, p in found[:4]],
                                 'peakStatistics': statistics,
                                 'rollAmplitude': float(np.max(np.abs(record['angles']))), 'recordEnd': float(record['times'][-1])}
        print(f'{case}: period {period:.4f} s, impacts ' + ', '.join(f'{p / 100:.2f} mbar at {t:.4f} s' for t, p in found[:6]))
    referencePath.parent.mkdir(parents = True, exist_ok = True)
    referencePath.write_text(json.dumps(result, indent = 1), encoding = 'utf-8')

    return result

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'SPHERIC test 10: fetch the package, write the reference readings')
    parser.add_argument('action', choices = ['fetch', 'reference'])
    arguments = parser.parse_args()
    if arguments.action == 'fetch':
        fetch()
    else:
        reference()
    sys.exit(0)
