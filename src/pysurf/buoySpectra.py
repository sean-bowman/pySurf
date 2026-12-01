
# -- pySurf: Measured Buoy Spectra -- #

'''

Measured seas from directional wave buoys, read from NDBC's text files, so a run can start from
the sea a buoy recorded offshore. CDIP's buoys appear in NDBC's files under their NDBC numbers.

    files       realtime2: '<station>.data_spec' (spectral density, m^2/Hz, at each band's centre
                frequency) and '.swdir', '.swdir2', '.swr1', '.swr2' (the directional Fourier
                parameters alpha1, alpha2, r1, r2 per band), each line a record: year, month, day,
                hour, minute, then 'value (frequency)' pairs, the spectral file's separation
                frequency first. The historical archive: '<station>w<year>.txt' and 'd', 'i', 'j',
                'k', the frequencies in the header and r1, r2 stored times 100. Missing values are
                999 or MM
    direction   NDBC gives alpha1 and alpha2 as the direction waves come from, degrees clockwise
                from true north. pySurf's frame takes the direction of travel, counterclockwise
                from +x; `xAxisBearing` places +x on the compass (90, east, by default, so +y is
                north)
    spreading   D(f, theta) = (1/pi) (1/2 + r1 cos(theta - theta1) + r2 cos(2 (theta - theta2)))
                (Longuet-Higgins et al. 1963, as NDBC defines it), theta1 and theta2 the mean
                directions turned into pySurf's frame
    sea         `seaFromRecord` turns a record into a `seaStates.Sea`: one component per band,
                a = sqrt(2 S df), random phase, its direction drawn from D(f, theta)

Validation:
    H_m0 from the spectrum against NDBC's own WVHT, over the 15,691 records of 2025 at station
    46086 (San Clemente Basin) whose spectral and standard records share a time: median +0.05 %,
    5th to 95th percentile -0.5 to +0.6 %, largest 2.9 % (WVHT holds two decimals there).
    tests/testBuoySpectra.py repeats it on six of those records, and checks the spreading's
    normalization and mean direction against their closed forms. On realtime2 records of CDIP's
    station 46225 the spectra fall on the hour and the WVHT on the half hours from other
    30-minute windows, rounded to 0.1 m, and the two differ by up to 16 %; compare heights only at
    matching times.

References:
-----------
National Data Buoy Center -- Handbook of automated data quality control checks and procedures
    (NDBC Technical Document 09-02), and the realtime2 file descriptions at ndbc.noaa.gov.
Longuet-Higgins, M.S., Cartwright, D.E. & Smith, N.D. (1963) -- Observations of the directional
    spectrum of sea waves using the motions of a floating buoy, Ocean Wave Spectra, Prentice-Hall.

Sean Bowman [11/30/2026]

'''

from __future__ import annotations

# Standard library imports
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

# Third-party imports
import numpy as np

# Local imports
from pysurf import constants
from pysurf.errors import InvalidInputError
from pysurf.seaStates import Sea

missingValue = 999.0

@dataclass
class BuoyRecord:

    '''

    One record of a directional wave buoy.

    Parameters:
    -----------
    time : datetime
        UTC
    frequency : np.ndarray
        Band centres [Hz]
    density : np.ndarray
        Spectral density [m^2/Hz]
    alpha1, alpha2 : np.ndarray
        Mean and principal directions waves come from, degrees clockwise from north (NaN if missing)
    r1, r2 : np.ndarray
        The first and second directional Fourier coefficients' magnitudes (NaN if missing)

    '''

    time: datetime
    frequency: np.ndarray
    density: np.ndarray
    alpha1: np.ndarray
    alpha2: np.ndarray
    r1: np.ndarray
    r2: np.ndarray

    def bandwidths(self) -> np.ndarray:

        '''Each band's width [Hz], halfway to its neighbours, the outer bands mirrored.'''

        f = self.frequency
        edges = np.concatenate([[f[0] - 0.5 * (f[1] - f[0])], 0.5 * (f[1:] + f[:-1]), [f[-1] + 0.5 * (f[-1] - f[-2])]])

        return np.diff(edges)

    @property
    def variance(self) -> float:
        '''m0 = sum of S df [m^2].'''
        return float(np.sum(self.density * self.bandwidths()))

    @property
    def significantHeight(self) -> float:
        '''H_m0 = 4 sqrt(m0) [m].'''
        return 4.0 * math.sqrt(self.variance)

    @property
    def peakFrequency(self) -> float:
        return float(self.frequency[np.argmax(self.density)])

    def travelDirection(self, bearing: np.ndarray, xAxisBearing: float = 90.0) -> np.ndarray:

        '''pySurf's direction of travel [rad, counterclockwise from +x, in (-pi, pi]] of waves coming from `bearing` [deg from north].'''

        return np.angle(np.exp(1j * np.radians(xAxisBearing - (np.asarray(bearing, dtype = float) + 180.0))))

    def spreading(self, theta, xAxisBearing: float = 90.0) -> np.ndarray:

        '''

        D(f, theta) [1/rad] for every band (rows) at directions of travel theta [rad] (columns), in
        pySurf's frame. The truncated Fourier series can dip below zero where r1 and r2 are large;
        it is returned as is, its integral 1.

        '''

        theta = np.asarray(theta, dtype = float)[None, :]
        theta1 = self.travelDirection(self.alpha1, xAxisBearing)[:, None]
        theta2 = self.travelDirection(self.alpha2, xAxisBearing)[:, None]
        r1, r2 = np.nan_to_num(self.r1)[:, None], np.nan_to_num(self.r2)[:, None]
        theta1, theta2 = np.nan_to_num(theta1), np.nan_to_num(theta2)

        return (0.5 + r1 * np.cos(theta - theta1) + r2 * np.cos(2.0 * (theta - theta2))) / math.pi

def readSpectralFile(path: Path) -> dict:

    '''

    The records of one NDBC spectral text file: {datetime: (frequency, values)}, values NaN where
    missing. Two layouts are read: realtime2, each line 'value (frequency)' pairs after the time,
    the '.data_spec' file's separation frequency first (dropped); and the historical archive, the
    frequencies in the header line and plain values in each row.

    '''

    records, headerFrequency = {}, None
    for line in Path(path).read_text(encoding = 'utf-8').splitlines():
        if not line.strip():
            continue
        if line.startswith('#'):
            tokens = line.lstrip('#').split()[5:]
            try:
                headerFrequency = np.array([float(token) for token in tokens]) if tokens else None
            except ValueError:
                headerFrequency = None
            continue
        fields = line.split()
        year = int(fields[0])
        year = year + 1900 if year < 100 else year
        time = datetime(year, int(fields[1]), int(fields[2]), int(fields[3]), int(fields[4]), tzinfo = timezone.utc)
        rest = fields[5:]
        if headerFrequency is not None:
            values = np.array([np.nan if v == 'MM' else float(v) for v in rest])
            frequency = headerFrequency.copy()
        else:
            # Pairs are 'value (frequency)'; a leading value with no frequency is the separation frequency
            if len(rest) % 2 == 1:
                rest = rest[1:]
            values = np.array([np.nan if v == 'MM' else float(v) for v in rest[0::2]])
            frequency = np.array([float(f.strip('()')) for f in rest[1::2]])
        values[values >= missingValue] = np.nan
        records[time] = (frequency, values)

    return records

def readNdbcStation(folder: Path, station: str) -> list[BuoyRecord]:

    '''The directional records of an NDBC station from its five realtime2 files in `folder`, newest first.'''

    folder = Path(folder)
    paths = {name: folder / f'{station}.{suffix}' for name, suffix in
             (('alpha1', 'swdir'), ('alpha2', 'swdir2'), ('r1', 'swr1'), ('r2', 'swr2'))}

    return readNdbcFiles(folder / f'{station}.data_spec', rScale = 1.0, **paths)

def readNdbcHistorical(folder: Path, station: str, year: int) -> list[BuoyRecord]:

    '''

    The directional records of an NDBC station's historical archive for a year, from the
    uncompressed files '<station>w<year>.txt' (density), 'd' (alpha1), 'i' (alpha2), 'j' (r1) and
    'k' (r2) in `folder`, newest first. The archive stores r1 and r2 times 100.

    '''

    folder = Path(folder)
    paths = {name: folder / f'{station}{letter}{year}.txt' for name, letter in
             (('alpha1', 'd'), ('alpha2', 'i'), ('r1', 'j'), ('r2', 'k'))}

    return readNdbcFiles(folder / f'{station}w{year}.txt', rScale = 0.01, **paths)

def readNdbcFiles(spectrum: Path, alpha1: Path | None = None, alpha2: Path | None = None, r1: Path | None = None,
                  r2: Path | None = None, rScale: float = 1.0) -> list[BuoyRecord]:

    '''

    Directional buoy records from a spectral density file and its four directional files (any
    missing file leaves NaN), newest first; a record without a directional file's entry at its
    time keeps NaN there.

    Parameters:
    -----------
    spectrum : Path
        Spectral density file [m^2/Hz]
    alpha1, alpha2, r1, r2 : Path | None
        The directional files
    rScale : float
        Factor applied to r1 and r2 as stored (0.01 for the historical archive)

    Returns:
    --------
    list[BuoyRecord]

    '''

    densities = readSpectralFile(spectrum)
    directional = {}
    for name, path in (('alpha1', alpha1), ('alpha2', alpha2), ('r1', r1), ('r2', r2)):
        table = readSpectralFile(path) if path is not None and Path(path).exists() else {}
        if name in ('r1', 'r2'):
            table = {time: (frequency, values * rScale) for time, (frequency, values) in table.items()}
        directional[name] = table
    records = []
    for time in sorted(densities, reverse = True):
        frequency, density = densities[time]
        extra = {}
        for name, table in directional.items():
            if time in table and np.allclose(table[time][0], frequency):
                extra[name] = table[time][1]
            else:
                extra[name] = np.full(frequency.size, np.nan)
        records.append(BuoyRecord(time, frequency, np.nan_to_num(density), **extra))

    return records

def readStandardMeteorology(path: Path) -> dict:

    '''NDBC's standard meteorological file (realtime '.txt' or historical) as {datetime: WVHT [m]}, missing heights left out.'''

    heights = {}
    for line in Path(path).read_text(encoding = 'utf-8').splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        fields = line.split()
        if fields[8] == 'MM' or float(fields[8]) >= 99.0:
            continue
        time = datetime(int(fields[0]), int(fields[1]), int(fields[2]), int(fields[3]), int(fields[4]), tzinfo = timezone.utc)
        heights[time] = float(fields[8])

    return heights

def seaFromRecord(record: BuoyRecord, depth: float, xAxisBearing: float = 90.0, seed: int = 0,
                  gravity: float = constants.gravity) -> Sea:

    '''

    A buoy record as a linear sea: one component per band, a = sqrt(2 S df), a random phase, and a
    direction of travel drawn from that band's spreading (the long-crested mean direction where
    the directional coefficients are missing).

    Parameters:
    -----------
    record : BuoyRecord
        The measured sea
    depth : float
        Still-water depth where the sea is set [m]
    xAxisBearing : float
        Compass bearing of pySurf's +x [deg]
    seed : int
        Random seed

    Returns:
    --------
    Sea

    '''

    if not depth > 0.0:
        raise InvalidInputError('Depth must be positive.', parameterName = 'depth', value = depth, validRange = '> 0')
    rng = np.random.default_rng(seed)
    keep = record.density > 0.0
    amplitude = np.sqrt(2.0 * record.density * record.bandwidths())[keep]
    theta = np.linspace(-math.pi, math.pi, 3601)
    spreading = np.clip(record.spreading(theta, xAxisBearing), 0.0, None)[keep]
    direction = np.empty(amplitude.size)
    mean = record.travelDirection(record.alpha1, xAxisBearing)[keep]
    for i in range(amplitude.size):
        total = np.cumsum(spreading[i])
        if np.isnan(record.r1[keep][i]) or total[-1] <= 0.0:
            direction[i] = mean[i] if np.isfinite(mean[i]) else 0.0
        else:
            direction[i] = np.interp(rng.uniform(), total / total[-1], theta)
    phase = rng.uniform(0.0, 2.0 * math.pi, amplitude.size)

    return Sea(record.frequency[keep], amplitude, phase, direction, depth, gravity)
