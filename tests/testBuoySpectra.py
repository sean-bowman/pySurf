
# -- pySurf: Measured Buoy Spectra -- #

'''

Checks of pysurf.buoySpectra, roadmap item 17d, on excerpts of real NDBC records in tests/data
(U.S. public domain).

    heights     H_m0 from the spectrum within 3 % of NDBC's WVHT at the same time, on six
                historical records of NDBC station 46086 (2025), whose spectra and heights share
                their times and carry two decimals. The check was first read on realtime2 records
                of CDIP's station 46225, whose hourly spectra fall between half-hourly heights from
                other 30-minute windows, rounded to 0.1 m: it failed there, by up to 16 %. Over
                all 15,691 matched records of 46086 in 2025 the largest difference is 2.9 %, the
                median +0.05 %
    spreading   D(f, theta) integrating to 1 within 1e-10, its mean direction at alpha1 within
                0.5 degrees, for both stations
    reading     both file layouts (realtime 'value (frequency)' pairs, historical header
                frequencies with r times 100), and the compass turned into pySurf's frame
    sea         a sea built from a record holding its variance

Sean Bowman [11/30/2026]

'''

import math
from pathlib import Path

import numpy as np
import pytest

from pysurf import buoySpectra

data = Path(__file__).resolve().parent / 'data'

def historical() -> list:
    return buoySpectra.readNdbcHistorical(data / 'ndbc46086', '46086', 2025)

def realtime() -> list:
    return buoySpectra.readNdbcStation(data / 'ndbc46225', '46225')

def testHistoricalHeightsMatchNdbcsOwn():

    heights = buoySpectra.readStandardMeteorology(data / 'ndbc46086' / '46086h2025.txt')
    records = historical()
    matched = [(record.significantHeight, heights[record.time]) for record in records if record.time in heights]

    assert len(matched) == 6
    for ours, theirs in matched:
        assert ours == pytest.approx(theirs, rel = 0.03)

@pytest.mark.parametrize('reader', [historical, realtime])
def testTheSpreadingIntegratesToOneAndPointsAlongAlpha1(reader):

    theta = np.linspace(-math.pi, math.pi, 7200, endpoint = False)
    step = theta[1] - theta[0]
    for record in reader():
        known = ~np.isnan(record.r1) & ~np.isnan(record.alpha1)
        density = record.spreading(theta)[known]
        mean = np.arctan2(density @ np.sin(theta), density @ np.cos(theta))
        gap = np.angle(np.exp(1j * (mean - record.travelDirection(record.alpha1)[known])))

        assert density.sum(axis = 1) * step == pytest.approx(np.ones(known.sum()), abs = 1e-10)
        assert np.degrees(np.abs(gap)).max() < 0.5

def testBothLayoutsAreRead():

    old, new = historical(), realtime()

    assert len(old) == 6 and len(new) == 6
    assert old[0].time > old[-1].time and new[0].time > new[-1].time
    assert new[0].frequency.size == 64 and new[0].frequency[0] == pytest.approx(0.025)
    assert old[0].frequency.size == 47 and old[0].frequency[0] == pytest.approx(0.02)
    for record in old + new:
        known = np.isfinite(record.r1)
        assert np.all((record.r1[known] >= 0.0) & (record.r1[known] <= 1.0))

def testCompassDirectionsTurnIntoTheDirectionOfTravel():

    record = historical()[0]

    # From the west, travelling east along +x; from the north, travelling south along -y
    assert float(record.travelDirection(270.0)) == pytest.approx(0.0, abs = 1e-12)
    assert float(record.travelDirection(0.0)) == pytest.approx(-0.5 * math.pi, abs = 1e-12)
    # With +x pointing north the same waves from the north travel along -x
    assert math.cos(float(record.travelDirection(0.0, xAxisBearing = 0.0))) == pytest.approx(-1.0, abs = 1e-12)

def testASeaFromARecordHoldsItsVariance():

    record = historical()[0]
    sea = buoySpectra.seaFromRecord(record, depth = 30.0, seed = 4)

    assert sea.variance == pytest.approx(record.variance, rel = 1e-12)
    assert np.all(np.isfinite(sea.direction))
