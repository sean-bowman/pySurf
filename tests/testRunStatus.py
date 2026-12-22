
# -- pySurf: Run Status Monitor Tests -- #

'''

Checks of the time left `tools/runStatus.py` gives a batch that runs one unit at a time, on logs whose
answer is known: units timed by the run times their step lines carry, the units after them by their
costs, and neither a log's age nor a stoppage counted as run time.

Sean Bowman [12/16/2026]

'''

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))

from runStatus import batchEstimate, parseJob, status, unitPace, unitSteps

# One unit of 1000 s ended, then one at 400 s per T, 3 T of 10 through, taken up again at T 2
batch = ['PROGRESS 0/3  a batch', 'first: t 0.0 T of 10, 0 s', 'first: t 10.0 T of 10, 1000 s', 'PROGRESS 1/3',
         'second: taken up at t 2.00 T from its checkpoint', 'second: t 3.0 T of 10, 1200 s']

def testAJobCarriesItsCosts():

    job = parseJob('a batch@C:/runs/batch.log:progress=1,4,0.5')
    assert (job.name, job.kind, job.costs) == ('a batch', 'progress', [1.0, 4.0, 0.5])
    assert parseJob('C:/runs/batch.log:progress').costs == []

def testStepLinesAreReadInEachOfTheirForms():

    lines = ['PROGRESS 2/4', 'a0.90 64 ppd: T   10.0 of 82.7, surface +0.0000 h0, 417 s',
             "linear at 0.1 h: t'    5.1 of 50, 423 surface nodes, 18 s", 'snake30 32 ppd: t   8.0 T of 12, 93440 s']
    assert unitSteps(lines[:2]) == {2: [(10.0, 82.7, 417.0)]}
    assert unitSteps([lines[0], lines[2]]) == {2: [(5.1, 50.0, 18.0)]}
    assert unitSteps([lines[0], lines[3]]) == {2: [(8.0, 12.0, 93440.0)]}

def testThePaceIsThePresentOne():

    # 100 s per T, then 1000: the pace since the latest line at least half an hour back
    assert unitPace([(1.0, 10.0, 100.0), (2.0, 10.0, 200.0), (4.0, 10.0, 2200.0)]) == pytest.approx(1000.0)

def testTheUnitsAheadTakeTheirCosts():

    # The second unit takes 4000 s in all; 5000 s over costs 1 + 4 make the third, at cost 2, 2000 s
    estimate = batchEstimate(batch, 1, [1.0, 4.0, 2.0], 0.0)
    assert estimate['unitLeft'] == pytest.approx(2800.0)
    assert estimate['left'] == pytest.approx(4800.0)
    assert estimate['ran'] == pytest.approx(2200.0)

def testARunThatHangsStopsCountingDown():

    lines = batch + ['second: t 4.0 T of 10, 1600 s']
    costs = [1.0, 4.0, 2.0]
    at = [batchEstimate(lines, 1, costs, since)['unitLeft'] for since in (0.0, 300.0, 400.0, 40000.0)]
    assert at == pytest.approx([2400.0, 2100.0, 2000.0, 2000.0])

def testAUnitWithNoLineCountsDownByItsCost():

    # The first unit's 1000 s at cost 1 make the second, at cost 4, 4000 s, counted from the log's last write
    lines, costs = batch[:4], [1.0, 4.0, 2.0]
    at = [batchEstimate(lines, 1, costs, since)['unitLeft'] for since in (0.0, 600.0, 40000.0)]
    assert at == pytest.approx([4000.0, 3400.0, 0.0])

def testWorkBeforeTheFirstStepStaysOutOfThePace():

    # 500 s of settling, then 100 s per T: one line takes the cost, two give the pace
    lines = batch[:4] + ['second: t 1.0 T of 10, 600 s']
    assert batchEstimate(lines, 1, [1.0, 1.5, 2.0], 0.0)['unitLeft'] == pytest.approx(900.0)
    assert batchEstimate(lines + ['second: t 2.0 T of 10, 700 s'], 1, [1.0, 1.5, 2.0], 0.0)['unitLeft'] == pytest.approx(800.0)

def testALogWithNoProgressLineSaysSo(tmp_path):

    log = tmp_path / 'run.log'
    log.write_text('run: t 1.0 of 10, 60 s\n', encoding = 'utf-8')
    assert 'no PROGRESS line' in status(parseJob(f'{log}:progress'))['detail']

def testNoTimeLeftShowsBeforeAPace(tmp_path):

    log = tmp_path / 'batch.log'
    log.write_text('PROGRESS 1/3  a batch, its first unit already recorded\n', encoding = 'utf-8')
    entry = status(parseJob(f'{log}:progress=1,4,2'))
    assert entry['left'] != entry['left'] and 'measuring' in entry['detail']
