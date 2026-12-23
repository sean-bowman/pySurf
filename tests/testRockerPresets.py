# -- pySurf: Rocker Presets -- #

'''

The three rocker presets of `Surfboard`, read along the stringer of the default 6 ft board.

    tips            each preset's bottom at the nose and tail tips, above the datum at the flat spot,
                    within 0.002 in of its stated heights: 'flat' 3.5 and 1.5 in and 'medium' 4 and
                    2 in (Greenlight's typical retro fish and modern fish), 'aggressive' 5.22 and
                    2.70 in (fitted to the reference thruster's STL)
    lowest point    rocker as a shaper reads it, from the bottom's lowest point: the bottom falls to
                    that point and rises after it, the point lies between 0.45 and 0.55 of the length
                    (the reference STL's at 0.50), and the tips read from it stand within 0.03 in of
                    the stated heights
    order           flat below medium below aggressive at both tips
    thickness       the lower presets keep the reference's foil: deck less bottom along the stringer
                    within 0.05 in of the 'aggressive' preset's at every station

The heights come from a shaper's published preferences and a fit to one board, so these checks hold
the presets to their own definition; they are not a validation of rocker design.

Sean Bowman [12/22/2026]

'''

import functools

import numpy as np
import pytest

from pysurf.Surfboard import Surfboard

statedTips = {'flat': (3.5, 1.5), 'medium': (4.0, 2.0), 'aggressive': (5.22, 2.70)}  # nose, tail [in]
inchesPerFoot = 12.0

@functools.lru_cache(maxsize = None)
def stringer(rocker: str) -> tuple:
    '''Station positions, deck and bottom along the stringer of the default board with this preset [in].'''
    board = Surfboard(rockerProfile = rocker)
    x, deck, _ = board._generateRockerProfile('top')
    _, bottom, _ = board._generateRockerProfile('bottom')
    return inchesPerFoot * x, inchesPerFoot * deck, inchesPerFoot * bottom

@pytest.mark.parametrize('rocker', list(statedTips))
def testTheTipsStandAtTheStatedHeights(rocker):

    _, _, bottom = stringer(rocker)
    nose, tail = statedTips[rocker]
    assert abs(bottom[-1] - nose) < 0.002
    assert abs(bottom[0] - tail) < 0.002

@pytest.mark.parametrize('rocker', list(statedTips))
def testTheBottomFallsToOneLowestPointNearHalfTheLength(rocker):

    x, _, bottom = stringer(rocker)
    lowest = int(np.argmin(bottom))
    assert np.all(np.diff(bottom[:lowest + 1]) <= 1e-9)
    assert np.all(np.diff(bottom[lowest:]) >= -1e-9)
    assert 0.45 < x[lowest] / x[-1] < 0.55
    nose, tail = statedTips[rocker]
    assert abs(bottom[-1] - bottom[lowest] - nose) < 0.03
    assert abs(bottom[0] - bottom[lowest] - tail) < 0.03

def testThePresetsRiseInOrder():

    tips = {rocker: (stringer(rocker)[2][-1], stringer(rocker)[2][0]) for rocker in statedTips}
    for end in (0, 1):
        assert tips['flat'][end] < tips['medium'][end] < tips['aggressive'][end]

@pytest.mark.parametrize('rocker', ['flat', 'medium'])
def testTheLowerPresetsKeepTheReferenceThickness(rocker):

    _, deck, bottom = stringer(rocker)
    _, referenceDeck, referenceBottom = stringer('aggressive')
    assert np.abs((deck - bottom) - (referenceDeck - referenceBottom)).max() < 0.05
