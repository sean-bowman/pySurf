# -- pySurf: Paddle Modules in the Particle Model Tests -- #

'''

Checks of `waveMakers.PaddleModules`, a piston split across a 3D channel's offshore wall into
modules with signals of their own, and of the linear snake theory they are measured against
(particle methods roadmap, item 21b).

The snake's amplitude (`snakeAmplitude`) falls to the 2D piston's TF S / 2 for a wave along the
channel and for modules of vanishing width, rises as 1 / cos(angle) for a continuous snake, and
loses sinc(k_y b / 2) to modules of finite width. `snakeMotions` gives each module the stroke that
amplitude asks and a phase that advances k_y b from one module to the next. The modules split the
offshore wall's particles by y into equal widths, take every one of them once, and each places its
particles by its own signal. The validation run (`validation/movingGenerators/paddleModules.py`),
paused at a checkpoint inside its fit window and taken up again, ends as the unbroken run does, bit
for bit.

Sean Bowman [12/11/2026]

'''

import math
import sys
from pathlib import Path

import numpy as np
import pytest

from pysurf import constants
from pysurf.bathymetry import Bathymetry
from pysurf.errors import InvalidInputError
from pysurf.sphBoundaries import BedBoundary
from pysurf.sphParticles import ParticleSystem, latticePoints
from pysurf.waveMakers import PaddleModules, TowMotion, snakeAmplitude, snakeMotions, transferFunction

try:
    import warp as wp
except ImportError:
    wp = None
needsCuda = pytest.mark.skipif(wp is None or wp.get_cuda_device_count() == 0,
                               reason = 'the validation run uses the GPU backend')

depth, spacing, length, width = 0.5, 1.0 / 8.0, 3.0, 2.0

def channel3D(fluidFrom: float = 0.25) -> tuple[BedBoundary, ParticleSystem]:

    '''A flat periodic 3D channel of still water with an offshore wall, the fluid from `fluidFrom`.'''

    bed = Bathymetry([0.0, length], [0.0, 0.0], stillWaterLevel = depth)
    boundary = BedBoundary(bed, spacing, nLayers = 3, wallTop = 0.9, width = width, endWallTop = None, periodic = True)
    fluid = latticePoints([fluidFrom, 0.0, 0.0], [length, width, depth], spacing)

    return boundary, ParticleSystem.assemble(fluid, boundary.positions(), spacing, constants.freshwaterDensity)

def testTheSnakesAmplitudeReducesToThe2DPiston():

    kd = 1.2
    twoD = 0.5 * 0.04 * float(transferFunction(kd, 'piston'))

    assert snakeAmplitude(0.04, kd, 0.0, 1.0) == pytest.approx(twoD, rel = 1e-14)
    assert snakeAmplitude(0.04, kd, 0.5, 1e-9) == pytest.approx(twoD / math.cos(0.5), rel = 1e-12)
    half = 0.5 * kd * math.sin(0.5) * 0.8
    assert snakeAmplitude(0.04, kd, 0.5, 0.8) == pytest.approx(twoD / math.cos(0.5) * math.sin(half) / half, rel = 1e-14)

def testSnakeMotionsPhaseTheModulesAndSizeTheirStroke():

    period, angle, count = 1.6, math.radians(30.0), 8
    motions = snakeMotions(0.03, period, depth, angle, width, count)
    omega = 2.0 * math.pi / period
    k = float(motions[0].sea.wavenumber[0])
    moduleWidth = width / count
    stroke = 0.03 / (2.0 * snakeAmplitude(1.0, k * depth, angle, moduleWidth / depth))

    t = np.linspace(0.0, 2.0 * period, 401)
    for j, motion in enumerate(motions):
        expected = 0.5 * stroke * np.sin(omega * t - k * math.sin(angle) * (j + 0.5) * moduleWidth)
        assert motion.displacement(t) == pytest.approx(expected, abs = 1e-12)
    # The made wave's amplitude is half the asked height
    assert snakeAmplitude(stroke, k * depth, angle, moduleWidth / depth) == pytest.approx(0.015, rel = 1e-12)

def testModulesSplitTheWallAndFollowTheirOwnSignals():

    boundary, particles = channel3D()
    start = particles.positions.copy()
    motions = [TowMotion(0.1 * (j + 1), rampTime = 0.2) for j in range(4)]
    modules = PaddleModules(boundary, particles, motions, restX = 0.25)

    # Every wall particle above the bed, once, in the module its y gives
    wall = (~particles.isFluid) & (start[:, 0] < -0.25 * spacing) & (start[:, 2] > 0.0)
    taken = np.concatenate([body.indices for body in modules.bodies])
    assert np.array_equal(np.sort(taken), np.flatnonzero(wall))
    for j, body in enumerate(modules.bodies):
        y = start[body.indices, 1]
        assert np.all((y >= j * modules.moduleWidth) & (y < (j + 1) * modules.moduleWidth))
        assert np.allclose(body.restPositions[:, 0], start[body.indices, 0] + 0.25)

    for j, body in enumerate(modules.bodies):
        body.place(particles, 0.5)
        shift = float(motions[j].displacement(0.5))
        assert particles.positions[body.indices, 0] == pytest.approx(start[body.indices, 0] + 0.25 + shift, abs = 1e-14)
        assert np.all(particles.velocities[body.indices, 0] == float(motions[j].velocity(0.5)))

def testModulesRefuseWhatTheyCannotDrive():

    boundary, particles = channel3D()
    with pytest.raises(InvalidInputError):
        PaddleModules(boundary, particles, [], restX = 0.25)
    with pytest.raises(InvalidInputError):
        PaddleModules(boundary, particles, [TowMotion(0.1)], restX = -0.1)
    with pytest.raises(InvalidInputError):
        PaddleModules(boundary, particles, [TowMotion(0.1)], restX = 0.5)        # the fluid starts at 0.25
    flat = BedBoundary(boundary.bathymetry, spacing, nLayers = 3, wallTop = 0.9)
    with pytest.raises(InvalidInputError):
        PaddleModules(flat, particles, [TowMotion(0.1)], restX = 0.25)

@needsCuda
def testAPausedRunTakesUpFromItsCheckpointBitForBit(tmp_path, monkeypatch):

    # Two validation folders hold a module named common: the script must get its own, and later tests theirs
    loaded = sys.modules.pop('common', None)
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1] / 'validation' / 'movingGenerators')
    import paddleModules
    sys.modules.pop('common', None)
    if loaded is not None:
        sys.modules['common'] = loaded

    # Half a period at 8 ppd, four frames, the fit over the last two; the one checkpoint at frame 3
    # falls inside the fit window, so the surfaces it holds must carry through. The channel is 2 d
    # wide, more than twice the kernel's support at this spacing
    for name, value in (('periods', 0.5), ('rampPeriods', 0.25), ('fitPeriods', 0.25), ('perPeriod', 8),
                        ('checkpointFrames', 3), ('resultsDir', tmp_path)):
        monkeypatch.setattr(paddleModules, name, value)
    monkeypatch.setitem(paddleModules.cases, 'inPhase', dict(paddleModules.cases['inPhase'], width = 2.0))
    unbroken = paddleModules.run('inPhase', 8)

    checkpoint, pause = tmp_path / 'inPhase.pkl', tmp_path / 'pause'
    pause.touch()
    assert paddleModules.run('inPhase', 8, checkpoint, pause) is None
    assert checkpoint.exists()
    pause.unlink()
    resumed = paddleModules.run('inPhase', 8, checkpoint, pause)

    assert resumed['steps'] == unbroken['steps']
    assert resumed['waves'] == unbroken['waves']
    assert not checkpoint.exists()

    # A checkpoint of other settings is refused
    pause.touch()
    paddleModules.run('inPhase', 8, checkpoint, pause)
    monkeypatch.setattr(paddleModules, 'perPeriod', 4)
    with pytest.raises(ValueError):
        paddleModules.run('inPhase', 8, checkpoint, pause)
