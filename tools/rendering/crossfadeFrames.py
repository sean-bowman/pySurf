# -- pySurf: Crossfade Between Two Renditions -- #

'''

Two renditions of the same run's frames, drawn by renderSurfaceFrames.py from the same camera and
saved uncaptioned with `--raw` (frame_<t'>.png), blended into one mp4: the first alone before the
fade, the second alone after it, and between them a smoothstep blend over `--fade t0 t1` [t']. The
caption is written over the blend, so it never doubles; the second caption line appears once the
second rendition shows. A fade after the last frame writes the first rendition alone, and one
before the first frame the second alone, so the same captions can go on each rendition by itself.
`--crf` is x264's quality, 18 by default; particles, all fine detail, take a few more megabytes
per step down.

    python crossfadeFrames.py <first folder> <second folder> <output.mp4> --fade t0 t1
        [--fps n] [--crf n] [--caption text] [--secondNote text]

The pool's peel, the particles fading into the surface with its whitewater:

    python tools/rendering/crossfadeFrames.py D:/pySurfRuns/poolView/particles
        D:/pySurfRuns/poolView/surface poolPeelFade32.mp4 --fade 22.8 23.8 --fps 24
        --caption "The Surf Ranch pool's peel at 64.5 deg: 3D SPH at 32 particles per depth, then
        the surface reconstructed from them"
        --secondNote "Spray, foam and bubbles after Ihmsen et al. (2012): a look, not physics."

Sean Bowman [12/09/2026]

'''

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from renderSurfaceFrames import caption

def frameTime(path: Path) -> float:

    '''The t' a raw frame's name carries (frame_<t'>.png).'''

    return float(path.stem.split('_', 1)[1])

def smoothstep(share: float) -> float:

    '''0 below 0, 1 above 1, and 3s^2 - 2s^3 between, so the blend starts and ends at rest.'''

    share = min(max(share, 0.0), 1.0)
    return share * share * (3.0 - 2.0 * share)

def main(arguments: list | None = None) -> None:
    parser = argparse.ArgumentParser(description = 'Blend two renditions of the same frames into one mp4.')
    parser.add_argument('first', type = Path)
    parser.add_argument('second', type = Path)
    parser.add_argument('output', type = Path)
    parser.add_argument('--fade', type = float, nargs = 2, required = True)
    parser.add_argument('--fps', type = int, default = 30)
    parser.add_argument('--crf', type = int, default = 18)
    parser.add_argument('--caption', default = '3D SPH, then the surface reconstructed from its particles')
    parser.add_argument('--secondNote', default = None)
    options = parser.parse_args(arguments)

    start, end = options.fade
    if end <= start:
        parser.error('--fade needs t0 < t1')
    firstFrames = {path.name: path for path in options.first.glob('frame_*.png')}
    secondFrames = {path.name: path for path in options.second.glob('frame_*.png')}
    names = sorted(set(firstFrames) & set(secondFrames), key = lambda name: frameTime(Path(name)))
    unmatched = len(set(firstFrames) ^ set(secondFrames))
    if not names:
        parser.error('the two folders share no frame times')
    if unmatched:
        print(f'{unmatched} frames lie in one folder only and are left out', flush = True)

    width, height = Image.open(firstFrames[names[0]]).size
    encoder = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-f', 'rawvideo',
                                '-pix_fmt', 'rgb24', '-s', f'{width}x{height}', '-r', str(options.fps), '-i', '-',
                                '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', str(options.crf), '-preset', 'slow',
                                str(options.output)], stdin = subprocess.PIPE)
    began = time.perf_counter()
    for count, name in enumerate(names, start = 1):
        moment = frameTime(Path(name))
        weight = smoothstep((moment - start) / (end - start))
        first = np.asarray(Image.open(firstFrames[name]).convert('RGB'), dtype = float) / 255.0 if weight < 1.0 else 0.0
        second = np.asarray(Image.open(secondFrames[name]).convert('RGB'), dtype = float) / 255.0 if weight > 0.0 else 0.0
        image = (1.0 - weight) * first + weight * second
        lines = [options.caption + '.  Not validated.']
        if options.secondNote and weight > 0.0:
            lines.append(options.secondNote)
        encoder.stdin.write(caption(image, lines + [f"t' = {moment:.3f}"]).tobytes())
        if count % 10 == 1 or count == len(names):
            print(f"PROGRESS {count}/{len(names)}  t' {moment:.3f}, blend {weight:.2f}, {time.perf_counter() - began:.0f} s",
                  flush = True)
    encoder.stdin.close()
    encoder.wait()
    print(f'written {options.output}: {len(names)} frames, {time.perf_counter() - began:.0f} s', flush = True)

if __name__ == '__main__':
    main()
