# -- The rocker presets read along the stringer, beside the reference thruster and Greenlight's table -- #

'''

Reads the three rocker presets of `Surfboard` along the stringer of the default board (6 ft, 20 in
wide, 2.5 in thick, point nose, round tail), as a shaper reads rocker: heights above the bottom's
lowest point. Beside them, the reference thruster STL's stringer at a 6 ft board (the bottom and
deck within 0.6 in of the centre line, in 0.5 in stations) and Greenlight's table of typical rockers
(shortboard 5 and 2.5 in at 6'2", modern fish 4 and 2 in at 6'0", retro fish 3.5 and 1.5 in at
5'8", nose and tail at the tips).

'aggressive' is fitted to the STL, so its agreement with it is a calibration. 'medium' and 'flat'
take the two fish rows of the table, a shaper's stated preferences rather than measured boards. The
readings check that the presets meet those definitions; they do not validate rocker design.

    python rockerPresets.py

Writes results/rockerPresets.json and assets/surfboard/rockerPresets.png.

Sean Bowman [12/22/2026]

'''

import json
import sys
from pathlib import Path

import numpy as np
import trimesh

repoRoot = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repoRoot / 'src'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from pysurf import palette
from pysurf.Surfboard import Surfboard

stlPath = repoRoot / 'assets' / 'referenceMaterial' / 'referenceThruster.stl'
boardLength = 72.0                                                # [in], the reference's 6 ft
inchesPerFoot = 12.0
presets = ['flat', 'medium', 'aggressive']
greenlight = {'flat': ('retro fish, 5\'8"', 3.5, 1.5), 'medium': ('modern fish, 6\'0"', 4.0, 2.0),
              'aggressive': ('shortboard, 6\'2"', 5.0, 2.5)}      # label, nose, tail [in]
statedTips = {'flat': (3.5, 1.5), 'medium': (4.0, 2.0), 'aggressive': (5.22, 2.70)}  # datum heights [in]
figureWidth, dpi = 14.0, 150                                      # [in], [dots per inch]

def stringer(rocker: str) -> tuple:
    '''Stations, deck and bottom along the stringer of the default board with this preset, above the datum [in].'''
    board = Surfboard(rockerProfile = rocker)
    x, deck, _ = board._generateRockerProfile('top')
    _, bottom, _ = board._generateRockerProfile('bottom')
    return inchesPerFoot * x, inchesPerFoot * deck, inchesPerFoot * bottom

def boardVolume(rocker: str) -> float:
    '''Volume of the default board's closed surface, without fins [in^3].'''
    board = Surfboard(rockerProfile = rocker, finConfig = 'thruster')
    board.generateGeometry()
    body = board.bodyMeshes(units = 'in')[0]
    return float(trimesh.Trimesh(body['vertices'], body['faces'], process = False).volume)

def referenceStringer() -> tuple:
    '''The STL board's bottom and deck on its centre line, by vertical rays at 0.25 in stations [in].'''
    mesh = trimesh.load(str(stlPath))
    board = max(mesh.split(only_watertight = False), key = lambda body: body.volume)
    scale = boardLength / (mesh.bounds[1, 2] - mesh.bounds[0, 2])
    v = board.vertices
    # The board's frame in inches: x from the tail, y across, z up (the STL's deck faces +y)
    board = trimesh.Trimesh(np.column_stack([(v[:, 2] - mesh.bounds[0, 2]) * scale, v[:, 0] * scale, v[:, 1] * scale]),
                            board.faces, process = False)
    centre = 0.5 * (board.bounds[0, 1] + board.bounds[1, 1])
    stations = np.arange(0.25, boardLength, 0.25)
    origins = np.column_stack([stations, np.full(len(stations), centre), np.full(len(stations), board.bounds[0, 2] - 1.0)])
    hits, rays, _ = board.ray.intersects_location(origins, np.tile([0.0, 0.0, 1.0], (len(stations), 1)))
    deck = np.full(len(stations), np.nan)
    bottom = np.full(len(stations), np.nan)
    for ray in np.unique(rays):
        deck[ray] = hits[rays == ray, 2].max()
        bottom[ray] = hits[rays == ray, 2].min()
    found = ~np.isnan(bottom) & (deck > bottom)
    return stations[found], deck[found], bottom[found]

def readings() -> dict:
    record = {'board': 'default: 6 ft, 20 in wide, 2.5 in thick, point nose, round tail', 'presets': {}}
    x, referenceDeck, referenceBottom = stringer('aggressive')
    for rocker in presets:
        _, deck, bottom = stringer(rocker)
        lowest = int(np.argmin(bottom))
        thickness = (deck - bottom) - (referenceDeck - referenceBottom)
        record['presets'][rocker] = {
            'statedTips': statedTips[rocker],
            'noseAboveDatum': float(bottom[-1]), 'tailAboveDatum': float(bottom[0]),
            'lowestAtFraction': float(x[lowest] / x[-1]), 'lowestBelowDatum': float(-bottom[lowest]),
            'noseAboveLowest': float(bottom[-1] - bottom[lowest]), 'tailAboveLowest': float(bottom[0] - bottom[lowest]),
            'greenlight': greenlight[rocker],
            'thicknessLessReferenceLargest': float(np.abs(thickness).max()),
            'volume_in3': boardVolume(rocker)}
        record['presets'][rocker]['volume_L'] = record['presets'][rocker]['volume_in3'] * 0.016387064
    stations, stlDeck, stlBottom = referenceStringer()
    stlLowest = int(np.argmin(stlBottom))
    _, deck, bottom = stringer('aggressive')
    inside = (stations > 0.05 * boardLength) & (stations < 0.95 * boardLength)
    presetBottom = np.interp(stations, x, bottom - bottom.min())
    record['referenceStl'] = {
        'lowestAtFraction': float(stations[stlLowest] / boardLength),
        'tailStation': float(stations[0]), 'tailAboveLowest': float(stlBottom[0] - stlBottom[stlLowest]),
        'noseStation': float(stations[-1]), 'noseAboveLowest': float(stlBottom[-1] - stlBottom[stlLowest]),
        'aggressiveBottomLessStlLargest_5to95': float(np.abs(presetBottom - (stlBottom - stlBottom[stlLowest]))[inside].max()),
        'note': 'aggressive is fitted to this board: a calibration'}
    return record

def draw(record: dict, out: Path) -> None:
    named = palette.colors()
    plt.rcParams.update(palette.matplotlibStyle())
    colors = {'flat': named['blue'], 'medium': named['green'], 'aggressive': named['accentText']}
    figure = plt.figure(figsize = (figureWidth, 7.0))
    grid = figure.add_gridspec(2, 2, height_ratios = [1.5, 1.0], hspace = 0.38, wspace = 0.18)
    side = figure.add_subplot(grid[0, :])
    thick = figure.add_subplot(grid[1, 0])
    less = figure.add_subplot(grid[1, 1])
    stations, stlDeck, stlBottom = referenceStringer()
    stlZero = stlBottom.min()
    side.plot(stations, stlBottom - stlZero, '.', color = named['textMuted'], markersize = 3,
              label = 'reference thruster STL (aggressive is fitted to it)')
    side.plot(stations, stlDeck - stlZero, '.', color = named['textMuted'], markersize = 3)
    thick.plot(stations, stlDeck - stlBottom, '.', color = named['textMuted'], markersize = 3, label = 'reference STL')
    x, referenceDeck, referenceBottom = stringer('aggressive')
    for rocker in presets:
        _, deck, bottom = stringer(rocker)
        zero = bottom.min()
        values = record['presets'][rocker]
        side.plot(x, bottom - zero, color = colors[rocker], lw = 1.8,
                  label = f'{rocker}: {values["noseAboveLowest"]:.2f} and {values["tailAboveLowest"]:.2f} in')
        side.plot(x, deck - zero, color = colors[rocker], lw = 1.0, ls = '--')
        label, nose, tail = greenlight[rocker]
        side.plot([x[-1], x[0]], [nose, tail], 'o', mfc = 'none', mec = colors[rocker], ms = 9, mew = 1.5)
        side.annotate(f'Greenlight {label}', (x[-1], nose), xytext = (8, 0), textcoords = 'offset points',
                      va = 'center', fontsize = 9, color = colors[rocker])
        thick.plot(x, deck - bottom, color = colors[rocker], lw = 1.4, label = rocker)
        if rocker != 'aggressive':
            less.plot(x, (deck - bottom) - (referenceDeck - referenceBottom), color = colors[rocker], lw = 1.4,
                      label = f'{rocker}: largest {values["thicknessLessReferenceLargest"]:.3f} in')
    side.set_xlim(-1.0, boardLength + 16.0)
    side.set_xlabel('from the tail [in]')
    side.set_ylabel('above the lowest point [in]')
    side.set_title('Stringer: bottom solid, deck dashed; Greenlight\'s table at the tips (circles)')
    side.legend(loc = 'upper center', fontsize = 9, ncol = 2, frameon = False)
    thick.set_xlabel('from the tail [in]')
    thick.set_ylabel('deck less bottom [in]')
    thick.set_title('Thickness along the stringer')
    thick.legend(loc = 'lower center', fontsize = 9, ncol = 4, frameon = False)
    for band in (-0.05, 0.05):
        less.axhline(band, color = named['red'], lw = 0.8, ls = ':')
    less.axhline(0.0, color = named['textMuted'], lw = 0.6)
    less.set_ylim(-0.08, 0.08)
    less.set_xlabel('from the tail [in]')
    less.set_ylabel('thickness less aggressive\'s [in]')
    less.set_title('The lower presets keep the reference foil (check band ±0.05 in dotted)')
    less.legend(loc = 'lower center', fontsize = 9, ncol = 2, frameon = False)
    figure.subplots_adjust(left = 0.06, right = 0.98, top = 0.95, bottom = 0.08)
    figure.savefig(out, dpi = dpi)
    plt.close(figure)
    print(f'wrote {out}')

if __name__ == '__main__':
    record = readings()
    results = Path(__file__).resolve().parent / 'results' / 'rockerPresets.json'
    results.write_text(json.dumps(record, indent = 1) + '\n', encoding = 'utf-8', newline = '\n')
    print(json.dumps(record, indent = 1))
    draw(record, repoRoot / 'assets' / 'surfboard' / 'rockerPresets.png')
