# -- Run status monitor -- #

'''

A console window that reports the progress of detached runs from their logs: elapsed time, work
done, rate and the time left, refreshed every few seconds. It only reads the logs, so closing it
leaves the runs alone.

Each job is a log path and how to count its progress:

    <log>:count=<N>            N units, one per line matching the run's unit pattern; the default
                               pattern counts a validation script's per-run lines ('  d ... cm'),
                               the 'none :' and 'smooth:' lines of a check, and 'PROGRESS k/N' lines
    <log>:time=<end>           a time-stepped run that prints "t'  <t>  wall  <s> s" lines; progress
                               is t' toward <end>. The latest t' on any line (a checkpoint's
                               included) is taken at the log's last write; the rate runs from the
                               latest step line at least 30 min of wall time before it, so a run
                               that slows (a crest zone splitting its particles) shows its present
                               rate, not its mean
    <log>:progress             a run that prints 'PROGRESS k/N' lines; the last one sets the progress,
                               and a line after it reading 'T <t> of <end>' (or 't <t> T of <end>')
                               adds the share of the unit under way. The rate is the one the window
                               has seen over its last hour once it has watched 10 min; before that,
                               the mean since the log's creation, or none when the log restarted its
                               count (a later 'PROGRESS 0/N'). Units of unequal length make the rate
                               a guide only
    <log>:foam=<end>           an OpenFOAM solver's log ('Time = <t>' and 'ClockTime = <s> s' each
                               step); progress is the solver time toward <end>, in the log's own
                               seconds. Only the log's tail is read, since a long run's log holds
                               millions of lines. The rate is the one the window has seen over its
                               last hour of the solver's clock once it has watched 10 min; before
                               that, the mean since the window began. A resumed run restarts its
                               clock, and the window starts its rate again

A log that holds 'RUN-END' is reported as finished, and an OpenFOAM log once 'End' closes it.
Elapsed time runs from the log's creation, for an OpenFOAM log from the solver's start (its latest
ClockTime). A job written 'Name@<log>:...' is shown as Name; otherwise
by its log's name, or for an OpenFOAM log by its case folder.

    python tools/runStatus.py temp/item14/runupFriction.log:count=154 D:/logs/poolPeel32.log:time=33
                              [--every 10] [--once]

Sean Bowman [12/05/2026]

'''

import argparse
import ctypes
import datetime
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

unitPattern = re.compile(r"^\s+d\s+[\d.]+ cm\s+H/d|^\s+(none|smooth|manning)\s*:\s+R/d|^PROGRESS\s+\d+/\d+")
progressPattern = re.compile(r'^PROGRESS\s+(\d+)/(\d+)')
# The unit under way: 'T 70.0 of 74.4' or 't 10.0 T of 12'
unitShare = re.compile(r'\b[tT]\s+([\d.]+)\s+(?:T\s+)?of\s+([\d.]+)')
stepPattern = re.compile(r"t'\s+([\d.]+)\s+wall\s+([\d.]+)\s+s")
# A checkpoint's t' or a step line's; a header's 't' 19.5' is neither
timePattern = re.compile(r"checkpoint at t'\s+([\d.]+)|t'\s+([\d.]+)\s+wall")
foamTimePattern = re.compile(r'^Time = ([-+\d.eE]+)\s*$', re.MULTILINE)
foamClockPattern = re.compile(r'ClockTime = ([\d.]+) s')
tailBytes = 262144              # [bytes] read from the end of an OpenFOAM log
rateWindow = 3600.0             # [s], how far back the observed progress rate looks
rateMinimum = 600.0             # [s], watched span before the observed rate is used
stepSpan = 1800.0               # [s], least wall time the time-stepped rate spans

@dataclass
class Job:

    '''One log and how its progress is counted.'''

    path: Path
    kind: str
    target: float = 0.0
    label: str | None = None
    name: str = field(init = False)
    # (clock time, share) each time the window saw the share change
    samples: list = field(init = False, default_factory = list)

    def __post_init__(self) -> None:
        # An OpenFOAM log is log.<solver> inside its case: the case names the job
        if self.label:
            self.name = self.label
        else:
            self.name = self.path.parent.name if self.kind == 'foam' else self.path.stem

def parseJob(text: str) -> Job:

    '''

    A job from '<log>:count=N', '<log>:time=END', '<log>:foam=END' or '<log>:progress', each with an
    optional 'Name@' in front; the drive letter's colon is kept.

    '''

    named = re.match(r'^([^@\\/:]+)@(.+)$', text)
    label, text = (named.group(1), named.group(2)) if named else (None, text)
    path, _, spec = text.rpartition(':') if re.search(r':(count|time|foam)=|:progress$', text) else (text, '', 'progress')
    kind, _, value = spec.partition('=')
    return Job(Path(path), kind, float(value) if value else 0.0, label)

def clock(seconds: float) -> str:
    if seconds != seconds or seconds == float('inf'):
        return '--:--:--'
    seconds = int(round(max(seconds, 0.0)))
    return f'{seconds // 3600:d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}'

def readLines(path: Path) -> list[str]:
    try:
        return path.read_text(encoding = 'utf-8', errors = 'replace').splitlines()
    except OSError:
        return []

def readTail(path: Path, size: int = tailBytes) -> str:
    try:
        with open(path, 'rb') as handle:
            handle.seek(max(0, path.stat().st_size - size))
            return handle.read().decode('utf-8', errors = 'replace')
    except OSError:
        return ''

def status(job: Job) -> dict:

    '''Progress, elapsed time, rate and time left for one job.'''

    if not job.path.exists():
        return {'name': job.name, 'state': 'waiting for the log', 'share': 0.0, 'elapsed': 0.0, 'left': float('nan'),
                'detail': '', 'last': ''}
    tail = readTail(job.path) if job.kind == 'foam' else ''
    lines = tail.splitlines() if job.kind == 'foam' else readLines(job.path)
    started = job.path.stat().st_ctime
    finished = next((line for line in lines if line.startswith('RUN-END')), None)
    if job.kind == 'foam' and any(line.strip() == 'End' for line in lines[-12:]):
        finished = 'RUN-END ok'
    elapsed = (job.path.stat().st_mtime if finished else time.time()) - started
    last = next((line.strip() for line in reversed(lines) if line.strip() and not line.startswith('RUN-END')), '')
    share, left, detail = 0.0, float('nan'), ''

    if job.kind == 'count':
        done = sum(1 for line in lines if unitPattern.search(line))
        share = done / job.target if job.target else 0.0
        # The mean rate so far; scripts that start their slowest cases first finish sooner than this says
        left = elapsed / done * (job.target - done) if done else float('nan')
        detail = f'{done} of {job.target:.0f} done'
    elif job.kind == 'progress':
        matches = [progressPattern.search(line) for line in lines]
        matches = [match for match in matches if match]
        if matches:
            done, total = int(matches[-1].group(1)), int(matches[-1].group(2))
            # The unit under way, from its latest 'T <t> of <end>' after the last PROGRESS line
            lastProgress = max(k for k, line in enumerate(lines) if progressPattern.search(line))
            under = [unitShare.search(line) for line in lines[lastProgress + 1:]]
            under = [match for match in under if match]
            partial = min(float(under[-1].group(1)) / float(under[-1].group(2)), 0.999) if under and done < total else 0.0
            share = (done + partial) / total
            detail = f'{done} of {total} done' + (f', the next {100.0 * partial:.0f} percent through' if partial else '')
            clockNow = time.time()
            if not job.samples or job.samples[-1][1] != share:
                job.samples.append((clockNow, share))
            job.samples[:] = [sample for sample in job.samples if clockNow - sample[0] <= rateWindow] or job.samples[-1:]
            first = job.samples[0]
            # A count restarts with a second header ('PROGRESS 0/N  <what>') or a zero after a nonzero
            counts, peak, restarted = [int(match.group(1)) for match in matches], 0, False
            for count in counts:
                restarted = restarted or (count == 0 and peak > 0)
                peak = max(peak, count)
            restarted = restarted or sum(1 for line in lines if re.match(r'^PROGRESS\s+0/\d+\s+\S', line)) > 1
            if clockNow - first[0] >= rateMinimum and share > first[1]:
                left = (1.0 - share) * (clockNow - first[0]) / (share - first[1])
                detail += f', rate over the last {(clockNow - first[0]) / 60.0:.0f} min'
            elif not restarted and share > 0.0:
                left = elapsed * (1.0 - share) / share
                detail += ', mean rate since the log began'
            else:
                detail += ', measuring the rate'
    elif job.kind == 'time':
        steps = [stepPattern.search(line) for line in lines]
        steps = [(float(match.group(1)), float(match.group(2))) for match in steps if match]
        times = [float(match.group(1) or match.group(2)) for match in (timePattern.search(line) for line in lines) if match]
        if steps:
            # The latest t' on any line, at the log's last write
            now, wall = max(times), job.path.stat().st_mtime - started
            if now <= steps[-1][0]:
                now, wall = steps[-1]
            share = now / job.target
            reference = next((step for step in reversed(steps) if wall - step[1] >= stepSpan and now > step[0]), steps[0])
            if now > reference[0]:
                wallPerTime = (wall - reference[1]) / (now - reference[0])
                left = (job.target - now) * wallPerTime
                detail = f"t' {now:.2f} of {job.target:.1f}, {wallPerTime / 60.0:.0f} min per t' since t' {reference[0]:.2f}"
            else:
                detail = f"t' {now:.2f} of {job.target:.1f}"

    elif job.kind == 'foam':
        times = [float(value) for value in foamTimePattern.findall(tail)]
        clocks = [float(value) for value in foamClockPattern.findall(tail)]
        if times and clocks:
            now, wall = times[-1], clocks[-1]
            share = now / job.target if job.target else 0.0
            # The solver's own clock: a log read through a share such as \\wsl.localhost may not
            # carry its creation time
            elapsed = wall
            # A resumed run restarts the solver's clock
            if job.samples and wall < job.samples[-1][0]:
                job.samples.clear()
            if not job.samples or job.samples[-1][1] != now:
                job.samples.append((wall, now))
            job.samples[:] = [sample for sample in job.samples if wall - sample[0] <= rateWindow] or job.samples[-1:]
            first = job.samples[0]
            detail = f'time {now:.4f} of {job.target:.4f} s'
            if now > first[1]:
                left = (job.target - now) * (wall - first[0]) / (now - first[1])
                minutes = (wall - first[0]) / 60.0
                detail += (f', rate over the last {minutes:.0f} min' if wall - first[0] >= rateMinimum
                           else f', rate over {minutes:.0f} min watched')
            else:
                detail += ', measuring the rate'

    if finished:
        state, share, left = f'finished ({finished.split()[1]})', 1.0, 0.0
    else:
        state = 'running'
    return {'name': job.name, 'state': state, 'share': min(share, 1.0), 'elapsed': elapsed, 'left': left,
            'detail': detail, 'last': last}

def bar(share: float, width: int = 30) -> str:
    filled = int(round(share * width))
    return '[' + '#' * filled + '.' * (width - filled) + ']'

def render(jobs: list[Job]) -> str:
    now = datetime.datetime.now()
    rows = [f'Run status  {now:%Y-%m-%d %H:%M:%S}', '']
    titles = []
    for job in jobs:
        entry = status(job)
        finish = now + datetime.timedelta(seconds = entry['left']) if entry['left'] == entry['left'] else None
        rows += [f'{entry["name"]}  ({entry["state"]})',
                 f'  {bar(entry["share"])} {100.0 * entry["share"]:5.1f} %   {entry["detail"]}',
                 f'  elapsed {clock(entry["elapsed"])}   left {clock(entry["left"])}'
                 + (f'   done about {finish:%H:%M}' if finish and entry['state'] == 'running' else ''),
                 f'  last: {entry["last"][:110]}', '']
        titles.append(f'{entry["name"]} {100.0 * entry["share"]:.0f}% {clock(entry["left"])}')
    rows.append('Closing this window leaves the runs running.')
    if os.name == 'nt':
        ctypes.windll.kernel32.SetConsoleTitleW(' | '.join(titles))
    return '\n'.join(rows)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'Progress of detached runs from their logs.')
    parser.add_argument('jobs', nargs = '+')
    parser.add_argument('--every', type = float, default = 10.0)
    parser.add_argument('--once', action = 'store_true')
    arguments = parser.parse_args()
    jobs = [parseJob(text) for text in arguments.jobs]
    while True:
        text = render(jobs)
        if arguments.once:
            print(text)
            break
        os.system('cls' if os.name == 'nt' else 'clear')
        print(text, flush = True)
        if all(status(job)['state'].startswith('finished') for job in jobs):
            print('\nEvery job has finished.')
            break
        time.sleep(arguments.every)
    if not arguments.once and sys.stdin and sys.stdin.isatty():
        input('Press Enter to close.')
