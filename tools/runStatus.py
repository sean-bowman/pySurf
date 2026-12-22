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
    <log>:progress[=<costs>]   a batch that prints 'PROGRESS k/N' lines as its units end, one unit at a
                               time. Where the unit under way prints 'T <t> of <end>, ..., <s> s' lines
                               (or 't <t> T of <end>', or with t'), <s> its own run time, the time left comes from
                               those: the unit's pace since its latest line at least 30 min of run time
                               back, then the units after it at their costs, N numbers apart by commas
                               in any one unit (hours, or particles times steps), scaled by the units
                               timed so far; without <costs> every unit counts the same. The run time,
                               the share and the time left leave out waits and stoppages. Between lines
                               the run is taken to keep its pace, for no longer than the last two lines
                               stand apart, so a run that hangs stops counting down. A unit with no line
                               yet, or with one, takes its length from its cost and counts down from the
                               log's last write.
                               Given <costs>, no time left shows until a line gives a pace.
                               Without them, a log with no run times takes the rate the window has seen over its
                               last hour once it has watched 10 min; before that, the mean since the
                               log's creation, or none when the log restarted its count (a later
                               'PROGRESS 0/N'). Units of unequal length make that rate a guide only
    <log>:foam=<end>           an OpenFOAM solver's log ('Time = <t>' and 'ClockTime = <s> s' each
                               step); progress is the solver time toward <end>, in the log's own
                               seconds. Only the log's tail is read, since a long run's log holds
                               millions of lines. The rate is the one the window has seen over its
                               last hour of the solver's clock once it has watched 10 min; before
                               that, the mean since the window began. A resumed run restarts its
                               clock, and the window starts its rate again

A log that holds 'RUN-END' is reported as finished, and an OpenFOAM log once 'End' closes it.
Elapsed time runs from the log's creation, for an OpenFOAM log from the solver's start (its latest
ClockTime); Windows gives a log recreated within seconds of a rename the old log's creation time. A job written 'Name@<log>:...' is shown as Name; otherwise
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
# The unit under way: 'T 70.0 of 74.4', 't 10.0 T of 12' or 't\' 35.2 of 50'
unitShare = re.compile(r'\b[tT]\'?\s+([\d.]+)\s+(?:T\s+)?of\s+([\d.]+)')
# The unit's own run time, which closes its step lines: ', 93440 s'
unitRunTime = re.compile(r',\s*([\d.]+)\s+s\s*$')
stepPattern = re.compile(r"t'\s+([\d.]+)\s+wall\s+([\d.]+)\s+s")
# A checkpoint's t' or a step line's; a header's 't' 19.5' is neither
timePattern = re.compile(r"checkpoint at t'\s+([\d.]+)|t'\s+([\d.]+)\s+wall")
foamTimePattern = re.compile(r'^Time = ([-+\d.eE]+)\s*$', re.MULTILINE)
foamClockPattern = re.compile(r'ClockTime = ([\d.]+) s')
tailBytes = 262144              # [bytes] read from the end of an OpenFOAM log
rateWindow = 3600.0             # [s], how far back the observed progress rate looks
rateMinimum = 600.0             # [s], watched span before the observed rate is used
stepSpan = 1800.0               # [s], least run time a rate read from step lines spans

@dataclass
class Job:

    '''One log and how its progress is counted.'''

    path: Path
    kind: str
    target: float = 0.0
    label: str | None = None
    # Relative cost of each unit of a progress job; empty for equal units
    costs: list = field(default_factory = list)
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

    A job from '<log>:count=N', '<log>:time=END', '<log>:foam=END' or '<log>:progress[=a,b,...]', each
    with an optional 'Name@' in front; the drive letter's colon is kept.

    '''

    named = re.match(r'^([^@\\/:]+)@(.+)$', text)
    label, text = (named.group(1), named.group(2)) if named else (None, text)
    path, _, spec = (text.rpartition(':') if re.search(r':(count|time|foam)=|:progress(=[\d.,]+)?$', text)
                     else (text, '', 'progress'))
    kind, _, value = spec.partition('=')
    if kind == 'progress':
        return Job(Path(path), kind, 0.0, label, [float(cost) for cost in value.split(',') if cost])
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

def unitSteps(lines: list[str]) -> dict[int, list[tuple[float, float, float]]]:

    '''

    The step lines of each unit of a one-at-a-time batch, by its place in the batch from 0: (t, end,
    the unit's run time [s]). A unit starts at the 'PROGRESS k/N' line before it, and its steps start
    again where its t falls back.

    '''

    units, unit = {}, 0
    for line in lines:
        header = progressPattern.search(line)
        if header:
            unit = int(header.group(1))
            units[unit] = []
            continue
        share, run = unitShare.search(line), unitRunTime.search(line)
        if share and run:
            steps = units.setdefault(unit, [])
            t = float(share.group(1))
            if steps and t <= steps[-1][0]:
                steps.clear()
            steps.append((t, float(share.group(2)), float(run.group(1))))
    return units

def unitPace(steps: list[tuple[float, float, float]]) -> float:

    '''

    Run time per unit of t [s], since the latest line at least `stepSpan` before the last one, else the
    unit's first line, so work before its first step stays out; a single line counts from the unit's start.

    '''

    if not steps:
        return float('nan')
    t, _, run = steps[-1]
    earlier = [(step[0], step[2]) for step in steps[:-1]] or [(0.0, 0.0)]
    reference = next((step for step in reversed(earlier) if run - step[1] >= stepSpan), earlier[0])
    return (run - reference[1]) / (t - reference[0]) if t > reference[0] else float('nan')

def batchEstimate(lines: list[str], done: int, costs: list[float], sinceWrite: float) -> dict | None:

    '''

    Run time so far, run time left and the time left in the unit under way [s] for a batch of one unit
    at a time, from the run times its step lines carry; None while no line gives a pace.

    Parameters:
    -----------
    lines : list[str]
        The log
    done : int
        Units ended
    costs : list[float]
        Each unit's relative cost
    sinceWrite : float
        Time since the log's last line [s]

    '''

    units = {unit: steps for unit, steps in unitSteps(lines).items() if unit < len(costs)}
    # Each timed unit's whole run time, at its present pace to its end
    totals = {}
    for unit, steps in units.items():
        pace = unitPace(steps)
        if pace == pace:
            totals[unit] = steps[-1][2] + max(steps[-1][1] - steps[-1][0], 0.0) * pace
    # A single line may hold work done before the first step: the cost says more once other units are timed
    if len(units.get(done, [])) == 1 and len(totals) > 1:
        totals.pop(done, None)
    if not totals:
        return None
    perCost = sum(totals.values()) / sum(costs[unit] for unit in totals)

    ran, unitLeft = 0.0, 0.0
    if done < len(costs):
        steps, total = units.get(done, []), totals.get(done, perCost * costs[done])
        if not steps:
            ran = min(sinceWrite, total)
        else:
            total = max(total, steps[-1][2])
            # On from the last line at its pace, no further than the lines stand apart
            apart = steps[-1][2] - steps[-2][2] if len(steps) > 1 else total
            ran = min(steps[-1][2] + min(sinceWrite, apart), total)
        unitLeft = total - ran

    return {'ran': perCost * sum(costs[:done]) + ran, 'unitLeft': unitLeft, 'unitShare': ran / (ran + unitLeft) if ran else 0.0,
            'left': unitLeft + perCost * sum(costs[done + 1:]), 'lines': len(units.get(done, []))}

def finishTime(left: float) -> str:
    '''The clock time `left` seconds from now, with the day when it is not today.'''
    now = datetime.datetime.now()
    finish = now + datetime.timedelta(seconds = left)
    return f'{finish:%H:%M}' if finish.date() == now.date() else f'{finish:%a %H:%M}'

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
    share, left, detail, runTime = 0.0, float('nan'), '', False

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
            costs = job.costs if len(job.costs) == total else [1.0] * total
            estimate = batchEstimate(lines, done, costs, time.time() - job.path.stat().st_mtime)
        if matches and estimate:
            elapsed, left, runTime = estimate['ran'], estimate['left'], True
            share = elapsed / (elapsed + left) if elapsed + left > 0.0 else 0.0
            detail = f'{done} of {total} done'
            if done < total:
                detail += (f", the next {100.0 * estimate['unitShare']:.0f} percent through, done about "
                           f"{finishTime(estimate['unitLeft'])}" + ('' if estimate['lines'] else ' by its cost'))
            if job.costs and len(job.costs) != total:
                detail += f' ({len(job.costs)} costs for {total} units, taken as equal)'
        elif matches:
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
            elif not restarted and not job.costs and share > 0.0:
                left = elapsed * (1.0 - share) / share
                detail += ', mean rate since the log began'
            else:
                detail += ', measuring the rate'
        else:
            detail = 'the log holds no PROGRESS line'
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
            'detail': detail, 'last': last, 'runTime': runTime, 'sinceWrite': time.time() - job.path.stat().st_mtime}

def bar(share: float, width: int = 30) -> str:
    filled = int(round(share * width))
    return '[' + '#' * filled + '.' * (width - filled) + ']'

def render(jobs: list[Job]) -> str:
    now = datetime.datetime.now()
    rows = [f'Run status  {now:%Y-%m-%d %H:%M:%S}', '']
    titles = []
    for job in jobs:
        entry = status(job)
        finish = finishTime(entry['left']) if entry['left'] == entry['left'] else None
        rows += [f'{entry["name"]}  ({entry["state"]})',
                 f'  {bar(entry["share"])} {100.0 * entry["share"]:5.1f} %   {entry["detail"]}',
                 f'  {"run time" if entry.get("runTime") else "elapsed"} {clock(entry["elapsed"])}   left {clock(entry["left"])}'
                 + (f'   done about {finish}' if finish and entry['state'] == 'running' else ''),
                 '  last' + (f' ({clock(entry["sinceWrite"])} ago)' if entry['state'] == 'running' else '')
                 + f': {entry["last"][:95]}', '']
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
