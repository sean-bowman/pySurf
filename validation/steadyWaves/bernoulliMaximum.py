# -- The steepness of the Bernoulli maximum against Maklakov's (Clamond and Dutykh 2018, table 3) -- #

'''

At a fixed kd the Bernoulli constant B of a steady periodic wave rises with the steepness kH/2 to a
first maximum just short of the highest wave. Clamond and Dutykh (2018, table 3) give the steepness
of that maximum, epsilon_B, from Maklakov's computations, which he guaranteed to six decimals. This
script finds it with pysurf.steadyWaves by a golden-section search on B(kH/2) at each kd, to 2e-6
in steepness, and checks the solve's resolution by the change of B at the peak when the modes
double.

Reading, set 2026-11-30 before any run (roadmap item 17a, check 1): at kd = infinity, 2, 1, 0.5
and 0.2, epsilon_B within 1e-4 of Maklakov's. A failure is reported as read.

    python bernoulliMaximum.py

Writes results/bernoulliMaximum.json.

Sean Bowman [11/30/2026]

'''

import json
import math
import sys
import time
from pathlib import Path

repoRoot = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repoRoot / 'src'))

from pysurf.steadyWaves import solveConformal

# Clamond and Dutykh (2018), table 3: kd, epsilon_B (Maklakov, six decimals guaranteed), and the modes used here
cases = [(math.inf, 0.435907, 4096), (2.0, 0.415166, 4096), (1.0, 0.309415, 8192), (0.5, 0.177626, 8192),
         (0.2, 0.075763, 8192)]
bound = 1e-4

def bernoulliPeak(kd: float, reference: float, modes: int) -> dict:

    '''The steepness of B's maximum by golden section over a bracket around the reference.'''

    def bernoulli(steepness: float) -> float:
        return solveConformal(kd, steepness, modes = modes, tolerance = 1e-14).bernoulli

    low, high = reference - 0.012 * max(reference, 0.1), reference + 0.004 * max(reference, 0.1)
    golden = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = high - golden * (high - low), low + golden * (high - low)
    fa, fb = bernoulli(a), bernoulli(b)
    while high - low > 2e-6:
        if fa > fb:
            high, b, fb = b, a, fa
            a = high - golden * (high - low)
            fa = bernoulli(a)
        else:
            low, a, fa = a, b, fb
            b = low + golden * (high - low)
            fb = bernoulli(b)
    peak = 0.5 * (low + high)
    atPeak = bernoulli(peak)
    doubled = solveConformal(kd, peak, modes = 2 * modes, tolerance = 1e-14).bernoulli

    return {'kd': 'infinity' if not math.isfinite(kd) else kd, 'reference': reference, 'epsilonB': peak,
            'difference': peak - reference, 'passes': abs(peak - reference) < bound, 'bernoulli': atPeak,
            'modes': modes, 'bernoulliChangeWithTwiceTheModes': doubled - atPeak}

def main() -> None:
    record = {'reference': 'Clamond and Dutykh (2018), table 3 (Maklakov)', 'bound': bound, 'cases': []}
    for kd, reference, modes in cases:
        began = time.perf_counter()
        result = bernoulliPeak(kd, reference, modes)
        result['seconds'] = round(time.perf_counter() - began, 1)
        record['cases'].append(result)
        print(f"kd {result['kd']}: epsilon_B {result['epsilonB']:.6f} against {reference:.6f} ({result['difference']:+.2e}); "
              f"B change with twice the modes {result['bernoulliChangeWithTwiceTheModes']:+.1e}; {result['seconds']} s",
              flush = True)
    record['passes'] = all(case['passes'] for case in record['cases'])
    out = repoRoot / 'validation' / 'steadyWaves' / 'results' / 'bernoulliMaximum.json'
    out.parent.mkdir(parents = True, exist_ok = True)
    out.write_text(json.dumps(record, indent = 1) + '\n', encoding = 'utf-8', newline = '\n')
    print(f"written {out.relative_to(repoRoot)}; passes {record['passes']}", flush = True)

if __name__ == '__main__':
    main()
