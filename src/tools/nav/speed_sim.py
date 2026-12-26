#!/usr/bin/env python3
"""Does a faster robot avoid people better? Same encounters as aware_sim.py at other speeds (offline).

    python3 src/tools/nav/speed_sim.py                       # seeds 4000-4059

cruise = speed towards the goal; wheel = rim speed limit, so how fast it can step aside (about wheel m/s straight,
wheel/1.41 at 45 degrees). Delay 0.3 s and acceleration 1 m/s2 stay as they are on the robot.
"""
import argparse
import csv
import functools
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aware_sim as A                                       # noqa: E402
S = A.S
_Filter = S.HolonomicCBFFilter
SPEEDS = ((.26, .5), (.26, 1.0), (.26, 1.5), (.5, 1.0), (.8, 1.0), (.8, 1.5), (1.2, 1.5))


def one(job):
    cruise, wheel, rest = job
    S.CRUISE, S.MAX_WHEEL, S.occ.MAX_WHEEL = cruise, wheel, wheel
    S.HolonomicCBFFilter = functools.partial(_Filter, max_wheel_speed=wheel)
    A.MAN = A._manoeuvres()
    return dict(cruise=cruise, wheel=wheel, **A.one(rest))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seeds', type=int, nargs=2, default=(4000, 4060))
    ap.add_argument('--arms', nargs='+', default=['today', 'aware35'])
    ap.add_argument('--procs', type=int, default=16)
    ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    jobs = [(c, w, (sc, env, re, False, sd, n, False)) for c, w in SPEEDS for sc in S.SCENARIOS for env in S.FLOORS[sc]
            for re in ('blind', 'partial') for sd in range(*a.seeds) for n in a.arms]
    with Pool(a.procs) as p:
        rows = p.map(one, jobs, chunksize=20)
    T = []
    for n in a.arms:
        for c, w in SPEEDS:
            R = [r for r in rows if r['controller'] == n and r['cruise'] == c and r['wheel'] == w]
            f = lambda key, sc, re: 100 * np.mean([r[key] for r in R if r['scenario'] in sc and r['reaction'] == re])
            walk = ('head_on', 'cross90', 'cross45', 'overtake')
            T.append(dict(arm=n, cruise=c, wheel=w, touch_blind=f('touch', walk, 'blind'), touch_partial=f('touch', walk, 'partial'),
                          moving_touch_partial=f('touch_moving', walk, 'partial'), **{f'{s}_partial': f('touch', (s,), 'partial') for s in walk},
                          passers_touch=f('touch', ('passers',), 'partial'), passers_moved=f('moved', ('passers',), 'partial'),
                          reached=f('reached', walk, 'partial'), stop_m=.3 * c + c * c / 2 / S.ACCEL))
    print(' '.join(f'{k[:13]:>13}' for k in T[0]))
    for d in T:
        print(' '.join(f'{v:>13}' if isinstance(v, str) else f'{v:13.2f}' for v in d.values()))
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        with open(a.out / 'episodes.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows(rows)
        (a.out / 'table.json').write_text(json.dumps(T, indent=1))


if __name__ == '__main__':
    main()
