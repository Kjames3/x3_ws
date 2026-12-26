"""Tables from range_quality.py:  range_report.py FOLDER  (every *.json there)"""
import glob, json, sys
import numpy as np

BANDS = [(1, 2), (2, 3.5), (3.5, 5), (5, 6), (6, 7), (7, 8), (8, 10)]


def md(a):
    return float(np.median(np.abs(a))) if len(a) else float('nan')


def p90(a):
    return float(np.percentile(np.abs(a), 90)) if len(a) else float('nan')


def follow(runs):
    for lo, hi in BANDS:
        q = [x for r in runs for x in r['follow'] if lo <= x['r'] < hi]
        if not q:
            continue
        w = [x for x in q if 'head' in x]; s = [x for x in q if x.get('speed', 1) < .15]
        g = lambda k: [x[k] for x in w if k in x]
        ap = [x for x in w if x['closing'] > .7]
        me = [x['miss'] - x['miss_ref'] for x in ap]
        flip = [np.sign(x['miss']) != np.sign(x['miss_ref']) for x in ap if abs(x['miss_ref']) > .3]
        print(f"{lo:>4}-{hi:<4}{len(q):6d}{100*np.mean([x['id'] is not None for x in q]):6.0f}%{len(w):6d}{100*md(g('pos')):6.0f}/{100*p90(g('pos')):<4.0f}{md(g('head')):5.0f}/{p90(g('head')):<4.0f}"
              f"{md(g('dspeed')):6.2f}/{p90(g('dspeed')):<5.2f}{np.mean(g('dspeed') or [np.nan]):+6.2f} |{len(ap):5d}{md(me):6.2f}/{p90(me):<5.2f}{100*np.mean(flip or [np.nan]):4.0f}%{len(flip):5d} |"
              f"{md(g('ahead2')):6.2f}/{p90(g('ahead2')):<5.2f}{md(g('ref2')):6.2f}/{p90(g('ref2')):<5.2f}| {md([x['speed'] + x['dspeed'] for x in s]):.2f}")


def find(runs):
    def sec(a):
        if not a:
            return '-'.center(17)
        return f"{100*np.mean([x['hit'] is not None and x['hit'] < 1 for x in a]):4.0f}% {100*np.mean([x['hit'] is not None for x in a]):4.0f}% ({len(a):3d})"

    def side(x):
        return 'front' if abs(x['az']) < 40 else 'rear' if abs(x['az']) > 140 else 'side'
    for lo, hi in BANDS:
        q = [x for r in runs for x in r['find'] if lo <= x['r'] < hi]
        if q:
            print(f'{lo:>4}-{hi:<4}', sec(q), '|', '  '.join(f'{k} {sec([x for x in q if side(x) == k])}' for k in ('front', 'side', 'rear')))


if __name__ == '__main__':
    files = sorted(glob.glob(sys.argv[1] + '/pose-*.json'))
    base = [json.load(open(f))[0] for f in files if '.births' not in f]
    births = [json.load(open(f))[0] for f in files if '.births' in f]
    H = ' range  frames track  walk  pos cm    head deg  speed m/s   bias |  toward: miss err m, wrong side(n) | 2 s ahead tracker / reference | still speed   (median/p90)'
    for n, rs in (('ALL', base), ('p01', [r for r in base if 'p01' in r['run']]), ('p02', [r for r in base if 'p02' in r['run']])):
        print(f'\nFOLLOW {n}\n{H}'); follow(rs)
    for n, rs in (('as on the robot', base), ('lidar may start tracks', births)):
        print(f'\nFIND, {n}: reported within 1 s / 3 s (starts)'); find(rs)
    print('\nIDs per run', {r['run']: len({x['id'] for x in r['follow'] if x['id']}) for r in base})
