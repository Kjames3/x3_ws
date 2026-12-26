"""Tables for front_rays.py output: front_rays_report.py FOLDER   (files <day>__<run>.json)

  find    tracker restarted every half second, walker within 15 deg ahead (parked single-walker runs)
  rooms   whole run replayed: confirmed tracks with and without front rays, and where the extra ones are
  check   boxes that have a depth position: ray body against the depth (depth reads up to ~0.5 m off)
"""
import collections, json, math, multiprocessing, os, pathlib, sys

SIDE = ('x', 'y', 'x_lo', 'x_hi', 'y_lo', 'y_hi', 'z_lo', 'z_hi', 'n', 'ax', 'ay', 'cam', 'tid', 'age')
BINS = [(1, 2), (2, 2.75), (2.75, 3.5), (3.5, 4.25), (4.25, 5), (5, 6), (6, 7), (7, 8)]


def arms(recs, d):
    """The recorded tracker inputs with the recomputed front camera, without and with its rays."""
    out = {'fixed': [], 'fixed+rays': []}
    for k, r in enumerate(recs):
        cam, age = d['camera'][str(k)]
        base = dict(r, camera=cam, packet_age=age)
        out['fixed'].append(base)
        rows = d['rows'].get(str(k))
        if rows:
            fs, now = r.get('side_fields') or list(SIDE), r['stamp']
            old = r['side'] if r.get('side') and abs(r['side_stamp'] - now) < .15 else []
            shift = now - r['side_stamp'] if old else 0.
            old = [[v + shift if n == 'age' else v for n, v in zip(fs, q)] for q in old]
            new = [[dict(zip(SIDE, q)).get(n, float('nan')) for n in fs] for q in rows]
            base = dict(base, side=old + new, side_fields=fs, side_stamp=now)
        out['fixed+rays'].append(base)
    return out


def work(f):
    day, run = pathlib.Path(f).stem.split('__')
    os.environ.update(WALK_DATA=f'artifacts/person-lidar-{day}', WALK_RUNS=run,
                      WALK_OUT=os.environ.get('WALK_OUT_ROOT', '/tmp') + f'/{day}')
    import common as C, lidar_person_replay as R, lidar_person_tracker as lpt, numpy as np
    d = json.load(open(f)); path = f'{C.D}{run}/lidar_persons.ndjson'
    recs = [json.loads(l) for l in open(path) if l.strip()]
    A, res = arms(recs, d), dict(name=f'{day[5:]} {run}', check=d['check'], find=[], rooms={}, extra=[], boxes=d['boxes'], no_depth=d['no_depth'], n=len(recs))
    org = R.bag_origin(path); pos = {}
    for a, rr in A.items():
        fr = []
        st = R.replay(rr, origin_at=org, frames_out=fr)['stats']
        span = collections.defaultdict(list)
        for g in fr:
            for t in g['tracks']:
                if t['confirmed']:
                    span[t['id']].append((g['stamp'], t['odom_x'], t['odom_y'], g['origin']))
        pos[a] = collections.defaultdict(list)
        for v in span.values():
            for q in v: pos[a][q[0]].append(q[1:3])
        res['rooms'][a] = (len(span), sum(map(len, span.values())) / 10, st['births'])
        if a == 'fixed+rays':
            for i, v in span.items():     # tracks mostly absent without the rays
                new = [q for q in v if all(math.dist(q[1:3], p) > .6 for p in pos['fixed'].get(q[0], []))]
                if len(new) >= 5:
                    o = v[0][3]
                    res['extra'].append((round(new[0][0] - recs[0]['stamp'], 1), round(len(new) / 10, 1), round(len(v) / 10, 1),
                                         round(math.dist(v[0][1:3], v[-1][1:3]), 1), round(math.dist(new[0][1:3], new[0][3]), 1) if new[0][3] else None,
                                         round(new[0][1], 2), round(new[0][2], 2)))
    if run.startswith('pose-') and '+' not in run and C.RUNS:
        import range_quality as Q, walker as W
        w = W.walker(run); T, o = w['T'], np.asarray(w['o']); raw = w['xy'] @ C.rot(w['th']).T + o
        p, _ = Q.reference(T, w['xy']); rng = np.hypot(*w['xy'].T); az = np.degrees(np.arctan2(w['xy'][:, 1], w['xy'][:, 0] - .3069))
        feeds = {a: Q.Feed(rr, o) for a, rr in A.items()}
        for k0 in range(0, len(T) - int(Q.FIND_S * 11), 5):
            if np.isnan(rng[k0]) or np.isnan(p[k0, 0]) or abs(az[k0]) > 15: continue
            row = dict(r=float(rng[k0]))
            for a, fd in feeds.items():
                tr, row[a], row[a + ' wrong'] = lpt.LidarPersonTracker(**Q.ROBOT), None, 0
                for k in range(k0, len(T)):
                    if T[k] - T[k0] > Q.FIND_S: break
                    hit = fd.step(tr, k)
                    if np.isnan(rng[k]): continue
                    if row[a] is None and Q.nearest(hit, raw[k]): row[a] = float(T[k] - T[k0])
                    row[a + ' wrong'] = max(row[a + ' wrong'], sum(math.hypot(h['odom_x'] - raw[k][0], h['odom_y'] - raw[k][1]) > 1 for h in hit))
            res['find'].append(row)
    return res


if __name__ == '__main__':
    sys.path.insert(0, str(pathlib.Path(__file__).parent)); os.environ.setdefault('WALK_DATA', 'artifacts/person-lidar-2026-12-04'); os.environ.setdefault('WALK_RUNS', 'none')
    files = sorted(map(str, pathlib.Path(sys.argv[1]).glob('*__*.json')))
    with multiprocessing.get_context('spawn').Pool(14, maxtasksperchild=1) as ex:     # common.py reads the run at import
        R_ = ex.map(work, files, chunksize=1)
    json.dump(R_, open(sys.argv[1] + '/report.json', 'w'))
    find = [q for r in R_ for q in r['find']]
    print('FIND, walker ahead: reported within 1 s / 3 s; "wrong" = also a confirmed track > 1 m from the walker')
    for lo, hi in BINS:
        s = [q for q in find if lo <= q['r'] < hi]
        if s:
            print(f'{lo}-{hi} m'.ljust(12), f'n {len(s):3d}', *(f"{a} {100 * sum(q[a] is not None and q[a] <= 1 for q in s) / len(s):3.0f}/{100 * sum(q[a] is not None for q in s) / len(s):3.0f}% wrong {100 * sum(q[a + ' wrong'] > 0 for q in s) / len(s):3.0f}%  " for a in ('fixed', 'fixed+rays')))
    print('\nROOMS: tracks, tracked person-seconds   [extra: start s, seconds new, track seconds, moved m, range m, x, y]')
    for r in R_:
        a, b = r['rooms']['fixed'], r['rooms']['fixed+rays']
        print(f"{r['name']:32s} {r['n'] / 600:4.1f} min boxes {r['boxes']:4d} (no depth {r['no_depth']:4d})  {a[0]:3d} tracks {a[1]:5.0f} s -> {b[0]:3d} tracks {b[1]:5.0f} s", *r['extra'][:12])
    print('\nCHECK: ray body minus depth along the ray, boxes that have both')
    tot = []
    for r in R_ + [None]:
        c = tot if r is None else r['check']; tot = tot + c if r else tot
        if not c: continue
        g = [q['ray'] - q['depth'] for q in c if q['ray'] is not None]
        print(f"{r['name'] if r else 'ALL':32s} boxes {len(c):4d}  no body {100 * (1 - len(g) / len(c)):3.0f}%  within 0.8 m {100 * sum(abs(x) < .8 for x in g) / max(len(g), 1):3.0f}%  nearer {100 * sum(x < -.8 for x in g) / max(len(g), 1):3.0f}%  farther {100 * sum(x > .8 for x in g) / max(len(g), 1):3.0f}%")
