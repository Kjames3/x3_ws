"""Ground-truth test for two_walkers: lay two single-walker runs of one parked session on top of each other.

    WALK_DATA=<day folder> python3 .../two_walkers_check.py <run with walk/stop cues> <run with turn cues>

Run B is turned about the robot (0, 90, 180, 270 deg) and shifted in time, which moves the meetings.  Clusters
within 0.5 m merge and the farther walker behind the nearer one on the same bearing is dropped.  Truth is each
run's own single-walker path.  The two cue streams here differ more than in a real two-walker run (one is
mostly stops, the other mostly turns), and occlusion is crude, so the numbers are optimistic.
"""
import json, math, sys
import common as C
import numpy as np
import walker as W
import two_walkers as T2


def rel(run):
    """-> times from the run's start, candidates (base axes), truth path (base axes), cues (times from start)."""
    L, T, P, o, th = W.load_far(run)
    R = C.rot(th)
    Q = [np.column_stack([(p[:, :2] - o) @ R, p[:, 2]]) if len(p) else np.zeros((0, 3)) for p in P]
    cues = [dict(c, stamp=c['stamp'] - T[0]) for c in map(json.loads, open(C.D + run + '/cues.ndjson'))]
    return T - T[0], Q, W.walker(run)['xy'], cues


def merge(a, b, shift, turn):
    (ta, Pa, xa, ca), (tb, Pb, xb, cb) = a, b
    M = C.rot(turn).T
    T, P, truth = [], [], []
    for k, t in enumerate(ta):
        j = int(np.argmin(np.abs(tb - (t - shift))))
        if abs(tb[j] - (t - shift)) > 0.08:
            continue
        pa, pb = Pa[k].copy(), Pb[j].copy()
        if len(pb):
            pb[:, :2] = pb[:, :2] @ M
        w = [xa[k], xb[j] @ M]
        if not np.isnan(w[0][0]) and not np.isnan(w[1][0]):
            r = [math.hypot(*x) for x in w]
            far = int(r[1] > r[0])
            bearing = abs(T2.wrap(math.atan2(w[0][1], w[0][0]) - math.atan2(w[1][1], w[1][0])))
            if np.hypot(*(w[0] - w[1])) < 0.5 or bearing < math.atan2(0.25, min(r)):
                q = [pa, pb][far]
                if len(q):
                    q = q[np.hypot(*(q[:, :2] - w[far]).T) > 0.4]
                if far:
                    pb = q
                else:
                    pa = q
                w[far] = np.array([np.nan, np.nan])
        T.append(t)
        P.append(np.concatenate([pa, pb]))
        truth.append(w)
    cues = {'left': ca, 'right': [dict(c, stamp=c['stamp'] + shift) for c in cb]}
    return np.array(T), P, np.array(truth).transpose(1, 0, 2), cues


def score(T, P, truth, cues):
    spots = W.static_spots(P)
    xy, ps, labels, S = T2.paths(T, P, np.zeros(2), spots, cues)
    d = np.array([[np.hypot(*(xy[e] - truth[t]).T) for t in (0, 1)] for e in (0, 1)])
    have = ~np.isnan(truth[:, :, 0])
    out = []
    for e in (0, 1):
        known = ~np.isnan(xy[e, :, 0])
        right = known & (d[e, e] < 0.3)
        swapped = known & ~right & (d[e, 1 - e] < 0.3)
        out.append((right.sum() / have[e].sum(), swapped.sum() / max(known.sum(), 1), (known & ~right & ~swapped).sum() / max(known.sum(), 1)))
    return np.array(out)


def main():
    a, b = (rel(r) for r in sys.argv[1:3])
    res = []
    print(f'A = {sys.argv[1]}, B = {sys.argv[2]}')
    print(' turn shift   A: found  swapped  other     B: found  swapped  other')
    for turn in (0, 90, 180, 270):
        for shift in (-20, -10, 0, 10, 20):
            r = score(*merge(a, b, shift, math.radians(turn)))
            res.append(r)
            print(f' {turn:4} {shift:+5}      ' + '       '.join('   '.join(f'{100 * v:5.1f}%' for v in row) for row in r))
    res = np.array(res)
    for e, name in enumerate('AB'):
        f, s, o = res[:, e].T
        print(f' {name} over {len(res)} overlays: found median {100 * np.median(f):.0f}% (worst {100 * f.min():.0f}%), '
              f'swapped median {100 * np.median(s):.1f}% (worst {100 * s.max():.0f}%), other median {100 * np.median(o):.1f}%')


if __name__ == '__main__':
    main()
