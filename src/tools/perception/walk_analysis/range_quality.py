"""How good are the lidar person tracks at each distance?  (robot parked, one walker)

    WALK_DATA=<day folder> [WALK_OUT=..] [WALK_RUNS=..] python3 .../range_quality.py OUT.json [--births]

Reruns the tracker as x3_server feeds it and compares it with the walker's path (walker.py), smoothed with
points from before and after each moment, which a live tracker cannot do.  Both start from the same lidar
clusters, so a steady offset of the cluster from the body's middle does not show.
  follow  every frame on the path: tracked or not, and the errors while the person walks
  --births  also let the lidar start tracks by itself (X3_LIDAR_BIRTHS=1, off on the robot)
  find    the tracker restarted once a second: how long until it reports the person
"""
import json, math, os, sys
import numpy as np
import common as C
import lidar_person_replay as R, lidar_person_tracker as lpt
import walker as W
from scipy.signal import savgol_filter

NEAR_M, WINDOW_S, FIND_S, WALKING = 0.5, float(os.environ.get('WALK_SMOOTH_S', '0.9')), 3.0, 0.5
ROBOT = dict(lidar_gap_s=.6, owned_birth_m=1.8, revive_s=6.)       # X3_TRACKER_SWEEP_TOP=1, as on the robot


def reference(T, xy, win=WINDOW_S):
    """Zero-lag smoothed position and velocity on the path; NaN where the path has gaps or is short."""
    p, v = np.full_like(xy, np.nan), np.full_like(xy, np.nan)
    ok = np.flatnonzero(~np.isnan(xy[:, 0]))
    if not len(ok):
        return p, v
    for s in np.split(ok, np.flatnonzero(np.diff(T[ok]) > 0.35) + 1):
        if T[s[-1]] - T[s[0]] < 1.5:
            continue
        g = np.arange(T[s[0]], T[s[-1]], 0.1)
        n = int(round(win / 0.1)) | 1
        for a in (0, 1):
            y = np.interp(g, T[s], xy[s, a])
            p[s, a] = np.interp(T[s], g, savgol_filter(y, n, 2))
            v[s, a] = np.interp(T[s], g, savgol_filter(y, n, 2, deriv=1, delta=0.1))
        edge = (T[s] - T[s[0]] < win / 2) | (T[s[-1]] - T[s] < win / 2)
        p[s[edge]], v[s[edge]] = np.nan, np.nan
    return p, v


class Feed:
    """One recorded run as x3_server hands it to the tracker."""

    def __init__(self, recs, o):
        self.rows, seeded = [], None
        for rec in recs:
            names = rec['fields']; now = rec['stamp']; side = None
            cands = [dict(zip(names, r)) for r in rec['candidates']]
            if rec.get('seeded'):
                seeded = (rec['seeded'], now)
            if seeded:
                cands = lpt.merge_seeded(cands, seeded[0], names, seeded[1], now)
            sf, ss = rec.get('side_fields'), rec.get('side_stamp')
            if rec.get('side') and sf and ss is not None and abs(ss - now) < R.SIDE_ROWS_MAX_AGE_S:
                cands = lpt.merge_seeded(cands, rec['side'], sf, ss, now)
                f = {k: i for i, k in enumerate(sf)}
                side = [dict(id=f"{R.CAMERA_ROLES[int(r[f['cam']])]}:{int(r[f['tid']])}", x=float(r[f['ax']]),
                             y=float(r[f['ay']]), last_seen=ss - float(r[f['age']])) for r in rec['side']]
            age = rec.get('packet_age')
            self.rows.append((now, cands, rec['camera'], math.inf if age is None else age, tuple(o), side))

    def step(self, tr, k):
        now, c, cam, age, o, side = self.rows[k]
        return [r for r in tr.update(now, c, cam, age, origin=o, side=side) if r['confirmed']]


def nearest(res, p):
    d = [(math.hypot(r['odom_x'] - p[0], r['odom_y'] - p[1]), r) for r in res]
    d = min(d, key=lambda q: q[0], default=(9, None))
    return d[1] if d[0] < NEAR_M else None


def run(name, **kw):
    w = W.walker(name); T, L, o = w['T'], w['L'], np.asarray(w['o']); B = C.rot(w['th'])
    feed, out = Feed(L, o), dict(run=name, follow=[], find=[])
    p, v = reference(T, w['xy']); podom = p @ B.T + o; raw = w['xy'] @ B.T + o
    rng = np.hypot(*w['xy'].T); prng = np.hypot(*p.T)
    tr = lpt.LidarPersonTracker(**kw)
    for k in range(len(T)):
        res = feed.step(tr, k)
        if np.isnan(rng[k]):
            continue
        t = nearest(res, raw[k]); q = dict(t=round(T[k] - T[0], 2), r=float(rng[k]), id=t and t['id'],
                                           az=float(math.degrees(math.atan2(w['xy'][k, 1], w['xy'][k, 0]))))
        if t and not np.isnan(p[k, 0]):
            vt = np.array([t['odom_vx'], t['odom_vy']]) @ B; pt = (np.array([t['odom_x'], t['odom_y']]) - o) @ B
            sp, st = np.hypot(*v[k]), np.hypot(*vt)
            q.update(r=float(prng[k]), speed=float(sp), pos=float(np.hypot(*(pt - p[k]))), dspeed=float(st - sp), mode=t['mode'])
            if sp > WALKING and st > .05:
                cr = lambda a, b: a[0] * b[1] - a[1] * b[0]
                head = math.degrees(math.atan2(cr(v[k], vt), float(v[k] @ vt)))
                q.update(head=head, closing=float(-(p[k] @ v[k]) / prng[k] / sp),
                         miss=float(cr(pt, vt) / st), miss_ref=float(cr(p[k], v[k]) / sp))
                for h in (1.0, 2.0):
                    j = int(np.argmin(np.abs(T - T[k] - h)))
                    if abs(T[j] - T[k] - h) < .1 and not np.isnan(p[j, 0]):
                        q[f'ahead{h:.0f}'] = float(np.hypot(*(pt + vt * h - p[j]))); q[f'ref{h:.0f}'] = float(np.hypot(*(p[k] + v[k] * h - p[j])))
        out['follow'].append(q)
    for k0 in range(0, len(T) - int(FIND_S * 11), 10):
        if np.isnan(rng[k0]) or np.isnan(prng[k0]):
            continue
        tr, hit = lpt.LidarPersonTracker(**kw), None
        for k in range(k0, len(T)):
            if T[k] - T[k0] > FIND_S:
                break
            res = feed.step(tr, k)
            if not np.isnan(rng[k]) and nearest(res, raw[k]):
                hit = float(T[k] - T[k0]); break
        out['find'].append(dict(r=float(rng[k0]), hit=hit, t=float(T[k0] - T[0]), speed=float(np.hypot(*v[k0])),
                                az=float(math.degrees(math.atan2(w['xy'][k0, 1], w['xy'][k0, 0])))))
    return out


if __name__ == '__main__':
    res = [run(r, **ROBOT, **(dict(lidar_birth_th=.9) if '--births' in sys.argv else {})) for r in C.RUNS]
    json.dump(res, open(sys.argv[1], 'w'))
    print('done', [(r['run'], len(r['follow']), len(r['find'])) for r in res])
