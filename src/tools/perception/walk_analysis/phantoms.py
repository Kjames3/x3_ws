"""Short static tracks born behind the walker from a side or rear camera: how the lidar picked their body.

The side and rear cameras send a bearing only; person_candidates.ray_candidates walks that ray through the
cloud, nearest object first, and takes the first that passes its tests.  For each such birth this re-runs
that search on the recorded cloud and reports why the walker's own object was passed over.

    WALK_DATA=<day folder> python3 .../phantoms.py
"""
import bisect, json, math, pathlib, sqlite3, struct, collections
import common as C
import numpy as np
import walker as W
import lidar_person_replay as R, lidar_person_dataset as lpd
from yahboomcar_bringup import person_candidates as pc

MAX_LIFE_S, MAX_MOVE_M, MAX_BEARING_DEG, MIN_BEHIND_M = 6.0, 0.6, 20.0, 0.8


def tracks(w):
    """Live confirmed tracks -> list of (id, first frame index, last, base-axes positions, camera id)."""
    out = {}
    for k, rec in enumerate(w['L']):
        for x in rec['results']:
            if not x.get('confirmed', True):
                continue
            p = (np.array([x['odom_x'], x['odom_y']]) - w['o']) @ C.rot(w['th'])
            t = out.setdefault(x['id'], dict(id=x['id'], k0=k, k1=k, p=[], cam=x.get('camera_id')))
            t['k1'] = k
            t['p'].append(p)
    return list(out.values())


def phantoms(w):
    T = w['T']
    for t in tracks(w):
        p = np.array(t['p'])
        walker = w['xy'][t['k0']]
        cam = str(t['cam'])
        if not cam.startswith(('rear', 'left', 'right')) or np.isnan(walker[0]):
            continue
        if T[t['k1']] - T[t['k0']] > MAX_LIFE_S or np.hypot(*np.ptp(p, 0)) > MAX_MOVE_M:
            continue
        a = math.degrees(abs(math.remainder(math.atan2(p[0, 1], p[0, 0]) - math.atan2(walker[1], walker[0]), math.tau)))
        rp, rw = np.hypot(*p[0]), np.hypot(*walker)
        if a <= MAX_BEARING_DEG and rp - rw >= MIN_BEHIND_M:
            yield dict(t, bearing=a, range=rp, walker_range=rw, life=T[t['k1']] - T[t['k0']])


def objects_on_ray(x, y, z, ray):
    """ray_candidates' search, keeping the verdict on every object along the ray, nearest first.
    A copy of its tests; checked against ray_candidates' own pick below."""
    ox, oy, oz, ux, uy, s_lo, s_hi, top_tan = ray
    n = math.hypot(ux, uy); ux, uy = ux / n, uy / n
    zok = np.flatnonzero((z > pc.SEED_Z_M[0]) & (z < pc.SEED_Z_M[1]) & np.isfinite(x) & np.isfinite(y))
    dx, dy = x[zok] - ox, y[zok] - oy
    s = dx * ux + dy * uy
    lat = -dx * uy + dy * ux
    up_all = z[zok] > pc.SEED_UPPER_Z_M
    cor = (np.abs(lat) < pc.SEED_LAT_M + pc.RAY_LAT_PER_M * np.maximum(s, 0.0)) & (s > max(s_lo, 0.0)) & (s < s_hi)
    up = cor & up_all
    su = np.sort(s[up])
    out = []
    if len(su) < pc.SEED_MIN_UPPER:
        return out
    cuts = np.flatnonzero(np.diff(su) > pc.SEED_GAP_M) + 1
    for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(su)]):
        o = dict(s=float(np.median(su[a:b])), n=int(b - a), why=None, row=None)
        out.append(o)
        if b - a < pc.SEED_MIN_UPPER:
            o['why'] = 'too few points'; continue
        if su[b - 1] - su[a] > pc.RAY_MAX_EXTENT_M:
            o['why'] = 'too long along the ray'; continue
        bm = up & (s >= su[a]) & (s <= su[b - 1])
        cut = pc._cut_body(x, y, z, zok, s, bm, pc.MIN_POINTS, pc.MIN_HEIGHT_M, pc.MIN_SPAN_M, pc.MAX_SPAN_M)
        if cut is None:
            o['why'] = 'size test (points, height or width)'; continue
        row, pi, rb = cut
        o['row'] = row
        fov_top = pc.SENSOR_Z_M + rb * pc.FOV_TOP_TAN - pc.NEAR_TOP_MARGIN_M
        if row[7] > pc.RAY_BODY_TOP_M[1]:
            o['why'] = 'top too high'; continue
        if row[7] < min(pc.RAY_BODY_TOP_M[0], fov_top):
            o['why'] = 'top too low'; continue
        if row[8] * rb * rb < pc.RAY_MIN_AREA:
            o['why'] = 'too few points for its range'; continue
        lb = float(np.median(lat[bm]))
        core_up = int(np.count_nonzero(z[pi] > pc.SEED_UPPER_Z_M))
        side = (up_all & (np.abs(s - rb) < pc.RAY_SIDE_DEPTH_M)
                & (np.abs(lat - lb) > pc.RAY_SIDE_M[0]) & (np.abs(lat - lb) < pc.RAY_SIDE_M[1]))
        if np.count_nonzero(side) > pc.RAY_SIDE_MAX_FRAC * max(core_up, pc.SEED_MIN_UPPER):
            o['why'] = 'continues sideways (wall test)'; continue
        if np.isfinite(top_tan) and np.isfinite(oz):
            head = oz + rb * top_tan
            if head < pc.SENSOR_Z_M + rb * pc.FOV_TOP_TAN - pc.RAY_TOP_FOV_MARGIN_M:
                if abs(row[7] - head) > pc.RAY_TOP_TOL_M + pc.RAY_TOP_TOL_PER_M * rb:
                    o['why'] = 'head height disagrees with box top'; continue
        o['why'] = 'picked'
        break
    return out


def clouds(run, wanted):
    """{frame index: (world x, y, z)} for the wanted tracker frames."""
    rd = pathlib.Path(C.D + run)
    T = [json.loads(l)['stamp'] for l in open(rd / 'lidar_persons.ndjson')]
    got = {}
    for f in lpd.iter_frames(rd):
        i = bisect.bisect_left(T, f['end'])
        for k in (i - 1, i):
            if k in wanted and abs(T[k] - f['end']) < .06:
                got[k] = (f['wx'], f['wy'], f['z'])
    return got


def main():
    total = collections.Counter()
    found_n = 0
    for run in C.RUNS:
        w = W.walker(run)
        ph = list(phantoms(w))
        found_n += len(ph)
        side_file = C.DATA / run / 'side' / 'side_rays.ndjson'
        if not ph or not side_file.exists():
            print(f'{run}: {len(ph)} phantom births')
            continue
        rays = [json.loads(l) for l in open(side_file)]
        get = clouds(run, {k for t in ph for k in range(max(t['k0'] - 8, 0), t['k0'] + 1)})
        print(f'{run}: {len(ph)} phantom births')
        for t in ph:
            role, tid = str(t['cam']).split(':')
            now = w['T'][t['k0']]
            target = w['o'] + C.rot(w['th']) @ t['p'][0]
            best = None
            for r in rays:
                if r['cam'] != role or not -0.1 <= now - r['stamp'] <= 0.9:
                    continue
                for q in r['rays']:
                    if q['tid'] != int(tid):
                        continue
                    ray = [q[k] if q[k] is not None else math.nan for k in pc.RAY_IN_FIELDS]
                    for k in range(t['k0'], max(t['k0'] - 8, 0), -1):
                        if k not in get or not -0.1 <= w['T'][k] - r['stamp'] <= pc_age:
                            continue
                        pick = pc.ray_candidates(*get[k], [ray])
                        if len(pick):
                            d = math.hypot(pick[0][0] - target[0], pick[0][1] - target[1])
                            if d < 0.35 and (best is None or d < best[0]):
                                best = (d, k, ray, q, r, pick[0])
            head = (f"  {t['id']:5} {t['cam']:9} t={now - w['T'][0]:6.1f}s lived {t['life']:.1f}s  "
                    f"track {t['range']:.1f} m, walker {t['walker_range']:.1f} m, {t['bearing']:.0f} deg apart")
            if best is None:
                print(head + '  | not reproduced from the recorded rays')
                total['not reproduced'] += 1
                continue
            _, k, ray, q, r, pick = best
            objs = objects_on_ray(*get[k], ray)
            assert objs and objs[-1]['why'] == 'picked' and np.allclose(objs[-1]['row'][:2], pick[:2], atol=1e-3)
            walker_odom = w['o'] + C.rot(w['th']) @ w['xy'][k]
            ox, oy, _, ux, uy, s_lo, s_hi, top = ray
            ws = (walker_odom[0] - ox) * ux + (walker_odom[1] - oy) * uy
            wl = -(walker_odom[0] - ox) * uy + (walker_odom[1] - oy) * ux
            before = [o for o in objs[:-1] if abs(o['s'] - ws) < 0.5]
            if ws < s_lo or ws > s_hi:
                why = 'walker outside the range window from the box'
            elif abs(wl) > pc.SEED_LAT_M + pc.RAY_LAT_PER_M * ws:
                why = 'walker outside the ray corridor'
            elif before:
                why = 'walker rejected: ' + max(before, key=lambda o: o['n'])['why']
            else:
                why = 'no object at the walker on this ray'
            total[why] += 1
            box = next((b for b in r['boxes'] if b[5] == q['tid']), None)
            cut = '' if box is None else ('box top cut off' if box[1] <= 3 else 'box top in image') + \
                  (', box side cut off' if box[0] <= 3 or box[2] >= r['wh'][0] - 4 else '')
            print(head + f"  | walker at {ws:.1f} m along ray ({wl:+.2f} m off), window {s_lo:.1f}-{s_hi:.1f}, "
                  f"picked {objs[-1]['s']:.1f} m; {cut}; {why}")
    print(f'\n{found_n} phantom births; why the walker was not picked:')
    for k, v in total.most_common():
        print(f'  {v:3}  {k}')


pc_age = 0.75   # == livox_scan_node.SIDE_RAY_MAX_AGE_S 0.6 plus the packet lag

if __name__ == '__main__':
    main()
