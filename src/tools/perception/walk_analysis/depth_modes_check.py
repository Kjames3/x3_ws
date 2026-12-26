"""The depth readings of a person box (window, nearest_mode, near_part) against the lidar, on recordings that were
not used to choose near_part: the 11-24 crowd and the 11-07..11-09 home runs (old chassis).

    WALK_DATA=<day> python3 .../depth_modes_check.py RUN OUT.json        then  --report FOLDER

The lidar body is the nearest body-shaped object along the box's direction, so where two boxes share columns it can
be the wrong person: those pictures are left out of the distances and counted on their own (how often a reading puts
both people at the same distance).  'near+far' is near_part with the readings past 4 m counted in the nearest quarter.
"""
import bisect, collections, glob, json, math, os, pathlib, sys
import numpy as np
MODES = ('window', 'nearest_mode', 'near_part', 'near+far')
BINS = ((.5, 1), (1, 2), (2, 2.75), (2.75, 3.5), (3.5, 4.25), (4.25, 6))


def report(d):
    J = [json.load(open(f)) for f in sorted(glob.glob(d + '/*.json'))]
    groups = {'crowd (11-24)': [j for j in J if j['run'].startswith('crowd')], 'home, seated': [j for j in J if j['run'].startswith('apt') and not any(k in j['run'] for k in ('close', 'occluded', 'empty'))],
              'home, close and occluded': [j for j in J if any(k in j['run'] for k in ('close', 'occluded'))]}
    old = [j for j in J if j['day'] >= '2026-11-20' and not j['run'].startswith('crowd')]; desk = ('seated-r1', 'seated-r2', 'seeded-desk-r1', 'seededlive-desk-r1')
    groups['USED TO CHOOSE near_part: at a desk'] = [j for j in old if j['run'] in desk]
    groups['USED TO CHOOSE near_part: standing and walking'] = [j for j in old if not any(k in j['run'] for k in ('seated', 'desk', 'couch'))]
    for g, js in groups.items():
        if not js: continue
        rows = [q for j in js for q in j['rows']]
        print(f"\n{g}: {', '.join(j['day'] + ' ' + j['run'] for j in js)}\n  camera minus lidar: median | within 0.3 m | over 0.5 m too near | placed")
        for a, b in BINS:
            s = [q for q in rows if a <= q['lidar'] < b and q['alone']]
            if len(s) < 25: continue
            print(f'  {a}-{b} m (n {len(s)})')
            for m in MODES:
                e = np.array([q[m] - q['lidar'] for q in s if q[m] is not None])
                if len(e): print(f'    {m:13s} {np.median(e):+.2f}  {100 * np.mean(abs(e) < .3):3.0f}%  {100 * np.mean(e < -.5):3.0f}%  {100 * len(e) / len(s):3.0f}%')
        for m in MODES:
            z = np.array([x for j in js for x in j['step'][m]]); p = [x for j in js for x in j['pairs'][m]]
            print(f"  {m:13s} change between pictures: median {np.median(z) * 100:.1f} cm, 95th {np.percentile(z, 95) * 100:.0f} cm, over 0.5 m {100 * np.mean(z > .5):.1f}%" + (f" | two people sharing columns, read within 0.2 m of each other: {100 * np.mean(np.array(p) < .2):.0f}% of {len(p)}" if len(p) > 20 else ''))
    print('\ntracker, per run: camera rows recomputed with each reading | frames with a confirmed track, ids, camera ids')
    for j in J:
        print(f"  {j['day']} {j['run']:24s} " + ' | '.join(f"{m} {100 * v[0]:3.0f}% {v[1]:3d} {v[2]:3d}" for m, v in j['tracker'].items()))


def main(run, out):
    os.environ['WALK_RUNS'] = run
    import common as C, c3_live, c3_person_tracker as pt, front_camera_fix as F, front_rays as FR, lidar_person_dataset as lpd, lidar_person_replay as R
    from yahboomcar_bringup import person_candidates as pc
    rd = pathlib.Path(C.D + run); day = C.DATA.name[-10:]; fixed = day >= '2026-11-20'   # corner boxes from then to 12-21
    recs = [json.loads(l) for l in open(rd / 'lidar_persons.ndjson') if l.strip()]
    P = [p for p in map(json.loads, open(rd / 'c3/c3.ndjson')) if p.get('k') == 'pkt' and p.get('cap')]
    off, fit, how = FR.clock_offset(recs, P); D = c3_live.read_depth_log(rd / 'c3/c3_depth.bin'); td = [d[0] for d in D]
    cam = {m: F.camera(run, off, fixed, m) for m in ('window', 'nearest_mode', 'near_part')}; mx, fx, cx = cam['window'][1:]
    H = P[0]['intr'][5]; jobs = []; step = {m: [] for m in MODES}; pairs = {m: [] for m in MODES}; prev = (0, [])

    def far(z, b):
        b = pt.clip_box_to_image(b, z.shape)
        if b is None: return None
        x1, y1, x2, y2 = b; w, h = x2 - x1, y2 - y1
        r = z[int(y1 + .2 * h):int(math.ceil(y1 + .8 * h)), int(x1 + .3 * w):int(math.ceil(x1 + .7 * w))]; v = r[r >= .5]
        if v.size < 30 or v.size < .2 * r.size: return None
        v = v[v <= np.percentile(v, 25) + .15]; m = float(np.median(v)); return m if m <= 4 else None
    for p, q in zip(P, cam['window'][0]):
        t0 = p['depth_t'] or p['cap']; j = bisect.bisect_left(td, t0); j = min((k for k in (j - 1, j) if 0 <= k < len(td)), key=lambda k: abs(td[k] - t0))
        st, dep = D[j][1:]; z = np.repeat(np.repeat(dep, st, 0), st, 1); cur = []
        for b, _ in q[4]:
            r = {m: (x := pt.person_measurement(z, b, depth_mode=m)) and float(x['z']) for m in MODES[:3]}; r['near+far'] = far(z, b)
            r['alone'] = not any(o is not b and min(o[2], b[2]) - max(o[0], b[0]) > 0 for o, _ in q[4]); cur.append((b, r))
        for i, (b, r) in enumerate(cur):
            for b2, r2 in cur[:i]:
                if min(b[2], b2[2]) - max(b[0], b2[0]) > .3 * min(b[2] - b[0], b2[2] - b2[0]):
                    for m in MODES:
                        if r[m] and r2[m]: pairs[m].append(abs(r[m] - r2[m]))
            if p['cap'] - prev[0] < .25:
                o = [r2 for b2, r2 in prev[1] if abs(b2[0] + b2[2] - b[0] - b[2]) < 40 and abs(b2[1] - b[1]) < 40]
                if len(o) == 1:
                    for m in MODES:
                        if r[m] and o[0][m]: step[m].append(abs(r[m] - o[0][m]))
        prev = (p['cap'], cur); jobs.append((q[3], p['pose'], cur))
    jt = [x[0] for x in jobs]; done, rows = set(), []
    for f in lpd.iter_frames(rd):
        j = bisect.bisect_left(jt, f['end']); j = min((k for k in (j - 1, j) if 0 <= k < len(jt)), key=lambda k: abs(jt[k] - f['end']))
        if j in done or abs(jt[j] - f['end']) > .1: continue
        done.add(j); _, o, cur = jobs[j]; c, s = math.cos(o['theta']), math.sin(o['theta'])
        for b, r in cur:
            a = o['theta'] + math.atan2(cx - (b[0] + b[2]) / 2, fx)
            got = pc.ray_candidates(f['wx'], f['wy'], f['z'], [[o['x'] + mx * c, o['y'] + mx * s, .213, math.cos(a), math.sin(a), .4, 8., float('nan')]])
            if len(got): rows.append(dict(r, lidar=float((got[0][0] - o['x']) * c + (got[0][1] - o['y']) * s - mx), t=jt[j], box=b))
    trk = {}
    for a in ('live',) + tuple(cam):
        rr = recs
        if a != 'live':
            pk = cam[a][0]; recv = [x[0] for x in pk]; rr = []
            for r in recs:
                i = bisect.bisect_right(recv, r['stamp']) - 1; rr.append(dict(r, camera=pk[i][1] if i >= 0 else [], packet_age=r['stamp'] - recv[i] if i >= 0 else None))
        fo = []; R.replay(rr, origin_at=R.bag_origin(rd / 'lidar_persons.ndjson'), frames_out=fo)
        trk[a] = (float(np.mean([any(t['confirmed'] for t in g['tracks']) for g in fo])), len({t['id'] for g in fo for t in g['tracks'] if t['confirmed']}), len({t['id'] for r in rr for t in r['camera'] or []}))
    json.dump(dict(run=run, day=day, clock=[fit, how], rows=rows, step=step, pairs=pairs, tracker=trk), open(out, 'w')); print(day, run, len(P), 'pictures', len(rows), 'compared', how, fit)


report(sys.argv[2]) if sys.argv[1] == '--report' else main(*sys.argv[1:3])
