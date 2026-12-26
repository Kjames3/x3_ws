"""Seated runs with the front boxes read the old way and as corners, against the lidar body (robot parked).

    WALK_DATA=<day> python3 .../desk_recheck.py RUN OUT.json

lidar body: person_candidates.ray_candidates along each corrected box, falling back to nothing; its median is the
person's place (the person sits still).  Also reruns the lidar tracker on each arm's camera rows.
"""
import collections, json, math, os, pathlib, sys
os.environ.setdefault('WALK_RUNS', sys.argv[1])
import numpy as np
import common as C, c3_live, front_camera_fix as F, front_rays as FR, lidar_person_dataset as lpd
import lidar_person_replay as R, side_person_rays as spr, bisect
from yahboomcar_bringup import person_candidates as pc

run, out = sys.argv[1:3]; rd = pathlib.Path(C.D + run)
recs = [json.loads(l) for l in open(rd / 'lidar_persons.ndjson') if l.strip()]
P = [p for p in map(json.loads, open(rd / 'c3/c3.ndjson')) if p.get('k') == 'pkt' and p.get('cap')]
off, fit, how = FR.clock_offset(recs, P); T = [r['stamp'] for r in recs]
pk = {'old': F.camera(run, off, False)[0], 'fixed': F.camera(run, off, True)[0]}
lv = np.array(lpd.livox_xyz_for(rd)); chain = lambda f: (np.eye(3), lv) if f == 'livox_frame' else None
D = c3_live.read_depth_log(rd / 'c3/c3_depth.bin'); td = [d[0] for d in D]
fr, rays = spr.FrontRays(), []
for p, q in zip(P, pk['fixed']):
    j = min(bisect.bisect_left(td, p['cap']), len(td) - 1)
    rays.append((q[3], fr.rows([b[0] for b in q[4]], [False] * len(q[4]), p['intr'], p['pose'], p['cap'], chain, np.where(D[j][2] > 0, D[j][2], np.nan))))
rt = [r[0] for r in rays]; body = []
for f in lpd.iter_frames(rd):
    j = min(bisect.bisect_left(rt, f['end']), len(rt) - 1)
    if abs(rt[j] - f['end']) < .35 and rays[j][1]:
        got = pc.ray_candidates(f['wx'], f['wy'], f['z'], np.array(rays[j][1])[:, :-1])
        c, s = math.cos(f['fa']), math.sin(f['fa'])
        body += [((x[0] - f['fx']) * c + (x[1] - f['fy']) * s, -(x[0] - f['fx']) * s + (x[1] - f['fy']) * c, x[7]) for x in got]
body = np.array(body).reshape(-1, 3); ref = np.median(body, 0) if len(body) else None
live = [(p['meas'], len(p['dets'])) for p in P]
arms = {'live': live, **{a: [(q[5], len(q[4])) for q in pk[a]] for a in pk}}
res = dict(run=run, packets=len(P), body=None if ref is None else ref.tolist(), body_n=len(body), body_std=body[:, :2].std(0).tolist() if len(body) else None, arms={})
print(f"{C.DATA.name[-5:]} {run}: {len(P)} pictures, tilt {fr.tilt_deg()}, lidar body {np.round(ref, 2) if ref is not None else None} from {len(body)} frames (std {np.round(res['body_std'], 2) if ref is not None else ''})")
for a, q in arms.items():
    m = np.array([(x['fwd'], x['left']) for ms, _ in q for x in ms]).reshape(-1, 2)
    e = m - ref[:2] if ref is not None and len(m) else np.full((1, 2), np.nan)
    recs2 = recs
    if a != 'live':
        recv = [x[0] for x in pk[a]]; recs2 = []
        for r in recs:
            i = bisect.bisect_right(recv, r['stamp']) - 1
            recs2.append(dict(r, camera=pk[a][i][1] if i >= 0 else [], packet_age=r['stamp'] - recv[i] if i >= 0 else None))
    fo = []; st = R.replay(recs2, origin_at=R.bag_origin(rd / 'lidar_persons.ndjson'), frames_out=fo)['stats']
    ids = collections.Counter(t['id'] for g in fo for t in g['tracks'] if t['confirmed'])
    cov = np.mean([any(t['confirmed'] for t in g['tracks']) for g in fo])
    c3ids = {t['id'] for r in recs2 for t in r['camera'] or []}
    res['arms'][a] = dict(boxed=sum(n > 0 for _, n in q), placed=sum(len(ms) > 0 for ms, _ in q), fwd=float(np.median(e[:, 0])), left=float(np.median(e[:, 1])), p90=float(np.percentile(np.hypot(*e.T), 90)), cover=float(cov), ids=len(ids), c3ids=len(c3ids))
    v = res['arms'][a]
    print(f"   {a:6s} pictures with a box {v['boxed']:4d}, placed {v['placed']:4d} ({100 * v['placed'] / len(P):3.0f}%) | against lidar: ahead {v['fwd']:+.2f} m, sideways {v['left']:+.2f} m, p90 {v['p90']:.2f} m | camera ids {len(c3ids):3d} | lidar track {100 * cov:3.0f}% of frames, {len(ids)} ids")
json.dump(res, open(out, 'w'))
