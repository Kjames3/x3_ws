"""Why the ray search misses the walker: for each front box without depth that points at the walker,
the verdict on the walker's own object, and the camera pitch error (box top against a 1.75 m head).

    WALK_DATA=<day> python3 .../front_rays_why.py RUN
"""
import bisect, collections, json, math, os, pathlib, sys
os.environ.setdefault('WALK_RUNS', sys.argv[1])
import numpy as np
import common as C, walker as W, phantoms as ph
import front_camera_fix as F, front_rays as FR, side_person_rays as spr, lidar_person_dataset as lpd

run = sys.argv[1]; rd = pathlib.Path(C.D + run)
recs = [json.loads(l) for l in open(rd / 'lidar_persons.ndjson') if l.strip()]
P = [p for p in map(json.loads, open(rd / 'c3/c3.ndjson')) if p.get('k') == 'pkt' and p.get('cap')]
off = FR.clock_offset(recs, P)[0]; pk = F.camera(run, off, True)[0]
w = W.walker(run); T = w['T']; l = lpd.livox_xyz_for(rd)
chain = lambda f: (np.eye(3), np.array(l)) if f == 'livox_frame' else None
want = collections.defaultdict(list); fr = spr.FrontRays()
for p, (_, _, _, t, boxes, _) in zip(P, pk):
    k = int(np.argmin(np.abs(T - t)))
    rows = fr.rows([b[0] for b in boxes], [False] * len(boxes), p['intr'], p['pose'], p['cap'], chain)
    if abs(T[k] - t) < .08 and not np.isnan(w['xy'][k, 0]):
        for q in rows: want[k].append(q[:-1])
out = []
for f in lpd.iter_frames(rd):
    k = int(np.argmin(np.abs(T - f['end'])))
    if abs(T[k] - f['end']) > .06 or k not in want: continue
    wo = w['o'] + C.rot(w['th']) @ w['xy'][k]
    for q in want.pop(k):
        dx, dy = wo[0] - q[0], wo[1] - q[1]; s = dx * q[3] + dy * q[4]; lat = -dx * q[4] + dy * q[3]
        if abs(lat) > .5 or s < .5: continue
        o = ph.objects_on_ray(f['wx'], f['wy'], f['z'], q); m = [x for x in o if abs(x['s'] - s) < .5]
        why = m[0]['why'] if m else ('outside range window' if not q[5] < s < q[6] else 'an earlier object taken' if o and o[-1]['why'] == 'picked' else 'no object there')
        out.append((s, lat, q[2] + s * q[7], m[0]['row'][7] if m and m[0]['row'] is not None else np.nan, why, q[5], q[6]))
for lo, hi in ((1, 3), (3, 4), (4, 5), (5, 6), (6, 8)):
    b = [x for x in out if lo <= x[0] < hi]
    if b:
        a = np.array([x[:4] + x[5:] for x in b], float)
        print(f"{run[5:]:18s} {lo}-{hi} m n {len(b):3d} side {np.median(a[:, 1]):+.2f} m  head implied by box {np.nanmedian(a[:, 2]):.2f} m, lidar top {np.nanmedian(a[:, 3]):.2f}, window {np.median(a[:, 4]):.1f}-{np.median(a[:, 5]):.1f} ", dict(collections.Counter(x[4] for x in b).most_common(5)))
