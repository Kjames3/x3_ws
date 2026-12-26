"""Tilt of the front OAK's picture, against the calibration, from recordings (positive: it looks higher).

    WALK_DATA=<day> python3 .../front_pitch.py RUN
  floor   plane fitted to the floor in the recorded depth (lower half, 0.6-2.0 m), camera height as a check
  feet / head  box bottom and top of the walker at the lidar range (feet on the floor, head at its lidar top)
"""
import json, math, os, pathlib, sys
os.environ.setdefault('WALK_RUNS', sys.argv[1])
import numpy as np
import common as C, side_person_rays as spr, c3_live, front_camera_fix as F, front_rays as FR, lidar_person_dataset as lpd

run = sys.argv[1]; rd = pathlib.Path(C.D + run)
P = [p for p in map(json.loads, open(rd / 'c3/c3.ndjson')) if p.get('k') == 'pkt' and p.get('cap')]
cam = spr.load_camera('front'); lv = np.array(lpd.livox_xyz_for(rd))
R, t = spr.camera_in_base(cam, lambda f: (np.eye(3), lv) if f == 'livox_frame' else None)
fx, fy, cx, cy, iw, ih = P[0]['intr']
D = c3_live.read_depth_log(rd / 'c3/c3_depth.bin'); est = []
rng = np.random.default_rng(0)
for _, step, d in D[:: max(1, len(D) // 40)]:
    v, u = np.mgrid[0:d.shape[0], 0:d.shape[1]] * step
    m = (v > ih * .55) & (d > .6) & (d < 2.0) & np.isfinite(d)
    if m.sum() < 500: continue
    p = np.c_[(u[m] - cx) / fx * d[m], (v[m] - cy) / fy * d[m], d[m]] @ R.T + t
    p = p[np.abs(p[:, 2]) < .15]                      # base axes; floor should be z = 0
    if len(p) < 500: continue
    best = None
    for _ in range(60):
        a = p[rng.choice(len(p), 3, False)]; n = np.cross(a[1] - a[0], a[2] - a[0]); L = np.linalg.norm(n)
        if L < 1e-6 or abs(n[2]) / L < .97: continue
        n = n / L * np.sign(n[2]); q = np.abs((p - a[0]) @ n) < .012
        if best is None or q.sum() > best.sum(): best = q
    if best is None or best.sum() < 400: continue
    A = np.c_[p[best, 0], p[best, 1], np.ones(best.sum())]; c = np.linalg.lstsq(A, p[best, 2], rcond=None)[0]
    est.append((-math.degrees(math.atan(c[0])), t[2] - (c[0] * t[0] + c[1] * t[1] + c[2])))
out = f"{C.DATA.name[-5:]} {run:24s} calibrated {math.degrees(math.asin(R[2, 2])):+.2f} deg up, {t[2]:.3f} m | floor "
if est:
    e = np.array(est); out += f"n {len(e):2d} {np.median(e[:, 0]):+.2f} (IQR {np.percentile(e[:, 0], 25):+.2f}..{np.percentile(e[:, 0], 75):+.2f}) height {np.median(e[:, 1]):.3f}"
if run.startswith('pose-') and '+' not in run and C.RUNS:
    import walker as W
    w = W.walker(run); T = w['T']; recs = w['L']; off = FR.clock_offset(recs, P)[0]; pk = F.camera(run, off, True)[0]; e = []
    for p, (_, _, _, tt, boxes, _) in zip(P, pk):
        k = int(np.argmin(np.abs(T - tt)))
        if abs(T[k] - tt) > .08 or np.isnan(w['xy'][k, 0]): continue
        wo = w['o'] + C.rot(w['th']) @ w['xy'][k]
        z = [r[7] for r in recs[k]['candidates'] if math.dist(r[:2], wo) < .3]
        for b, _ in boxes:
            q = spr.detection_ray(b, (480, 640), np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]]), cam['D'], R, t, p['pose'])
            if q is None: continue
            dx, dy = wo[0] - q['ox'], wo[1] - q['oy']; s = dx * q['ux'] + dy * q['uy']
            if abs(-dx * q['uy'] + dy * q['ux']) > .3 or s < 2 or not .2 < (b[3] - b[1]) * s / fy / 1.75 < 1.3 or (b[3] - b[1]) * s / fy < 1.2: continue
            e.append((s, math.degrees(math.atan(-q['oz'] / s) - math.atan(q['bot_tan'])), math.degrees(math.atan((z[0] - q['oz']) / s) - math.atan(q['top_tan'])) if z and s > 2.5 else np.nan))
    for lo, hi in ((2, 4), (4, 8)):
        g = np.array([x for x in e if lo <= x[0] < hi])
        if len(g) > 5: out += f" | {lo}-{hi} m n {len(g):3d} feet {np.nanmedian(g[:, 1]):+.2f} head {np.nanmedian(g[:, 2]):+.2f}"
print(out)
