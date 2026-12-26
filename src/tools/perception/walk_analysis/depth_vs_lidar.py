"""Front OAK depth against the lidar in the same directions (robot parked): is the depth right, and is the person's?

    WALK_DATA=<day> python3 .../depth_vs_lidar.py RUN
Lidar points of 3 s go into the depth picture (tilt from the floor), nearest point per 8 px cell, and are compared with
the median depth there where both are smooth.  'person': only points of the lidar body on the corrected box's ray.
"""
import bisect, json, math, os, pathlib, sys
os.environ.setdefault('WALK_RUNS', sys.argv[1])
import numpy as np
import common as C, c3_live, c3_person_tracker as pt, front_camera_fix as F, front_rays as FR, lidar_person_dataset as lpd, side_person_rays as spr
from yahboomcar_bringup import person_candidates as pc

run = sys.argv[1]; rd = pathlib.Path(C.D + run)
recs = [json.loads(l) for l in open(rd / 'lidar_persons.ndjson') if l.strip()]
P = [p for p in map(json.loads, open(rd / 'c3/c3.ndjson')) if p.get('k') == 'pkt' and p.get('cap')]
off = FR.clock_offset(recs, P)[0]; pk = F.camera(run, off, True)[0]
D = c3_live.read_depth_log(rd / 'c3/c3_depth.bin'); td = np.array([d[0] for d in D]) + off
lv = np.array(lpd.livox_xyz_for(rd)); cam = spr.load_camera('front'); R, t = spr.camera_in_base(cam, lambda f: (np.eye(3), lv) if f == 'livox_frame' else None)
fx, fy, cx, cy, W, H = P[0]['intr']; K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]]); fr = spr.FrontRays()
for i in range(0, len(D), max(1, len(D) // 9)):
    fr._level(np.where(D[i][2] > 0, D[i][2], np.nan), K, (W, H), R, t, i * 10.)
Rl = fr._level(None, K, (W, H), R, t, 1e9) @ R
S = 8; allr, per, spots = [], [], []
fs = []
for n, f in enumerate(lpd.iter_frames(rd)):
    c, s = math.cos(f['fa']), math.sin(f['fa']); dx, dy = f['wx'] - f['fx'], f['wy'] - f['fy']
    fs.append((f['end'], np.c_[dx * c + dy * s, -dx * s + dy * c, f['z']], f))
def project(p):
    q = (p - t) @ Rl; ok = q[:, 2] > .3; q = q[ok]; u = fx * q[:, 0] / q[:, 2] + cx; v = fy * q[:, 1] / q[:, 2] + cy
    m = (u >= 0) & (u < W) & (v >= 0) & (v < H); return u[m], v[m], q[m, 2], np.flatnonzero(ok)[m]
def cells(d, step):
    k = S // step; h, w = d.shape[0] // k * k, d.shape[1] // k * k; b = np.where(d > 0, d, np.nan)[:h, :w].reshape(h // k, k, w // k, k).transpose(0, 2, 1, 3).reshape(h // k, w // k, -1)
    with np.errstate(all='ignore'): lo, md, hi = np.nanpercentile(b, [10, 50, 90], axis=2)
    return np.where((np.isnan(b).mean(2) < .3) & (hi - lo < .08 * md), md, np.nan)
import warnings; warnings.simplefilter('ignore')
for i in np.linspace(20, len(fs) - 20, 14).astype(int):
    j = int(np.argmin(np.abs(td - fs[i][0]))); g = cells(D[j][2], D[j][1])
    u, v, z, _ = project(np.concatenate([q[1] for q in fs[i - 12:i + 13]])); key = (v // S).astype(int) * 1000 + (u // S).astype(int)
    o = np.argsort(z); ku, first, cnt = np.unique(key[o], return_index=True, return_counts=True); zo = z[o]
    for kk, a, n in zip(ku, first, cnt):
        r, cc = divmod(kk, 1000)
        if n >= 4 and r < g.shape[0] and cc < g.shape[1] and np.isfinite(g[r, cc]) and np.ptp(zo[a:a + 1]) < .1:
            zs = z[key == kk]
            if np.percentile(zs, 90) - np.percentile(zs, 10) < .08 * np.median(zs): allr.append((np.median(zs), g[r, cc]))
ct = [q[3] for q in pk]
for i in np.linspace(5, len(fs) - 5, 60).astype(int):
    j = int(np.argmin(np.abs(np.array(ct) - fs[i][0]))); q = pk[j]
    if abs(ct[j] - fs[i][0]) > .15 or not q[4]: continue
    b = q[4][0][0]; f = fs[i][2]; ray = spr.detection_ray(b, (W, H), K, cam['D'], Rl, t, P[j]['pose'], (.4, 8.))
    got = pc.ray_candidates(f['wx'], f['wy'], f['z'], [spr.ray_row(ray)]) if ray else []
    if not len(got): continue
    k = np.hypot(f['wx'] - got[0][0], f['wy'] - got[0][1]) < .3; u, v, z, ix = project(fs[i][1][k]); dj = D[int(np.argmin(np.abs(td - ct[j])))]; st = dj[1]
    dd = dj[2][(v // st).astype(int).clip(0, dj[2].shape[0] - 1), (u // st).astype(int).clip(0, dj[2].shape[1] - 1)]; ok = (dd > 0)
    full = np.repeat(np.repeat(dj[2], st, 0), st, 1); m = pt.person_measurement(full, [int(x) for x in b], clip_box=True, depth_mode='window'); m2 = pt.person_measurement(full, [int(x) for x in b], clip_box=True, depth_mode='nearest_mode')
    if ok.sum() > 8: per.append((np.median(z), np.median(dd[ok]), m['z'] if m else np.nan, m2['z'] if m2 else np.nan, np.percentile(dd[ok], 20), *b))
a = np.array(allr); print(f"{C.DATA.name[-5:]} {run}: scene depth/lidar ", '  '.join(f"{lo}-{hi} m {np.median(a[m, 1] / a[m, 0]):.3f} ({m.sum()})" for lo, hi in ((.8, 1.5), (1.5, 2), (2, 2.5), (2.5, 3), (3, 3.5), (3.5, 4.5)) if (m := (a[:, 0] >= lo) & (a[:, 0] < hi)).sum() > 20))
if per:
    p = np.array(per); q = np.nanmedian(p, 0); print(f"    person n {len(p)}: lidar {q[0]:.2f} m | depth at the lidar's own points {q[1]:.2f} (nearest fifth {q[4]:.2f}) | torso window {q[2]:.2f} | nearest-mode {q[3]:.2f} | box {q[5:].round().astype(int).tolist()}")
