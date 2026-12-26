"""Where in the (corrected) person box to read the depth: a few fixed choices against the lidar body.
    WALK_DATA=<day> python3 .../depth_window.py RUN OUT.json        then  --report FOLDER
"""
import bisect, glob, json, math, os, pathlib, sys
import numpy as np
NAMES = ('today (20-55% of height)', 'nearest-mode (in the code)', 'lower (45-75%)', 'nearer part of 20-80%')
SEATED = ('seated', 'desk', 'couch')


def report(d):
    rows = [q for f in sorted(glob.glob(d + '/window-*.json')) for q in json.load(open(f))]
    print('camera distance minus lidar body distance, m: median, share within 0.3 m, share placed')
    groups = [('seated at a desk', lambda q: q[0] in ('seated-r1', 'seated-r2', 'seeded-desk-r1', 'seededlive-desk-r1'))]
    groups += [(f'standing/walking {a}-{b} m', lambda q, a=a, b=b: not any(k in q[0] for k in SEATED) and a <= q[1] < b) for a, b in ((1, 2), (2, 2.75), (2.75, 3.5), (3.5, 4.25))]
    for name, g in groups:
        s = [q for q in rows if g(q)]
        print(f'{name} (n {len(s)}, {len({q[0] for q in s})} runs)')
        for i, w in enumerate(NAMES):
            e = np.array([q[2 + i] - q[1] for q in s if q[2 + i] is not None])
            if len(e): print(f'    {w:28s} {np.median(e):+.2f}   {100 * np.mean(np.abs(e) < .3):3.0f}%   {100 * len(e) / len(s):3.0f}%')


def main(run, out):
    os.environ['WALK_RUNS'] = run
    import common as C, c3_live, c3_person_tracker as pt, front_camera_fix as F, front_rays as FR, lidar_person_dataset as lpd, side_person_rays as spr
    from yahboomcar_bringup import person_candidates as pc
    from oakd_driver import OAK_MOUNT_X
    rd = pathlib.Path(C.D + run); recs = [json.loads(l) for l in open(rd / 'lidar_persons.ndjson') if l.strip()]
    P = [p for p in map(json.loads, open(rd / 'c3/c3.ndjson')) if p.get('k') == 'pkt' and p.get('cap')]
    off = FR.clock_offset(recs, P)[0]; pk = F.camera(run, off, True)[0]
    D = c3_live.read_depth_log(rd / 'c3/c3_depth.bin'); td = [d[0] for d in D]
    lv = np.array(lpd.livox_xyz_for(rd)); chain = lambda f: (np.eye(3), lv) if f == 'livox_frame' else None
    fr, jobs = spr.FrontRays(), []
    for p, q in zip(P, pk):
        j = bisect.bisect_left(td, p['cap']); j = min((k for k in (j - 1, j) if 0 <= k < len(td)), key=lambda k: abs(td[k] - p['cap']))
        b = [x[0] for x in q[4]]; full = D[j][2]
        rows = fr.rows(b, [False] * len(b), p['intr'], p['pose'], p['cap'], chain, np.where(full > 0, full, np.nan)); ids = {tuple(v['box']): k for k, v in fr.ids.tracks.items()}
        jobs.append((q[3], j, [(r[:-1], next(bx for bx, k in ids.items() if k == int(r[-1]))) for r in rows], p['pose']))
    jt = [x[0] for x in jobs]; res = []; done = set()

    def part(z, b, v0, v1, pick):
        x1, y1, x2, y2 = b; w, h = x2 - x1, y2 - y1
        r = z[max(0, int(y1 + v0 * h)):int(math.ceil(y1 + v1 * h)), max(0, int(x1 + .3 * w)):int(math.ceil(x1 + .7 * w))]
        v = r[(r >= .5) & (r <= 4.)]
        if v.size < 30 or v.size < .2 * r.size: return None
        if pick == 'near':
            v = v[v <= np.percentile(v, 25) + .15]
        return float(np.median(v))
    for f in lpd.iter_frames(rd):
        j = min(range(max(0, bisect.bisect_left(jt, f['end']) - 1), min(len(jt), bisect.bisect_left(jt, f['end']) + 1)), key=lambda k: abs(jt[k] - f['end']), default=None)
        if j is None or j in done or abs(jt[j] - f['end']) > .1: continue
        done.add(j); _, dj, rays, pose = jobs[j]; st, z = D[dj][1:]; z = np.repeat(np.repeat(z, st, 0), st, 1)
        for ray, b in rays:
            got = pc.ray_candidates(f['wx'], f['wy'], f['z'], [ray]); cb = pt.clip_box_to_image(b, z.shape)
            if not len(got) or cb is None: continue
            c, s = math.cos(pose['theta']), math.sin(pose['theta']); fwd = (got[0][0] - pose['x']) * c + (got[0][1] - pose['y']) * s
            a, n = (pt.person_measurement(z, b, clip_box=True, depth_mode=m) for m in ('window', 'nearest_mode'))
            res.append((run, float(fwd) - OAK_MOUNT_X, a and float(a['z']), n and float(n['z']), part(z, cb, .45, .75, 'mid'), part(z, cb, .2, .8, 'near')))
    json.dump(res, open(out, 'w'))


report(sys.argv[2]) if sys.argv[1] == '--report' else main(*sys.argv[1:3])
