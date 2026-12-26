"""Front-camera people without depth as lidar rays (X3_FRONT_RAYS): the server's own code on recordings.

    WALK_DATA=<day folder> [WALK_OUT=..] python3 .../front_rays.py RUN OUT.json

Boxes are recomputed as front_camera_fix.py does (recordings 2026-11-20 .. 12-21 have the corner bug), given to
side_person_rays.FrontRays, and every ray is searched in the recorded cloud by person_candidates.ray_candidates
as livox_scan_node does.  Writes
  rows   per tracker frame, the front rows of /livox/person_candidates_side (index of the frame, rows)
  check  boxes that DO have a depth position, searched the same way: where the ray's body is against the depth
  camera the recomputed C3 tracks per tracker frame, so front_rays_report.py can rerun the tracker
"""
import bisect, json, math, os, pathlib, sys
os.environ.setdefault('WALK_RUNS', sys.argv[1])
import numpy as np
import common as C
import c3_live, front_camera_fix as F, side_person_rays as spr, lidar_person_dataset as lpd
from yahboomcar_bringup import person_candidates as pc

RAY_MAX_AGE_S = 0.6           # == livox_scan_node.SIDE_RAY_MAX_AGE_S (that module needs rclpy)


def clock_offset(recs, P):
    """ROS time minus the monotonic clock of c3.ndjson.  The packets come at an even rhythm, so stamps alone fit
    many shifts; the track positions, logged on both sides, are unique."""
    at = {(round(t['x'], 3), round(t['y'], 3)): p['cap'] for p in P for t in p.get('tracks') or []}
    got = [c['state_stamp_s'] - at[k] for r in recs for c in r['camera'] or []
           if (k := (round(c['odom_x'], 3), round(c['odom_y'], 3))) in at]
    if len(got) >= 3:
        o = float(np.median(got))
        return o, float(np.median(np.abs(np.array(got) - o))), 'track positions'
    # nobody seen: both files start within ~2 s, and a packet's age at a tracker frame gives its arrival time
    recv = np.array([p['recv'] for p in P])
    up = np.unique(np.round([r['stamp'] - r['packet_age'] for r in recs if r['packet_age'] is not None], 2))
    cand = np.arange(-2.5, 2.5, .01) + recs[0]['stamp'] - recv[0]
    near = lambda q: np.abs(recv[np.clip(np.searchsorted(recv, q), 1, len(recv) - 1)[:, None] + np.array([-1, 0])] - q[:, None]).min(1)
    err = [np.minimum(near(up - o), .1).mean() for o in cand]
    return float(cand[int(np.argmin(err))]) + .05, float(min(err)), 'packet ages'


def main(run, out):
    rd = pathlib.Path(C.D + run)
    recs = [json.loads(l) for l in open(rd / 'lidar_persons.ndjson') if l.strip()]
    P = [p for p in map(json.loads, open(rd / 'c3/c3.ndjson')) if p.get('k') == 'pkt' and p.get('cap')]
    off, fit, how = clock_offset(recs, P)
    pk = F.camera(run, off, True)[0]
    lx, ly, lz = lpd.livox_xyz_for(rd)
    chain = lambda f: (np.eye(3), np.array([lx, ly, lz])) if f == 'livox_frame' else None
    fr, every, sent = spr.FrontRays(), spr.FrontRays(), []
    D = c3_live.read_depth_log(rd / 'c3/c3_depth.bin'); td = [d[0] for d in D]
    n_box = n_far = 0
    for p, (recv, _, _, t, boxes, _) in zip(P, pk):
        b, placed = [q[0] for q in boxes], [q[1] for q in boxes]
        n_box += len(b); n_far += len(b) - sum(placed)
        j = bisect.bisect_left(td, p['cap']); j = min((q for q in (j - 1, j) if 0 <= q < len(td)), key=lambda q: abs(td[q] - p['cap']))
        dep_img = np.where(D[j][2] > 0, D[j][2], np.nan)
        rows = fr.rows(b, placed, p['intr'], p['pose'], p['cap'], chain, dep_img)
        allr = every.rows(b, [False] * len(b), p['intr'], p['pose'], p['cap'], chain, dep_img)
        meas = {tuple(m['bbox']): m for m in pk[len(sent)][5]}
        ids = {k: v['box'] for k, v in every.ids.tracks.items()}
        th = p['pose']['theta']; dep = {}
        for k, box in ids.items():
            m = meas.get(tuple(box))
            if m:
                dep[k] = (p['pose']['x'] + math.cos(th) * m['fwd'] - math.sin(th) * m['left'],
                          p['pose']['y'] + math.sin(th) * m['fwd'] + math.cos(th) * m['left'], m['z'])
        sent.append((recv, t, rows, allr, dep))
    recv = [s[0] for s in sent]; T = [r['stamp'] for r in recs]
    res = dict(run=run, off=off, fit=fit, how=how, boxes=n_box, no_depth=n_far, rows={}, check=[], camera={})
    for k, now in enumerate(T):
        i = bisect.bisect_right(recv, now) - 1
        res['camera'][k] = [pk[i][1], now - recv[i]] if i >= 0 else [[], None]
    checked = set()
    for f in lpd.iter_frames(rd):
        end = f['end']; i = bisect.bisect_left(T, end)
        k = min((j for j in (i - 1, i) if 0 <= j < len(T)), key=lambda j: abs(T[j] - end))
        j = bisect.bisect_right(recv, end + .05) - 1          # the node hears the packet about when it arrives
        if abs(T[k] - end) > .06 or j < 0:
            continue
        _, t, rows, allr, dep = sent[j]; age = end - t
        cands = np.array([r[:9] for r in recs[k]['candidates']], np.float32).reshape(-1, 9)
        if rows and -.15 <= age <= RAY_MAX_AGE_S:
            r = np.array(rows); found = pc.ray_candidates(f['wx'], f['wy'], f['z'], r[:, :-1], existing=cands)
            if len(found):
                tid = r[found[:, -1].astype(int), -1]
                res['rows'][k] = np.round(np.c_[found[:, :-1], np.zeros(len(found)), tid, np.full(len(found), age)], 3).tolist()
        if j not in checked and dep and allr and abs(age) < .35:
            checked.add(j)
            for q in allr:
                d = dep.get(int(q[-1]))
                if d is None:
                    continue
                got = pc.ray_candidates(f['wx'], f['wy'], f['z'], np.array([q[:-1]]), existing=cands)
                s = lambda x, y: (x - q[0]) * q[3] + (y - q[1]) * q[4]
                res['check'].append(dict(depth=float(s(d[0], d[1])), ray=float(s(got[0][0], got[0][1])) if len(got) else None))
    json.dump(res, open(out, 'w'))
    tilt = fr.tilt_deg(); print(f"{run:26s} tilt {'none' if tilt is None else f'{tilt:+.1f}'} off fit {fit * 1e3:.0f} ms ({how}); boxes {n_box}, without depth {n_far}, frames with a front body {len(res['rows'])}/{len(T)}, checks {len(res['check'])}")


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
