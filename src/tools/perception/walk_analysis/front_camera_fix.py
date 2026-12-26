"""What the yolo26n corner-box fix changes for the front camera, on recorded walks.

    WALK_DATA=<day> [WALK_OUT=..] [WALK_RUNS=..] python3 .../front_camera_fix.py OUT.json

Recomputes the front camera's people from the recorded detector output and depth with the server's own
placement code, then restarts the lidar tracker once a second as range_quality.py does.  Arms:
  live    the camera rows as recorded          old    recomputed with the boxes as they were read (must match live)
  fixed   boxes read as corners                fixed+ray   also a direction-only anchor for boxes without depth,
          put on the lidar cluster nearest that direction, like the side cameras (NOT in the server: an estimate)
"""
import bisect, json, math, sys
import numpy as np
import common as C
import c3_live, c3_person_tracker as pt, lidar_person_tracker as lpt, oakd_driver
import range_quality as Q, walker as W

RAY_M = 0.4


def corners(b):
    return [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1], b[4]]


def camera(run, off, fixed, mode='window'):
    """Per packet: arrival time (ROS), rows for the tracker, unplaced directions (odom), placed boxes, lidar-free z."""
    P = [p for p in map(json.loads, open(f'{C.D}{run}/c3/c3.ndjson')) if p.get('k') == 'pkt' and p.get('cap')]
    D = c3_live.read_depth_log(f'{C.D}{run}/c3/c3_depth.bin'); td = [d[0] for d in D]
    tr = pt.KalmanTracker(dict(c3_live.ARM_C_CONFIG)); c3 = object.__new__(c3_live.C3Live); out = []
    mx = next((m['fwd'] - m['z'] for p in P for m in p['meas']), oakd_driver.OAK_MOUNT_X)
    c3.mount_x, c3.tracker, c3.clip_box, c3.depth_mode, c3._meas_log = mx, tr, True, mode, []
    for p in P:
        raw = [corners(b) if fixed else b for b in p['raw'] if b[4] >= p['nn_conf']]
        if raw:
            a = np.array(raw, np.float32); keep = oakd_driver._nms(a[:, :4], a[:, 4], p['nn_iou']); raw = [raw[i] for i in keep]
        i = bisect.bisect_left(td, p['depth_t'] or p['cap']); j = min((k for k in (i - 1, i) if 0 <= k < len(td)), key=lambda k: abs(td[k] - (p['depth_t'] or p['cap'])))
        step, dep = D[j][1], D[j][2]; full = np.repeat(np.repeat(dep, step, 0), step, 1)
        dets = [dict(label='person', bbox=[int(v) for v in b[:4]]) for b in raw]; c3._meas_log = []
        rows = c3._measurements(dets, full, p['intr'], p['pose'], None); t = p['cap']
        tracks = c3._to_local(tr.update(t, rows), p['pose'], state_stamp_s=t + off)
        placed = {tuple(m['bbox']) for m in c3._meas_log}; fx, cx = p['intr'][0], p['intr'][2]; th = p['pose']['theta']
        rays = [(p['pose']['x'] + mx * math.cos(th), p['pose']['y'] + mx * math.sin(th), th + math.atan2(cx - (b[0] + b[2]) / 2, fx))
                for b in raw if tuple(int(v) for v in b[:4]) not in placed]
        out.append((p['recv'] + off, tracks, rays, t + off, [(d['bbox'], tuple(d['bbox']) in placed) for d in dets], c3._meas_log))
    return out, mx, fx, cx


def run(name):
    w = W.walker(name); T, L, o = w['T'], w['L'], np.asarray(w['o']); B = C.rot(w['th'])
    F = json.loads(open(f'{C.D}{name}/cams/frames.ndjson').readline()); off = F['stamp'] - F['t_mono']
    p, v = Q.reference(T, w['xy']); raw = w['xy'] @ B.T + o; rng = np.hypot(*w['xy'].T)
    cams = {'old': camera(name, off, False), 'fixed': camera(name, off, True)}; mx, fx, cx = cams['fixed'][1:]
    az = np.degrees(np.arctan2(w['xy'][:, 1], w['xy'][:, 0] - mx)); res = dict(run=name, place=[], find=[])
    for arm in ('old', 'fixed'):
        for _, _, _, t, boxes, meas in cams[arm][0]:
            k = int(np.argmin(np.abs(T - t)))
            if abs(T[k] - t) > .08 or np.isnan(rng[k]) or abs(az[k]) > 15:
                continue
            u = cx - fx * math.tan(math.radians(az[k])); good = [m for m in meas if abs(m['u'] - u) < 60]
            e = min((math.hypot(m['fwd'] - w['xy'][k, 0], m['left'] - w['xy'][k, 1]) for m in meas), default=None)
            res['place'].append(dict(arm=arm, r=float(rng[k]), box=bool(boxes), placed=bool(meas), err=e, good=bool(good)))
    feeds = {'live': Q.Feed(L, o)}
    for arm in ('old', 'fixed', 'fixed+ray'):
        f = Q.Feed(L, o); pk = cams[arm.split('+')[0]][0]; ta = [q[0] for q in pk]; new = []
        for now, c, _, _, org, side in f.rows:
            i = bisect.bisect_right(ta, now) - 1
            if i < 0:
                new.append((now, c, [], math.inf, org, side)); continue
            side = list(side or [])
            if 'ray' in arm:
                for n, (x, y, a) in enumerate(pk[i][2]):
                    d = [(abs(-(q['x'] - x) * math.sin(a) + (q['y'] - y) * math.cos(a)), q) for q in c
                         if .3 < (q['x'] - x) * math.cos(a) + (q['y'] - y) * math.sin(a) < 9]
                    d = min(d, key=lambda z: z[0], default=(9, None))
                    if d[0] < RAY_M:
                        side.append(dict(id=f'front:{n}', x=d[1]['x'], y=d[1]['y'], last_seen=pk[i][3]))
            new.append((now, c, pk[i][1], now - ta[i], org, side or None))
        f.rows = new; feeds[arm] = f
    for k0 in range(0, len(T) - int(Q.FIND_S * 11), 5):
        if np.isnan(rng[k0]) or np.isnan(p[k0, 0]) or abs(az[k0]) > 15:
            continue
        row = dict(r=float(rng[k0]))
        for arm, f in feeds.items():
            tr, row[arm] = lpt.LidarPersonTracker(), None
            for k in range(k0, len(T)):
                if T[k] - T[k0] > Q.FIND_S:
                    break
                hit = f.step(tr, k)
                if not np.isnan(rng[k]) and Q.nearest(hit, raw[k]):
                    row[arm] = float(T[k] - T[k0]); break
        res['find'].append(row)
    return res


if __name__ == '__main__':
    json.dump([run(r) for r in C.RUNS], open(sys.argv[1], 'w'))
