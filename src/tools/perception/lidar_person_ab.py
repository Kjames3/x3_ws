#!/usr/bin/env python3
"""Score lidar-person CBF feed runs (on vs off) recorded by scripts/record_person_lidar.sh.

    python3 src/tools/perception/lidar_person_ab.py artifacts/person-lidar-<date>/idle-on-r2 ...

Per run (arm from cbf_feed.txt), using the lidar tracker's own tracks as the reference for
where the person was -- they are recorded in both arms, because the tracker always runs:

  * approaching:  person within APPROACH_R_M and closing faster than CLOSING_MPS, split by
                  whether the camera (C3) saw them; for each, how much of that time the
                  robot was retreating (> RETREAT_MPS away from them) and how fast.
  * false moves:  seconds the robot moved with no tracked person within ALONE_R_M.
  * footprint:    /people/obstacles points inside the robot outline (should be 0; the
                  2026-10-30 pose bug put 26-60 there and aborted a Nav2 goal).
  * max |vy|:     the largest sideways command on /cmd_vel_safe.

The robot pose is read from /odom in the bag, the frame the tracker works in.  Reads the
bag's sqlite directly (no ROS needed).  One run is a handful of seconds of close approach:
compare arms over several runs each, not single runs.
"""
import argparse
import json
import math
import pathlib
import sqlite3
import struct

import numpy as np

APPROACH_R_M = 1.2
CLOSING_MPS = 0.2
RETREAT_MPS = 0.05
ALONE_R_M = 1.5
MOVING_MPS = 0.03
FOOTPRINT = (-0.18, 0.21, -0.16, 0.16)    # people_buffer.ROBOT_KEEPOUT


def _align(o, a):
    return ((o - 4 + a - 1) // a) * a + 4      # CDR alignment counts from after the 4-byte header


def _odom(d):
    o = 12
    n = struct.unpack_from('<I', d, o)[0]
    o = _align(o + 4 + n, 4)
    n = struct.unpack_from('<I', d, o)[0]
    o = _align(o + 4 + n, 8)
    x, y, _, qx, qy, qz, qw = struct.unpack_from('<7d', d, o)
    return x, y, math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))


def _cloud_xyz(d):
    o = 12
    n = struct.unpack_from('<I', d, o)[0]
    o = _align(o + 4 + n, 4) + 8
    nf = struct.unpack_from('<I', d, o)[0]
    o += 4
    for _ in range(nf):
        n = struct.unpack_from('<I', d, o)[0]
        o = _align(o + 4 + n, 4) + 5
        o = _align(o, 4) + 4
    o = _align(o + 1, 4)
    step = struct.unpack_from('<I', d, o)[0]
    o += 8
    n = struct.unpack_from('<I', d, o)[0]
    return np.frombuffer(d[o + 4:o + 4 + n], dtype='<f4').reshape(-1, step // 4)[:, :3]


def _series(db, tid, name, parse):
    if name not in tid:
        return []
    return [(ts / 1e9, parse(d)) for ts, d in
            db.execute('select timestamp, data from messages where topic_id=? order by timestamp',
                       (tid[name],))]


def _at(series, stamps, t):
    i = int(np.searchsorted(stamps, t))
    return series[min(max(i - 1, 0), len(series) - 1)][1]


def score(run):
    run = pathlib.Path(run)
    db = sqlite3.connect(str(run / 'bag' / 'bag_0.db3'))
    tid = {n: i for i, n in db.execute('select id, name from topics')}
    odo = _series(db, tid, '/odom', _odom)
    safe = _series(db, tid, '/cmd_vel_safe', lambda d: struct.unpack_from('<6d', d, 4))
    o_ts = np.array([t for t, _ in odo])
    s_ts = np.array([t for t, _ in safe])
    frames = [json.loads(l) for l in open(run / 'lidar_persons.ndjson') if l.strip()]
    rows = []
    for rec in frames:
        t = rec['stamp']
        px, py, pa = _at(odo, o_ts, t)
        c, s = math.cos(pa), math.sin(pa)
        best = None
        for x in rec['results']:
            if not x['confirmed'] or x['lidar_age_s'] > 0:
                continue
            dx, dy = x['odom_x'] - px, x['odom_y'] - py
            f, l = c * dx + s * dy, -s * dx + c * dy
            r = math.hypot(f, l)
            vx = c * x['odom_vx'] + s * x['odom_vy']
            vy = -s * x['odom_vx'] + c * x['odom_vy']
            closing = -(vx * f + vy * l) / max(r, 1e-3)
            if best is None or r < best[0]:
                best = (r, f, l, closing)
        cam = any(x.get('measured') is not False
                  and t - (x['state_stamp_s'] - x['obs_age_s']) <= 0.65 for x in rec['camera'])
        rows.append((best, cam, _at(safe, s_ts, t) if safe else (0.0,) * 6))

    def away(b, v):
        return -(v[0] * b[1] + v[1] * b[2]) / max(b[0], 1e-3)

    out = {'run': run.name, 'frames': len(rows)}
    try:
        out['arm'] = (run / 'cbf_feed.txt').read_text().strip()
    except OSError:
        out['arm'] = '?'
    for key, want_cam in (('blind', False), ('seen', True)):
        sel = [away(b, v) for b, cam, v in rows
               if b and b[0] < APPROACH_R_M and b[3] > CLOSING_MPS and cam == want_cam]
        a = np.array(sel)
        out[key] = (len(sel), float(np.mean(a > RETREAT_MPS)) if len(a) else None,
                    float(a.mean()) if len(a) else None)
    moving = [b for b, _, v in rows if abs(v[0]) + abs(v[1]) > MOVING_MPS]
    out['moving'] = len(moving)
    out['alone'] = sum(1 for b in moving if b is None or b[0] > ALONE_R_M)
    x0, x1, y0, y1 = FOOTPRINT
    out['footprint'] = sum(int(((p[:, 0] > x0) & (p[:, 0] < x1) & (p[:, 1] > y0) & (p[:, 1] < y1)).sum())
                           for _, p in _series(db, tid, '/people/obstacles', _cloud_xyz))
    out['max_vy'] = max((abs(v[1]) for _, v in safe), default=0.0)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', nargs='+', help='run directories from record_person_lidar.sh')
    args = ap.parse_args()
    hz = 10.0      # tracker frames per second
    arms = {}
    print(f"{'run':16s} {'arm':4s} | {'approach, camera blind':30s} | {'approach, camera sees':30s} | moving  alone | footprint pts  max|vy|")
    for r in args.runs:
        s = score(r)
        arms.setdefault(s['arm'], []).append(s)

        def cell(v):
            n, frac, mean = v
            return f"{n / hz:4.1f}s retreat {frac * 100:3.0f}% {mean:+.2f} m/s" if n else f"{'-':30s}"
        print(f"{s['run']:16s} {s['arm']:4s} | {cell(s['blind']):30s} | {cell(s['seen']):30s} | "
              f"{s['moving'] / hz:5.1f}s {s['alone'] / hz:5.1f}s | {s['footprint']:13d}  {s['max_vy']:.2f}")
    if len(arms) > 1:
        print('\npooled by arm (frame-weighted):')
        for arm, ss in sorted(arms.items()):
            for key in ('blind', 'seen'):
                n = sum(s[key][0] for s in ss)
                frac = sum(s[key][0] * (s[key][1] or 0) for s in ss) / n if n else float('nan')
                print(f"  feed {arm}: approach, camera {key:5s} {n / hz:5.1f}s, robot retreating {frac * 100:4.0f}%")


if __name__ == '__main__':
    main()
