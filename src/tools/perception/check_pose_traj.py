#!/usr/bin/env python3
"""Payload check of a record_pose_traj.sh run. Exit 1 if it is not usable.

    python3 src/tools/perception/check_pose_traj.py RUN_DIR

Also lists, per camera, how often it reported a person while the live lidar tracker had a moving one in its
view.  A low share suggests a blocked or badly aimed view; it is a LOOK note, not a failure.
"""
import bisect
import collections
import glob
import hashlib
import json
import math
import pathlib
import sqlite3
import sys

import cv2
import numpy as np

MIN_FPS = {'front': 10, 'left': 10, 'right': 10, 'rear': 7}
MAX_GAP_S, MAX_REPEAT, MAX_AGE_P95_S = 0.5, 0.05, 0.4
# camera -> (yaw in the robot frame, half field checked), degrees
VIEWS = {'front': (0, 15), 'left': (90, 40), 'right': (-90, 40), 'rear': (180, 30)}   # front: portrait, 38 deg wide
VIEW_RANGE_M = (1.5, 5.0)
MOVED_M_PER_S = 0.3        # only moving tracks: fixed clutter scored as a person must not count
MIN_IN_VIEW, MIN_SEEN = 30, 0.3
MATCH_DEG = 12


def check_cams(d, problems):
    idx = d / 'frames.ndjson'
    rows = collections.defaultdict(list)
    if idx.exists():
        for line in idx.read_text().splitlines():
            r = json.loads(line)
            rows[r['role']].append(r)
    span = None
    for role, need in MIN_FPS.items():
        rs = rows.get(role, [])
        if len(rs) < 10:
            problems.append(f'{role}: {len(rs)} frames')
            continue
        data = (d / f'{role}.mjpg').read_bytes()
        t = np.array([r['stamp'] for r in rs])
        dt = np.diff([r['t_mono'] for r in rs])
        fps = len(dt) / max(dt.sum(), 1e-9)
        age = np.percentile([r['saved_mono'] - r['t_mono'] for r in rs], 95)
        blobs = [data[r['offset']:r['offset'] + r['len']] for r in rs]
        repeat = 1 - len({hashlib.md5(b).digest() for b in blobs}) / len(rs)
        bad = sum(1 for b, r in zip(blobs, rs) if len(b) != r['len']
                  or b[:2] != b'\xff\xd8' or b[-2:] != b'\xff\xd9')
        means = []
        for i in np.linspace(0, len(rs) - 1, 20).astype(int):
            im = cv2.imdecode(np.frombuffer(blobs[i], np.uint8), 0) if blobs[i] else None
            if im is None or [im.shape[1], im.shape[0]] != rs[i]['wh']:
                bad += 1
            else:
                means.append(im.mean())
        mean = np.median(means) if means else 0
        print(f"{role:6s} {len(rs):5d} frames {fps:5.1f} fps  gap max {dt.max():.2f} s  repeated {repeat:.0%}"
              f"  age p95 {age * 1e3:.0f} ms  brightness {mean:.0f}  {len(data) / 1e6:.0f} MB  {rs[0]['wh']}")
        for cond, msg in ((fps < need, f'{fps:.1f} fps, need {need}'), (dt.max() > MAX_GAP_S, f'gap of {dt.max():.2f} s'),
                          (dt.min() <= 0, 'timestamps go backwards'), (repeat > MAX_REPEAT, f'{repeat:.0%} repeated frames'),
                          (age > MAX_AGE_P95_S or age < 0, f'age p95 {age:.2f} s'), (bad > 0, f'{bad} unreadable frames'),
                          (not 10 < mean < 245, f'image too dark or bright ({mean:.0f})')):
            if cond:
                problems.append(f'{role}: {msg}')
        s = (t[0], t[-1])
        span = s if span is None else (max(span[0], s[0]), min(span[1], s[1]))
    return span


def check_bag(d, span, problems):
    need = {'/livox/lidar': (8, 0.5), '/odom': (10, 0.5), '/livox/person_candidates': (8, 0.5)}
    times = collections.defaultdict(list)
    for db in sorted(glob.glob(str(d / '*.db3'))):
        c = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
        for name, ts in c.execute('select t.name, m.timestamp from messages m join topics t on t.id = m.topic_id'
                                  ' where t.name in (?,?,?,?) order by m.timestamp', (*need, '/tf_static')):
            times[name].append(ts * 1e-9)
        c.close()
    for name, (hz, gap) in need.items():
        t = np.array(times.get(name, []))
        if len(t) < 10:
            problems.append(f'bag {name}: {len(t)} messages')
            continue
        dt = np.diff(t)
        print(f'{name:26s} {len(t):6d} msgs {len(dt) / dt.sum():5.1f} Hz  gap max {dt.max():.2f} s')
        if len(dt) / dt.sum() < hz or dt.max() > gap:
            problems.append(f'bag {name}: {len(dt) / dt.sum():.1f} Hz, gap {dt.max():.2f} s')
        if span and (t[0] > span[0] + 1 or t[-1] < span[1] - 1):
            problems.append(f'bag {name} does not cover the camera frames')
    if not times.get('/tf_static'):
        problems.append('bag /tf_static: no camera poses')


def front_boxes(packets, clock):
    """C3 person boxes -> [(ros time, bearing deg in the robot frame)].  clock: ros time - monotonic."""
    out = []
    for r in packets:
        if r.get('k') != 'pkt':
            continue
        fx, cx = r['intr'][0], r['intr'][2]
        out += [(r['cap'] + clock, math.degrees(math.atan2(cx - 0.5 * (b[0] + b[2]), fx))) for b in r['raw']
                if b[4] >= 0.35]
    return out


def view_shares(lidar, side, front=()):
    """{camera: (frames with a moving lidar person in its view, share of those the camera reported)}.

    lidar: lidar_persons.ndjson records; side: side_rays.ndjson records (they also give the robot pose);
    front: front_boxes()."""
    if not side:
        return {}
    pose = side[len(side) // 2]['pose']
    def bearing(x, y):
        return math.degrees(math.atan2(y - pose['y'], x - pose['x']) - pose['theta'])
    def apart(a, b):
        return abs((a - b + 180) % 360 - 180)
    seen = collections.defaultdict(list)             # camera -> [(time, bearing)]
    for r in side:
        for q in r.get('rays') or []:
            seen[r['cam']].append((r['stamp'], math.degrees(math.atan2(q['uy'], q['ux']) - pose['theta'])))
    seen['front'] = list(front)
    for v in seen.values():
        v.sort()
    history = collections.defaultdict(collections.deque)
    n, hit = collections.Counter(), collections.Counter()
    for r in lidar:
        now = r['stamp']
        for x in r.get('results') or []:
            if not x.get('confirmed', True):
                continue
            h = history[x['id']]
            h.append((now, x['odom_x'], x['odom_y']))
            while now - h[0][0] > 1.0:
                h.popleft()
            if math.hypot(x['odom_x'] - h[0][1], x['odom_y'] - h[0][2]) < MOVED_M_PER_S:
                continue
            d = math.hypot(x['odom_x'] - pose['x'], x['odom_y'] - pose['y'])
            if not VIEW_RANGE_M[0] <= d <= VIEW_RANGE_M[1]:
                continue
            b = bearing(x['odom_x'], x['odom_y'])
            for cam, (yaw, half) in VIEWS.items():
                if apart(b, yaw) <= half:
                    n[cam] += 1
                    times = seen[cam]
                    lo, hi = bisect.bisect_left(times, (now - 0.4,)), bisect.bisect_right(times, (now + 0.4,))
                    hit[cam] += any(apart(b, a) <= MATCH_DEG for _, a in times[lo:hi])
    return {cam: (n[cam], hit[cam] / n[cam] if n[cam] else 0.0) for cam in VIEWS}


def check_views(d):
    def rows(f):
        return [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.exists() else []
    frames = rows(d / 'cams/frames.ndjson')
    packets = rows(d / 'c3/c3.ndjson') if frames else []
    front = front_boxes(packets, frames[0]['stamp'] - frames[0]['t_mono']) if packets else []
    shares = view_shares(rows(d / 'lidar_persons.ndjson'), rows(d / 'side/side_rays.ndjson'), front)
    for cam, (n, share) in shares.items():
        if cam == 'front' and not front:
            print('view front  not tested: no C3 log')
        elif n < MIN_IN_VIEW:
            print(f'view {cam:6} not tested: a moving lidar person was in it for only {n} frames')
        elif share < MIN_SEEN:
            print(f'  LOOK {cam}: reported a person in only {share:.0%} of {n} frames with one in view: '
                  'blocked or mis-aimed?')
        else:
            print(f'view {cam:6} reported a person in {share:.0%} of {n} frames with one in view')


def main(run):
    run, problems = pathlib.Path(run), []
    span = check_cams(run / 'cams', problems)
    check_bag(run / 'bag', span, problems)
    for f in ('lidar_persons.ndjson', 'cues.ndjson', 'meta.json'):
        if not (run / f).exists() or not (run / f).stat().st_size:
            problems.append(f'{f} missing or empty')
    p = run / 'lidar_persons.ndjson'
    if p.exists():
        n = sum(1 for _ in p.open())
        print(f'tracker frames: {n}')
    if not (run / 'side/side_rays.ndjson').exists():
        print('note: no side/side_rays.ndjson (X3_SIDE_PERSONS off?)')
    else:
        try:                          # advisory only: it must never hide the USABLE line
            check_views(run)
        except Exception as e:
            print(f'view note skipped: {type(e).__name__}: {e}')
    print('\n'.join('  PROBLEM ' + p for p in problems) if problems else 'OK')
    print(f"{'NOT USABLE' if problems else 'USABLE'}: {run}")
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1]))
