#!/usr/bin/env python3
"""Payload check of a record_pose_traj.sh run. Exit 1 if it is not usable.

    python3 src/tools/perception/check_pose_traj.py RUN_DIR
"""
import collections
import glob
import hashlib
import json
import pathlib
import sqlite3
import sys

import cv2
import numpy as np

MIN_FPS = {'front': 10, 'left': 10, 'right': 10, 'rear': 7}
MAX_GAP_S, MAX_REPEAT, MAX_AGE_P95_S = 0.5, 0.05, 0.4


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
    print('\n'.join('  PROBLEM ' + p for p in problems) if problems else 'OK')
    print(f"{'NOT USABLE' if problems else 'USABLE'}: {run}")
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1]))
