#!/usr/bin/env python3
"""Score the CBF vs ORCA replay with social-navigation metrics (tables, plots, clips).

Runs orca_cbf_compare's closed loop on each bag, scores the recorded robot and
every simulated controller with social_metrics, and writes a run report under
artifacts/runs/: metrics per run and controller, a summary, the replay plots and
one top-down H.264 clip per run.

  source /opt/ros/humble/setup.bash && source install/setup.bash
  python3 src/tools/nav/social_score.py artifacts/cbf-2026-10-1*/walk-*

The people are the robot's own tracker output, not ground truth.
"""
import sys as _sys
from pathlib import Path as _Path
_SRC = _Path(__file__).resolve().parents[2]
for _p in (_SRC, _SRC / 'tools' / 'common', _SRC / 'tools' / 'nav'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import argparse
import logging
import math
import shutil
import subprocess

import numpy as np

import birdseye
import orca_cbf_compare as occ
import run_report as rr
import social_metrics as sm

ROBOT_RADIUS = float(np.hypot(*occ._HALF))      # half diagonal of the replay's CBF outline
COLOURS = {'recorded': (255, 255, 255), 'cbf': (0, 220, 0), 'orca': (0, 165, 255),
           'orca-recip': (255, 0, 255)}          # BGR
PERSON_STALE_DRAW_S = occ.PED_STALE_S


def people_at(run, t):
    """(M, 2) tracked people in the odom frame at time t (empty when the message is stale)."""
    j = int(np.searchsorted(run['ped_t'], t, side='right')) - 1
    if j < 0 or t - run['ped_t'][j] > occ.PED_STALE_S:
        return np.zeros((0, 2))
    return np.array([p for _, p, _ in run['wped'][j][1]], float).reshape(-1, 2)


def score_run(run, tracks):
    """Rows of metrics for one run, plus the shared per-tick data for the clip."""
    n = min(len(tr) for tr in tracks.values())
    t = occ.span(run)[0] + tracks['recorded'][:n, 0]
    yaw = np.array([occ.pose_at(run['odom'], x)[2] for x in t])
    people = [people_at(run, x) for x in t]
    rows = []
    for name, tr in tracks.items():
        s = sm.score(tr[:n, 1:3], tr[:n, 3:5], yaw, people, 1.0 / occ.TICK_HZ, ROBOT_RADIUS)
        rows.append(dict(run=run['name'], controller=name, **s))
    return rows, dict(t=t, yaw=yaw, people=people)


def write_clip(path, run, tracks, data, size=800, fps=10):
    """Top-down odom view: every controller's robot, the tracked people and their zone rings."""
    import cv2
    step = max(int(round(occ.TICK_HZ / fps)), 1)
    idx = range(0, len(data['t']), step)
    pts = [tr[i, 1:3] for tr in tracks.values() for i in idx]
    pts += [p for i in idx for p in data['people'][i]
            if np.hypot(*(p - tracks['recorded'][i, 1:3])) < 5.0]
    view = birdseye.WorldView([dict(origin=None, cands=[(p[0], p[1]) for p in pts], camera=[], tracks=[])],
                              size=size, margin_m=1.0, min_span_m=4.0)
    ff = subprocess.Popen(
        ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{size}x{size}',
         '-r', str(fps), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '24',
         '-movflags', '+faststart', str(path)], stdin=subprocess.PIPE)
    scan_t = run['scan_t']
    r_px = max(int(round(ROBOT_RADIUS * view.px_per_m)), 3)
    for i in idx:
        t = data['t'][i]
        img = np.full((size, size, 3), 30, np.uint8)
        k = int(np.searchsorted(scan_t, t, side='right')) - 1
        if k >= 0:
            for p in run['wscans'][k][1]:
                c = view.to_px(*p)
                if 0 <= c[0] < size and 0 <= c[1] < size:
                    cv2.circle(img, c, 1, (130, 130, 130), -1)
        for p in data['people'][i]:
            c = view.to_px(*p)
            cv2.circle(img, c, int(sm.PERSON_RADIUS * view.px_per_m), (255, 160, 0), -1, cv2.LINE_AA)
            # a robot CENTRE inside a ring is inside that zone
            for edge, col in ((0.45, (60, 60, 200)), (1.2, (60, 130, 160))):
                cv2.circle(img, c, int((edge + ROBOT_RADIUS + sm.PERSON_RADIUS) * view.px_per_m),
                           col, 1, cv2.LINE_AA)
        hud = [(run['name'], (255, 255, 255)), (f"t = {t - data['t'][0]:5.1f} s", (255, 255, 255))]
        for name, tr in tracks.items():
            col = COLOURS.get(name, (200, 200, 200))
            trail = [view.to_px(*tr[j, 1:3]) for j in range(max(0, i - int(3 * occ.TICK_HZ)), i + 1, step)]
            for a, b in zip(trail, trail[1:]):
                cv2.line(img, a, b, col, 1, cv2.LINE_AA)
            c = view.to_px(*tr[i, 1:3])
            cv2.circle(img, c, r_px, col, 2, cv2.LINE_AA)
            yaw = data['yaw'][i]
            nose = tr[i, 1:3] + ROBOT_RADIUS * np.array([math.cos(yaw), math.sin(yaw)])
            cv2.line(img, c, view.to_px(*nose), col, 2, cv2.LINE_AA)
            gap = sm.closest_gap(tr[i:i + 1, 1:3], [data['people'][i]], ROBOT_RADIUS)[0]
            hud.append((f"{name}: {'no person' if np.isnan(gap) else f'gap {gap:.2f} m'}", col))
        hud += [('blue disc = tracked person, grey = lidar', (180, 180, 180)),
                ('robot centre inside red ring = gap < 0.45 m', (180, 180, 180)),
                ('inside amber ring = gap < 1.2 m', (180, 180, 180))]
        cv2.rectangle(img, (0, 0), (350, 18 * len(hud) + 8), (0, 0, 0), -1)
        for n, (line, col) in enumerate(hud):
            cv2.putText(img, line, (6, 17 + 18 * n), cv2.FONT_HERSHEY_SIMPLEX, 0.47, col, 1, cv2.LINE_AA)
        ff.stdin.write(img.tobytes())
    ff.stdin.close()
    if ff.wait():
        raise RuntimeError(f'ffmpeg failed on {path}')
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('runs', nargs='+', help='run dirs (containing bag/) or .db3 files')
    ap.add_argument('--delay', type=float, default=0.1)
    ap.add_argument('--accel', type=float, default=1.0)
    ap.add_argument('--no-clips', action='store_true')
    a = ap.parse_args()
    logging.getLogger('cbf_filter').setLevel(logging.ERROR)
    if not a.no_clips and not shutil.which('ffmpeg'):
        ap.error('ffmpeg not found (or use --no-clips)')
    controllers = [occ.CBFController(), occ.ORCAController(1.0, name='orca'),
                   occ.ORCAController(0.5, name='orca-recip')]
    rep = rr.RunReport('social_score', dataset=', '.join(a.runs))
    rows, nominals = [], {}
    for p in a.runs:
        run = occ.load_run(p)
        if len(run['scans']) < 2 or len(run['odom']) < 2:
            print(f"{run['name']}: no scan or odom data, skipped")
            continue
        res, ol, tracks = occ.compare(run, controllers, a.delay, a.accel, False)
        run_rows, data = score_run(run, tracks)
        for r in run_rows:      # the replay's own check: rectangle outline, person radius 0.25
            r['min_outline_clearance_m'] = res['closed_loop'][r['controller']]['min_person_clearance']
        rows += run_rows
        nominals[run['name']] = res['nominal']
        occ.plot(res, ol, tracks, rep.dir)
        if not a.no_clips:
            write_clip(rep.dir / f"{run['name']}.mp4", run, tracks, data)
        print(f"{run['name']}: {res['duration']:.0f} s, person tracked {run_rows[0]['observed_s']:.0f} s")
    if not rows:
        raise SystemExit('nothing scored')
    summary = sm.summarize(rows)
    for r in summary:
        r['min_outline_clearance_m'] = min((x['min_outline_clearance_m'] for x in rows
                                            if x['controller'] == r['controller']
                                            and x['min_outline_clearance_m'] is not None), default=None)
    rep.write_table('metrics_by_run', rows)
    rep.write_table('summary', summary)
    rep.finish(conventions='gap and contacts treat robot and person as discs (gap < 0.02 m = contact); '
                           'min_outline_clearance_m uses the rectangular outline and a 0.25 m person',
               robot_radius_m=round(ROBOT_RADIUS, 3), person_radius_m=sm.PERSON_RADIUS,
               nominal=nominals, delay_s=a.delay, accel=a.accel)
    print((rep.dir / 'summary.md').read_text())
    print(rep.dir)


if __name__ == '__main__':
    main()
