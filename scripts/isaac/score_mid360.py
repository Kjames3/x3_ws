#!/usr/bin/env python3
"""Score Isaac Mid-360 runs against notes/plans/isaac_mid360_test_2026-12-13.md.

    python3 scripts/isaac/score_mid360.py REAL_A_BAG REAL_B_BAG SIM_DIR NAME=stem ...

SIM_DIR holds <stem>.npz and <stem>.json from mid360_isaac.py.  Writes a run
report with the rule-by-rule table and a coverage clip.
"""
import json
import pathlib
import subprocess
import sys

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src/tools/lidar'), str(ROOT / 'src/tools/common')]
import mid360_pattern as mp  # noqa: E402
import run_report as rr  # noqa: E402

PERSON = [(2.31, 326), (3.80, 137), (4.33, 112)]


def raster(frames, k, window=5, w=720, h=124):
    """Azimuth x elevation image of the points in the window ending at frame k."""
    img = np.zeros((h, w), np.uint8)
    for az, el in frames[max(0, k - window + 1):k + 1]:
        x = (((180.0 - az) % 360.0) / 360.0 * w).astype(int) % w
        y = ((54.0 - el) / 62.0 * h).astype(int)
        ok = (y >= 0) & (y < h)
        img[y[ok], x[ok]] = 255
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def clip(path, panels, n=80):
    size = (720, 150 * len(panels) + 22)
    ff = subprocess.Popen(
        ['ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
         '-s', f'{size[0]}x{size[1]}', '-r', '10', '-i', '-', '-c:v', 'libx264',
         '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(path)], stdin=subprocess.PIPE)
    for k in range(n):
        rows = []
        for name, frames in panels:
            bar = np.zeros((26, 720, 3), np.uint8)
            got = len(frames[k][0])
            cv2.putText(bar, f'{name}  t={k / 10:.1f}s  {got} points this frame', (6, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1, cv2.LINE_AA)
            rows += [bar, raster(frames, k)]
        foot = np.zeros((22, 720, 3), np.uint8)
        cv2.putText(foot, 'image = last 0.5 s of azimuth x elevation; black = no return', (6, 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
        ff.stdin.write(np.vstack(rows + [foot]).tobytes())
    ff.stdin.close()
    ff.wait()


def main(argv):
    a_bag, b_bag, sim_dir, *routes = argv
    a, b = mp.load(a_bag), mp.load(b_bag)
    mp.BIN = 0.5
    mask = mp.mask_of(a, b)
    rep = rr.RunReport('isaac_mid360', dataset=sim_dir, model='isaac-sim-5.1.0')
    ref = mp.score(a, b, mask)
    rows = [dict(run='real A vs real B', **ref)]
    rules, panels = [], [('real (held-out recording)', b)]
    for item in routes:
        name, stem = item.split('=')
        d = np.load(f'{sim_dir}/{stem}.npz')
        info = json.load(open(f'{sim_dir}/{stem}.json'))
        n = len(info['counts'])
        empty = (np.zeros(0), np.zeros(0))
        order = np.argsort(d['frame'], kind='stable')
        cut = np.searchsorted(d['frame'][order], np.arange(n + 1))
        frames = [(d['az'][order][cut[i]:cut[i + 1]].astype(float),
                   d['el'][order][cut[i]:cut[i + 1]].astype(float)) if cut[i + 1] > cut[i] else empty
                  for i in range(n)]
        s = mp.score(frames, b, mask)
        counts = np.array(info['counts'])
        inrange = float(((counts >= 16200) & (counts <= 19800)).mean())
        s['returned_per_frame'] = float(np.median(counts))
        rows.append(dict(run=name, **s, frames_in_range=inrange, empty_frames=int((counts == 0).sum())))
        box = np.median(np.array(info['box']), axis=0)
        err = [box[i] / real - 1 for i, (_, real) in enumerate(PERSON)]
        passed = dict(
            r1_points_per_frame=inrange >= 0.99,
            r2_elevation=s['el_tvd'] <= 0.04,
            r3_coverage=s['max_cov_gap'] <= 0.02,
            r4_600_frames=n >= 600 and int((counts == 0).sum()) == 0,
            r5_person=bool(max(np.abs(err)) <= 0.25))
        rules.append(dict(
            run=name, **{k: 'pass' if v else 'FAIL' for k, v in passed.items()},
            overall='pass' if all(passed.values()) else 'FAIL',
            box_points=' / '.join(f'{v:.0f}' for v in box),
            real_person_points=' / '.join(str(r) for _, r in PERSON)))
        panels.append((name, frames))
    rep.write_table('scores', rows)
    rep.write_table('rules', rules)

    def draw(ax):
        for name, frames in panels:
            cov = mp.coverage(frames, mask)
            ax.plot([w / 10 for w in cov], [100 * v for v in cov.values()], marker='o', label=name)
        ax.set_xscale('log')
        ax.set_xlabel('accumulation time (s)')
        ax.set_ylabel('directions covered (%, 0.5 deg cells)')
        ax.legend()
        ax.grid(True, alpha=0.3)
    rep.save_plot('coverage', draw)
    clip(rep.dir / 'coverage_compare.mp4', panels)
    rep.finish(rule='notes/plans/isaac_mid360_test_2026-12-13.md')
    print(rep.dir)
    for f in ('scores.md', 'rules.md'):
        print((rep.dir / f).read_text())


if __name__ == '__main__':
    main(sys.argv[1:])
