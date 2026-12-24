#!/usr/bin/env python3
"""Compare Nav2 settings that drove the same goals with twin_nav.sh, pairing runs by seed.

python3 compare_nav.py MAP_YAML RUN_DIR NAME_A NAME_B      (files RUN_DIR/NAME_s<seed>.json and .npz)
"""
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

HALF = (.32, .30)


def measure(f, dist, org, res):
    d = json.loads(f.read_text())
    L = np.load(f.with_suffix('.npz'))['log']
    t, p, v, wz = L[:, 0], L[:, 1:4], L[:, 4:6], L[:, 6]
    sp = np.hypot(*v.T)
    go = sp > .08
    off = np.degrees(np.arctan2(abs(v[:, 1]), v[:, 0]))
    e = np.array([(sx * HALF[0] * a, sy * HALF[1] * b) for sx in (1, -1) for sy in (1, -1) for a, b in ((1, 1), (.5, 1), (0, 1), (1, .5), (1, 0))])
    c, s = np.cos(p[:, 2])[:, None], np.sin(p[:, 2])[:, None]
    k = np.floor((np.stack([p[:, :1] + c * e[:, 0] - s * e[:, 1], p[:, 1:2] + s * e[:, 0] + c * e[:, 1]], -1) - org) / res).astype(int)
    k = np.clip(k, 0, np.array(dist.shape)[::-1] - 1)
    gap = dist[k[..., 1], k[..., 0]].min(1)[go]
    leg = d['legs']
    return dict(goals_reached=sum(x['ok'] for x in leg), goals=len(leg), time_s=sum(x['seconds'] for x in leg), driven_m=sum(x['driven_m'] for x in leg),
                speed=float(sp[go].mean()), over_20deg_pct=float((off[go] > 20).mean() * 100), over_30deg_pct=float((off[go] > 30).mean() * 100), nose_off_deg_p50=float(np.median(off[go])), nose_off_deg_p95=float(np.percentile(off[go], 95)),
                turned_deg=float(np.degrees(np.abs(np.diff(np.unwrap(p[:, 2]))).sum())), gap_p5_cm=float(np.percentile(gap, 5) * 100),
                stopped_s=sum(x['stopped_s'] for x in leg), touching_s=sum(x['touching_s'] for x in leg), recoveries=sum(x['recoveries'] for x in leg),
                end_error_cm=float(np.mean([x['end_error_m'] for x in leg]) * 100), localization_cm=float(np.median([x['localization_median_cm'] for x in leg])),
                localization_max_cm=max(x['localization_max_cm'] for x in leg), lidar_ms=d['lidar_ms_p50_p95'][0])


def main():
    m, run, A, B = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
    y = m.read_text()
    res = float(re.search(r'resolution:\s*(\S+)', y).group(1))
    org = np.array([float(v) for v in re.search(r'origin:\s*\[(.*?),(.*?),', y).groups()])
    img = cv2.imread(str(m.parent / re.search(r'image:\s*(\S+)', y).group(1)), 0)[::-1]
    dist = cv2.distanceTransform((img > 60).astype(np.uint8), cv2.DIST_L2, 5) * res
    R = {}
    for n in (A, B):
        for f in run.glob(f'{n}_s*.json'):
            R[n, int(re.search(r'_s(\d+)$', f.stem).group(1))] = measure(f, dist, org, res)
    seeds = sorted(s for n, s in R if n == A and (B, s) in R and R[A, s]['goals'] == R[B, s]['goals'])
    print(f'{len(seeds)} pairs, seeds {seeds}\n{"":22s}{A:>18s}{B:>18s}   difference (each pair)')
    for k in R[A, seeds[0]]:
        a, b = (np.array([R[n, s][k] for s in seeds], float) for n in (A, B))
        print(f'{k:22s}{a.mean():18.2f}{b.mean():18.2f}   {(b - a).mean():+.2f}   ' + ' '.join(f'{v:+.2f}' for v in b - a))
    (run / 'compare.json').write_text(json.dumps({f'{n}_s{s}': v for (n, s), v in R.items()}, indent=1))


if __name__ == '__main__':
    main()
