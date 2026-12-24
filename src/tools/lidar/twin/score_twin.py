#!/usr/bin/env python3
"""Fire the recorded lidar directions inside the scene and compare ranges with the recording.

python3 score_twin.py WORK_DIR TWIN_DIR [--every 40] [--out scores.json]

If the scene was built with --holdout N, only the keyframes left out of the build are used.
short = the scene has a surface nearer than the real return; long = it has none there.
"""
import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np

from build_twin import level
from twin_sim import glass_returns


def sim_ranges(m, d, origin, dirs, groups=(1, 1, 1, 0, 0, 0), cutoff=40.):
    gid = np.zeros(len(dirs), np.int32)
    dist = np.zeros(len(dirs))
    nrm = np.zeros((len(dirs), 3))
    mujoco.mj_multiRay(m, d, origin, dirs.ravel(), np.array(groups, np.uint8), 1, -1, gid, dist, nrm.ravel(), len(dirs), cutoff)
    dist[dist < 0] = np.inf
    return dist, gid, abs((nrm * dirs).sum(1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('work', type=Path)
    ap.add_argument('twin', type=Path)
    ap.add_argument('--every', type=int, default=40, help='keyframe step when nothing was held out')
    ap.add_argument('--rays', type=int, default=4000)
    ap.add_argument('--no-glass', action='store_true', help='ignore the panes added by glass.py')
    ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    meta = json.loads((a.twin / 'meta.json').read_text())
    z = np.load(a.work / 'kf.npz')
    X = np.load(a.work / 'X.npy')
    off = np.r_[0, np.cumsum(z['n'])]
    pts = z['p']
    t0 = time.time()
    m = mujoco.MjModel.from_xml_path(str(a.twin / 'scene.xml'))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    load = time.time() - t0
    h = meta['holdout']
    ks = [i for i in range(len(X)) if (i % h == h // 2 if h else i % a.every == 0)]
    rng = np.random.default_rng(0)
    rows, sec = [], 0.
    names = [m.body(i).name for i in range(m.nbody)]
    for i in ks:
        p = level(pts[off[i]:off[i + 1]], np.array(meta['tilt']))
        p = p[(np.hypot(p[:, 0], p[:, 1]) < meta['range_used'] - .2) & ~((abs(p[:, 0]) < .37) & (abs(p[:, 1]) < .34))
              & (p[:, 2] > -.06) & (p[:, 2] < 4.2)]
        p = p[rng.permutation(len(p))[:a.rays]].astype(float)
        c, s = np.cos(X[i, 2]), np.sin(X[i, 2])
        R = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        o = np.array(meta['sensor']) @ R + [*X[i, :2], 0]
        D = p @ R + [*X[i, :2], 0] - o
        r = np.linalg.norm(D, axis=1)
        t0 = time.time()
        q, g, cn = sim_ranges(m, d, o, D / r[:, None])
        sec += time.time() - t0
        if meta.get('glass_return') and not a.no_glass:
            glass_returns(m, d, o, D / r[:, None], q, meta['glass_return'], rng.random(4099))
        rows.append(np.c_[np.full(len(r), i), r, q, p[:, 2], g, cn])
    A = np.vstack(rows)
    e = A[:, 2] - A[:, 1]
    perp = np.abs(np.where(np.isfinite(e), e, 1e3)) * np.where(np.isfinite(e), A[:, 5], 1)
    band = {'floor': A[:, 3] < .05, 'low 0.05-0.5': (A[:, 3] >= .05) & (A[:, 3] < .5), 'wall 0.5-2.4': (A[:, 3] >= .5) & (A[:, 3] < 2.4), 'above 2.4': A[:, 3] >= 2.4}
    band = {'all': np.ones(len(A), bool), **band}
    out = {'keyframes': len(ks), 'rays': len(A), 'geoms': int(m.ngeom), 'load_s': round(load, 1), 'rays_per_s': round(len(A) / sec)}
    print(out)
    print(f"{'band':14s}{'rays':>8s}{'med err cm':>11s}{'bias cm':>8s}{'perp cm':>8s}{'perp<5':>7s}{'<10':>6s}{'<5cm':>7s}{'<10cm':>7s}{'<20cm':>7s}{'short':>7s}{'long':>7s}   (short/long: off by >20 cm)")
    for k, b in band.items():
        x = e[b]
        v = dict(n=int(b.sum()), perp_median_cm=float(np.median(perp[b]) * 100), perp5=float((perp[b] < .05).mean()), perp10=float((perp[b] < .1).mean()), bias_cm=float(np.median(x) * 100), median_abs_cm=float(np.median(abs(x)) * 100), w5=float((abs(x) < .05).mean()), w10=float((abs(x) < .1).mean()),
                 w20=float((abs(x) < .2).mean()), short=float((x < -.2).mean()), long=float((x > .2).mean()))
        out[k] = v
        print(f"{k:14s}{v['n']:8d}{v['median_abs_cm']:11.1f}{v['bias_cm']:8.1f}{v['perp_median_cm']:8.1f}{v['perp5']:7.1%}{v['perp10']:6.0%}{v['w5']:7.1%}{v['w10']:7.1%}{v['w20']:7.1%}{v['short']:7.1%}{v['long']:7.1%}")
    if a.out:
        a.out.write_text(json.dumps(out, indent=1))
        np.save(a.out.with_suffix('.npy'), A.astype('f4'))


if __name__ == '__main__':
    main()
