#!/usr/bin/env python3
"""Compare Livox scan patterns: real Mid-360S bags, the published CSV, a simulator.

A pattern is a list of 0.1 s frames, each the (azimuth, elevation) in degrees of
the points that returned, in the driver's convention (azimuth counter-clockwise).
Zero points carry no direction and are left out.

    python3 src/tools/lidar/mid360_pattern.py REF_A REF_B [CANDIDATE ...]

Each source is a bag folder with a Livox CustomMsg topic, the published
mid360.csv (time, azimuth clockwise, zenith), or an .npz with arrays
frame, az, el (simulator dumps).
"""
import pathlib
import sys

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(_HERE.parent / 'calibration'), str(_HERE.parent / 'common')]

FRAME_POINTS = 20064          # our unit: one point per 4.95 us, 4 lines, 10 Hz
BIN = 2.0                     # coverage cell, degrees
EL_RANGE = (-8.0, 54.0)
WINDOWS = (1, 5, 10, 20, 50)  # frames accumulated
EL_EDGES = np.arange(EL_RANGE[0], EL_RANGE[1] + 1.0, 1.0)


def load_bag(path):
    import sqlite3

    from bag_signals import decode_livox_custom
    db = sorted(pathlib.Path(path).glob('*.db3'))[0]
    rows = sqlite3.connect(f'file:{db}?mode=ro', uri=True).execute(
        "select m.data from messages m join topics t on t.id = m.topic_id "
        "where t.name = '/livox/lidar' order by m.timestamp")
    frames = []
    for (data,) in rows:
        p = decode_livox_custom(data)
        xyz = np.stack([p['x'], p['y'], p['z']], 1).astype(float)
        r = np.linalg.norm(xyz, axis=1)
        xyz, r = xyz[r > 0], r[r > 0]
        frames.append((np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0])),
                       np.degrees(np.arcsin(xyz[:, 2] / r))))
    return frames


def load_csv(path, n_frames=100):
    """The published pattern, looped to n_frames. Azimuth is mirrored."""
    rows = np.loadtxt(path, delimiter=',', skiprows=1)
    az, el = -rows[:, 1], 90.0 - rows[:, 2]
    az = (az + 180.0) % 360.0 - 180.0
    idx = [np.arange(k * FRAME_POINTS, (k + 1) * FRAME_POINTS) % len(az)
           for k in range(n_frames)]
    return [(az[i], el[i]) for i in idx]


def load_npz(path):
    d = np.load(path)
    return [(d['az'][d['frame'] == k], d['el'][d['frame'] == k])
            for k in np.unique(d['frame'])]


def load(path):
    p = pathlib.Path(path)
    if p.is_dir():
        return load_bag(p)
    return load_csv(p) if p.suffix == '.csv' else load_npz(p)


def cells(az, el):
    """Boolean azimuth x elevation grid of the directions hit."""
    na, ne = int(360 / BIN), int((EL_RANGE[1] - EL_RANGE[0]) / BIN)
    g = np.zeros((na, ne), bool)
    i = ((np.asarray(az) + 180.0) // BIN).astype(int) % na
    j = np.floor((np.asarray(el) - EL_RANGE[0]) / BIN).astype(int)
    ok = (j >= 0) & (j < ne)
    g[i[ok], j[ok]] = True
    return g


def coverage(frames, mask, windows=WINDOWS, starts=8):
    """Mean share of mask cells hit after each window, over several start frames."""
    out = {}
    for w in windows:
        if w > len(frames):
            continue
        vals = []
        for s in np.unique(np.linspace(0, len(frames) - w, starts).astype(int)):
            az = np.concatenate([f[0] for f in frames[s:s + w]])
            el = np.concatenate([f[1] for f in frames[s:s + w]])
            vals.append((cells(az, el) & mask).sum() / mask.sum())
        out[w] = float(np.mean(vals))
    return out


def elevation_hist(frames):
    h = np.histogram(np.concatenate([f[1] for f in frames]), EL_EDGES)[0]
    return h / h.sum()


def tvd(a, b):
    return float(0.5 * np.abs(a - b).sum())


def mask_of(*sources):
    """Cells every reference hits at some point (drops the robot's own blind spots)."""
    mask = None
    for frames in sources:
        g = cells(np.concatenate([f[0] for f in frames]),
                  np.concatenate([f[1] for f in frames]))
        mask = g if mask is None else mask & g
    return mask


def score(frames, ref, mask):
    cov, rcov = coverage(frames, mask), coverage(ref, mask)
    return dict(
        returned_per_frame=float(np.median([len(f[0]) for f in frames])),
        el_tvd=tvd(elevation_hist(frames), elevation_hist(ref)),
        **{f'cov_{w * 100}ms': cov[w] for w in cov},
        max_cov_gap=max(abs(cov[w] - rcov[w]) for w in cov if w in rcov))


def main(argv):
    if len(argv) < 2:
        raise SystemExit(__doc__)
    srcs = {a: load(a) for a in argv}
    mask = mask_of(srcs[argv[0]], srcs[argv[1]])
    for name, frames in srcs.items():
        s = score(frames, srcs[argv[1]], mask)
        print(pathlib.Path(name).parts[-2:], {k: round(v, 3) for k, v in s.items()})


if __name__ == '__main__':
    main(sys.argv[1:])
