"""Check two separate lab surveys. Assumes robot parked between their end and start."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def read(folder):
    with (folder / "lab.ply").open("rb") as stream:
        while True:
            line = stream.readline()
            if not line:
                raise ValueError("Missing PLY header")
            if line.strip() == b"end_header":
                break
        points = np.fromfile(stream, "<f4").reshape(-1, 3)
    poses = np.loadtxt(folder / "poses.csv", delimiter=",", ndmin=2)
    return points[(points[:, 2] > .1) & (points[:, 2] < 2.4)], poses


def rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def compare(first, second):
    src, track = read(first)
    dst, ref = read(second)
    a, b = track[-1, 1:], ref[0, 1:]
    yaw = b[2] - a[2]
    offset = b[:2] - rotation(yaw) @ a[:2]
    # Exclude alternating one-metre square tiles from fitting.
    test = np.floor(src[:, :2]).sum(axis=1).astype(int) % 2 == 0
    fit = src[~test][::5].astype(float)
    tree = cKDTree(dst)

    def transform(points):
        return np.column_stack((points[:, :2] @ rotation(yaw).T + offset, points[:, 2]))

    def score():
        distances = tree.query(transform(src[test]))[0]
        return dict(points=len(distances), within_5cm=float((distances <= .05).mean()),
                    p50_p90_p95_m=np.percentile(distances, [50, 90, 95]).tolist())

    before = score()
    for radius in np.linspace(.2, .05, 30):
        p = transform(fit)
        dist, idx = tree.query(p, distance_upper_bound=radius)
        ok = np.isfinite(dist)
        if ok.mean() < .45:
            raise ValueError("Insufficient overlap to compare the two passes")
        x, y = p[ok, :2], dst[idx[ok], :2]
        xc, yc = x - x.mean(0), y - y.mean(0)
        angle = np.arctan2(np.sum(xc[:, 0]*yc[:, 1] - xc[:, 1]*yc[:, 0]), np.sum(xc*yc))
        offset = rotation(angle) @ (offset - x.mean(0)) + y.mean(0)
        yaw += angle
    result = dict(initial=before, aligned=score(), yaw_rad=float(yaw), xy_m=offset.tolist(),
                  source=first.name, target=second.name)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    compare(*map(Path, sys.argv[1:]))
