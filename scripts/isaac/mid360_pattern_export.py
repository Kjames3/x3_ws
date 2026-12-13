#!/usr/bin/env python3
"""Export a real Mid-360 recording as a firing table for Isaac Sim.

    python3 scripts/isaac/mid360_pattern_export.py BAG OUT.npz

az/el are (frames, 20064) degrees in the driver's convention, NaN where the
sensor got no return (no direction is known there).  Point i of a frame fired
i * 4.947 us after it started, on line i % 4.
"""
import pathlib
import sqlite3
import sys

import numpy as np

sys.path.append(str(pathlib.Path(__file__).resolve().parents[2] / 'src/tools/calibration'))
from bag_signals import decode_livox_custom  # noqa: E402

N = 20064

db = sorted(pathlib.Path(sys.argv[1]).glob('*.db3'))[0]
rows = sqlite3.connect(f'file:{db}?mode=ro', uri=True).execute(
    "select m.data from messages m join topics t on t.id = m.topic_id "
    "where t.name = '/livox/lidar' order by m.timestamp")
p = np.concatenate([decode_livox_custom(d) for (d,) in rows])
p = p[:len(p) // N * N]
x, y, z = (p[k].astype(float) for k in ('x', 'y', 'z'))
r = np.sqrt(x * x + y * y + z * z)
with np.errstate(invalid='ignore'):
    az = np.where(r > 0, np.degrees(np.arctan2(y, x)), np.nan)
    el = np.where(r > 0, np.degrees(np.arcsin(z / r)), np.nan)
np.savez_compressed(sys.argv[2], az=az.reshape(-1, N).astype('f4'), el=el.reshape(-1, N).astype('f4'))
print('frames', len(az) // N, 'no-return share', round(float(np.isnan(az).mean()), 3))
