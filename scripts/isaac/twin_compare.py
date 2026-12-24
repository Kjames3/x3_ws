"""Rays for the Isaac check, answered by MuJoCo, and the comparison afterwards.

    twin_compare.py rays TWIN_DIR POSES_CSV rays.npz
    twin_compare.py score OUT_DIR
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src/tools/lidar/twin'))


def rays(twin, poses, out):
    from twin_sim import TwinSim
    sim = TwinSim(twin)
    P = np.loadtxt(poses, delimiter=',')[:, 1:]
    rng = np.random.default_rng(0)
    O, D, R = [], [], []
    for i in np.linspace(0, len(P) - 1, 40).astype(int):
        sim.reset(P[i])
        az, el = rng.uniform(-np.pi, np.pi, 1500), np.radians(rng.uniform(-7, 52, 1500))
        d = np.c_[np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]
        R.append(sim.lidar(d))                 # robot frame directions, ranges from the same poses
        c, s = np.cos(P[i, 2]), np.sin(P[i, 2])
        D.append(d @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]))
        O.append(np.tile([P[i, 0], P[i, 1], sim.d.qpos[2] + sim.meta['sensor'][2]], (1500, 1)))
    # an open drop: hole cells far from any floor, back in the map frame
    import cv2
    g = np.load(Path(twin) / 'grid.npz')
    far = cv2.distanceTransform((~g['floor']).astype(np.uint8), cv2.DIST_L2, 5) * g['hole']
    y, x = np.unravel_index(far.argmax(), far.shape)
    c, s = np.cos(float(g['yaw'])), np.sin(float(g['yaw']))
    hole = np.array([x + .5, y + .5]) * .05 + g['lo']
    hole = hole @ np.array([[c, s], [-s, c]])
    p, q = P[2500], P[2512]
    np.savez(out, o=np.vstack(O), d=np.vstack(D), mujoco=np.concatenate(R), floor_xy=P[0, :2] , hole_xy=hole,
             eye=[p[0], p[1], 1.2], look=[q[0], q[1], 1.1], eye2=[62, -45, 70], look2=[42, 22, 0])


def score(out):
    import cv2
    out = Path(out)
    a, b = np.load(out / 'rays.npz')['mujoco'], np.load(out / 'ranges.npz')['r']
    ha, hb = np.isfinite(a) & (a < 40), np.isfinite(b)
    e = abs(a - b)[ha & hb]
    print(f'{len(a)} rays: hit or miss agrees on {(ha == hb).mean():.2%}; range within 1 cm on {(e < .01).mean():.2%}, 99.9th percentile {np.percentile(e, 99.9) * 100:.2f} cm')
    for f in ('corridor', 'above'):
        cv2.imwrite(str(out / f'{f}.png'), np.load(out / f'{f}.npy')[:, :, ::-1])
    print((out / 'info.json').read_text())


if __name__ == '__main__':
    {'rays': rays, 'score': score}[sys.argv[1]](*sys.argv[2:])
