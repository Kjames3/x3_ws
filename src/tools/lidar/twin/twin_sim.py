#!/usr/bin/env python3
"""Drive a stand-in X3 through the scene, headless. Import TwinSim, or run the checks:

python3 twin_sim.py TWIN_DIR POSES_CSV [--barriers]
python3 -m mujoco.viewer --mjcf=TWIN_DIR/scene.xml        (look around by hand)

The stand-in is a box with the X3's footprint that follows (vx, vy, wz) commands through
speed servos. It has no wheel slip, motor dead band or tipping, so it tests planning and
perception, not low-level control.
"""
import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np

HALF = (.32, .30)               # x3_v2 footprint half sizes
WHEELS = [(sx * .267, sy * .264) for sx in (1, -1) for sy in (1, -1)]
ROBOT = f'''<mujoco><worldbody><body name="x3" pos="0 0 0">
<inertial pos="0 0 .15" mass="20" diaginertia="1 1 1"/>
<joint name="x" type="slide" axis="1 0 0"/><joint name="y" type="slide" axis="0 1 0"/>
<joint name="z" type="slide" axis="0 0 1"/><joint name="yaw" type="hinge" axis="0 0 1"/>
<geom name="chassis" type="box" size="{HALF[0]} {HALF[1]} .13" pos="0 0 .19" contype="2" conaffinity="1" condim="1" priority="1" group="4" rgba=".1 .4 .8 1"/>
''' + ''.join(f'<geom type="sphere" size=".04" pos="{x} {y} .04" contype="2" conaffinity="1" condim="1" priority="1" group="4" rgba=".1 .1 .1 1"/>' for x, y in WHEELS) + '''
</body></worldbody><actuator><velocity joint="x" kv="400" forcerange="-60 60"/><velocity joint="y" kv="400" forcerange="-60 60"/>
<velocity joint="yaw" kv="40" forcerange="-20 20"/></actuator></mujoco>'''


def glass_returns(m, d, origin, dirs, r, glass, luck, cutoff=40.):
    """Glass (geom group 4) sends back only rays that hit it nearly straight on. r: ranges without
    glass, changed in place. glass: meta.json's glass_return, measured by glass.py. luck: numbers in 0..1."""
    n = len(dirs)
    g, q, nv = np.zeros(n, np.int32), np.zeros(n), np.zeros(3 * n)
    mujoco.mj_multiRay(m, d, origin, dirs.ravel(), np.array([0, 0, 0, 0, 1, 0], np.uint8), 1, -1, g, q, nv, n, cutoff)
    k = np.flatnonzero((q > 0) & ((q < r) | (r < 0)))
    if len(k):
        ang = np.degrees(np.arccos(np.clip(abs((nv.reshape(-1, 3)[k] * dirs[k]).sum(1)), 0, 1)))
        k = k[luck[k % len(luck)] < np.interp(ang, glass['angle_deg'], glass['share'])]
        r[k] = q[k]
    return r


def add_boxes(spec, boxes):
    """Extra walls the lidar sees and the robot bumps into: [x, y, z, half x, half y, half z, yaw] each."""
    for b in boxes:
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=b[:3], size=b[3:6], quat=[np.cos(b[6] / 2), 0, 0, np.sin(b[6] / 2)],
                                group=1, contype=1, conaffinity=0, rgba=[.8, .5, .2, 1])


class TwinSim:
    def __init__(self, twin, barriers=False, painted=False, boxes=()):
        twin = Path(twin)
        self.meta = json.loads((twin / 'meta.json').read_text())
        g = np.load(twin / 'grid.npz')
        self.floor, self.lo, self.yaw, self.res = g['floor'], g['lo'], float(g['yaw']), self.meta['res'][0]
        spec = mujoco.MjSpec.from_file(str(twin / ('scene' + '_painted' * painted + '_barriers' * barriers + '.xml')))
        add_boxes(spec, boxes)
        spec.attach(mujoco.MjSpec.from_string(ROBOT), prefix='', frame=spec.worldbody.add_frame())
        self.m = spec.compile()
        self.d = mujoco.MjData(self.m)
        self.chassis = self.m.geom('chassis').id
        self.groups = np.array([1, 1, 1, int(barriers), 0, 0], np.uint8)
        self.reset(self.meta['start'])

    def reset(self, pose):
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[:] = [pose[0], pose[1], .002, pose[2]]
        mujoco.mj_forward(self.m, self.d)

    @property
    def pose(self):
        return self.d.qpos[[0, 1, 3]].copy()

    def step(self, vx, vy, wz, seconds=.05):
        for _ in range(round(seconds / self.m.opt.timestep)):
            c, s = np.cos(self.d.qpos[3]), np.sin(self.d.qpos[3])
            self.d.ctrl[:] = [c * vx - s * vy, s * vx + c * vy, wz]
            mujoco.mj_step(self.m, self.d)

    def bumped(self):
        g = self.d.contact.geom
        return bool(len(g)) and bool((g == self.chassis).any())

    def floor_under(self, xy):
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        k = np.floor((np.atleast_2d(xy) @ np.array([[c, -s], [s, c]]) - self.lo) / self.res).astype(int)
        return self.floor[np.clip(k[:, 1], 0, self.floor.shape[0] - 1), np.clip(k[:, 0], 0, self.floor.shape[1] - 1)]

    def wheels_supported(self):
        x, y, h = self.pose
        c, s = np.cos(h), np.sin(h)
        return self.floor_under(np.array(WHEELS) @ np.array([[c, s], [-s, c]]) + [x, y])

    def lidar(self, dirs, cutoff=40.):
        """Ranges for unit directions in the robot frame (n, 3); inf where nothing is hit."""
        x, y, h = self.pose
        c, s = np.cos(h), np.sin(h)
        R = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        o = np.array(self.meta['sensor']) @ R + [x, y, self.d.qpos[2]]
        gid, r = np.zeros(len(dirs), np.int32), np.zeros(len(dirs))
        mujoco.mj_multiRay(self.m, self.d, o, (np.asarray(dirs, float) @ R).ravel(), self.groups, 1, -1, gid, r, None, len(dirs), cutoff)
        r[r < 0] = np.inf
        return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('twin', type=Path)
    ap.add_argument('poses', type=Path)
    ap.add_argument('--barriers', action='store_true')
    a = ap.parse_args()
    t0 = time.time()
    sim = TwinSim(a.twin, a.barriers)
    print(f'loaded in {time.time() - t0:.0f} s, {sim.m.ngeom} geoms')
    P = np.loadtxt(a.poses, delimiter=',')[:, 1:]
    hit, off = [], []
    for i, p in enumerate(P):
        sim.reset(p)
        (hit.append(i) if sim.bumped() else None)
        (off.append(i) if not sim.wheels_supported().all() else None)
    print(f'recorded poses: {len(P)}, touching something {len(hit)} {hit[:40]}, wheel without floor {len(off)} {off[:20]}')
    # drive the recorded path with a simple follower
    sim.reset(P[0])
    t0, simt, k, err, bumps, stuck = time.time(), 0., 0, [], 0, None
    while k < len(P) - 1 and simt < 6000:
        p = sim.pose
        while k < len(P) - 1 and np.hypot(*(P[k, :2] - p[:2])) < .30:
            k += 1
        dx, dy = P[k, :2] - p[:2]
        c, s = np.cos(p[2]), np.sin(p[2])
        v = .4 * np.array([c * dx + s * dy, -s * dx + c * dy]) / max(np.hypot(dx, dy), .4)
        w = np.clip(1.5 * ((P[k, 2] - p[2] + np.pi) % (2 * np.pi) - np.pi), -.8, .8)
        k0 = k
        sim.step(*v, w, .1)
        simt += .1
        bumps += sim.bumped()
        if sim.d.qpos[2] < -.05:
            stuck = 'fell'
            break
        err.append(k)
        if len(err) > 200 and err[-200] == k:
            stuck = 'stuck'
            break
    print(f'path drive: reached pose {k} of {len(P) - 1} ({stuck or "finished"}), {simt:.0f} s simulated in {time.time() - t0:.0f} s, touching for {bumps * .1:.1f} s, at {sim.pose.round(2)}')
    el = np.radians(np.linspace(-7, 52, 40))
    az = np.linspace(-np.pi, np.pi, 500, endpoint=False)
    D = np.array([[np.cos(e) * np.cos(b), np.cos(e) * np.sin(b), np.sin(e)] for e in el for b in az])
    t0 = time.time()
    r = sim.lidar(D)
    print(f'one 20,000-ray scan: {(time.time() - t0) * 1000:.0f} ms, {np.isfinite(r).mean():.0%} return')


if __name__ == '__main__':
    main()
