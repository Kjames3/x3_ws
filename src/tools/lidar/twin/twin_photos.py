#!/usr/bin/env python3
"""Step 1 of painting the scene: pick photos from a recording and work out what each one sees.

MUJOCO_GL=egl python3 twin_photos.py WORK_DIR TWIN_DIR RECORDING_DIR OUT_DIR [--step 0.25]

For every camera, one photo per STEP metres of driving, taken while the robot turned least.
Saves, per camera: straightened photos, the scene's depth from the same spot, a mask of
usable pixels (people and the robot's own cables removed), and the camera pose.
"""
import argparse
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[4]
OUT = dict(front=(640, 400, 284.), rear=(1280, 720, 730.), left=(640, 400, 400.), right=(1280, 800, 640.))     # straightened: w, h, focal length


def lens(role, rec):
    """Function photo -> straightened photo, and T: camera pose in the lidar frame."""
    ext = json.loads(next((rec / 'calib').glob('camera_lidar*')).read_text())[role]['T_lidar_camera']
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = Rotation.from_quat(ext[3:]).as_matrix(), ext[:3]
    w, h, f = OUT[role]
    Kn = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    if role in ('left', 'right'):
        c = json.loads((ROOT / 'config' / dict(left='left_u20cam_intrinsics.json', right='arducam_uc844_intrinsics.json')[role]).read_text())['fisheye']
        K = np.array(c['K'])
        K[:2] *= w / c['width']
        m = cv2.fisheye.initUndistortRectifyMap(K, np.array(c['D']), np.eye(3), Kn, (w, h), cv2.CV_32FC1)
        inside = cv2.remap(np.ones((h, w), np.uint8), *m, cv2.INTER_NEAREST)
    else:
        if role == 'front':                                       # the recorded view is the OAK's left grey sensor
            c = json.loads((rec / 'calib/oak_front_eeprom_calib.json').read_text())
            B = np.array(c['T_CAM_B_to_CAM_A_cm'], float)
            B[:3, 3] /= 100
            T = T @ B
            K, D = np.array(c['CAM_B']['K_640x400']), np.array(c['CAM_B']['D'])
        else:
            c = json.loads((ROOT / 'config/oak_rear_rgb_intrinsics.json').read_text())['pinhole']
            K, D = np.array(c['K']), np.array(c['D'])
        m = cv2.initUndistortRectifyMap(K, D, None, Kn, (w, h), cv2.CV_32FC1)
        inside = cv2.remap(np.ones((h, w), np.uint8), *m, cv2.INTER_NEAREST)
    return (lambda im: cv2.remap(im, *m, cv2.INTER_LINEAR)), T, inside > 0


class Path3:
    """Robot pose at any time: the nearest corrected keyframe plus odometry from there."""

    def __init__(self, work, tilt, sensor):
        z = np.load(work / 'kf.npz')
        self.t, self.pose, self.X = z['t'], z['pose'], np.load(work / 'X.npy')
        self.od = np.load(work / 'od.npy')
        self.od[3] = np.unwrap(self.od[3])
        # the lidar leans slightly: tilt = floor height a x + b y + c in its frame
        a, b, c = tilt
        self.L = np.eye(4)
        self.L[:3, :3] = Rotation.from_rotvec([-b, a, 0]).as_matrix()
        self.L[:3, 3] = [sensor[0], sensor[1], sensor[2] - c]

    def odom(self, t):
        return np.array([np.interp(t, self.od[0], self.od[k]) for k in (1, 2, 3)])

    def at(self, t):
        k = int(abs(self.t - t).argmin())
        p, q, x = self.odom(t), self.pose[k], self.X[k]
        d, a = p[:2] - q[:2], x[2] - q[2]
        c, s = np.cos(a), np.sin(a)
        return np.array([x[0] + c * d[0] - s * d[1], x[1] + s * d[0] + c * d[1], p[2] + a])

    def camera(self, t, T):
        x, y, h = self.at(t)
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = Rotation.from_euler('z', h).as_matrix(), [x, y, 0]
        return M @ self.L @ T


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('work', type=Path)
    ap.add_argument('twin', type=Path)
    ap.add_argument('rec', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--step', type=float, default=.25)
    ap.add_argument('--late', type=float, default=0., help='seconds to add to photo times')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((a.twin / 'meta.json').read_text())
    route = Path3(a.work, meta['tilt'], meta['sensor'])
    allf = {}
    for f in map(json.loads, open(a.rec / 'cams/frames.ndjson')):
        allf.setdefault(f['role'], []).append(f)
    od = route.od
    dist = np.r_[0, np.cumsum(np.hypot(np.diff(od[1]), np.diff(od[2])) + .4 * abs(np.diff(od[3])))]
    m = mujoco.MjModel.from_xml_path(str(a.twin / 'scene.xml'))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    opt, cam = mujoco.MjvOption(), mujoco.MjvCamera()
    opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    from ultralytics import YOLO
    yolo = YOLO(str(ROOT / 'src/yolo_models/default/yolo26n.pt'))
    for role, fr in allf.items():
        fix, T, inside = lens(role, a.rec)
        w, h, f = OUT[role]
        t = np.array([x['stamp'] for x in fr]) + a.late
        s = np.interp(t, od[0], dist)
        turn = abs(np.interp(t + .05, od[0], od[3]) - np.interp(t - .05, od[0], od[3])) / .1
        ok = (t > od[0, 0] + .1) & (t < od[0, -1] - .1)
        pick = []
        cell = (s / a.step).astype(int)
        for c in np.unique(cell[ok]):
            i = np.flatnonzero((cell == c) & ok)
            i = i[np.argmin(turn[i])]
            if turn[i] < .35:
                pick.append(i)
        n = len(pick)
        ch = 3 if role == 'rear' else 1
        ims = np.lib.format.open_memmap(a.out / f'{role}_im.npy', 'w+', np.uint8, (n, h, w, ch))
        dep = np.lib.format.open_memmap(a.out / f'{role}_z.npy', 'w+', np.float16, (n, h // 2, w // 2))
        good = np.lib.format.open_memmap(a.out / f'{role}_ok.npy', 'w+', bool, (n, h // 2, w // 2))
        pose = np.zeros((n, 4, 4))
        small = cv2.erode(cv2.resize(inside.astype(np.uint8), (w // 2, h // 2), interpolation=cv2.INTER_NEAREST), np.ones((5, 5))) > 0
        small[[0, 1, -2, -1]] = False
        if role == 'right':
            small[int(.70 * small.shape[0]):] = False               # the robot's own cables
        small[:, [0, 1, -2, -1]] = False
        m.vis.global_.fovy = np.degrees(2 * np.arctan(h / 2 / f))
        people = 0
        with mujoco.Renderer(m, h // 2, w // 2) as r, open(a.rec / f'cams/{role}.mjpg', 'rb') as fh:
            r.enable_depth_rendering()
            for j in range(0, n, 32):
                raw = []
                for i in pick[j:j + 32]:
                    fh.seek(fr[i]['offset'])
                    raw.append(fix(cv2.imdecode(np.frombuffer(fh.read(fr[i]['len']), np.uint8), 1)))
                for k, res in enumerate(yolo.predict(raw, classes=[0], conf=.2, imgsz=640, verbose=False)):
                    g = small.copy()
                    for x0, y0, x1, y1 in res.boxes.xyxy.cpu().numpy() / 2:
                        px, py = (.6 if role == 'rear' else .15) * (x1 - x0) + 6, .06 * (y1 - y0) + 6
                        g[max(0, int(y0 - py)):int(y1 + py) + 1, max(0, int(x0 - px)):int(x1 + px) + 1] = False
                        people += 1          # wide in the rear view: a cart follows beside the driver
                    M = route.camera(t[pick[j + k]], T)
                    r.update_scene(d, cam, opt)
                    r.scene.flags[mujoco.mjtRndFlag.mjRND_CULL_FACE] = 0
                    for c in r.scene.camera:
                        c.pos[:], c.forward[:], c.up[:] = M[:3, 3], M[:3, 2], -M[:3, 1]
                    ims[j + k] = raw[k] if ch == 3 else raw[k][:, :, :1]
                    dep[j + k], good[j + k], pose[j + k] = np.minimum(r.render(), 100.), g, M
        np.savez(a.out / f'{role}_meta.npz', pose=pose, stamp=t[pick], turn=turn[pick], f=f)
        print(f'{role}: {n} photos of {len(fr)}, {people} person boxes masked', flush=True)


if __name__ == '__main__':
    main()
