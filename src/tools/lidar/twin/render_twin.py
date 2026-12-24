#!/usr/bin/env python3
"""Pictures of the scene: an overview, and real front-camera frames beside the same view in it.

MUJOCO_GL=egl python3 render_twin.py TWIN_DIR POSES_CSV RECORDING_DIR OUT_DIR [--at 200,900,...]
"""
import argparse
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from twin_sim import TwinSim

W, H = 640, 400                 # the recorded front view is the OAK's grey sensor (--sensor)
FX = 284.


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('twin', type=Path)
    ap.add_argument('poses', type=Path)
    ap.add_argument('rec', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--at', default='150,700,1300,2000,2500')
    ap.add_argument('--sensor', default='CAM_B')
    a = ap.parse_args()
    P = np.loadtxt(a.poses, delimiter=',')
    sim = TwinSim(a.twin, barriers=True)
    m, d = sim.m, sim.d
    opt = mujoco.MjvOption()
    cam = mujoco.MjvCamera()

    opt.geomgroup[:] = [1, 1, 0, 1, 1, 0]
    mid = (P[:, 1:3].min(0) + P[:, 1:3].max(0)) / 2
    m.vis.global_.fovy = 45
    with mujoco.Renderer(m, 1080, 1920) as r:
        for name, look, dist, az, el in (('overview', [*mid, 0], 125, 85, -60), ('atrium', [35, 30, 0], 45, 60, -40)):
            cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = look, dist, az, el
            r.update_scene(d, cam, opt)
            r.scene.flags[mujoco.mjtRndFlag.mjRND_CULL_FACE] = 0
            cv2.imwrite(str(a.out / f'{name}.png'), r.render()[:, :, ::-1])

    ext = json.loads(next((a.rec / 'calib').glob('camera_lidar*')).read_text())['front']['T_lidar_camera']
    eep = json.loads((a.rec / 'calib/oak_front_eeprom_calib.json').read_text())
    T = np.array(eep[f'T_{a.sensor}_to_CAM_A_cm'])
    eep = eep[a.sensor]
    K = np.array(eep['K_640x400'])
    Kn = np.array([[FX, 0, W / 2], [0, FX, H / 2], [0, 0, 1]])
    frames = [f for f in map(json.loads, open(a.rec / 'cams/frames.ndjson')) if f['role'] == 'front']
    ts = np.array([f['stamp'] for f in frames])
    m.vis.global_.fovy = np.degrees(2 * np.arctan(H / 2 / FX))
    opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    rows = []
    with mujoco.Renderer(m, H, W) as r, open(a.rec / 'cams/front.mjpg', 'rb') as fh:
        for i in map(int, a.at.split(',')):
            t, x, y, h = P[i]
            f = frames[int(np.argmin(abs(ts - t)))]
            fh.seek(f['offset'])
            real = cv2.imdecode(np.frombuffer(fh.read(f['len']), np.uint8), 1)
            real = cv2.undistort(real, K, np.array(eep['D']), None, Kn)
            B = Rotation.from_euler('z', h)
            A = Rotation.from_quat(ext[3:]) # color camera in the lidar frame, then grey sensor in the color frame
            pos = B.apply(np.array(sim.meta['sensor']) + ext[:3] + A.apply(T[:3, 3] / 100)) + [x, y, 0]
            Rc = B.as_matrix() @ A.as_matrix() @ T[:3, :3]
            r.update_scene(d, cam, opt)
            r.scene.flags[mujoco.mjtRndFlag.mjRND_CULL_FACE] = 0
            for g in r.scene.camera:
                g.pos[:], g.forward[:], g.up[:] = pos, Rc[:, 2], -Rc[:, 1]
            sim_img = r.render()[:, :, ::-1].copy()
            r.enable_depth_rendering()
            z = r.render()
            r.disable_depth_rendering()
            edge = cv2.dilate((abs(cv2.Laplacian(np.log(np.clip(z, .05, 100)), cv2.CV_32F, ksize=1)) > .06).astype(np.uint8), np.ones((2, 2))) > 0
            over = real.copy()
            over[edge] = (0, 220, 0)
            for im, s in ((real, f'real camera, {f["stamp"] - t:+.2f} s'), (sim_img, 'scene, same spot'), (over, 'scene edges on the photo')):
                cv2.putText(im, s, (10, 24), 0, .65, (0, 0, 0), 4)
                cv2.putText(im, s, (10, 24), 0, .65, (255, 255, 255), 1)
            rows.append(np.hstack([real, sim_img, over]))
    cv2.imwrite(str(a.out / 'real_vs_scene.png'), np.vstack(rows))


if __name__ == '__main__':
    main()
