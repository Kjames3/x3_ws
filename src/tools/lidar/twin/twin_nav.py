#!/usr/bin/env python3
"""The digital twin as a robot on ROS 2, so the real Nav2 settings can drive it.

Normally started by twin_nav.sh, which also runs Nav2 and AMCL in a container.

Simulated Mid-360S frames (your lidar's recorded firing pattern, all rays, 10 Hz) go through the
robot's own livox_scan_node code, so /scan and /livox/obstacles are made exactly as on the robot.
Odometry is given an error on purpose, so AMCL has to work. Goals run one after another.

Not simulated: the CBF safety gate, wheel stalls and slip beyond the odometry error, people,
the camera layers, points smeared by motion within one frame.
"""
import argparse
import json
import math
import struct
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped, Twist
from nav2_msgs.action import NavigateToPose
from nav2_msgs.srv import ClearEntireCostmap
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from std_msgs.msg import String
from tf2_ros import Buffer, StaticTransformBroadcaster, TransformBroadcaster, TransformListener

from twin_sim import TwinSim, add_boxes, glass_returns

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'src/yahboomcar_bringup'))
# livox_scan_node only needs the message type to subscribe; frames are handed to it directly here.
stub = types.ModuleType('livox_ros_driver2.msg')
stub.CustomMsg = String
sys.modules.setdefault('livox_ros_driver2', types.ModuleType('livox_ros_driver2'))
sys.modules.setdefault('livox_ros_driver2.msg', stub)
from yahboomcar_bringup.livox_scan_node import LivoxScanNode  # noqa: E402

LASER_YAW = 3.226241            # x3_v2.urdf.xacro


class Lidar:
    """Ray casting on a copy of the scene without collision boxes: 20x faster."""

    def __init__(self, twin, pattern, barriers, workers=8, boxes=()):
        spec = mujoco.MjSpec.from_file(str(Path(twin) / 'scene.xml'))
        for b in list(spec.bodies):
            if b.name.endswith('_solid'):
                spec.delete(b)
        add_boxes(spec, boxes)
        self.m = spec.compile()
        self.d = [mujoco.MjData(self.m) for _ in range(workers)]
        for d in self.d:
            mujoco.mj_forward(self.m, d)
        self.pool = ThreadPoolExecutor(workers)
        p = np.load(pattern)
        self.dirs = []
        for az, el in zip(np.radians(p['az']), np.radians(p['el'])):
            ok = np.isfinite(az)
            az, el = az[ok], el[ok]
            self.dirs.append(np.c_[np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)].astype(float))
        self.k = 0
        # glass sends back only the rays that hit it nearly straight on (measured by glass.py)
        self.glass = json.loads((Path(twin) / 'meta.json').read_text()).get('glass_return')

    def frame(self, x, y, h, z, noise, rng):
        D = self.dirs[self.k % len(self.dirs)]
        self.k += 1
        c, s = np.cos(h), np.sin(h)
        W = D @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        o, grp = np.array([x, y, z]), np.array([1, 1, 1, 0, 0, 0], np.uint8)

        def cast(a):
            d, w = a
            g, r = np.zeros(len(w), np.int32), np.zeros(len(w))
            mujoco.mj_multiRay(self.m, d, o, w.ravel(), grp, 1, -1, g, r, None, len(w), 40.)
            if self.glass:
                glass_returns(self.m, d, o, w, r, self.glass, luck)
            return r
        luck = rng.random(4099)
        r = np.concatenate(list(self.pool.map(cast, zip(self.d, np.array_split(W, len(self.d))))))
        ok = r > .1
        return D[ok] * (r[ok] + rng.normal(0, noise, ok.sum()))[:, None]


def custom_msg(xyz, stamp_ns):
    """The bytes livox_scan_node.decode_points reads: header, count, 20-byte points."""
    p = np.zeros(len(xyz), np.dtype({'names': ['t', 'x', 'y', 'z'], 'formats': ['<u4', '<f4', '<f4', '<f4'], 'offsets': [0, 4, 8, 12], 'itemsize': 20}))
    p['x'], p['y'], p['z'] = xyz.T
    return b'\0\1\0\0' + struct.pack('<iI', *divmod(stamp_ns, 10 ** 9)) + b'\0' * 24 + struct.pack('<I', len(p)) + p.tobytes()[:-1]


class Robot(Node):
    def __init__(self, a):
        super().__init__('twin_robot')
        self.a = a
        self.sim = TwinSim(a.twin, barriers=not a.no_barriers, boxes=a.doors['boxes'])
        self.sim.reset(a.start)
        self.lidar = Lidar(a.twin, a.pattern, not a.no_barriers, boxes=a.doors['boxes'])
        self.rng = np.random.default_rng(a.seed)
        self.odo = np.zeros(3)
        self.vel, self.cmd, self.cmd_t = np.zeros(3), np.zeros(3), 0.
        self.now, self.try_from = {}, 0      # what live_loop shows
        self.log, self.slow, self.lock, self.stop = [], [], threading.Lock(), False
        self.tf, self.st = TransformBroadcaster(self), StaticTransformBroadcaster(self)
        z = self.sim.meta['sensor'][2]
        self.st.sendTransform([self._tf('base_footprint', 'base_link', 0, 0, 0), self._tf('base_footprint', 'livox_frame', 0, 0, 0, z),
                               self._tf('livox_frame', 'laser_link', 0, 0, LASER_YAW)])
        self.odom = self.create_publisher(Odometry, '/odom', 10)
        self.init = self.create_publisher(PoseWithCovarianceStamped, '/initialpose', 10)
        self.create_subscription(Twist, '/cmd_vel', self._cmd, 10)
        self.buf = Buffer()
        self.lis = TransformListener(self.buf, self)
        self.scan_node = LivoxScanNode()

    def _tf(self, f, c, x, y, yaw, z=0., stamp=None):
        t = TransformStamped()
        t.header.stamp, t.header.frame_id, t.child_frame_id = stamp or self.get_clock().now().to_msg(), f, c
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = float(x), float(y), float(z)
        t.transform.rotation.z, t.transform.rotation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        return t

    def _cmd(self, m):
        self.cmd, self.cmd_t = np.array([m.linear.x, m.linear.y, m.angular.z]), time.monotonic()

    def physics(self):
        """50 Hz: follow the command with the driver's 0.15 s lag and 0.5 s watchdog, publish odometry."""
        last = time.monotonic()
        while not self.stop:
            now = time.monotonic()
            dt = min(now - last, .1)
            if dt < .02:
                time.sleep(.02 - dt)
                continue
            last = now
            want = self.cmd if now - self.cmd_t < .5 else np.zeros(3)
            self.vel += (want - self.vel) * min(1., dt / .15)
            p0 = self.sim.pose
            with self.lock:
                self.sim.step(*self.vel, seconds=dt)
                p = self.sim.pose
                stamp = self.get_clock().now()
            dw = (p[2] - p0[2] + math.pi) % (2 * math.pi) - math.pi
            c, s = math.cos(p0[2]), math.sin(p0[2])
            dx, dy = p[0] - p0[0], p[1] - p0[1]
            body = np.array([c * dx + s * dy, -s * dx + c * dy])
            fwd = body * (1 + self.a.odom_scale) + self.rng.normal(0, .02, 2) * abs(body)
            c, s = math.cos(self.odo[2]), math.sin(self.odo[2])
            self.odo += [c * fwd[0] - s * fwd[1], s * fwd[0] + c * fwd[1], dw + math.radians(self.a.yaw_drift) / 60 * dt]
            self.tf.sendTransform(self._tf('odom', 'base_footprint', *self.odo, stamp=stamp.to_msg()))
            o = Odometry()
            o.header.stamp, o.header.frame_id, o.child_frame_id = stamp.to_msg(), 'odom', 'base_footprint'
            o.pose.pose.position.x, o.pose.pose.position.y = float(self.odo[0]), float(self.odo[1])
            o.pose.pose.orientation.z, o.pose.pose.orientation.w = math.sin(self.odo[2] / 2), math.cos(self.odo[2] / 2)
            v = body / dt
            o.twist.twist.linear.x, o.twist.twist.linear.y, o.twist.twist.angular.z = float(v[0]), float(v[1]), float(dw / dt)
            self.odom.publish(o)
            self.scan_node.on_odom(o)
            self.log.append((now, *p, *v, dw / dt, self.sim.bumped(), self.sim.d.qpos[2], *self.believed()))

    def believed(self):
        try:
            t = self.buf.lookup_transform('map', 'odom', Time()).transform
        except Exception:
            return (np.nan,) * 3
        h = 2 * math.atan2(t.rotation.z, t.rotation.w)
        c, s = math.cos(h), math.sin(h)
        return t.translation.x + c * self.odo[0] - s * self.odo[1], t.translation.y + s * self.odo[0] + c * self.odo[1], h + self.odo[2]

    def lidar_loop(self):
        while not self.stop:
            t0 = time.monotonic()
            with self.lock:
                p, z, stamp = self.sim.pose, self.sim.d.qpos[2], self.get_clock().now()
            xyz = self.lidar.frame(*p, z + self.sim.meta['sensor'][2], self.a.range_noise, self.rng)
            if len(xyz):
                self.scan_node.on_cloud(custom_msg(xyz, stamp.nanoseconds))
            used = time.monotonic() - t0
            self.slow.append(used)
            time.sleep(max(0., .1 - used))

    def live_loop(self, path):
        """Small file twice a second for tune_view.py: where the robot is and what it is trying."""
        while not self.stop:
            L = np.array(self.log[self.try_from::10])
            path.with_suffix('.tmp').write_text(json.dumps(dict(self.now, pose=[round(float(v), 3) for v in self.sim.pose],
                                                                trail=L[-400:, 1:3].round(2).tolist() if len(L) else [])))
            path.with_suffix('.tmp').replace(path)
            time.sleep(.5)

    def send_pose(self, p):
        m = PoseWithCovarianceStamped()
        m.header.frame_id, m.header.stamp = 'map', self.get_clock().now().to_msg()
        m.pose.pose.position.x, m.pose.pose.position.y = float(p[0]), float(p[1])
        m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(p[2] / 2), math.cos(p[2] / 2)
        m.pose.covariance[0] = m.pose.covariance[7] = .1
        m.pose.covariance[35] = .03
        self.init.publish(m)


def report(L, goal, ok, rec, timeout):
    p, v = L[:, 1:3], L[:, 4:6]
    d = np.hypot(*np.diff(p, axis=0).T).sum()
    e = np.hypot(*(L[:, 9:11] - p).T)
    e = e[np.isfinite(e)]
    sp = np.hypot(*v.T)
    out = dict(goal=[round(float(g), 2) for g in goal], ok=bool(ok), seconds=round(float(L[-1, 0] - L[0, 0]), 1), driven_m=round(float(d), 1),
               straight_m=round(float(np.hypot(*(goal[:2] - p[0]))), 1), end_error_m=round(float(np.hypot(*(goal[:2] - p[-1]))), 2), recoveries=int(rec),
               stopped_s=round(float((np.diff(L[:, 0]) * (sp[1:] < .02)).sum()), 1), touching_s=round(float((np.diff(L[:, 0]) * L[1:, 7]).sum()), 1),
               fell=bool((L[:, 8] < -.05).any()))
    if len(e):
        out.update(localization_median_cm=round(float(np.median(e)) * 100, 1), localization_max_cm=round(float(e.max()) * 100, 1))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--twin', required=True)
    ap.add_argument('--pattern', required=True, help='npz from scripts/isaac/mid360_pattern_export.py')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--start', type=lambda s: [float(v) for v in s.split(',')], help='x,y,yaw_deg (default: start of the recording)')
    ap.add_argument('--goals', default='', help='x,y,yaw_deg;x,y,yaw_deg;... (empty: just run, e.g. for RViz)')
    ap.add_argument('--doors', type=Path, help='doors.json from gaps.py: extra walls, and one fresh try per entry instead of --goals')
    ap.add_argument('--live', type=Path, help='keep writing the robot position to this file')
    ap.add_argument('--timeout', type=float, default=900)
    ap.add_argument('--no-barriers', action='store_true')
    ap.add_argument('--odom-scale', type=float, default=.01)
    ap.add_argument('--yaw-drift', type=float, default=.5, help='degrees per minute')
    ap.add_argument('--range-noise', type=float, default=.01, help='metres')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    doors = str(a.doors)
    a.doors = json.loads(a.doors.read_text()) if a.doors else dict(boxes=[], tries=[])
    if a.doors['tries']:
        a.start = a.doors['tries'][0]['start']
    a.start = [a.start[0], a.start[1], math.radians(a.start[2])] if a.start else json.loads((Path(a.twin) / 'meta.json').read_text())['start']
    rclpy.init()
    print('loading ...', flush=True)
    bot = Robot(a)
    ex = MultiThreadedExecutor(3)
    ex.add_node(bot)
    ex.add_node(bot.scan_node)
    threads = [threading.Thread(target=f, daemon=True) for f in (ex.spin, bot.physics, bot.lidar_loop)]
    for t in threads:
        t.start()
    print('twin running', flush=True)
    if a.live:
        threading.Thread(target=bot.live_loop, args=(a.live,), daemon=True).start()
    nav = ActionClient(bot, NavigateToPose, 'navigate_to_pose')
    assert nav.wait_for_server(120.), 'Nav2 did not come up'
    for _ in range(60):
        bot.send_pose(bot.sim.pose)
        time.sleep(1.)
        if np.isfinite(bot.believed()[0]):
            break
    else:
        raise SystemExit('AMCL never placed the robot')

    def wait(f, t):
        end = time.monotonic() + t
        while not f.done() and time.monotonic() < end:
            time.sleep(.02)
        return f.result() if f.done() else None
    legs = []
    a.out.parent.mkdir(parents=True, exist_ok=True)
    clear = [bot.create_client(ClearEntireCostmap, f'/{n}_costmap/clear_entirely_{n}_costmap') for n in ('local', 'global')]
    tries = a.doors['tries'] or [dict(goal=[float(v) for v in g.split(',')]) for g in a.goals.split(';') if g]
    for t in tries:
        x, y, yaw = t['goal']
        if 'start' in t:                    # put the robot there, tell AMCL, forget the old costmaps
            bot.cmd = np.zeros(3)
            time.sleep(1.)
            with bot.lock:
                bot.sim.reset([*t['start'][:2], math.radians(t['start'][2])])
            for _ in range(3):
                bot.send_pose(bot.sim.pose)
                time.sleep(1.)
            for c in clear:
                wait(c.call_async(ClearEntireCostmap.Request()), 5.)
            time.sleep(2.)
        bot.now, bot.try_from = dict(t, number=len(legs) + 1, of=len(tries)), len(bot.log)
        m = NavigateToPose.Goal()
        m.pose.header.frame_id = 'map'
        m.pose.pose.position.x, m.pose.pose.position.y = x, y
        m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(math.radians(yaw) / 2), math.cos(math.radians(yaw) / 2)
        rec, h = [0], None
        for _ in range(60):
            h = wait(nav.send_goal_async(m, lambda f: rec.__setitem__(0, f.feedback.number_of_recoveries)), 5.)
            if h and h.accepted:
                break
            time.sleep(1.)
        i0 = max(len(bot.log) - 1, 0)
        res = wait(h.get_result_async(), a.timeout)
        if res is None:
            wait(h.cancel_goal_async(), 5.)
        legs.append(report(np.array(bot.log[i0:]), np.array([x, y, yaw]), res is not None and res.status == GoalStatus.STATUS_SUCCEEDED, rec[0], a.timeout))
        legs[-1].update({k: t[k] for k in ('width', 'way', 'door') if k in t}, t=[float(bot.log[i0][0]), float(bot.log[-1][0])])
        print(legs[-1], flush=True)
        L = np.array(bot.log)
        np.savez_compressed(a.out.with_suffix('.npz'), log=L[::5])
        a.out.write_text(json.dumps(dict(args={k: str(v) for k, v in (vars(a) | dict(doors=doors)).items()}, legs=legs, lidar_ms_p50_p95=[round(float(v) * 1000) for v in np.percentile(bot.slow, [50, 95])],
                                         physics_hz=round(len(L) / (L[-1, 0] - L[0, 0]), 1)), indent=1))
    if not tries:
        print('ready: send goals from RViz (ROS_DOMAIN_ID and ROS_LOCALHOST_ONLY as in twin_nav.sh). Ctrl-C stops.', flush=True)
        try:
            while True:
                time.sleep(1.)
        except KeyboardInterrupt:
            pass
    bot.stop = True
    time.sleep(.3)
    import os
    os._exit(0)


if __name__ == '__main__':
    main()
