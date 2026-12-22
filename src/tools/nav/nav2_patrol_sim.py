"""Drive a real Nav2 stack with a simulated X3 on a saved map, to compare parameter files.

The robot is kinematic: /cmd_vel through a 0.15 s lag, a 2D scan cast on the map, perfect
localization. No CBF, no wheel stalls, no people, no camera layers: compare settings with
it, do not predict lap times. Runs beside Nav2; needs only rclpy.

  nav2_patrol_sim.py --map m.yaml --out r.json --goals "10.44,-0.02,180;-0.13,0.04,0" \
      [--disc 6.1,-0.85,0.15]
"""
import argparse
import json
import math
import re
import threading
import time

import numpy as np
from PIL import Image
import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import TransformStamped, Twist
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

FOOT = (0.32, 0.293)          # half length, half width


class Sim(Node):
    def __init__(self, a):
        super().__init__("x3_sim")
        text = open(a.map).read()
        self.res = float(re.search(r"resolution: ([\d.]+)", text)[1])
        self.ox, self.oy = map(float, re.search(r"origin: \[([-\d.e]+), ([-\d.e]+)", text).groups())
        img = np.array(Image.open(a.map.replace(".yaml", ".pgm")))[::-1]
        self.occ = img < 90
        for d in a.disc:
            x, y, r = d
            gy, gx = np.indices(self.occ.shape)
            self.occ |= np.hypot(gx * self.res + self.ox - x, gy * self.res + self.oy - y) <= r
        oy, ox = np.nonzero(self.occ)
        self.pts = np.c_[ox * self.res + self.ox, oy * self.res + self.oy] + self.res / 2
        self.p = np.array(a.start, float)
        self.v = np.zeros(3)
        self.cmd, self.cmd_t = np.zeros(3), 0.0
        self.log = []
        self.tf, st = TransformBroadcaster(self), StaticTransformBroadcaster(self)
        self.st = st
        st.sendTransform([self._tf("map", "odom", 0, 0, 0), self._tf("base_footprint", "livox_frame", 0, 0, 0, .31),
                          self._tf("base_footprint", "base_link", 0, 0, 0)])
        self.odom, self.scan = self.create_publisher(Odometry, "/odom", 10), self.create_publisher(LaserScan, "/scan", 10)
        self.create_subscription(Twist, "/cmd_vel", self._cmd, 10)
        self.last = time.monotonic()
        self.create_timer(0.02, self._step)
        self.create_timer(0.1, self._scan)

    def _tf(self, f, c, x, y, yaw, z=0.0):
        t = TransformStamped()
        t.header.stamp, t.header.frame_id, t.child_frame_id = self.get_clock().now().to_msg(), f, c
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = float(x), float(y), float(z)
        t.transform.rotation.z, t.transform.rotation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        return t

    def _cmd(self, m):
        self.cmd, self.cmd_t = np.array([m.linear.x, m.linear.y, m.angular.z]), time.monotonic()

    def clearance(self, p):
        d = self.pts - p[:2]
        d = d[np.abs(d).max(1) < 1.5]
        if not len(d):
            return 1.0
        c, s = math.cos(p[2]), math.sin(p[2])
        q = np.abs(np.c_[c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]]) - FOOT
        return float((np.hypot(*np.maximum(q, 0).T) + np.minimum(q.max(1), 0)).min())

    def _step(self):
        now = time.monotonic()
        dt, self.last = min(now - self.last, 0.1), now
        want = self.cmd if now - self.cmd_t < 0.5 else np.zeros(3)     # the driver's watchdog
        self.v += (want - self.v) * min(1.0, dt / 0.15)
        c, s = math.cos(self.p[2]), math.sin(self.p[2])
        self.p = self.p + dt * np.array([c * self.v[0] - s * self.v[1], s * self.v[0] + c * self.v[1], self.v[2]])
        self.tf.sendTransform(self._tf("odom", "base_footprint", *self.p))
        o = Odometry()
        o.header.stamp, o.header.frame_id, o.child_frame_id = self.get_clock().now().to_msg(), "odom", "base_footprint"
        o.pose.pose.position.x, o.pose.pose.position.y = float(self.p[0]), float(self.p[1])
        o.pose.pose.orientation.z, o.pose.pose.orientation.w = math.sin(self.p[2] / 2), math.cos(self.p[2] / 2)
        o.twist.twist.linear.x, o.twist.twist.linear.y, o.twist.twist.angular.z = map(float, self.v)
        self.odom.publish(o)
        self.log.append((now, *self.p, *self.v))

    def _scan(self):
        n, rmax = 720, 12.0
        ang = self.p[2] + np.arange(n) * 2 * math.pi / n - math.pi
        r = np.arange(0.1, rmax, self.res * 0.8)
        gx = ((self.p[0] + np.outer(np.cos(ang), r) - self.ox) / self.res).astype(int)
        gy = ((self.p[1] + np.outer(np.sin(ang), r) - self.oy) / self.res).astype(int)
        ok = (gx >= 0) & (gy >= 0) & (gx < self.occ.shape[1]) & (gy < self.occ.shape[0])
        hit = np.zeros_like(ok)
        hit[ok] = self.occ[gy[ok], gx[ok]]
        m = LaserScan()
        m.header.stamp, m.header.frame_id = self.get_clock().now().to_msg(), "livox_frame"
        m.angle_min, m.angle_increment = -math.pi, 2 * math.pi / n
        m.angle_max = m.angle_min + (n - 1) * m.angle_increment
        m.range_min, m.range_max = 0.1, rmax
        m.ranges = np.where(hit.any(1), r[hit.argmax(1)], np.inf).astype(np.float32).tolist()
        self.scan.publish(m)


def metrics(sim, i0, i1):
    L = np.array(sim.log[i0:i1])
    sp = np.hypot(L[:, 4], L[:, 5])
    dt = np.diff(L[:, 0], append=L[-1, 0])
    mv = sp > 0.08
    off = np.degrees(np.abs(np.arctan2(L[:, 5], L[:, 4])))[mv]
    clear = [sim.clearance(p) for p in L[::10, 1:4]]
    pct = lambda k: round(100 * float(k.mean()), 1) if len(k) else None
    return dict(time_s=round(float(L[-1, 0] - L[0, 0]), 1), path_m=round(float((sp * dt).sum()), 2),
                still_s=round(float(dt[(sp < .03) & (np.abs(L[:, 6]) < .05)].sum()), 1),
                diag_30_60=pct((off >= 30) & (off < 60)), over_60=pct(off >= 60),
                off_nose_median=round(float(np.median(off)), 1) if len(off) else None,
                turned_deg=round(math.degrees(float((np.abs(L[:, 6]) * dt).sum()))),
                min_clear_m=round(min(clear), 3))


def main():
    nums = lambda s: tuple(float(v) for v in s.split(","))
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=nums, default=(0.33, 0.0, 0.0))
    ap.add_argument("--goals", required=True, help="x,y,yaw_deg;x,y,yaw_deg;...")
    ap.add_argument("--disc", type=nums, action="append", default=[], help="x,y,r: extra obstacle, not on Nav2's map")
    ap.add_argument("--timeout", type=float, default=150.0)
    a = ap.parse_args()
    rclpy.init()
    sim = Sim(a)
    ex = MultiThreadedExecutor(4)
    ex.add_node(sim)
    threading.Thread(target=ex.spin, daemon=True).start()
    nav = ActionClient(sim, NavigateToPose, "navigate_to_pose")
    assert nav.wait_for_server(60.0), "Nav2 did not come up"

    def wait(f, t):
        end = time.monotonic() + t
        while not f.done() and time.monotonic() < end:
            time.sleep(0.02)
        return f.result() if f.done() else None

    legs = []
    for x, y, yaw in (nums(g) for g in a.goals.split(";")):
        g = NavigateToPose.Goal()
        g.pose.header.frame_id = "map"
        g.pose.pose.position.x, g.pose.pose.position.y = x, y
        g.pose.pose.orientation.z = math.sin(math.radians(yaw) / 2)
        g.pose.pose.orientation.w = math.cos(math.radians(yaw) / 2)
        rec = [0]
        h, tries = None, 0
        while (h is None or not h.accepted) and tries < 30:         # inactive while starting
            h = wait(nav.send_goal_async(g, lambda m: rec.__setitem__(0, m.feedback.number_of_recoveries)), 5.0)
            tries += 1
            if h is None or not h.accepted:
                time.sleep(1.0)
        i0 = len(sim.log)
        res = wait(h.get_result_async(), a.timeout)
        ok = res is not None and res.status == GoalStatus.STATUS_SUCCEEDED
        if res is None:
            wait(h.cancel_goal_async(), 5.0)
        legs.append(dict(goal=(x, y, yaw), ok=ok, recoveries=rec[0], **metrics(sim, i0, len(sim.log))))
        print(legs[-1], flush=True)
    json.dump(dict(legs=legs, track=[[round(v, 3) for v in r[1:7]] for r in sim.log[::25]]), open(a.out, "w"))


if __name__ == "__main__":
    main()
    import os
    os._exit(0)
