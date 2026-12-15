"""Offline, level-floor Livox reconstruction. Run in a sourced X3 ROS environment.

python3 src/tools/lidar/build_lab_map.py CLOSED_BAG OUTPUT_DIRECTORY
Use a separate output per SLAM session. Never open a live SQLite recording.
"""
import argparse
import json
import sqlite3
import struct
from pathlib import Path

import numpy as np
from rclpy.serialization import deserialize_message
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from refine_lab_map import refine
from tf2_msgs.msg import TFMessage
from yahboomcar_bringup.livox_scan_node import decode_points


def messages(bag, topics):
    if not (bag / "metadata.yaml").exists():
        raise ValueError("Close or reindex the bag first")
    for path in sorted(bag.glob("*.db3"), key=lambda p: int(p.stem.split("_")[-1])):
        db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
        try:
            names = dict(db.execute("SELECT id,name FROM topics"))
            ids = [i for i, name in names.items() if name in topics]
            query = "SELECT topic_id,data FROM messages WHERE topic_id IN (%s) ORDER BY id"
            for i, data in db.execute(query % ",".join("?" * len(ids)), ids):
                yield names[i], data
        finally:
            db.close()


def transforms(bag):
    static = {}
    tracks = {"odom": [], "base_footprint": []}
    for name, data in messages(bag, {"/tf_static", "/tf"}):
        for tf in deserialize_message(data, TFMessage).transforms:
            child = tf.child_frame_id
            a, q = tf.transform.translation, tf.transform.rotation
            if name == "/tf_static":
                mat = np.eye(4)
                mat[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
                mat[:3, 3] = a.x, a.y, a.z
                static[child] = tf.header.frame_id, mat
            elif (tf.header.frame_id, child) in (("map", "odom"), ("odom", "base_footprint")):
                s = tf.header.stamp
                yaw = np.arctan2(2*(q.w*q.z + q.x*q.y), 1-2*(q.z*q.z + q.y*q.y))
                tracks[child].append([s.sec + s.nanosec*1e-9, a.x, a.y, yaw])
    mount = np.eye(4)
    frame = "livox_frame"
    while frame != "base_footprint":
        frame, mat = static[frame]
        mount = mat @ mount
    for key, rows in tracks.items():
        if not rows:
            raise ValueError("Missing TF to " + key)
        arr = np.array(sorted(rows)).T
        arr[3] = np.unwrap(arr[3])
        tracks[key] = arr
    return mount, tracks["odom"], tracks["base_footprint"]


def interp(track, t):
    return [np.interp(t, track[0], v) for v in track[1:]]


def move(x, y, pose):
    dx, dy, angle = pose
    c, s = np.cos(angle), np.sin(angle)
    return dx+c*x-s*y, dy+s*x+c*y


def scans(bag):
    mount, correction, odom = transforms(bag)
    last = None
    repeats = 0
    for _, data in messages(bag, {"/livox/lidar"}):
        sec, ns = struct.unpack_from("<iI", data, 4)
        t = sec + ns*1e-9
        mid = t + .05
        if any(np.min(abs(track[0]-mid)) > tol for track, tol in
               [(odom, .05), (correction, .5)]):
            continue
        base = interp(odom, mid)
        offset = interp(correction, mid)
        pose = np.array([*move(*base[:2], offset), base[2]+offset[2]])
        if last is None or np.linalg.norm(pose-last) > .06:
            last, repeats = pose, 0
        repeats += 1
        if repeats > 10:
            continue
        p = decode_points(data)
        if p is None:
            continue
        xyz = np.column_stack([p[k] for k in "xyz"])
        radius = np.linalg.norm(xyz, axis=1)
        good = (radius > .32) & (radius < 12)
        xyz = xyz[good] @ mount[:3, :3].T + mount[:3, 3]
        times = t + p["t"][good]*1e-9
        x, y = move(xyz[:, 0], xyz[:, 1], interp(odom, times))
        xyz[:, 0], xyz[:, 1] = move(x, y, offset)
        yield mid, pose, xyz[(xyz[:, 2] > -.12) & (xyz[:, 2] < 4)]


def write_ply(path, points):
    with path.open("wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\n"
                 "property float x\nproperty float y\nproperty float z\nend_header\n"
                 % len(points)).encode())
        points.astype("<f4").tofile(f)


def build(bag, out):
    out.mkdir(parents=True, exist_ok=True)
    trajectory, clouds, held = [], [], []
    for i, (t, pose, xyz) in enumerate(scans(bag)):
        if i % 10 == 9:
            held.append(xyz[::40].astype(np.float32))
            continue
        trajectory.append([t, *pose])
        clouds.append(xyz.astype(np.float32))
    if not clouds:
        raise ValueError("No synchronized scans")
    np.savetxt(out/"slam.csv", trajectory, delimiter=",", header="time,x,y,yaw")
    registration = refine(trajectory, clouds)
    np.savetxt(out/"poses.csv", trajectory, delimiter=",", header="time,x,y,yaw")
    xyz = np.vstack(clouds)
    cells = np.floor(xyz/.02).astype(np.int32)
    keys = (cells[:, 0].astype(np.int64)*100000 + cells[:, 1])*100000 + cells[:, 2]
    del cells, clouds
    _, ids, counts = np.unique(keys, return_inverse=True, return_counts=True)
    ids = ids.ravel()
    points = np.column_stack([np.bincount(ids, v)/counts for v in xyz.T])[counts >= 3]
    write_ply(out/"lab.ply", points)
    info = dict(bag=str(bag), scans=len(trajectory), returns=len(xyz), points=len(points),
                registration=registration, held_out_scans=len(held),
                frame="map", voxel_m=.02, min_returns=3, min_xyz=points.min(0).tolist(),
                max_xyz=points.max(0).tolist(), trajectory_m=float(np.linalg.norm(
                    np.diff(np.array(trajectory)[:, 1:3], axis=0), axis=1).sum()))
    if held:
        check = np.vstack(held)
        check = check[(check[:, 2] > .1) & (check[:, 2] < 2.5)]
        if len(check):
            dist = cKDTree(points).query(check)[0]
            info["held_out_slam_to_map_m_p50_p90_p95"] = np.percentile(dist, [50,90,95]).tolist()
    (out/"summary.json").write_text(json.dumps(info, indent=2))
    print(info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    build(args.bag, args.out)
