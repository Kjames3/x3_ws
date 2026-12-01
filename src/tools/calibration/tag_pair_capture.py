#!/usr/bin/env python3
"""Record stationary AprilTag pairs from the running GUI feed on the AGX.

Example: python3 src/tools/calibration/tag_pair_capture.py front right --out ~/calib/fr
Timestamps are host receipt times. A static hold is essential. Each saved pair
contains both original JPEGs and a CSV row with the two monotonic timestamps.
"""
import argparse
import asyncio
import csv
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import websockets

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from recording_activity import RecordingActivity

ROLES = ("front", "rear", "left", "right")


async def capture(args, activity):
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11))
    latest = {}
    anchor = last_accepted = None
    hold_start = last_seen = 0
    with (args.out / "pairs.csv").open("x", buffering=1) as log:
        writer = csv.writer(log)
        writer.writerow(["pair", *[r + "_receipt_ns" for r in args.roles], "accepted_pose"])
        async with websockets.connect("ws://localhost:8081", max_size=None) as ws:
            while True:
                frame = await ws.recv()
                if not isinstance(frame, bytes) or frame[:4] != b"CAM1" or len(frame) < 7:
                    continue
                role = ROLES[frame[4]] if frame[4] < len(ROLES) else None
                if role not in args.roles:
                    continue
                now = time.monotonic_ns()
                latest[role] = (now, frame[6:])
                if len(latest) != 2:
                    continue
                pair = [latest[r] for r in args.roles]
                if abs(pair[0][0] - pair[1][0]) > 80_000_000:
                    continue
                latest.clear()
                corners = []
                index = activity.count + 1
                for r, (_, jpeg) in zip(args.roles, pair):
                    (args.out / f"{index:06d}_{r}.jpg").write_bytes(jpeg)
                    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
                    detected, ids, _ = detector.detectMarkers(image)
                    if ids is not None and args.tag_id in ids:
                        corners.extend(detected[list(ids.flatten()).index(args.tag_id)][0])
                accepted = False
                if len(corners) == 8:
                    points = np.asarray(corners)
                    if anchor is None or now-last_seen > 500_000_000 or np.max(np.linalg.norm(points-anchor, axis=1)) > 6:
                        anchor, hold_start = points, now
                    last_seen = now
                    novel = last_accepted is None or np.max(np.linalg.norm(points-last_accepted, axis=1)) > 15
                    accepted = novel and now-hold_start >= 1_000_000_000
                    if accepted:
                        last_accepted = points
                    activity.hint = "HOLD" if novel and not accepted else "MOVE"
                else:
                    activity.hint = "FIND"
                writer.writerow([index, pair[0][0], pair[1][0], int(accepted)])
                activity.count = index
                activity.poses += int(accepted)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roles", nargs=2, choices=ROLES)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tag-id", type=int, default=1)
    args = parser.parse_args()
    if args.roles[0] == args.roles[1]:
        parser.error("Choose two different camera roles")
    args.out.mkdir(parents=True, exist_ok=False)
    with RecordingActivity("PAIR") as activity:
        try:
            asyncio.run(capture(args, activity))
        except KeyboardInterrupt:
            pass
