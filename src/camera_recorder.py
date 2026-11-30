"""Raw camera recorder for the body-pose trajectory test (scripts/record_pose_traj.sh).

While FLAG exists (it holds an output directory) every camera's frames are saved:
  <dir>/<role>.mjpg     JPEGs back to back
  <dir>/frames.ndjson   one row per frame: role, file offset/length, size, t_mono (monotonic
                        capture time: depthai's for the OAKs, grab return for the USB
                        cameras), stamp (same instant in ROS time, as in the bag),
                        saved_mono, encode_ms
Pure consumer: reads the frames other threads already captured. Without FLAG it only
polls for it once a second.
"""
import json
import logging
import os
import threading
import time

import cv2

logger = logging.getLogger(__name__)
FLAG = '/tmp/x3_cam_record'
QUALITY = 90
MAX_HZ = 15.0
MIN_FREE_BYTES = 5 << 30


class CameraRecorder:
    """sources: role -> callable returning (image, t_mono) or None."""

    def __init__(self, sources, ros_time_of, flag=FLAG, max_hz=MAX_HZ):
        self.sources, self.ros_time_of, self.flag = sources, ros_time_of, flag
        self.min_dt = 0.7 / max_hz      # below one interval: 30 fps -> 15, and 20 fps keeps every frame
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.dir = self.index = None
        self.failed = None              # directory that failed; not retried

    def start(self):
        threading.Thread(target=self._watch, name='cam-rec', daemon=True).start()
        return self

    def stop(self):
        self._stop.set()

    def _wanted(self):
        try:
            with open(self.flag) as f:
                d = f.read().strip()
        except OSError:
            return None
        return d if d and d != self.failed else None

    def _watch(self):
        while not self._stop.wait(1.0):
            d = self._wanted()
            if d:
                self._session(d)

    def _session(self, d):
        done, threads = threading.Event(), []
        try:
            os.makedirs(d)                # a fresh directory: never mix two recordings
            self.index = open(os.path.join(d, 'frames.ndjson'), 'w', buffering=1)
        except OSError as e:
            logger.error("[cam-rec] cannot record to %s: %s", d, e)
            self.failed = d
            return
        self.dir = d
        logger.info("[cam-rec] recording %s to %s", ', '.join(self.sources), d)
        for role in self.sources:
            t = threading.Thread(target=self._role_loop, args=(role, done), daemon=True)
            t.start()
            threads.append(t)
        while not self._stop.wait(0.5) and self._wanted() == d:
            st = os.statvfs(d)
            if st.f_bavail * st.f_frsize < MIN_FREE_BYTES:
                logger.error("[cam-rec] less than 5 GB free: stopped")
                self.failed = d
        done.set()
        for t in threads:
            t.join(3.0)
        with self._lock:
            self.index.close()
            self.index = self.dir = None
        logger.info("[cam-rec] closed %s", d)

    def _role_loop(self, role, done):
        last, offset, errors = None, 0, 0
        with open(os.path.join(self.dir, f'{role}.mjpg'), 'wb') as f:
            while not done.wait(0.005):
                try:
                    got = self.sources[role]()
                    if got is None or (last is not None and got[1] - last < self.min_dt):
                        done.wait(0.01)
                        continue
                    img, t = got
                    last = t
                    t0 = time.monotonic()
                    ok, jpg = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])
                    if not ok:
                        raise RuntimeError('JPEG encode failed')
                    data = jpg.tobytes()
                    f.write(data)
                    now = time.monotonic()
                    row = {'role': role, 'offset': offset, 'len': len(data),
                           'wh': [img.shape[1], img.shape[0]], 't_mono': round(t, 6),
                           'stamp': round(self.ros_time_of(t), 6), 'saved_mono': round(now, 6),
                           'encode_ms': round((now - t0) * 1e3, 2)}
                    offset += len(data)
                    with self._lock:
                        self.index.write(json.dumps(row) + '\n')
                except OSError as e:
                    logger.error("[cam-rec] %s stopped: %s", role, e)
                    return
                except Exception as e:
                    errors += 1
                    if errors == 1:
                        logger.warning("[cam-rec] %s: %s", role, e)
                    done.wait(0.1)
