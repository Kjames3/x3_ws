"""Local recorder status shared with the Teensy battery UART owner on the AGX."""
import argparse
import json
import logging
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import uuid


def activity_dir():
    return Path(f"/tmp/x3-recorders-{os.getuid()}")


def current_message():
    """A live job takes precedence over a recently completed job."""
    now = time.monotonic()
    candidates = []
    for path in activity_dir().glob("*.json"):
        try:
            start, updated, kind, elapsed, count, poses, hint = json.loads(path.read_text())
            if 0 <= now - updated < 4:
                candidates.append((kind in ("BAG", "CAL", "PAIR"), start, kind, elapsed, count, poses, hint))
            elif now - updated > 60 or now < updated:
                path.unlink(missing_ok=True)
        except (ValueError, OSError, TypeError):
            continue
    if candidates:
        _, _, kind, elapsed, count, poses, hint = max(candidates)
        return f"ACT\t{kind}\t{elapsed}\t{count}\t{poses}\t{hint}\n".encode("ascii")
    return None


class RecordingActivity:
    def __init__(self, kind):
        self.kind = kind
        self.count = 0
        self.poses = 0
        self.hint = "CAPTURE"
        self.started = time.monotonic()
        self.path = activity_dir() / (uuid.uuid4().hex + ".json")
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._heartbeat, daemon=True)

    def _publish(self, kind):
        try:
            now = time.monotonic()
            self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps([self.started, now, kind, int(now-self.started), self.count, self.poses, self.hint]))
            tmp.replace(self.path)
        except OSError as exc:
            logging.debug("Display status unavailable: %s", exc)
            return
        # Standalone calibration can run with x3_server stopped. Exclusive open
        # fails while the normal battery reader owns the port and relays the file.
        try:
            import serial
            with serial.Serial(os.environ.get("X3_ACTIVITY_PORT", "/dev/ttyTHS1"), 115200,
                               exclusive=True, write_timeout=0.2) as port:
                message = current_message()
                if message:
                    port.write(message)
        except (ImportError, OSError):
            pass

    def _heartbeat(self):
        while not self.stop.is_set():
            self._publish(self.kind)
            self.stop.wait(1)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, typ, value, trace):
        self.stop.set()
        self.thread.join()
        success = typ is None and (self.kind == "BAG" or self.count > 0)
        self._publish("SAVED" if success else "ERROR")


def record_bag(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--duration", type=float)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    cmd = args.command[1:] if args.command[:1] == ["--"] else args.command
    with RecordingActivity("BAG"):
        proc = subprocess.Popen(cmd, start_new_session=True)
        def forward(signum, frame):
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
        previous = {s: signal.signal(s, forward) for s in (signal.SIGINT, signal.SIGTERM)}
        try:
            try:
                rc = proc.wait(timeout=args.duration)
            except subprocess.TimeoutExpired:
                forward(signal.SIGINT, None)
                rc = proc.wait()
        finally:
            for s, handler in previous.items():
                signal.signal(s, handler)
        if rc not in (0, 130, -signal.SIGINT) or not (Path(args.output)/"metadata.yaml").is_file():
            raise RuntimeError(f"bag did not finalize successfully (exit {rc})")


if __name__ == "__main__":
    record_bag(sys.argv[1:])
