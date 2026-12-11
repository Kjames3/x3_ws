"""Prediction-error margin: grow each person's safety radius by how wrong
constant velocity has recently been.

Idea from Prediction-Error-Tightened MPC (arXiv 2611.15781): instead of a
fixed buffer around a predicted pedestrian, measure the realised error of the
predictor online and tighten the collision constraint by a quantile of it.

Here the predictor is the one the CBF and the DBaS critic already use: the
velocity estimator's constant velocity. Every PERIOD_S per track we store
where constant velocity says the person will be HORIZON_S later (odom frame,
so the robot's own motion does not count as error). When the track is seen
again at that time, the distance between the prediction and where they really
are is one error sample. Samples from every track are pooled over the last
WINDOW_S, because the CBF's moving-obstacle list carries no track ids.

    extra = clip(gain * (quantile(errors, q) - deadzone), 0, cap)

The extra radius is only ever added to today's person radius (CBF row and
/pedestrian_states radius for the DBaS critic). It never shrinks them, and
with too few samples it is 0, so the robot behaves exactly as before.

Inputs match traj_shadow: estimates are mapped to base axes with
base_from_estimate (what publish_pedestrians fills) and rotated into odom with
the /odom pose. Pure Python + numpy, no ROS, so it is testable offline.

Off by default. server_x3 turns it on with X3_PRED_ERR_MARGIN=1.
"""
import math
import time
from collections import deque

import numpy as np

HORIZON_S = 1.0          # look-ahead the error is measured at
PERIOD_S = 0.2           # at most one stored prediction per track per period
MATCH_TOL_S = 0.25       # a sample counts only if the track is seen within this after the target time
WINDOW_S = 30.0          # pooled errors older than this are dropped
MIN_SAMPLES = 15         # below this the margin is 0 (behave as before)
QUANTILE = 0.9
GAIN = 1.0
DEADZONE_M = 0.10        # error today's radius already absorbs; tune from traj-shadow logs
CAP_M = 0.40             # never add more than this
TRACK_STALE_S = 1.0      # forget a track not seen for this long
ODOM_STALE_S = 0.5       # skip ticks without a fresh /odom (same rule as traj_shadow)


def base_from_estimate(est):
    """(px, py, vx, vy) in base axes exactly as publish_pedestrians fills /pedestrian_states."""
    return (float(est.get("z", 1.0)), -float(est.get("x", 0.0)),
            float(est.get("vx", 0.0)), float(est.get("vy", 0.0)))


class PredictionErrorMargin:
    def __init__(self, horizon_s=HORIZON_S, period_s=PERIOD_S, match_tol_s=MATCH_TOL_S,
                 window_s=WINDOW_S, min_samples=MIN_SAMPLES, quantile=QUANTILE, gain=GAIN,
                 deadzone_m=DEADZONE_M, cap_m=CAP_M, track_stale_s=TRACK_STALE_S):
        if not 0.0 < quantile <= 1.0:
            raise ValueError("quantile must be in (0, 1]")
        self.horizon_s = float(horizon_s)
        self.period_s = float(period_s)
        self.match_tol_s = float(match_tol_s)
        self.window_s = float(window_s)
        self.min_samples = int(min_samples)
        self.quantile = float(quantile)
        self.gain = float(gain)
        self.deadzone_m = float(deadzone_m)
        self.cap_m = max(0.0, float(cap_m))
        self.track_stale_s = float(track_stale_s)
        self._pending = {}     # tid -> deque[(t_target, t0, x0, y0, vx0, vy0)] in odom
        self._last_issue = {}  # tid -> monotonic time of the last stored prediction
        self._last_seen = {}   # tid -> monotonic time last observed
        self._errors = deque() # (t, error_m), pooled over tracks
        self._extra_m = 0.0    # cached; read by the control loop without a lock
        self.stats = {"ticks": 0, "skipped_stale_odom": 0, "samples": 0, "missed": 0}

    @property
    def extra_m(self):
        """Extra person radius in metres (0.0 until enough samples)."""
        return self._extra_m

    def observe(self, tid, t, x, y, vx, vy):
        """One odom-frame observation of track tid at monotonic time t."""
        self._last_seen[tid] = t
        q = self._pending.get(tid)
        if q is not None:
            # Score on the first sighting at or after the target time, against the
            # constant-velocity prediction evaluated at that sighting's own time, so
            # a camera frame landing a little late is not counted as error.
            while q and q[0][0] <= t:
                t_target, t0, px, py, pvx, pvy = q.popleft()
                if t - t_target <= self.match_tol_s:
                    dt = t - t0
                    self._errors.append((t, math.hypot(x - (px + pvx * dt), y - (py + pvy * dt))))
                    self.stats["samples"] += 1
                else:
                    self.stats["missed"] += 1   # gap in the track: no fair sample
        if t - self._last_issue.get(tid, -math.inf) >= self.period_s:
            self._last_issue[tid] = t
            self._pending.setdefault(tid, deque()).append((t + self.horizon_s, t, x, y, vx, vy))

    def update(self, estimates, pose, now=None, odom_age_s=0.0):
        """estimates: velocity_estimator.get_estimates(); pose: {x, y, theta} in odom.
        Returns the extra radius in metres."""
        now = time.monotonic() if now is None else now
        self.stats["ticks"] += 1
        if pose is None or odom_age_s > ODOM_STALE_S:
            self.stats["skipped_stale_odom"] += 1
        else:
            x0, y0, th = float(pose["x"]), float(pose["y"]), float(pose["theta"])
            c, s = math.cos(th), math.sin(th)
            for est in estimates:
                if est.get("is_person") is False:
                    continue
                tid = int(est.get("id", 0))
                px, py, vx, vy = base_from_estimate(est)
                self.observe(tid, now,
                             x0 + c * px - s * py, y0 + s * px + c * py,
                             c * vx - s * vy, s * vx + c * vy)
        self._forget(now)
        self._extra_m = self._compute()
        return self._extra_m

    def _forget(self, now):
        for tid in [t for t, seen in self._last_seen.items() if now - seen > self.track_stale_s]:
            self._last_seen.pop(tid, None)
            self._last_issue.pop(tid, None)
            self._pending.pop(tid, None)
        while self._errors and now - self._errors[0][0] > self.window_s:
            self._errors.popleft()

    def _compute(self):
        if len(self._errors) < self.min_samples:
            return 0.0
        q = float(np.quantile([e for _, e in self._errors], self.quantile))
        return min(self.cap_m, max(0.0, self.gain * (q - self.deadzone_m)))

    def summary(self):
        errs = [e for _, e in self._errors]
        return {"extra_m": round(self._extra_m, 3), "n": len(errs),
                "q": None if not errs else round(float(np.quantile(errs, self.quantile)), 3),
                **self.stats}
