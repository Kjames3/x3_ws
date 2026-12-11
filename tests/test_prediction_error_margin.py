"""Prediction-error margin: zero for walkers constant velocity gets right,
grows when it gets them wrong, capped, forgets, robot motion is not error."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import prediction_error_margin as pem  # noqa: E402


def _estimate(tid, base_xy, base_v):
    """An estimator dict whose /pedestrian_states mapping gives base_xy / base_v."""
    return {"id": tid, "x": -base_xy[1], "z": base_xy[0], "vx": base_v[0], "vy": base_v[1]}


def _run(m, world_fn, vel_fn, pose_fn=lambda t: (0.0, 0.0, 0.0), t_end=10.0, dt=0.1, tid=3):
    out = 0.0
    for k in range(int(round(t_end / dt)) + 1):
        t = k * dt
        x0, y0, th = pose_fn(t)
        c, s = math.cos(th), math.sin(th)
        R = np.array([[c, -s], [s, c]])
        p_base = R.T @ (np.asarray(world_fn(t)) - (x0, y0))
        v_base = R.T @ np.asarray(vel_fn(t))
        out = m.update([_estimate(tid, p_base, v_base)], {"x": x0, "y": y0, "theta": th}, now=t)
    return out


def test_base_from_estimate_matches_traj_shadow():
    import traj_shadow
    e = {"x": 0.4, "z": 2.0, "vx": 0.3, "vy": -0.1}
    assert pem.base_from_estimate(e) == traj_shadow.base_from_estimate(e)


def test_straight_walker_gives_no_margin():
    m = pem.PredictionErrorMargin(deadzone_m=0.0)
    extra = _run(m, lambda t: (2.0 + 0.8 * t, 1.0), lambda t: (0.8, 0.0))
    assert m.stats["samples"] > pem.MIN_SAMPLES
    assert extra == pytest.approx(0.0, abs=1e-9)


def test_robot_turning_and_driving_is_not_prediction_error():
    m = pem.PredictionErrorMargin(deadzone_m=0.0)
    extra = _run(m, lambda t: (2.0 + 0.8 * t, 1.0), lambda t: (0.8, 0.0),
                 pose_fn=lambda t: (0.2 * t, -0.1 * t, 0.6 * t))
    assert m.stats["samples"] > pem.MIN_SAMPLES
    assert extra == pytest.approx(0.0, abs=1e-6)


def test_walker_who_stops_grows_the_margin():
    # walks at 1 m/s, the estimator still reports 1 m/s while they stand still
    # every other second: constant velocity is 1 m wrong at 1 s on those windows.
    def world(t):
        n = int(t)
        return (1.0 + (n + 1) // 2 + (t - n if n % 2 == 0 else 0.0), 0.5)
    m = pem.PredictionErrorMargin(deadzone_m=0.1, quantile=0.9, cap_m=2.0)
    extra = _run(m, world, lambda t: (1.0, 0.0))
    assert extra > 0.5


def test_cap_and_gain():
    m = pem.PredictionErrorMargin(deadzone_m=0.0, gain=5.0, cap_m=0.3)
    extra = _run(m, lambda t: (2.0, 0.0), lambda t: (1.0, 0.0))   # never moves, reads 1 m/s
    assert extra == pytest.approx(0.3)


def test_deadzone_absorbs_small_error():
    m = pem.PredictionErrorMargin(deadzone_m=0.2)
    extra = _run(m, lambda t: (2.0 + 0.85 * t, 0.0), lambda t: (0.8, 0.0))  # 5 cm/s too slow
    assert extra == 0.0


def test_too_few_samples_means_no_margin():
    m = pem.PredictionErrorMargin(deadzone_m=0.0, min_samples=1000)
    assert _run(m, lambda t: (2.0, 0.0), lambda t: (1.0, 0.0)) == 0.0


def test_window_forgets_old_errors():
    m = pem.PredictionErrorMargin(deadzone_m=0.0, window_s=3.0, min_samples=5, cap_m=2.0)
    _run(m, lambda t: (2.0, 0.0), lambda t: (1.0, 0.0), t_end=5.0)
    assert m.extra_m > 0.5
    # then a well-predicted walker for longer than the window
    for k in range(80):
        t = 5.1 + 0.1 * k
        m.update([_estimate(4, (1.0 + 0.5 * t, 0.0), (0.5, 0.0))], {"x": 0, "y": 0, "theta": 0}, now=t)
    assert m.extra_m == pytest.approx(0.0, abs=1e-9)


def test_stale_tracks_and_gaps_are_dropped_not_scored():
    m = pem.PredictionErrorMargin(deadzone_m=0.0, track_stale_s=0.5)
    pose = {"x": 0, "y": 0, "theta": 0}
    m.update([_estimate(1, (2.0, 0.0), (1.0, 0.0))], pose, now=0.0)
    m.update([], pose, now=0.8)                          # track gone > stale
    assert 1 not in m._pending
    m.update([_estimate(1, (2.0, 0.0), (1.0, 0.0))], pose, now=1.0)
    assert m.stats["samples"] == 0                       # old prediction was not scored


def test_stale_odom_skips_the_tick():
    m = pem.PredictionErrorMargin()
    m.update([_estimate(1, (2.0, 0.0), (1.0, 0.0))], {"x": 0, "y": 0, "theta": 0},
             now=0.0, odom_age_s=2.0)
    assert m.stats["skipped_stale_odom"] == 1 and not m._pending


def test_non_person_estimates_are_ignored():
    m = pem.PredictionErrorMargin()
    m.update([dict(_estimate(1, (2.0, 0.0), (1.0, 0.0)), is_person=False)],
             {"x": 0, "y": 0, "theta": 0}, now=0.0)
    assert not m._pending


def test_bad_quantile_rejected():
    with pytest.raises(ValueError):
        pem.PredictionErrorMargin(quantile=0.0)


def test_server_flag_is_off_by_default():
    src = (ROOT / "src" / "server_x3.py").read_text()
    assert "os.environ.get('X3_PRED_ERR_MARGIN', '0') == '1'" in src
