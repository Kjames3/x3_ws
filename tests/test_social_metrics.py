import math

import numpy as np
import pytest

import social_metrics as sm

R, DT = 0.2, 0.05


def _still(n):
    return np.zeros((n, 2)), np.zeros((n, 2)), np.zeros(n)


def test_static_person_lands_in_one_zone():
    pos, vel, yaw = _still(100)
    people = [np.array([[1.0, 0.0]])] * 100          # gap 1.0 - 0.2 - 0.3 = 0.5 m
    s = sm.score(pos, vel, yaw, people, DT, R)
    assert s['min_gap_m'] == pytest.approx(0.5)
    assert s['personal_pct'] == 100.0
    assert s['intimate_pct'] == s['social_pct'] == s['public_pct'] == 0.0
    assert s['observed_s'] == pytest.approx(5.0) and s['contacts'] == 0


def test_a_gap_in_the_track_is_not_filled():
    pos, vel, yaw = _still(90)
    nobody = np.zeros((0, 2))
    people = [nobody] * 30 + [np.array([[1.0, 0.0]])] * 15 + [np.array([[5.0, 0.0]])] * 15 + [nobody] * 30
    s = sm.score(pos, vel, yaw, people, DT, R)
    assert s['observed_s'] == pytest.approx(30 * DT)
    assert s['personal_pct'] == pytest.approx(50.0) and s['public_pct'] == pytest.approx(50.0)


def test_nobody_seen_gives_no_distances():
    pos, vel, yaw = _still(10)
    s = sm.score(pos, vel, yaw, [np.zeros((0, 2))] * 10, DT, R)
    assert s['min_gap_m'] is None and s['personal_pct'] is None and s['observed_s'] == 0.0


def test_each_touch_counts_once():
    pos, vel, yaw = _still(6)
    near, far = np.array([[0.4, 0.0]]), np.array([[2.0, 0.0]])
    s = sm.score(pos, vel, yaw, [near, near, far, near, near, far], DT, R)
    assert s['contacts'] == 2


def test_strafe_then_drive_counts_as_turning_without_a_heading_change():
    vel = np.array([[0.0, 0.3]] * 10 + [[0.0, 0.0]] * 5 + [[0.3, 0.0]] * 10)
    assert sm.travel_direction_change(vel, np.zeros(len(vel))) == pytest.approx(math.pi / 2)


def test_summary_weights_shares_by_observed_time():
    base = dict(controller='cbf', min_gap_m=1.0, mean_closest_gap_m=1.0, intimate_pct=0.0, social_pct=0.0,
                public_pct=0.0, contacts=0, path_m=1.0, mean_speed=0.1, not_moving_s=1.0,
                travel_dir_change_rad=0.0)
    rows = [dict(base, run='a', observed_s=30.0, personal_pct=100.0),
            dict(base, run='b', observed_s=10.0, personal_pct=0.0)]
    s = sm.summarize(rows)[0]
    assert s['personal_pct'] == pytest.approx(75.0) and s['path_m'] == 2.0 and s['runs'] == 2
