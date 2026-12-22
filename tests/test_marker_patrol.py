"""Tests for back-and-forth MarkerPatrol controller."""

import math
import time

import marker_patrol as mp
import pytest
import stuck_recovery

from marker_patrol import (
    MODE_LOOP,
    MODE_PING_PONG,
    MarkerPatrol,
    PATROL_ACTIVE,
    PATROL_FAILED,
    PATROL_IDLE,
    PATROL_RETURNING,
    STATE_FAILED,
    STATE_IDLE,
    STATE_SUCCEEDED,
)

STATE_EXECUTING = "EXECUTING"


class _FakeNav2:
    def __init__(self):
        self.calls = []
        self.cancels = 0
        self._next_id = 0
        self._states = {}

    def navigate_to(self, x, y, theta=0.0):
        self._next_id += 1
        gid = self._next_id
        self.calls.append((gid, x, y, theta))
        self._states[gid] = {"state": STATE_EXECUTING}
        return gid

    def cancel(self, goal_id=None):
        self.cancels += 1
        for gid in list(self._states):
            if goal_id is None or gid == goal_id:
                self._states[gid] = {"state": STATE_IDLE}

    def is_busy(self):
        return any(s["state"] == STATE_EXECUTING for s in self._states.values())

    def set_goal_state(self, gid, state, fail_reason=None):
        self._states[gid] = {"state": state, "fail_reason": fail_reason}

    def get_status(self, goal_id=None):
        if goal_id is None:
            return {"state": STATE_IDLE}
        return dict(self._states.get(goal_id, {"state": STATE_IDLE}))


def _wait_until(pred, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.01)
    return False


def test_start_validation():
    nav = _FakeNav2()
    patrol = MarkerPatrol(nav, poll_s=0.01)

    ok, _ = patrol.start([{"x": 0.0, "y": 0.0}])
    assert not ok

    ok, _ = patrol.start([{"x": 0.0, "y": 0.0}, {"x": math.nan, "y": 1.0}])
    assert not ok


def test_ping_pong_three_markers():
    nav = _FakeNav2()
    patrol = MarkerPatrol(nav, poll_s=0.01)
    markers = [
        {"x": 0.0, "y": 0.0, "theta": 0.0},
        {"x": 1.0, "y": 0.0, "theta": 0.5},
        {"x": 2.0, "y": 0.0, "theta": 1.0},
    ]

    ok, _ = patrol.start(markers, return_to_first=False)
    assert ok
    assert nav.calls[-1][1:3] == (0.0, 0.0)

    # 0 -> 1 -> 2 -> 1 -> 0 -> 1
    expected_xy = [(1.0, 0.0), (2.0, 0.0), (1.0, 0.0), (0.0, 0.0), (1.0, 0.0)]
    for idx, xy in enumerate(expected_xy, start=1):
        nav.set_goal_state(idx, STATE_SUCCEEDED)
        assert _wait_until(lambda n=idx + 1: len(nav.calls) == n)
        assert nav.calls[-1][1:3] == xy

    patrol.abort()
    assert patrol.status()["state"] == PATROL_IDLE


def test_stop_in_place_when_return_disabled():
    nav = _FakeNav2()
    patrol = MarkerPatrol(nav, poll_s=0.01)
    markers = [{"x": 0.0, "y": 0.0}, {"x": 2.0, "y": 0.0}]

    ok, _ = patrol.start(markers, return_to_first=False)
    assert ok
    nav.set_goal_state(1, STATE_SUCCEEDED)
    assert _wait_until(lambda: len(nav.calls) == 2)

    ok, msg = patrol.stop()
    assert ok
    assert "in place" in msg.lower()
    assert patrol.status()["state"] == PATROL_IDLE
    assert nav.cancels == 1


def test_stop_returns_to_first_when_enabled():
    nav = _FakeNav2()
    patrol = MarkerPatrol(nav, poll_s=0.01)
    markers = [{"x": 0.5, "y": 1.5, "theta": 0.2}, {"x": 3.0, "y": 1.5, "theta": 0.0}]

    ok, _ = patrol.start(markers, return_to_first=False)
    assert ok
    # Toggle mid-patrol
    patrol.set_return_to_first(True)
    nav.set_goal_state(1, STATE_SUCCEEDED)
    assert _wait_until(lambda: len(nav.calls) == 2)
    assert patrol.status()["active_index"] == 1

    ok, _ = patrol.stop()
    assert ok
    assert patrol.status()["state"] == PATROL_RETURNING
    assert nav.calls[-1][1:] == (0.5, 1.5, 0.2)

    # Completing return-to-first transitions to IDLE
    nav.set_goal_state(3, STATE_SUCCEEDED)
    assert _wait_until(lambda: patrol.status()["state"] == PATROL_IDLE)


def test_second_stop_during_return_cancels_immediately():
    nav = _FakeNav2()
    patrol = MarkerPatrol(nav, poll_s=0.01)
    markers = [{"x": 0.0, "y": 0.0}, {"x": 2.0, "y": 0.0}]

    patrol.start(markers, return_to_first=True)
    nav.set_goal_state(1, STATE_SUCCEEDED)
    assert _wait_until(lambda: len(nav.calls) == 2)

    patrol.stop()
    assert patrol.status()["state"] == PATROL_RETURNING

    ok, _ = patrol.stop()
    assert ok
    assert patrol.status()["state"] == PATROL_IDLE
    assert nav.cancels == 1


def test_abort_always_stops_in_place():
    nav = _FakeNav2()
    patrol = MarkerPatrol(nav, poll_s=0.01)
    markers = [{"x": 0.0, "y": 0.0}, {"x": 2.0, "y": 0.0}]

    patrol.start(markers, return_to_first=True)
    patrol.abort()
    assert patrol.status()["state"] == PATROL_IDLE
    assert nav.cancels == 1
    assert len(nav.calls) == 1


def test_nav_failure_sets_failed_state():
    nav = _FakeNav2()
    patrol = MarkerPatrol(nav, poll_s=0.01)
    markers = [{"x": 0.0, "y": 0.0}, {"x": 2.0, "y": 0.0}]

    patrol.start(markers, return_to_first=True)
    nav.set_goal_state(1, STATE_FAILED, fail_reason="No path")
    assert _wait_until(lambda: patrol.status()["state"] == PATROL_FAILED)
    assert patrol.status()["reason"] == "No path"


def test_loop_mode_three_markers():
    nav = _FakeNav2()
    patrol = MarkerPatrol(nav, poll_s=0.01)
    markers = [
        {"x": 0.0, "y": 0.0},
        {"x": 1.0, "y": 0.0},
        {"x": 2.0, "y": 0.0},
    ]

    ok, _ = patrol.start(markers, mode=MODE_LOOP)
    assert ok
    assert nav.calls[-1][1:3] == (0.0, 0.0)

    # 0 -> 1 -> 2 -> 0 -> 1
    expected_xy = [(1.0, 0.0), (2.0, 0.0), (0.0, 0.0), (1.0, 0.0)]
    for idx, xy in enumerate(expected_xy, start=1):
        nav.set_goal_state(idx, STATE_SUCCEEDED)
        assert _wait_until(lambda n=idx + 1: len(nav.calls) == n)
        assert nav.calls[-1][1:3] == xy

    patrol.abort()


def test_invalid_mode_rejected():
    nav = _FakeNav2()
    patrol = MarkerPatrol(nav, poll_s=0.01)
    ok, _ = patrol.start([{"x": 0.0, "y": 0.0}, {"x": 1.0, "y": 0.0}], mode="zigzag")
    assert not ok
    assert not patrol.set_mode("zigzag")
    assert patrol.set_mode(MODE_PING_PONG)


def _headings(nav):
    return [round(math.degrees(c[3])) for c in nav.calls]


def _drive_legs(nav, n):
    for i in range(n):
        assert _wait_until(lambda: len(nav.calls) == i + 1)
        nav.set_goal_state(nav.calls[-1][0], STATE_SUCCEEDED)
    assert _wait_until(lambda: len(nav.calls) == n + 1)


def test_markers_without_heading_face_the_next_leg():
    nav = _FakeNav2()
    patrol = MarkerPatrol(nav, poll_s=0.005)
    ok, _ = patrol.start([{"x": 0, "y": 0, "theta": None}, {"x": 4, "y": 0}, {"x": 4, "y": 3}])
    assert ok
    _drive_legs(nav, 4)
    patrol.abort()
    # 1 -> 2 -> 3 -> 2 -> 1: the turn is made at the marker, before the next leg.
    assert _headings(nav) == [0, 90, -90, 180, 0]


def test_loop_faces_the_closing_leg_and_set_headings_are_kept():
    nav = _FakeNav2()
    patrol = MarkerPatrol(nav, poll_s=0.005)
    ok, _ = patrol.start([{"x": 0, "y": 0, "theta": 0.0}, {"x": 4, "y": 0},
                          {"x": 0, "y": -3}], mode=MODE_LOOP)
    assert ok
    _drive_legs(nav, 3)
    patrol.abort()
    assert _headings(nav) == [0, round(math.degrees(math.atan2(-3, -4))), 90, 0]


def _stuck_patrol(monkeypatch, nav, cmd=(0.2, -0.2, 0.0, 0.01), backout=0.1):
    monkeypatch.setattr(mp, "BACKOUT_S", backout)
    monkeypatch.setattr(mp, "is_stuck",
                        lambda *a: stuck_recovery.is_stuck(*a, window_s=0.55))
    patrol = MarkerPatrol(nav, poll_s=0.01)
    patrol.drives, patrol.discs = [], []
    patrol.drive_fn = lambda *v: patrol.drives.append(v)
    patrol.get_pose = lambda: (1.0, 0.0, 0.0)
    patrol.get_drive_cmd = lambda: cmd
    patrol.add_keepout = lambda *k: patrol.discs.append(k)
    return patrol


ROUTE = [{"x": 0, "y": 0}, {"x": 4, "y": 0}]


def test_stuck_backs_out_and_retries_then_marks_keepout_on_repeat(monkeypatch):
    nav = _FakeNav2()
    patrol = _stuck_patrol(monkeypatch, nav)
    assert patrol.start(ROUTE)[0]
    assert _wait_until(lambda: len(nav.calls) == 2)
    assert nav.calls[1][1:] == nav.calls[0][1:]          # same marker again
    assert patrol.discs == []                            # nothing marked the first time
    vx, vy, wz = patrol.drives[0]
    assert vx == pytest.approx(-vy) and vx < 0 and wz == 0
    assert patrol.drives[-1] == (0.0, 0.0, 0.0)
    assert _wait_until(lambda: len(nav.calls) == 3)
    assert len(patrol.discs) == 1
    patrol.abort()


def test_stuck_too_often_ends_the_patrol(monkeypatch):
    monkeypatch.setattr(mp, "MAX_STUCK_PER_LEG", 1)
    nav = _FakeNav2()
    patrol = _stuck_patrol(monkeypatch, nav, backout=0.02)
    assert patrol.start(ROUTE)[0]
    assert _wait_until(lambda: patrol.status()["state"] == PATROL_FAILED, 4.0)
    assert "Stuck" in patrol.status()["reason"] and not nav.is_busy()


def test_held_still_by_the_cbf_is_not_stuck(monkeypatch):
    nav = _FakeNav2()
    patrol = _stuck_patrol(monkeypatch, nav, cmd=(0.0, 0.0, 0.0, 0.01))
    assert patrol.start(ROUTE)[0]
    time.sleep(0.9)
    assert patrol.status()["stuck_count"] == 0 and nav.cancels == 0
    patrol.abort()


def test_abort_during_back_out_stops_driving_and_sends_no_goal(monkeypatch):
    nav = _FakeNav2()
    patrol = _stuck_patrol(monkeypatch, nav, backout=5.0)
    assert patrol.start(ROUTE)[0]
    assert _wait_until(lambda: len(patrol.drives) > 2)
    patrol.abort()
    patrol._thread.join(1.0)
    assert not patrol._thread.is_alive()
    assert patrol.drives[-1] == (0.0, 0.0, 0.0) and len(nav.calls) == 1


def test_return_to_first_requested_during_back_out(monkeypatch):
    nav = _FakeNav2()
    patrol = _stuck_patrol(monkeypatch, nav, backout=0.3)
    assert patrol.start(ROUTE)[0]
    nav.set_goal_state(nav.calls[0][0], STATE_SUCCEEDED)
    assert _wait_until(lambda: patrol.drives)
    assert patrol.stop(return_to_first=True)[0]
    assert _wait_until(lambda: len(nav.calls) == 3)
    assert nav.calls[2][1:3] == (0.0, 0.0)
    assert patrol.status()["state"] == PATROL_RETURNING
    patrol.abort()
