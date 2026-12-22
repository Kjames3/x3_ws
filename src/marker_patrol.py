"""Back-and-forth multi-marker Nav2 patrol controller."""

from __future__ import annotations

import logging
import math
import threading
import time

try:
    from nav2_client import (
        STATE_EXECUTING,
        STATE_FAILED,
        STATE_IDLE,
        STATE_SUCCEEDED,
        STATE_UNAVAILABLE,
    )
except ImportError:
    STATE_EXECUTING = "EXECUTING"
    STATE_IDLE = "IDLE"
    STATE_SUCCEEDED = "SUCCEEDED"
    STATE_FAILED = "FAILED"
    STATE_UNAVAILABLE = "UNAVAILABLE"

from stuck_recovery import command_direction, is_stuck

logger = logging.getLogger(__name__)

# Stuck recovery: back out opposite the command, then retry the same marker.
BACKOUT_SPEED = 0.12
BACKOUT_S = 2.5              # ~0.3 m
MAX_STUCK_PER_LEG = 4        # then the patrol ends as FAILED
# The first stall leaves no keep-out: on 2026-12-21 the wheels stalled with nothing near
# the robot. A second one at the same spot marks a disc so the route goes round it.
STUCK_SAME_SPOT_M = 0.5
KEEPOUT_AHEAD_M = 0.42       # footprint front 0.32 + 0.10
KEEPOUT_RADIUS_M = 0.15
CANCEL_WAIT_S = 5.0
MIN_HEADING_DIST_M = 0.05    # markers closer than this give no direction

PATROL_IDLE = "IDLE"
PATROL_ACTIVE = "PATROLLING"
PATROL_RETURNING = "RETURNING_FIRST"
PATROL_FAILED = "FAILED"

MODE_PING_PONG = "ping_pong"
MODE_LOOP = "loop"
VALID_MODES = (MODE_PING_PONG, MODE_LOOP)


def _parse_markers(markers) -> list[dict]:
    """Validate marker dicts to finite {x, y, theta}; theta None = no heading was set."""
    if not isinstance(markers, (list, tuple)) or len(markers) < 2:
        raise ValueError("At least 2 markers are required for patrol")
    parsed = []
    for i, m in enumerate(markers):
        if not isinstance(m, dict):
            raise ValueError(f"Marker {i + 1} is not an object")
        try:
            x = float(m["x"])
            y = float(m["y"])
            theta = None if m.get("theta") is None else float(m["theta"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Marker {i + 1} has invalid coordinates") from exc
        if not (math.isfinite(x) and math.isfinite(y) and (theta is None or math.isfinite(theta))):
            raise ValueError(f"Marker {i + 1} has non-finite coordinates")
        parsed.append({"x": x, "y": y, "theta": theta})
    return parsed


class MarkerPatrol:
    """Drives the robot back and forth between map markers via Nav2Client."""

    def __init__(self, nav2_client, poll_s: float = 0.2) -> None:
        self._nav2 = nav2_client
        self._poll_s = float(poll_s)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._generation = 0

        self._state = PATROL_IDLE
        self._markers: list[dict] = []
        self._active_index: int | None = None
        self._direction = 1
        self._leg_count = 0
        self._current_goal_id: int | None = None
        self._return_to_first = False
        self._mode = MODE_PING_PONG
        self._reason: str | None = None

        # Optional hooks (server_x3 sets them); without all three there is no stuck check.
        self.drive_fn = None     # (vx, vy, wz) into the CBF-filtered motion queue, any thread
        self.get_pose = None     # () -> map-frame (x, y, yaw) or None
        # () -> (vx, vy, wz, age_s) the wheels were actually given, AFTER the CBF, so
        # waiting for a person is not "stuck".
        self.get_drive_cmd = None
        self.add_keepout = None  # (x, y, radius), map frame
        self.stuck_count = 0
        self._recovering = False

    def is_active(self) -> bool:
        with self._lock:
            return self._state in (PATROL_ACTIVE, PATROL_RETURNING)

    def set_return_to_first(self, enabled: bool) -> None:
        with self._lock:
            self._return_to_first = bool(enabled)

    def set_mode(self, mode: str) -> bool:
        if mode not in VALID_MODES:
            return False
        with self._lock:
            self._mode = mode
            if mode == MODE_LOOP:
                self._direction = 1
        return True

    def start(
        self,
        markers,
        return_to_first: bool = False,
        mode: str = MODE_PING_PONG,
    ) -> tuple[bool, str]:
        """Begin patrol across the given markers in ping_pong or loop mode."""
        if mode not in VALID_MODES:
            return False, f"Invalid patrol mode: {mode}"
        try:
            parsed = _parse_markers(markers)
        except ValueError as exc:
            return False, str(exc)

        with self._lock:
            if self._state in (PATROL_ACTIVE, PATROL_RETURNING):
                return False, "Patrol is already running"

            first = parsed[0]
            goal_id = self._nav2.navigate_to(
                first["x"], first["y"], self._heading(parsed, 0, 1))
            if goal_id is None:
                return False, "Nav2 is unavailable or a goal is still being cancelled"

            self._generation += 1
            gen = self._generation
            self._stop_event = threading.Event()
            self._markers = parsed
            self._active_index = 0
            self._direction = 1
            self._leg_count = 1
            self.stuck_count = 0
            self._recovering = False
            self._current_goal_id = goal_id
            self._return_to_first = bool(return_to_first)
            self._mode = mode
            self._state = PATROL_ACTIVE
            self._reason = None

            self._thread = threading.Thread(
                target=self._run_loop,
                args=(gen, self._stop_event),
                name="marker-patrol",
                daemon=True,
            )
            self._thread.start()

        logger.info(
            "[MarkerPatrol] Started with %d markers (mode=%s, return_to_first=%s)",
            len(parsed), mode, bool(return_to_first),
        )
        return True, f"Patrol started ({len(parsed)} markers, {mode})"

    def stop(self, return_to_first: bool | None = None) -> tuple[bool, str]:
        """
        Stop the patrol.

        If return_to_first is enabled and the patrol is currently active,
        navigate back to the first marker before idling. A second stop()
        while returning cancels immediately and stops in place.
        """
        cancel_nav = False
        msg = "Patrol stopped in place"
        with self._lock:
            if return_to_first is not None:
                self._return_to_first = bool(return_to_first)

            if self._state not in (PATROL_ACTIVE, PATROL_RETURNING):
                return False, "Patrol is not running"

            if self._state == PATROL_RETURNING or not self._return_to_first:
                self._generation += 1
                self._stop_event.set()
                self._state = PATROL_IDLE
                self._active_index = None
                self._current_goal_id = None
                self._reason = "Stopped in place"
                cancel_nav = True
            elif self._recovering:
                # Nav2 is cancelled for the back-out; the recovery sends marker #1 next.
                self._state = PATROL_RETURNING
                self._active_index = 0
                self._reason = msg = "Returning to marker #1"
            else:
                first = self._markers[0]
                goal_id = self._nav2.navigate_to(
                    first["x"], first["y"], self._heading(self._markers, 0, 1))
                if goal_id is None:
                    self._generation += 1
                    self._stop_event.set()
                    self._state = PATROL_FAILED
                    self._active_index = None
                    self._current_goal_id = None
                    self._reason = "Failed to send return-to-first goal"
                    cancel_nav = True
                    msg = self._reason
                else:
                    self._state = PATROL_RETURNING
                    self._active_index = 0
                    self._current_goal_id = goal_id
                    self._reason = "Returning to marker #1"
                    msg = "Returning to marker #1"

        if cancel_nav:
            self._nav2.cancel()
        logger.info("[MarkerPatrol] %s", msg)
        return True, msg

    def abort(self) -> None:
        """Immediately stop in place (used by Motion Lock / E-stop / Nav2 shutdown)."""
        with self._lock:
            was_active = self._state in (PATROL_ACTIVE, PATROL_RETURNING)
            self._generation += 1
            self._stop_event.set()
            if was_active:
                self._state = PATROL_IDLE
                self._active_index = None
                self._current_goal_id = None
                self._reason = "Aborted"
        if was_active:
            self._nav2.cancel()
            logger.info("[MarkerPatrol] Aborted")

    def status(self) -> dict:
        with self._lock:
            return {
                "state": self._state,
                "active_index": self._active_index,
                "marker_count": len(self._markers),
                "leg_count": self._leg_count,
                "return_to_first": self._return_to_first,
                "mode": self._mode,
                "reason": self._reason,
                "stuck_count": self.stuck_count,
            }

    @staticmethod
    def _heading(markers, index, onward) -> float:
        """Heading to finish at markers[index] with: its own if one was set, else toward
        the marker driven to after it, so the next leg starts nose first."""
        here, there = markers[index], markers[onward]
        if here["theta"] is not None:
            return here["theta"]
        dx, dy = there["x"] - here["x"], there["y"] - here["y"]
        return math.atan2(dy, dx) if math.hypot(dx, dy) >= MIN_HEADING_DIST_M else 0.0

    def _next_step_locked(self) -> tuple[int, int]:
        """Compute (next_index, next_direction) for loop or ping-pong traversal."""
        return self._step_from(self._active_index or 0, self._direction)

    def _step_from(self, index: int, direction: int) -> tuple[int, int]:
        n = len(self._markers)
        if self._mode == MODE_LOOP:
            return (index + 1) % n, 1
        idx = index + direction
        if idx >= n:
            direction = -1
            idx = n - 2
        elif idx < 0:
            direction = 1
            idx = 1
        return idx, direction

    def _run_loop(self, gen: int, stop_event: threading.Event) -> None:
        history: list = []           # stuck detector samples of the current goal
        watched = None               # goal the history belongs to
        spots: list = []             # where this leg got stuck
        while not stop_event.is_set():
            with self._lock:
                if gen != self._generation or self._state not in (PATROL_ACTIVE, PATROL_RETURNING):
                    return
                goal_id = self._current_goal_id
                state = self._state

            nav_status = self._nav2.get_status(goal_id)
            nav_state = nav_status.get("state")
            if goal_id != watched:
                watched, history, spots = goal_id, [], []

            if nav_state == STATE_EXECUTING and self._check_stuck(history):
                if not self._recover(gen, stop_event, goal_id, history, spots):
                    return
                with self._lock:
                    watched, history = self._current_goal_id, []
                continue

            if nav_state == STATE_SUCCEEDED:
                with self._lock:
                    if gen != self._generation:
                        return
                    if state == PATROL_RETURNING:
                        self._state = PATROL_IDLE
                        self._active_index = None
                        self._current_goal_id = None
                        self._reason = "Returned to marker #1"
                        logger.info("[MarkerPatrol] Returned to marker #1")
                        return
                    if state == PATROL_ACTIVE:
                        next_idx, next_dir = self._next_step_locked()
                        target = self._markers[next_idx]
                        onward, _ = self._step_from(next_idx, next_dir)
                        new_goal_id = self._nav2.navigate_to(
                            target["x"], target["y"],
                            self._heading(self._markers, next_idx, onward)
                        )
                        if new_goal_id is None:
                            self._state = PATROL_FAILED
                            self._active_index = None
                            self._current_goal_id = None
                            self._reason = "Nav2 unavailable for next marker"
                            logger.warning("[MarkerPatrol] %s", self._reason)
                            return
                        self._active_index = next_idx
                        self._direction = next_dir
                        self._leg_count += 1
                        self._current_goal_id = new_goal_id
            elif nav_state in (STATE_FAILED, STATE_UNAVAILABLE, STATE_IDLE):
                # STATE_IDLE can occur if the goal was externally cancelled
                # (e.g. a manual Nav2 cancel or preemption).
                with self._lock:
                    if gen != self._generation:
                        return
                    if nav_state == STATE_IDLE:
                        self._state = PATROL_IDLE
                        self._reason = "Cancelled"
                    else:
                        self._state = PATROL_FAILED
                        self._reason = nav_status.get("fail_reason") or "Navigation failed"
                    self._active_index = None
                    self._current_goal_id = None
                    logger.info("[MarkerPatrol] Ended (%s): %s", self._state, self._reason)
                    return

            stop_event.wait(self._poll_s)

    def _check_stuck(self, history) -> bool:
        if None in (self.drive_fn, self.get_pose, self.get_drive_cmd):
            return False
        pose = self.get_pose()
        if pose is None:
            history.clear()
            return False
        return is_stuck(history, time.monotonic(), pose, self.get_drive_cmd())

    def _recover(self, gen, stop_event, goal_id, history, spots) -> bool:
        """Back out opposite the command and resend the marker. False when the patrol ended."""
        _, x, y, yaw = history[-1][:4]
        ux, uy = command_direction(history)
        repeat = any(math.hypot(x - a, y - b) < STUCK_SAME_SPOT_M for a, b in spots)
        spots.append((x, y))
        with self._lock:
            if gen != self._generation or self._current_goal_id != goal_id:
                return gen == self._generation
            self.stuck_count += 1
            give_up = len(spots) > MAX_STUCK_PER_LEG
            if give_up:
                self._end_locked(PATROL_FAILED, f"Stuck {len(spots)} times on one leg")
            else:
                self._recovering = True
                self._reason = "Not moving; backing out"
        self._nav2.cancel(goal_id)
        if give_up:
            logger.warning("[MarkerPatrol] Stuck %d times on one leg at (%.2f, %.2f); stopping",
                           len(spots), x, y)
            return False
        logger.warning("[MarkerPatrol] Commanded but not moving at (%.2f, %.2f), cmd dir "
                       "(%.2f, %.2f); backing out", x, y, ux, uy)

        # Let the cancel settle so Nav2's commands do not fight the back-out.
        deadline = time.monotonic() + CANCEL_WAIT_S
        while self._nav2.is_busy() and time.monotonic() < deadline:
            if stop_event.wait(0.05):
                return False
        if not self._nav2.is_busy():
            end = time.monotonic() + BACKOUT_S
            while time.monotonic() < end and not stop_event.is_set():
                self.drive_fn(-ux * BACKOUT_SPEED, -uy * BACKOUT_SPEED, 0.0)
                stop_event.wait(0.05)
            self.drive_fn(0.0, 0.0, 0.0)
        if stop_event.is_set():
            return False
        if repeat and self.add_keepout is not None:
            c, s = math.cos(yaw), math.sin(yaw)
            self.add_keepout(x + KEEPOUT_AHEAD_M * (c * ux - s * uy),
                             y + KEEPOUT_AHEAD_M * (s * ux + c * uy), KEEPOUT_RADIUS_M)

        deadline = time.monotonic() + CANCEL_WAIT_S
        while True:
            with self._lock:
                if gen != self._generation:
                    return False
                i = self._active_index or 0
                onward = 1 if self._state == PATROL_RETURNING else self._step_from(i, self._direction)[0]
                target = self._markers[i]
                new_id = self._nav2.navigate_to(
                    target["x"], target["y"], self._heading(self._markers, i, onward))
                if new_id is not None:
                    self._current_goal_id = new_id
                    self._recovering = False
                    self._reason = ("Returning to marker #1"
                                    if self._state == PATROL_RETURNING else None)
                    return True
                if time.monotonic() >= deadline:
                    self._end_locked(PATROL_FAILED, "Nav2 unavailable after backing out")
                    logger.warning("[MarkerPatrol] %s", self._reason)
                    return False
            stop_event.wait(0.1)

    def _end_locked(self, state, reason) -> None:
        self._state, self._reason = state, reason
        self._active_index = self._current_goal_id = None
        self._recovering = False
