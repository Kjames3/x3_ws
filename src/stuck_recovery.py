"""Detect "commanded to move but not moving", shared by Auto-Explore and the marker patrol.

The map pose is compared with the command, because Nav2 cannot see this case: it keeps
commanding while the wheels are caught or stalled (2026-12-21, patrol-r2: 42 s and 33 s).
"""

from __future__ import annotations

import math

STUCK_WINDOW_S = 4.0
STUCK_MOVE_M = 0.04
STUCK_TURN_RAD = 0.15
STUCK_MIN_CMD_V = 0.05
STUCK_MIN_CMD_W = 0.25


def is_stuck(history, now, pose, cmd, window_s=STUCK_WINDOW_S):
    """Add one sample to `history`; True once a full window was commanded but not driven.

    pose: map-frame (x, y, yaw). cmd: (vx, vy, wz, age_s) or None.
    """
    vx, vy, wz, age = cmd if cmd is not None else (0.0, 0.0, 0.0, math.inf)
    moving = age < 0.5 and (math.hypot(vx, vy) >= STUCK_MIN_CMD_V or abs(wz) >= STUCK_MIN_CMD_W)
    history.append((now, pose[0], pose[1], pose[2], moving, (vx, vy)))
    while history and now - history[0][0] > window_s:
        history.pop(0)
    if not history or now - history[0][0] < window_s - 0.5:
        return False
    if not all(h[4] for h in history):
        return False
    _, x0, y0, a0 = history[0][:4]
    moved = math.hypot(pose[0] - x0, pose[1] - y0)
    turned = abs(math.atan2(math.sin(pose[2] - a0), math.cos(pose[2] - a0)))
    return moved < STUCK_MOVE_M and turned < STUCK_TURN_RAD


def command_direction(history):
    """Unit vector (body frame) of the mean command in `history`; forward if there is none."""
    vx = sum(h[5][0] for h in history) / len(history)
    vy = sum(h[5][1] for h in history) / len(history)
    n = math.hypot(vx, vy)
    return (vx / n, vy / n) if n > 1e-3 else (1.0, 0.0)
