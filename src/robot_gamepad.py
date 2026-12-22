"""Logitech F710 whose USB receiver is plugged into the robot (no browser, no Wi-Fi).

The pad's switch must be on X: in D mode the Jetson kernel's logitech driver fails
to probe and no joystick device appears.

  hold LB         enable driving (released = stop)
  right stick     forward / strafe        left stick X   rotate
  RT              boost, same speeds as the browser gamepad
  A               stop everything (latched, like the GUI Stop)
  START           enable movement again after a stop

Bench check without moving anything (prints what would be sent):
  python3 src/robot_gamepad.py
"""
from __future__ import annotations

import glob
import os
import struct
import time

DEVICE_GLOB = "/dev/input/by-id/*Logitech*F710*-joystick"
_EVENT = struct.Struct("IhBB")        # linux/joystick.h js_event
_BUTTON, _AXIS, _INIT = 0x01, 0x02, 0x80
_AX_ROT, _AX_STRAFE, _AX_FWD, _AX_BOOST = 0, 3, 4, 5      # xpad axis order
_BTN_A, _BTN_LB, _BTN_START = 0, 4, 7                     # xpad button order

DEADZONE = 0.1
BASE_SCALE, FAST_SCALE = 0.20, 0.45   # m/s, keep equal to pollGamepad() in web/main.js
BASE_ROT, FAST_ROT = 0.5, 1.0         # rad/s
# Backup for a lost pad. The pad only reports changes, so a stick held steady is silent
# too: 1 s here stopped normal driving after ~2 s. In a battery-pull test on 2026-12-21
# the receiver appeared to report LB released, which stops the robot without this.
SILENCE_S = 10.0


def d_mode_receiver_present(root="/sys/bus/usb/devices"):
    for path in glob.glob(os.path.join(root, "*", "idProduct")):
        try:
            with open(path) as f, open(os.path.join(os.path.dirname(path), "idVendor")) as v:
                if f.read().strip() == "c219" and v.read().strip() == "046d":
                    return True
        except OSError:
            pass
    return False


class RobotGamepad:
    """poll() returns (actions, command). actions holds "stop" / "enable" button presses.

    command is (vx, vy, omega) to send now, or None to send nothing, so an idle pad
    never overrides the browser or Nav2. Releasing LB gives one zero command.
    """

    def __init__(self, pattern=DEVICE_GLOB, clock=time.monotonic):
        self._pattern, self._clock = pattern, clock
        self._fd = None
        self._next_open = 0.0
        self._was_driving = False
        self._reset()

    @property
    def connected(self):
        return self._fd is not None

    def _reset(self):
        self._axes, self._buttons = {}, {}
        self._armed = False           # LB must be pressed after connecting or going silent
        self._last_event = float("-inf")

    def close(self):
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
        self._reset()

    def _open(self):
        now = self._clock()
        if now < self._next_open:
            return
        self._next_open = now + 1.0
        for path in glob.glob(self._pattern):
            if "-event-" in path:     # evdev node of the same pad, different record format
                continue
            try:
                self._fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
                self._reset()
                return
            except OSError:
                pass

    def poll(self):
        if self._fd is None:
            self._open()
        actions = []
        if self._fd is not None:
            try:
                while True:
                    data = os.read(self._fd, _EVENT.size * 64)
                    if not data:
                        self.close()
                        break
                    self._feed(data, actions)
            except BlockingIOError:
                pass
            except OSError:           # unplugged, or the switch moved to D
                self.close()
        return actions, self._command()

    def _feed(self, data, actions):
        for _ms, value, kind, number in _EVENT.iter_unpack(data):
            if kind & _INIT:          # state replayed at open, not something the user did
                continue
            self._last_event = self._clock()
            if kind == _AXIS:
                self._axes[number] = max(-1.0, value / 32767.0)
            elif kind == _BUTTON:
                self._buttons[number] = value
                if number == _BTN_LB:
                    self._armed = bool(value)
                elif value and number == _BTN_A:
                    actions.append("stop")
                elif value and number == _BTN_START:
                    actions.append("enable")

    def _command(self):
        if self._armed and self._clock() - self._last_event > SILENCE_S and self._moving():
            self._armed = False
        if self._buttons.get(_BTN_A):
            self._armed = False
        if not self._armed:
            stop, self._was_driving = self._was_driving, False
            return (0.0, 0.0, 0.0) if stop else None
        self._was_driving = True
        return self._velocity()

    def _moving(self):
        return any(self._velocity())

    def _velocity(self):
        def stick(axis):
            v = self._axes.get(axis, 0.0)
            return 0.0 if abs(v) < DEADZONE else (1 if v > 0 else -1) * abs(v) ** 1.5
        boost = (self._axes.get(_AX_BOOST, -1.0) + 1.0) / 2.0
        move = BASE_SCALE + boost * (FAST_SCALE - BASE_SCALE)
        rot = BASE_ROT + boost * (FAST_ROT - BASE_ROT)
        # "+ 0.0" turns -0.0 into 0.0
        return (round(-stick(_AX_FWD) * move, 2) + 0.0,
                round(-stick(_AX_STRAFE) * move, 2) + 0.0,
                round(-stick(_AX_ROT) * rot, 2) + 0.0)


def main():
    pad, was, last = RobotGamepad(), None, None
    while True:
        actions, cmd = pad.poll()
        if cmd is None and pad._moving():
            cmd = "none: sticks moving but LB is not held"
        if pad.connected != was:
            was = pad.connected
            print("connected" if was else "no pad" + (
                " (switch is on D, move it to X)" if d_mode_receiver_present() else ""), flush=True)
        if actions or cmd != last:
            print(actions or "", "vx vy omega =", cmd, flush=True)
            last = cmd
        time.sleep(0.05)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
