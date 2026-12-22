"""The robot-side F710 reader, fed joystick events through a pipe."""
import os
import struct

import pytest

import robot_gamepad as rg

ROT, STRAFE, FWD, BOOST = 0, 3, 4, 5
A, LB, START = 0, 4, 7


@pytest.fixture
def rig():
    r, w = os.pipe()
    os.set_blocking(r, False)
    now = [100.0]
    pad = rg.RobotGamepad(pattern="/nonexistent", clock=lambda: now[0])
    pad._fd = r

    def send(kind, number, value):
        os.write(w, struct.pack("IhBB", 0, value, kind, number))
    yield pad, send, now, w
    pad.close()
    try:
        os.close(w)
    except OSError:
        pass


def test_sticks_do_nothing_without_lb(rig):
    pad, send, _, _ = rig
    send(2, FWD, -32767)
    assert pad.poll() == ([], None)


def test_directions_and_speeds_match_the_browser(rig):
    pad, send, _, _ = rig
    send(1, LB, 1)
    send(2, FWD, -32767)
    assert pad.poll()[1] == (0.20, 0.0, 0.0)       # stick up = forward
    send(2, BOOST, 32767)
    assert pad.poll()[1] == (0.45, 0.0, 0.0)
    send(2, BOOST, -32767)
    send(2, FWD, 0)
    send(2, STRAFE, 32767)
    send(2, ROT, 32767)
    assert pad.poll()[1] == (0.0, -0.20, -0.5)     # right = strafe right, rotate clockwise


def test_release_sends_one_stop_then_goes_quiet(rig):
    pad, send, _, _ = rig
    send(1, LB, 1)
    send(2, FWD, -32767)
    pad.poll()
    send(1, LB, 0)
    assert pad.poll()[1] == (0.0, 0.0, 0.0)
    assert pad.poll()[1] is None


def test_silence_while_moving_stops_until_lb_is_pressed_again(rig):
    pad, send, now, _ = rig
    send(1, LB, 1)
    send(2, FWD, -32767)
    pad.poll()
    now[0] += rg.SILENCE_S + 0.1
    assert pad.poll()[1] == (0.0, 0.0, 0.0)
    send(2, FWD, -32000)
    assert pad.poll()[1] is None
    send(1, LB, 0)
    send(1, LB, 1)
    assert pad.poll()[1][0] > 0


def test_unplugging_while_driving_stops(rig):
    pad, send, _, w = rig
    send(1, LB, 1)
    send(2, FWD, -32767)
    pad.poll()
    os.close(w)
    assert pad.poll()[1] == (0.0, 0.0, 0.0)
    assert not pad.connected


def test_state_replayed_at_open_cannot_drive_or_press(rig):
    pad, send, _, _ = rig
    send(0x81, LB, 1)
    send(0x81, A, 1)
    send(0x82, FWD, -32767)
    assert pad.poll() == ([], None)


def test_stop_button_disarms_and_start_enables(rig):
    pad, send, _, _ = rig
    send(1, LB, 1)
    send(2, FWD, -32767)
    pad.poll()
    send(1, A, 1)
    assert pad.poll() == (["stop"], (0.0, 0.0, 0.0))
    send(1, A, 0)
    send(1, START, 1)
    assert pad.poll() == (["enable"], None)        # LB must be pressed again


def test_server_loop_drives_stops_and_survives_errors(monkeypatch):
    import ast
    import asyncio
    import logging
    import time
    from pathlib import Path
    tree = ast.parse((Path(rg.__file__).parent / "server_x3.py").read_text())
    fn = [n for n in tree.body if getattr(n, "name", "") == "robot_gamepad_loop"]
    steps = [([], (0.2, 0.0, 0.0)), RuntimeError("boom"), (["stop"], (0.0, 0.0, 0.0)),
             ([], (0.2, 0.0, 0.0)), (["enable"], None), ([], (0.1, 0.0, 0.0))]
    sent, states = [], []

    class FakePad:
        connected = True

        def poll(self):
            step = steps.pop(0)
            env["_shutting_down"] = not steps
            if isinstance(step, Exception):
                raise step
            return step

        def close(self):
            pass

    async def broadcast(msg):
        states.append(msg["enabled"])

    def set_motors(on):
        env["motors_enabled"] = on
        return True
    env = dict(asyncio=asyncio, time=time, logger=logging.getLogger("t"), _shutting_down=False,
               motors_enabled=True, is_auto_driving=False, _broadcast_json=broadcast,
               _stop_all_motion=lambda: set_motors(False), _resume_motion=lambda: set_motors(True),
               _enqueue_motion=lambda *a, instant: sent.append(a))
    monkeypatch.setattr(rg, "RobotGamepad", FakePad)
    exec(compile(ast.Module(body=fn, type_ignores=[]), "server", "exec"), env)
    asyncio.run(env["robot_gamepad_loop"]())
    assert sent == [(0.2, 0.0, 0.0), (0.1, 0.0, 0.0)]     # nothing while stopped
    assert states == [False, True]


def test_event_node_of_the_same_pad_is_not_opened(tmp_path):
    (tmp_path / "F710-event-joystick").touch()
    pad = rg.RobotGamepad(pattern=str(tmp_path / "*-joystick"))
    pad.poll()
    assert not pad.connected
