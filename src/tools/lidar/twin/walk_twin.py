#!/usr/bin/env python3
"""Move through the scene in a window.

python3 walk_twin.py TWIN_DIR [--no-barriers] [--at X Y [YAW_DEG]]

W A S D move, mouse looks, Shift is faster, Esc frees the mouse, Q quits.
Tab  switch between FLY (through anything) and DRIVE (as the robot: walls stop it, drops do not)
E C  up and down in FLY     V  chase or on-board view in DRIVE
O    ceiling on/off         B  barriers on/off (looks only)     R  back to the start
"""
import argparse
import time
from pathlib import Path

import glfw
import mujoco
import numpy as np

from twin_sim import TwinSim


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('twin', type=Path)
    ap.add_argument('--no-barriers', action='store_true')
    ap.add_argument('--plain', action='store_true', help='without the camera pictures')
    ap.add_argument('--at', type=float, nargs='+')
    ap.add_argument('--seconds', type=float, help='close by itself, for testing')
    a = ap.parse_args()
    print('loading, about 30 s ...', flush=True)
    sim = TwinSim(a.twin, not a.no_barriers, not a.plain and (a.twin / 'scene_painted.xml').exists())
    m, d = sim.m, sim.d
    start = list(sim.meta['start'])
    if a.at:
        start = [a.at[0], a.at[1], np.radians(a.at[2]) if len(a.at) > 2 else 0.]
        sim.reset(start)
    if not glfw.init():
        raise SystemExit('no display')
    glfw.window_hint(glfw.SAMPLES, 4)
    win = glfw.create_window(1600, 900, 'Digital twin', None, None)
    if not win:
        raise SystemExit('could not open a window')
    glfw.make_context_current(win)
    glfw.swap_interval(1)
    m.vis.global_.fovy = 70
    m.vis.map.znear = .02 / m.stat.extent
    m.vis.map.zfar = 250. / m.stat.extent
    opt, cam, scn = mujoco.MjvOption(), mujoco.MjvCamera(), mujoco.MjvScene(m, 3000)
    con = mujoco.MjrContext(m, mujoco.mjtFontScale.mjFONTSCALE_150)
    opt.geomgroup[:] = [1, 1, 1, 1, 1, 0]
    scn.flags[mujoco.mjtRndFlag.mjRND_CULL_FACE] = 0      # walls are single surfaces: show both sides

    st = dict(fly=True, chase=True, free=False, yaw=start[2], pitch=0., pos=np.array([start[0], start[1], 1.5]), last=None)

    def grab(on):
        st['free'], st['last'] = not on, None
        glfw.set_input_mode(win, glfw.CURSOR, glfw.CURSOR_DISABLED if on else glfw.CURSOR_NORMAL)

    def on_key(_, key, sc, act, mods):
        if act != glfw.PRESS:
            return
        if key == glfw.KEY_ESCAPE:
            grab(False)
        elif key == glfw.KEY_Q:
            glfw.set_window_should_close(win, True)
        elif key == glfw.KEY_TAB:
            st['fly'] = not st['fly']
            if st['fly']:
                st['pos'] = np.array([d.qpos[0], d.qpos[1], 1.5])
            else:
                st['yaw'], st['pitch'] = d.qpos[3], -.15
        elif key == glfw.KEY_V:
            st['chase'] = not st['chase']
        elif key == glfw.KEY_O:
            opt.geomgroup[2] ^= 1
        elif key == glfw.KEY_B:
            opt.geomgroup[3] ^= 1
        elif key == glfw.KEY_R:
            sim.reset(start)
            st.update(yaw=start[2], pitch=0., pos=np.array([start[0], start[1], 1.5]))

    def on_mouse(_, x, y):
        if st['free']:
            return
        if st['last']:
            st['yaw'] -= (x - st['last'][0]) * .0022
            st['pitch'] = float(np.clip(st['pitch'] - (y - st['last'][1]) * .0022, -1.5, 1.5))
        st['last'] = (x, y)

    glfw.set_key_callback(win, on_key)
    glfw.set_cursor_pos_callback(win, on_mouse)
    glfw.set_mouse_button_callback(win, lambda *_: grab(True))
    glfw.set_window_focus_callback(win, lambda _, f: None if f else grab(False))
    grab(True)
    print('ready', flush=True)
    t0 = last = time.time()
    n, owed = 0, 0.
    down = lambda k: glfw.get_key(win, k) == glfw.PRESS
    while not glfw.window_should_close(win):
        now = time.time()
        dt, last = min(now - last, .1), now
        fast = down(glfw.KEY_LEFT_SHIFT)
        f, s, u = (down(p) - down(q) for p, q in ((glfw.KEY_W, glfw.KEY_S), (glfw.KEY_A, glfw.KEY_D), (glfw.KEY_E, glfw.KEY_C)))
        cy, sy, cp, sp = np.cos(st['yaw']), np.sin(st['yaw']), np.cos(st['pitch']), np.sin(st['pitch'])
        look = np.array([cy * cp, sy * cp, sp])
        if st['fly']:
            st['pos'] = st['pos'] + (look * f + np.array([-sy, cy, 0]) * s + np.array([0, 0, 1.]) * u) * dt * (12. if fast else 3.)
            eye = st['pos']
        else:
            v = 1.2 if fast else .4
            turn = (st['yaw'] - d.qpos[3] + np.pi) % (2 * np.pi) - np.pi
            owed += dt
            k = int(owed / m.opt.timestep)
            owed -= k * m.opt.timestep
            if k:
                sim.step(v * f, v * s, float(np.clip(4 * turn, -2, 2)), k * m.opt.timestep)
            body = np.array([d.qpos[0], d.qpos[1], d.qpos[2]])
            eye = body + [0, 0, .75] - look * 1.6 if st['chase'] else body + [.34 * np.cos(d.qpos[3]), .34 * np.sin(d.qpos[3]), .30]
            if d.qpos[2] < -4:
                sim.reset(start)
        w, h = glfw.get_framebuffer_size(win)
        mujoco.mjv_updateScene(m, d, opt, None, cam, mujoco.mjtCatBit.mjCAT_ALL, scn)
        for g in scn.camera:
            g.pos[:], g.forward[:] = eye, look
            g.up[:] = [-cy * sp, -sy * sp, cp]
        view = mujoco.MjrRect(0, 0, w, h)
        mujoco.mjr_render(view, scn, con)
        at = eye if st['fly'] else sim.pose
        state = ('FLY' if st['fly'] else 'DRIVE' + ('  FELL' if d.qpos[2] < -.1 else '  touching' if sim.bumped() else '')) + f'   x {at[0]:.1f}  y {at[1]:.1f}'
        mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT, view, state,
                           '', con)
        mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, view,
                           'WASD move | mouse look | Shift fast | Tab fly/drive | E/C up/down | V view | O ceiling | B barriers | R start | Esc mouse | Q quit', '', con)
        glfw.swap_buffers(win)
        glfw.poll_events()
        n += 1
        if a.seconds and now - t0 > a.seconds:
            break
    print(f'{n / (time.time() - t0):.0f} frames/s')
    glfw.terminate()


if __name__ == '__main__':
    main()
