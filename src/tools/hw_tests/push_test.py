#!/usr/bin/env python3
"""How hard can the robot push, and does it stick on a cable? Decides whether it needs stronger motors.

Run it on the robot through the wrapper, which sets up ROS:

    bash scripts/push_test.sh pull  --weight-kg 13.8       # luggage scale
    bash scripts/push_test.sh cable                        # drive over an unplugged cable

pull: tie the scale low on the frame, on the side AWAY from the push, with 1.2 m or more of cord to something that
cannot move. The robot pulls the cord tight, pushes at full power for about 1.5 s and stops; type in the scale's peak.
cable: put the robot 20-30 cm before the cable; it drives up to --distance and reports if it got over.

Commands go through the CBF gate like Nav2's, so keep people and objects at least 1 m away on the side it moves to.
Stops by itself: moved too far, a wheel too fast, no wheel data, CBF changed the command, or Ctrl+C. If the
connection drops, the driver stops the wheels within 0.5 s.
"""
import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

G = 9.81
WHEEL_R = 0.0521                    # m, x3_v2_cad_frames.yaml
STALL_KGCM = 8.3                    # MD520Z56 maker's figure at 12 V
WHEELS = ('FL', 'RL', 'FR', 'RR')
# push direction in degrees from the nose, left positive
DIRS = {'forward': 0.0, 'back': 180.0, 'left': 90.0, 'right': -90.0, 'diag-left': 45.0, 'diag-right': -45.0}
FULL_PWM = 85                       # the driver calls a wheel stalled from here on


def command(name, speed):
    a = math.radians(DIRS[name])
    return round(speed * math.cos(a), 4), round(speed * math.sin(a), 4)


def wheel_targets(vx, vy):
    return [vx - vy, vx + vy, vx + vy, vx - vy]                     # FL RL FR RR, as in wheel_speed_control.py


def rated_push(name, kgcm=STALL_KGCM):
    """Newtons the motors could give in this direction, no losses: rim force times rim speed equals push times speed."""
    vx, vy = command(name, 1.0)
    w = [abs(t) for t in wheel_targets(vx, vy)]
    rim = kgcm * G / 100 / WHEEL_R
    return rim * sum(x for x in w if x > 0.05)


def analyse(enc, targets):
    """enc: [(t, speeds[4], pwm[4])] of one try. What each pushing wheel did."""
    push = [i for i in range(4) if abs(targets[i]) > 0.02]
    full = {i: sum(b[0] - a[0] for a, b in zip(enc, enc[1:]) if abs(b[2][i]) >= FULL_PWM and abs(b[1][i]) < 0.02) for i in push}
    together = sum(b[0] - a[0] for a, b in zip(enc, enc[1:]) if all(abs(b[2][i]) >= FULL_PWM and abs(b[1][i]) < 0.02 for i in push))
    # still turning in the last 0.5 s before the stop: it slipped, or the cord was slack
    tail = [r for r in enc if r[0] > enc[-1][0] - 0.5] if enc else []
    turning = [WHEELS[i] for i in push if tail and statistics.mean(abs(r[1][i]) for r in tail) > 0.4 * abs(targets[i])]
    return dict(pushing=[WHEELS[i] for i in push], stalled_full_power_s={WHEELS[i]: round(v, 2) for i, v in full.items()},
                all_together_s=round(together, 2), turning_at_end=turning, peak_pwm=max((abs(p) for r in enc for p in r[2]), default=0))


def summary(rows, weight_kg):
    """Table lines from pull rows [{direction, newtons, volts_rest, volts_min, ...}]."""
    out = ['%-11s %5s %9s %9s %10s %9s %11s' % ('direction', 'tries', 'median N', 'range N', 'rated N', '% rated', '% weight')]
    for d in DIRS:
        v = [r['newtons'] for r in rows if r['direction'] == d and r.get('newtons') is not None]
        if v:
            m, q = statistics.median(v), rated_push(d)
            out.append('%-11s %5d %9.0f %9s %10.0f %9.0f %11s' % (d, len(v), m, '%.0f-%.0f' % (min(v), max(v)), q, 100 * m / q,
                                                               '%.0f' % (100 * m / weight_kg / G) if weight_kg else '-'))
    sag = [r['volts_rest'] - r['volts_min'] for r in rows if r.get('volts_min') and r.get('volts_rest')]
    if sag:
        out.append('largest battery drop while pushing: %.1f V (reported 10 times a second, so short dips can be missed)' % max(sag))
    return out


def run(a):
    import rclpy
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.signals import SignalHandlerOptions
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Float32

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)       # so Ctrl+C can still send a stop
    n = Node('push_test')
    pub = n.create_publisher(Twist, '/cmd_vel', 10)
    enc, odom, volts, safe = [], [], [], []
    now = time.monotonic
    n.create_subscription(JointState, '/wheel_encoders', lambda m: len(m.velocity) == 4 and len(m.effort) >= 4 and enc.append(
        (now(), list(m.velocity), list(m.effort[:4]))), 50)
    n.create_subscription(Odometry, '/odom', lambda m: odom.append((now(), m.pose.pose.position.x, m.pose.pose.position.y)), 50)
    n.create_subscription(Float32, '/voltage', lambda m: volts.append((now(), m.data)), 10)
    n.create_subscription(Twist, '/cmd_vel_safe', lambda m: safe.append((now(), m.linear.x, m.linear.y)), 50)

    def spin(s):
        end = now() + s
        while now() < end:
            rclpy.spin_once(n, timeout_sec=0.02)

    def send(vx, vy):
        t = Twist()
        t.linear.x, t.linear.y = float(vx), float(vy)
        pub.publish(t)

    def stop():
        for _ in range(10):
            send(0, 0)
            spin(0.05)

    def drive(vx, vy, seconds, far, end_on_stall):
        """One try. Returns (why it stopped, start time, end time, metres moved)."""
        want, top = wheel_targets(vx, vy), max(abs(t) for t in wheel_targets(vx, vy))
        push = [i for i in range(4) if abs(want[i]) > 0.02]
        spin(0.3)
        for q in (enc, odom, volts, safe):
            del q[:-50]
        if not enc or now() - enc[-1][0] > 0.5:
            return 'no wheel data: is the driver running with speed control on?', now(), now(), 0.0
        if not odom or now() - odom[-1][0] > 0.5:
            return 'no /odom', now(), now(), 0.0
        p0, t0, nxt, held, was_full, why, moved = odom[-1][1:], now(), 0.0, {i: 0.0 for i in push}, set(), 'time', 0.0
        last_t = enc[-1][0]
        while now() - t0 < seconds:
            if now() >= nxt:
                send(vx, vy)
                nxt = now() + 0.05
            rclpy.spin_once(n, timeout_sec=0.01)
            moved = math.hypot(odom[-1][1] - p0[0], odom[-1][2] - p0[1])
            if moved > far:
                why = 'distance'
                break
            if max(abs(w) for w in enc[-1][1]) > 2 * top + 0.15:
                why = 'a wheel ran too fast'
                break
            if now() - enc[-1][0] > 0.4:
                why = 'wheel data stopped (did the motor board brown out?)'
                break
            if now() - t0 > 0.8:
                s = [r for r in safe if r[0] > now() - 0.4]
                if not s:
                    why = 'nothing on /cmd_vel_safe: is x3_server running?'
                    break
                mx, my = (statistics.mean(r[i] for r in s) for i in (1, 2))
                v = math.hypot(vx, vy)
                if (mx * vx + my * vy) / v < 0.5 * v or abs(mx * vy - my * vx) / v > 0.35 * v:
                    why = 'the CBF or motor lock changed the command (%.2f, %.2f instead of %.2f, %.2f)' % (mx, my, vx, vy)
                    break
            if enc[-1][0] > last_t:                          # full power without turning, then PWM 0: the driver's stall cut-off
                last_t = enc[-1][0]
                for i in push:
                    if abs(enc[-1][2][i]) >= FULL_PWM and abs(enc[-1][1][i]) < 0.02:
                        held[i] = held[i] or last_t
                    else:
                        if held[i] and last_t - held[i] > 1.2 and enc[-1][2][i] == 0:
                            was_full.add(i)
                        held[i] = 0.0
                if end_on_stall and was_full:
                    why = 'stalled'
                    break
        t1 = now()
        stop()
        return why, t0, t1, moved

    out = Path(a.out or time.strftime('artifacts/push-test-%Y-%m-%d')).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    f = out / time.strftime(f'{a.mode}-%H%M%S.json')
    rows = []

    def keep():
        f.write_text(json.dumps(dict(mode=a.mode, weight_kg=a.weight_kg, speed=a.speed, time=time.strftime('%F %T'), rows=rows)))

    unit = {'kg': G, 'lb': 0.45359 * G, 'n': 1.0}[a.unit]
    print(next(q for q in ('\n' + __doc__).replace('\ncable:', '\n\ncable:').split('\n\n') if q.startswith(a.mode + ':')))
    try:
        for d in a.directions:
            vx, vy = command(d, a.speed)
            for k in range(a.tries):
                where = 'cord on the opposite side, scale zeroed' if a.mode == 'pull' else 'robot 20-30 cm before the cable'
                ans = input(f'\n{d.upper()}  try {k + 1}/{a.tries}: {where}, everyone 1 m clear. Enter = go, s = skip, q = finish: ').strip().lower()
                if ans == 'q':
                    raise KeyboardInterrupt
                if ans == 's':
                    continue
                spin(0.3)
                rest = volts[-1][1] if volts else None
                why, t0, t1, moved = drive(vx, vy, 8.0, a.distance, True)
                E = [e for e in enc if t0 <= e[0] <= t1]
                V = [v for t, v in volts if t0 <= t <= t1 + 0.2]
                r = dict(direction=d, attempt=k + 1, ended=why, seconds=round(t1 - t0, 2), moved_m=round(moved, 3), volts_rest=rest,
                         volts_min=min(V) if V else None, **analyse(E, wheel_targets(vx, vy)),
                         trace=[(round(e[0] - t0, 3), [round(w, 3) for w in e[1]], e[2]) for e in E])
                print(f"  ended: {why}; moved {100 * moved:.0f} cm; full power without turning {r['stalled_full_power_s']} s"
                      + (f"; battery {rest:.1f} -> {r['volts_min']:.1f} V" if V and rest else ''))
                if a.mode == 'pull':
                    if r['turning_at_end']:
                        print('  Wheels were still turning:', *r['turning_at_end'], '- slipping, or the cord was slack. That reading is grip, not motor limit.')
                    s = '' if why != 'stalled' and not r['turning_at_end'] else input(f'  peak on the scale in {a.unit} (Enter = no reading): ').strip().replace(',', '.')
                    try:
                        r['newtons'] = round(float(s) * unit, 1) if s else None
                    except ValueError:
                        print('  not a number, left empty')
                        r['newtons'] = None
                else:
                    r['result'] = {'distance': 'crossed', 'stalled': 'STUCK'}.get(why, 'unclear')
                    print('  ->', r['result'])
                rows.append(r)
                keep()
    except (KeyboardInterrupt, EOFError):
        print('\nfinishing')
    finally:
        stop()
    keep()
    if a.mode == 'pull':
        print('\n' + '\n'.join(summary(rows, a.weight_kg)))
    else:
        print('\n%-11s %8s %6s %8s' % ('direction', 'crossed', 'stuck', 'unclear'))
        for d in a.directions:
            c = [r['result'] for r in rows if r['direction'] == d]
            if c:
                print('%-11s %8d %6d %8d' % (d, c.count('crossed'), c.count('STUCK'), c.count('unclear')))
    print('saved', f.resolve())
    n.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=('pull', 'cable'))
    ap.add_argument('--directions', nargs='+', choices=list(DIRS))
    ap.add_argument('--tries', type=int, default=3)
    ap.add_argument('--speed', type=float, help='m/s asked for; default 0.12 pull, 0.26 cable (patrol speed)')
    ap.add_argument('--distance', type=float, help='most it may move, m; default 0.5 pull, 0.8 cable')
    ap.add_argument('--weight-kg', type=float)
    ap.add_argument('--unit', choices=('kg', 'lb', 'n'), default='kg')
    ap.add_argument('--out')
    a = ap.parse_args()
    pull = a.mode == 'pull'
    a.directions = a.directions or (['forward', 'diag-right', 'left'] if pull else ['forward', 'diag-right'])
    a.speed = a.speed or (0.12 if pull else 0.26)
    a.distance = a.distance or (0.5 if pull else 0.8)
    if not 0.05 <= a.speed <= 0.3 or not 0.1 <= a.distance <= 1.5:
        ap.error('speed must be 0.05-0.3 m/s and distance 0.1-1.5 m')
    if not sys.stdin.isatty() and not a.out:
        ap.error('needs a terminal: ssh -t ...')
    run(a)


if __name__ == '__main__':
    main()
