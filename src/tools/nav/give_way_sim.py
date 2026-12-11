#!/usr/bin/env python3
"""Does the live safety stack let the robot step out of a head-on walker's path?

Closed-loop synthetic scenes through the REAL stack, with the defaults in
server_x3.py: HolonomicCBFFilter (footprint 0.32/0.32/0.293/0.293, margin 0.05,
gamma 1, person radius 0.25, person gamma 1, person rows soft), the mover gate
(person within 1.8 m, faster than 0.15 m/s), the lidar range gate (returns
0.12-1.0 m only, so a walker's legs join as a firm static point inside 1 m) and
people_buffer.cap_velocity. The robot is a point mass with a command delay and
an acceleration limit.

Policies for the NOMINAL command (what the operator / planner asks for):
  still      u_nom = 0                       (the parked robot of the lab tests)
  strafe     u_nom = (0, +-s) from range R   (oracle: knows which way, from when)
and each can be run with the filter bypassed ("raw", what an offline replay that
ignores the filter assumes) or through the stack ("stack").

Scenes: walker starts 5 m ahead, walks straight at the robot's start point at v
(lateral offset e), on an open floor or with a wall at lateral distance `wall`
on the side the robot strafes toward.

Read the limits before quoting a number: the walker never reacts, the sim robot
is a point mass, no ToF, no person memory, tracker velocity is exact.

  python3 src/tools/nav/give_way_sim.py            # the tables in PROGRESS.md
"""
import argparse
import math
import os
import sys

import numpy as np

_SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _SRC)
sys.path.insert(0, os.path.join(_SRC, 'src'))
sys.path.insert(0, os.path.join(_SRC, 'src', 'tools'))
from cbf_filter import HolonomicCBFFilter          # noqa: E402
from people_buffer import cap_velocity             # noqa: E402

# ── server_x3.py defaults ──
FOOTPRINT = (0.32, 0.32, 0.293, 0.293)
MARGIN = 0.05
GAMMA = 1.0
PERSON_R = 0.25
PERSON_GAMMA = 1.0
MOVER_RANGE = 1.8
MOVER_MIN_SPEED = 0.15
SCAN_MIN, SCAN_MAX = 0.12, 1.0
CONTACT_M = 0.55          # centre distance; the same figure as the 2026-12-08 sidestep replay
DT = 0.05
DELAY_S = 0.3
ACCEL = 1.0


def make_filter(cone=False, **kw):
    cls = ConeFilter if cone else HolonomicCBFFilter
    return cls(gamma=GAMMA, footprint=FOOTPRINT, margin=MARGIN, **kw)


class ConeFilter(HolonomicCBFFilter):
    """PROTOTYPE, offline only: a person's row is a collision-cone half-plane on one side.

    The live row is radial, n = person -> robot: it can only ask for a retreat, and for a
    walker closing at v it asks for v - gamma*spare, which uses up the wheel-speed budget.
    Here the relative velocity w = u - v_p must leave the cone of directions that hit a disc
    of radius R round the person: n_s . w >= slack, n_s the normal of the chosen tangent
    (side s = +-1). A walker who would pass wider than R is outside the cone, so the row is
    already met and the robot does not move for them. Inside R, or when the walker is not
    closing, the original radial row is kept.

    The side comes from side_scores(): cheaper required lateral speed, minus a penalty when
    the static points leave little room on that side, held for hold_s.
    """

    def __init__(self, *a, cone_r=0.62, slack=0.05, hold_s=1.5, room_margin=0.10,
                 horizon=3.5, inflate_deg=0.0, **kw):
        super().__init__(*a, **kw)
        self.cone_r, self.slack, self.hold_s = cone_r, slack, hold_s
        self.room_margin, self.horizon, self.inflate = room_margin, horizon, math.radians(inflate_deg)
        self.side, self.side_t, self.now = 0, -1e9, 0.0
        self.last = None

    def _normal(self, p, side):
        """Unit normal of the tangent to the (inflated) cone on `side`, pointing away from the cone."""
        d = math.hypot(*p)
        alpha = math.asin(min(self.cone_r / d, 0.999)) + self.inflate
        edge = math.atan2(p[1], p[0]) + side * min(alpha, 1.5)
        return np.array([-math.sin(edge), math.cos(edge)]) * side

    def pick_side(self, p, vp, static_pts):
        """Side with the smaller lateral move that the room allows; held for hold_s.

        m: where the walker crosses the robot's lateral axis, from the robot's position now.
        Going to +y must gain m + R of clearance, going to -y must gain R - m. The room on a
        side is measured from the same position, so moving does not change the margin.
        """
        m = p[1] - p[0] * vp[1] / vp[0] if vp[0] < -0.05 else p[1]
        R = self.cone_r + math.tan(self.inflate) * math.hypot(*p) * 0.5
        need = {+1: max(0.0, m + R), -1: max(0.0, R - m)}
        score = {}
        for sd in (+1, -1):
            gaps = [sd * q[1] for q in static_pts if abs(q[0]) < 0.8 and sd * q[1] > 0.0]
            room = (min(gaps) - 0.293 - MARGIN) if gaps else 9.0
            slack_room = room - need[sd]
            score[sd] = need[sd] + (0.0 if slack_room >= self.room_margin else 5.0 - slack_room)
        best = min(score, key=score.get)
        held = self.side != 0 and (self.now - self.side_t) < self.hold_s
        if held and (score[self.side] < 5.0 or score[best] >= 5.0):
            return self.side                     # never leaves a feasible side for another
        if self.side != 0 and score[self.side] < 5.0 and score[best] >= score[self.side] - 0.15:
            return self.side                     # hysteresis once the hold has run out
        if best != self.side:
            self.side, self.side_t = best, self.now
        return best

    def constraint_rows(self, robot_pos, obstacles, obstacle_velocities=None, omega=0.0,
                        obstacle_radii=None, obstacle_gammas=None, with_keep=False):
        n, c, keep = super().constraint_rows(robot_pos, obstacles, obstacle_velocities, omega,
                                             obstacle_radii, obstacle_gammas, with_keep=True)
        if obstacle_radii is not None and obstacle_velocities is not None:
            radii = np.asarray(obstacle_radii, float)[keep]
            obs = np.asarray(obstacles, float).reshape(-1, 2)[keep]
            vel = np.asarray(obstacle_velocities, float).reshape(-1, 2)[keep]
            static = [tuple(q) for q in obs[radii == 0.0]]
            for i in np.flatnonzero(radii > 0.0):
                p, vp = obs[i], vel[i]
                d = math.hypot(*p)
                closing = -(p @ vp) / max(d, 1e-9)
                if d <= self.cone_r + 0.05 or d > self.horizon or closing < 0.1:
                    continue
                sd = self.pick_side(p, vp, static)
                ns = self._normal(p, sd)
                # row convention n . u >= c ; the radial row's n points person -> robot
                n[i], c[i] = ns, float(ns @ vp) + self.slack
                self.last = (sd, d)
        return (n, c, keep) if with_keep else (n, c)


def lidar_points(robot, walker, wall_y, wall_x=(-3.0, 6.0), wall2_y=None):
    """What the 0.12-1.0 m scan gate hands the CBF, in body axes (robot heading fixed)."""
    pts = []
    for wy in (wall_y, wall2_y):
        if wy is not None:
            xs = np.arange(wall_x[0], wall_x[1], 0.05)
            pts.extend((x - robot[0], wy - robot[1]) for x in xs)
    pts.append((walker[0] - robot[0], walker[1] - robot[1]))      # the walker's legs
    pts = [p for p in pts if SCAN_MIN < math.hypot(*p) < SCAN_MAX]
    return pts


def run(policy, side=+1, speed=1.2, strafe=0.45, trigger=2.5, offset=0.0, wall=None,
        through_stack=True, with_legs=True, people_cap=True, t_end=9.0, cone=False,
        mover_range=MOVER_RANGE, drive=0.0, cone_kw=None, wall2=None, vel_noise=None, seed=0):
    """One scene. Returns a dict of scores. side +1 = robot strafes toward +y."""
    filt = make_filter(cone, **(cone_kw or {}))
    robot = np.zeros(2)
    vel = np.zeros(2)
    walker = np.array([5.0, offset])
    wv = np.array([-speed, 0.0])
    queue = []
    wall_y = None if wall is None else side * wall
    rng = np.random.default_rng(seed)
    bias = 0.0 if vel_noise is None else math.radians(rng.normal(0.0, vel_noise))
    min_centre = 9.0
    min_clear = 9.0
    peak_lat = 0.0
    retreat = 0.0
    asked = got = 0.0
    n_active = 0
    t = 0.0
    while t < t_end:
        rel = walker - robot
        d = math.hypot(*rel)
        filt.now = t
        nominal = np.array([drive, 0.0])
        if policy == 'strafe' and rel[0] < trigger:
            nominal = np.array([0.0, side * strafe])
        if through_stack:
            obs = lidar_points(robot, walker, wall_y, wall2_y=wall2) if with_legs else \
                [p for p in lidar_points(robot, walker, wall_y, wall2_y=wall2)
                 if not (abs(p[0] - rel[0]) < 1e-9 and abs(p[1] - rel[1]) < 1e-9)]
            vels = [(0.0, 0.0)] * len(obs)
            radii = [0.0] * len(obs)
            gams = [GAMMA] * len(obs)
            soft = [False] * len(obs)
            mover = rel[0] < mover_range and rel[0] > -0.5 and speed > MOVER_MIN_SPEED
            if mover:
                obs = obs + [tuple(rel)]
                if vel_noise is None:
                    seen_v = wv
                else:
                    a = bias + math.radians(rng.normal(0.0, vel_noise * 0.5))
                    ca, sa = math.cos(a), math.sin(a)
                    seen_v = np.array([ca * wv[0] - sa * wv[1], sa * wv[0] + ca * wv[1]]) * (1 + rng.normal(0, 0.08))
                vels.append(tuple(seen_v))
                radii.append(PERSON_R)
                gams.append(PERSON_GAMMA)
                soft.append(True)
            cmd = np.array(filt.filter_twist(nominal[0], nominal[1], 0.0, (0.0, 0.0), obs,
                                             vels if obs else None, radii, gams, soft)[:2]) \
                if obs else nominal.copy()
            if people_cap:
                cmd = np.array(cap_velocity(cmd[0], cmd[1], [tuple(rel)]))
        else:
            cmd = nominal
        queue.append(cmd)
        applied = queue[max(0, len(queue) - 1 - int(round(DELAY_S / DT)))]
        dv = applied - vel
        step = ACCEL * DT
        n = np.linalg.norm(dv)
        vel = applied if n <= step else vel + dv / n * step
        robot = robot + vel * DT
        walker = walker + wv * DT
        t += DT
        rel = walker - robot
        min_centre = min(min_centre, math.hypot(*rel))
        q = np.abs(rel - np.array([0.0, 0.0])) - np.array([0.32, 0.293])
        outline = math.hypot(max(q[0], 0.0), max(q[1], 0.0))
        min_clear = min(min_clear, outline - PERSON_R)
        peak_lat = max(peak_lat, abs(robot[1]) if cone else side * robot[1])
        retreat = max(retreat, -robot[0])
        if policy == 'strafe' and rel[0] < trigger and rel[0] > -0.3:
            asked += strafe
            got += max(side * vel[1], 0.0)
            n_active += 1
        if wall is not None and side * robot[1] > wall - 0.293 - 0.02:
            pass
        if rel[0] < -1.0:
            break
    side_used = getattr(filt, 'side', 0)
    return dict(side=side_used, lat_signed=float(robot[1]), contact=min_centre < CONTACT_M, min_centre=min_centre, min_clear=min_clear,
                lateral=peak_lat, retreat=retreat, delivered=(got / asked) if asked else float('nan'))


OFFSETS = tuple(np.round(np.arange(-0.3, 0.31, 0.1), 2))     # walker's lateral miss of the robot's start point


def sweep(policy, through_stack, speeds, triggers, strafes, offsets=OFFSETS, **kw):
    rows = []
    for v in speeds:
        for R in triggers:
            for s in strafes:
                res = [run(policy, speed=v, trigger=R, strafe=s, offset=e, through_stack=through_stack, **kw)
                       for e in offsets]
                rows.append((v, R, s,
                             100.0 * np.mean([r['contact'] for r in res]),
                             float(np.mean([r['lateral'] for r in res])),
                             float(np.mean([r['retreat'] for r in res])),
                             float(np.nanmean([r['delivered'] for r in res])) if policy == 'strafe' else float('nan')))
    return rows


def table(title, rows):
    print('\n' + title)
    print('| walker m/s | trigger m | strafe m/s | contact % | sideways m | back m | strafe delivered % |')
    print('|---|---|---|---|---|---|---|')
    for v, R, s, c, lat, back, dl in rows:
        print('| %.1f | %s | %s | %3.0f | %.2f | %.2f | %s |' % (
            v, '-' if R is None else '%.1f' % R, '-' if s is None else '%.2f' % s, c, lat, back,
            '-' if math.isnan(dl) else '%.0f' % (100 * dl)))


def rate(n_seeds=1, **kw):
    """Contact %, mean |sideways|, mean back, mean overlap-free clearance over offsets x seeds."""
    offs = kw.pop('offsets', OFFSETS)
    res = [run(offset=e, seed=k, **kw) for e in offs for k in range(n_seeds)]
    return (100.0 * np.mean([r['contact'] for r in res]),
            float(np.mean([abs(r['lat_signed']) for r in res])),
            float(np.mean([r['retreat'] for r in res])),
            100.0 * np.mean([r['min_clear'] < 0 for r in res]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--speeds', type=float, nargs='+', default=[0.8, 1.2, 1.6])
    ap.add_argument('--triggers', type=float, nargs='+', default=[1.8, 2.5, 3.5])
    ap.add_argument('--strafes', type=float, nargs='+', default=[0.26, 0.45])
    ap.add_argument('--part', default='ABCDE', help='which tables: A B C D (live stack) E (cone prototype)')
    ap.add_argument('--report', action='store_true', help='also write artifacts/runs/<time>_give_way_sim/')
    a = ap.parse_args()
    if a.report:
        import contextlib
        import io
        from tools.common.run_report import RunReport
        rep = RunReport('give_way_sim', dataset='synthetic head-on walker scenes')
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            _tables(a)
        text = buf.getvalue()
        (rep.dir / 'tables.md').write_text(text)
        print(text)
        print('written', rep.finish(note='synthetic, non-reacting walker, point-mass robot; see the module doc'))
        return
    _tables(a)


def _tables(a):

    if 'A' in a.part:
        table('A. parked robot, nothing asked (today): the stack alone',
              [(v, None, None) + r[3:6] + (float('nan'),) for v in a.speeds
               for r in [sweep('still', True, [v], [None], [None])[0]]])
    if 'B' in a.part:
        for stack in (False, True):
            table('B. oracle strafe, %s' % ('filter + cap bypassed (what an offline replay assumes)' if not stack
                                            else 'through CBF + people cap (live stack)'),
                  sweep('strafe', stack, a.speeds, a.triggers, a.strafes))
    if 'C' in a.part:
        table('C. oracle strafe through the stack, wall 0.9 m on that side',
              sweep('strafe', True, a.speeds, a.triggers, a.strafes, wall=0.9))
    if 'D' in a.part:
        print('\nD. which part of the stack removes the strafe (trigger 2.5 m, strafe 0.45 m/s)')
        print('| walker m/s | stack | contact % | strafe delivered % |')
        print('|---|---|---|---|')
        for v in (0.8, 1.2, 1.6):
            for name, kw in (('bypassed', dict(through_stack=False)),
                             ('full stack', {}),
                             ('no people cap', dict(people_cap=False)),
                             ('no leg point', dict(with_legs=False)),
                             ('no cap, no legs (person row only)', dict(people_cap=False, with_legs=False))):
                res = [run('strafe', speed=v, trigger=2.5, strafe=0.45, offset=e, **kw) for e in OFFSETS]
                print('| %.1f | %s | %3.0f | %.0f |' % (v, name, 100 * np.mean([r['contact'] for r in res]),
                                                      100 * np.nanmean([r['delivered'] for r in res])))
    if 'E' in a.part:
        print('\nE. collision-cone person row (prototype), nothing asked of the robot unless noted')
        print('Contact = centre distance < 0.55 m; overlap = person disc touches the outline. '
              '"sideways"/"back" are the robot\'s travel. 5 noise seeds where noise is on.')
        print('| scene | walker m/s | contact % | overlap % | sideways m | back m |')
        print('|---|---|---|---|---|---|')
        def line(name, v, **kw):
            c, lat, back, ov = rate(speed=v, **kw)
            print('| %s | %.1f | %3.0f | %3.0f | %.2f | %.2f |' % (name, v, c, ov, lat, back))
        base = dict(policy='still', cone=True, mover_range=3.5)
        for v in a.speeds:
            line('today: radial row (parked)', v, policy='still')
        for v in a.speeds:
            line('cone, open floor', v, **base)
        for v in a.speeds:
            line('cone, mover range 1.8 m (today gate)', v, **{**base, 'mover_range': 1.8})
        for v in a.speeds:
            line('cone, people cap off', v, **base, people_cap=False)
        for v in a.speeds:
            line('cone, wall 0.9 m on +y', v, **base, wall=0.9)
        for v in a.speeds:
            line('today: radial row, wall 0.9 m on +y', v, policy='still', wall=0.9)
        for v in a.speeds:
            line('cone, wall 0.7 m on +y (tight)', v, **base, wall=0.7)
        for v in a.speeds:
            line('cone, corridor 2.2 m wide', v, **base, wall=1.1, wall2=-1.1)
        for v in a.speeds:
            line('cone, corridor 1.6 m wide', v, **base, wall=0.8, wall2=-0.8)
        for v in a.speeds:
            line('cone, tracker heading noise 10 deg', v, **base, vel_noise=10.0, n_seeds=5)
        for v in a.speeds:
            line('cone, tracker heading noise 25 deg', v, **base, vel_noise=25.0, n_seeds=5)
        for infl in (10.0, 20.0):
            for v in a.speeds:
                line('cone +%d deg margin, heading noise 10 deg' % infl, v, **base, vel_noise=10.0, n_seeds=5,
                     cone_kw=dict(inflate_deg=infl))
            for v in a.speeds:
                line('cone +%d deg margin, heading noise 25 deg' % infl, v, **base, vel_noise=25.0, n_seeds=5,
                     cone_kw=dict(inflate_deg=infl))
            for v in a.speeds:
                line('cone +%d deg margin, clean velocity' % infl, v, **base, cone_kw=dict(inflate_deg=infl))
        for v in a.speeds:
            line('cone, robot driving 0.26 m/s at them', v, **base, drive=0.26)
        for v in a.speeds:
            line('today, robot driving 0.26 m/s at them', v, policy='still', drive=0.26)
        print('\nWalkers who would have passed anyway (offset from the robot line): does the robot move?')
        print('| offset m | walker m/s | sideways m | back m | overlap % |')
        print('|---|---|---|---|---|')
        for off in (0.7, 0.9, 1.2):
            for v in (0.8, 1.2):
                c, lat, back, ov = rate(speed=v, offsets=(off, -off), **base)
                print('| %.1f | %.1f | %.2f | %.2f | %3.0f |' % (off, v, lat, back, ov))


if __name__ == '__main__':
    main()
