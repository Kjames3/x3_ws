#!/usr/bin/env python3
"""CBF, the give-way cone row and ORCA against pedestrians who react (offline).

Scripted encounters (head-on, crossing, overtaking, standing, passers) between a
goal-driven point-mass robot with the Design_v2 footprint and one social-force
pedestrian.  The rule the results are judged by, and what each controller and
reaction setting means, are in notes/plans/reacting_pedestrians_2026-12-13.md.

    python3 src/tools/nav/scenario_sim.py                 # held-out grid + report
    python3 src/tools/nav/scenario_sim.py --design        # seeds 0-49, no report

The cone row is loaded from the t3/cbf-give-way worktree (not copied).
"""
import argparse
import dataclasses
import importlib.util
import logging
import math
import os
import sys
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parents[1]
sys.path[:0] = [str(_SRC), str(_HERE), str(_SRC / 'tools' / 'common')]

from cbf_filter import HolonomicCBFFilter                      # noqa: E402
from people_buffer import cap_velocity                          # noqa: E402

GIVE_WAY_SIM = os.environ.get(
    'X3_GIVE_WAY_SIM', str(Path.home() / '.t3/worktrees/x3_ws/cbf-give-way-2026-12-11'
                           / 'src/tools/nav/give_way_sim.py'))


def _load_give_way():
    """None where the cone-row worktree is absent; only cone360 and gate 1 need it."""
    if not Path(GIVE_WAY_SIM).is_file():
        return None
    saved = list(sys.path)
    spec = importlib.util.spec_from_file_location('give_way_sim', GIVE_WAY_SIM)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)         # cbf_filter/people_buffer are already imported
    sys.path[:] = saved
    return mod


def _private_orca():
    """Own copy of orca_cbf_compare: its chassis constants are changed below."""
    spec = importlib.util.spec_from_file_location('_scenario_orca', _HERE / 'orca_cbf_compare.py')
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


gws = _load_give_way()
occ = _private_orca()

# ── live server_x3.py settings (Design_v2) ──
FOOTPRINT = (0.32, 0.32, 0.293, 0.293)
HALF = np.array([0.32, 0.293])
MARGIN, GAMMA, PERSON_R, PERSON_GAMMA = 0.05, 1.0, 0.25, 1.0
SCAN_MIN, SCAN_MAX = 0.12, 1.0
# The lidar sees the person's near surface.  Equal to PERSON_R so the thing the
# robot can see and the thing it can touch are the same cylinder.
LEG_POINT_R = PERSON_R
MOVER_MIN_SPEED = 0.15
CMD_MIN, MAX_WHEEL = 0.002, 0.5

# ── robot and task ──
DT, DELAY_S, ACCEL = 0.05, 0.3, 1.0
CRUISE, GOAL_X, T_MAX = 0.26, 4.0, 30.0

# ORCA plans with a disc round THIS robot, not the 2026-10 one the module was built for.
occ._FC = np.zeros(2)
occ.ORCA_ROBOT_RADIUS = float(np.hypot(*HALF)) + MARGIN
occ.PERSON_RADIUS, occ.CMD_MIN, occ.MAX_WHEEL = PERSON_R, CMD_MIN, MAX_WHEEL

SENSE = dict(front=dict(fov_deg=48.0, forward=1.8), all=dict(radius=3.5))


@dataclasses.dataclass
class Controller:
    name: str
    kind: str            # goal | cbf | cone | orca
    sense: str = 'all'
    inflate_deg: float = 10.0


CONTROLLERS = (Controller('goal', 'goal'), Controller('today', 'cbf', 'front'),
               Controller('radial360', 'cbf'), Controller('cone360', 'cone'),
               Controller('orca360', 'orca'))


@dataclasses.dataclass
class Tracker:
    """Error on what the controller is told about the person."""
    latency: float = 0.2
    confirm: float = 0.5
    heading_scale_deg: float = 8.6     # Student t, 2 dof: median 7 deg, p90 25 deg
    speed_sd: float = 0.08
    pos_sd: float = 0.05


CLEAN = Tracker(0.0, 0.0, 0.0, 0.0, 0.0)
TRACKER = Tracker()

# ── social force (textbook values, not fitted to our walkers) ──
SFM_TAU, SFM_A, SFM_B, SFM_LAMBDA, SFM_LOOK_S, SFM_MAX_ACC = 0.5, 2.5, 0.4, 0.35, 3.0, 5.0
REACTION = dict(blind=0.0, partial=0.35, full=1.0)

SCENARIOS = ('head_on', 'cross90', 'cross45', 'overtake', 'standing', 'passers')
ENVS = dict(open=None, corridor22=1.1, corridor16=0.8)       # corridor half widths
FLOORS = dict(head_on=('open', 'corridor22', 'corridor16'), cross90=('open',), cross45=('open',),
              overtake=('open', 'corridor22', 'corridor16'),
              standing=('open', 'corridor22', 'corridor16'), passers=('open', 'corridor22'))
PARKED = ('head_on', 'cross90', 'cross45')
REACTIONS = ('blind', 'partial', 'full', 'mixed')


@dataclasses.dataclass
class Episode:
    p0: np.ndarray        # person start
    head: np.ndarray      # unit walking direction
    speed: float          # desired walking speed (0 = standing)
    t_start: float        # when they appear
    t_meet: float         # when they would reach the meeting point
    k: float              # reaction strength
    tie: int              # which way they lean when dead ahead
    wall: float | None
    parked: bool


def seed_of(*parts):
    return zlib.crc32('|'.join(str(p) for p in parts).encode())


def make_episode(scenario, env, reaction, parked, seed):
    """Geometry depends on (scenario, env, parked, seed), not on reaction or controller."""
    rng = np.random.default_rng(seed_of('geo', scenario, env, parked, seed))
    wall = ENVS[env]
    speed = rng.uniform(0.8, 1.6)
    e = rng.uniform(-0.3, 0.3)
    jitter = rng.uniform(-1.0, 1.0)
    side = 1 if rng.random() < 0.5 else -1
    tie = 1 if rng.random() < 0.5 else -1
    x_meet = 0.0 if parked else rng.uniform(1.2, 2.8)
    if reaction == 'mixed':
        k = REACTION[('blind', 'partial', 'partial', 'full', 'full')[
            np.random.default_rng(seed_of('who', scenario, env, parked, seed)).integers(5)]]
    else:
        k = REACTION[reaction]
    if scenario == 'standing':
        p0 = np.array([rng.uniform(1.5, 3.0), e])
        return Episode(p0, np.array([1.0, 0.0]), 0.0, 0.0, p0[0] / CRUISE, k, tie, wall, parked)
    deg = dict(head_on=180.0, passers=180.0, cross90=90.0 * side, cross45=135.0 * side,
               overtake=0.0)[scenario]
    head = np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg))])
    perp = np.array([-head[1], head[0]])
    if scenario == 'passers':
        e = side * rng.uniform(0.7, 1.2 if wall is None else wall - PERSON_R)
    elif wall is not None:
        e = float(np.clip(e, -(wall - PERSON_R), wall - PERSON_R))
    t_meet = 5.0 if parked else x_meet / CRUISE
    arrive = max(t_meet + jitter, 1.0)
    meet = np.array([x_meet, 0.0]) + perp * e
    lead = min(5.0, speed * arrive)                 # walk in from at most 5 m out
    return Episode(meet - head * lead, head, speed, arrive - lead / speed, arrive, k, tie, wall, parked)


def rect_gap(rel):
    """Distance from a point (robot frame) to the footprint, and the outward direction."""
    q = np.abs(rel) - HALF
    out = np.maximum(q, 0.0)
    d = math.hypot(out[0], out[1])
    if d > 1e-9:
        return d, np.sign(rel) * out / d
    n = math.hypot(*rel)
    return 0.0, (rel / n if n > 1e-9 else np.array([1.0, 0.0]))


def pedestrian_accel(ep, pos, vel, robot, rvel):
    """Social-force acceleration: keep to the path, and keep clear of robot and walls."""
    if ep.speed > 0.0:
        ahead = ep.p0 + ep.head * (float((pos - ep.p0) @ ep.head) + 1.5)
        want = ahead - pos
        want = want / max(math.hypot(*want), 1e-9) * ep.speed
    else:
        want = np.zeros(2)
    a = (want - vel) / SFM_TAU
    if ep.k > 0.0:
        rel, rv = pos - robot, vel - rvel
        # look ahead to the closest approach, so people step aside early
        t = min(max(-float(rel @ rv) / max(float(rv @ rv), 1e-9), 0.0), SFM_LOOK_S)
        fut = rel + rv * t
        d, n = rect_gap(fut)
        heading = vel / max(math.hypot(*vel), 1e-9) if ep.speed > 0.0 else -rel / max(math.hypot(*rel), 1e-9)
        lat = np.array([-heading[1], heading[0]])
        if ep.speed > 0.0 and abs(float(n @ lat)) < 0.35:
            n = n + lat * ep.tie * 0.6              # dead ahead: pick a side
            n = n / math.hypot(*n)
        cosphi = float(heading @ (-rel)) / max(math.hypot(*rel), 1e-9)
        w = SFM_LAMBDA + (1.0 - SFM_LAMBDA) * (1.0 + cosphi) / 2.0
        mag = min(SFM_A * math.exp(-(d - PERSON_R) / SFM_B) * w, SFM_MAX_ACC)
        a = a + ep.k * mag * n
    if ep.wall is not None:
        for s in (1.0, -1.0):
            gap = ep.wall - s * pos[1] - PERSON_R
            a[1] -= s * min(3.0 * math.exp(-gap / 0.1), SFM_MAX_ACC)
    return a


class Perception:
    """What the controller is told: delayed, noisy, and only inside its field of view."""

    def __init__(self, sense, tracker, seed):
        self.sense, self.tr = SENSE[sense], tracker
        rng = np.random.default_rng(seed)
        n = int(T_MAX / DT) + 2
        # correlated (0.5 s) heading error with a heavy tail
        a = math.exp(-DT / 0.5)
        g = np.empty(n)
        g[0] = rng.standard_normal()
        for i in range(1, n):
            g[i] = a * g[i - 1] + math.sqrt(1 - a * a) * rng.standard_normal()
        chi = np.repeat((rng.standard_normal((n // 20 + 1, 2)) ** 2).sum(1) / 2.0, 20)[:n]
        t2 = g / np.sqrt(np.maximum(chi, 1e-3))
        self.herr = np.clip(t2 * math.radians(tracker.heading_scale_deg), -math.pi / 2, math.pi / 2)
        self.serr = rng.standard_normal(n) * tracker.speed_sd
        self.perr = rng.standard_normal((n, 2)) * tracker.pos_sd
        self.hist, self.seen_for = [], 0.0

    def inside(self, rel):
        if 'radius' in self.sense:
            return math.hypot(*rel) <= self.sense['radius']
        return (0.0 < rel[0] <= self.sense['forward']
                and abs(math.degrees(math.atan2(rel[1], rel[0]))) <= self.sense['fov_deg'])

    def __call__(self, i, present, pos, vel, robot):
        """Returns (rel position, velocity, is_mover) or None."""
        self.hist.append((present, pos.copy(), vel.copy()))
        j = max(0, i - int(round(self.tr.latency / DT)))
        was, p, v = self.hist[j]
        rel = p - robot + self.perr[i]
        if not was or not self.inside(rel):
            self.seen_for = 0.0
            return None
        self.seen_for += DT
        if self.seen_for + 1e-9 < self.tr.confirm:
            return None
        c, s = math.cos(self.herr[i]), math.sin(self.herr[i])
        v = np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]]) * (1.0 + self.serr[i])
        return rel, v, math.hypot(*v) > MOVER_MIN_SPEED


def lidar_points(robot, ped, present, wall):
    """The 0.12-1.0 m scan gate: walls, and the person's legs as one firm point."""
    pts = np.zeros((0, 2))
    if wall is not None:
        xs = np.arange(math.floor((robot[0] - 1.1) / 0.05), math.ceil((robot[0] + 1.1) / 0.05)) * 0.05
        pts = np.concatenate([np.column_stack([xs, np.full(len(xs), w)]) - robot for w in (wall, -wall)])
    if present:
        rel = ped - robot
        d = math.hypot(*rel)
        pts = np.concatenate([pts, (rel * max(1.0 - LEG_POINT_R / max(d, 1e-9), 0.0))[None]])
    r = np.hypot(pts[:, 0], pts[:, 1])
    return pts[(r > SCAN_MIN) & (r < SCAN_MAX)]


class Policy:
    """One controller: (nominal, lidar, person, time) -> velocity command."""

    def __init__(self, c):
        self.c = c
        if c.kind == 'cbf':
            self.f = HolonomicCBFFilter(gamma=GAMMA, footprint=FOOTPRINT, margin=MARGIN)
        elif c.kind == 'cone':
            if gws is None:
                raise RuntimeError(f'cone360 needs give_way_sim.py (X3_GIVE_WAY_SIM): {GIVE_WAY_SIM}')
            self.f = gws.ConeFilter(gamma=GAMMA, footprint=FOOTPRINT, margin=MARGIN,
                                    inflate_deg=c.inflate_deg)
        elif c.kind == 'orca':
            self.orca = occ.ORCAController(share=1.0, dt=DT)

    def __call__(self, t, u_nom, v_now, lidar, person):
        kind = self.c.kind
        if kind == 'goal':
            return u_nom
        if kind == 'orca':
            people = [] if person is None else [(0, person[0], person[1], person[2])]
            u = self.orca([u_nom[0], u_nom[1], 0.0], v_now, lidar, people)
        else:
            obs = [tuple(p) for p in lidar]
            vels = radii = gammas = soft = None
            if person is not None and person[2]:
                n = len(obs)
                obs = obs + [tuple(person[0])]
                vels = [(0.0, 0.0)] * n + [tuple(person[1])]
                radii = [0.0] * n + [PERSON_R]
                gammas = [GAMMA] * n + [PERSON_GAMMA]
                soft = [False] * n + [True]
            if not obs:
                u = np.array(u_nom, float)
            else:
                self.f.now = t                  # the cone row holds its side in time
                vx, vy, _ = self.f.filter_twist(u_nom[0], u_nom[1], 0.0, (0.0, 0.0), obs, vels,
                                                radii, gammas, soft)
                u = np.array(occ.limit_for_deadband(self.f, vx, vy, obs, vels, radii, gammas, soft,
                                                    deadband=0.0, cmd_min=CMD_MIN))
        if person is not None:
            u = np.array(cap_velocity(u[0], u[1], [tuple(person[0])]))
        return np.asarray(u, float)


def simulate(ep, controller, tracker=None, noise_seed=0, record=False, present_person=True):
    """Run one encounter. Returns the measures (and the trajectory when record)."""
    policy = Policy(controller)
    see = Perception(controller.sense, TRACKER if tracker is None else tracker, noise_seed)
    robot, v = np.zeros(2), np.zeros(2)
    queue = [np.zeros(2)] * int(round(DELAY_S / DT))
    goal = np.zeros(2) if ep.parked else np.array([GOAL_X, 0.0])
    ped, pv = ep.p0.astype(float).copy(), ep.head * ep.speed
    r = dict(touch=False, close=False, min_clear=9.0, wall_touch=False, freeze_s=0.0, reached=ep.parked,
             t_goal=None, max_off=0.0, back=0.0, ped_path=0.0, ped_dev=0.0, ped_lost_s=0.0,
             touch_moving=False)
    traj, far_x = [], 0.0
    for i in range(int(T_MAX / DT)):
        t = i * DT
        present = present_person and t >= ep.t_start
        to_goal = goal - robot
        dist = math.hypot(*to_goal)
        u_nom = to_goal / dist * min(CRUISE, dist / 0.5) if dist > 0.02 and not ep.parked else np.zeros(2)
        lidar = lidar_points(robot, ped, present, ep.wall)
        person = see(i, present, ped, pv, robot)
        u = policy(t, u_nom, v, lidar, person)
        queue.append(u)
        applied = queue.pop(0)
        dv = applied - v
        n = math.hypot(*dv)
        v = applied if n <= ACCEL * DT else v + dv / n * ACCEL * DT
        if present:
            a = pedestrian_accel(ep, ped, pv, robot, v)
            pv = pv + a * DT
            top = 1.3 * ep.speed if ep.speed > 0.0 else 0.6
            sp = math.hypot(*pv)
            if sp > top:
                pv = pv * (top / sp)
            step = pv * DT
            ped = ped + step
            if ep.wall is not None:
                ped[1] = min(max(ped[1], -(ep.wall - PERSON_R)), ep.wall - PERSON_R)
            r['ped_path'] += math.hypot(*step)
        robot = robot + v * DT
        if present:
            gap = rect_gap(ped - robot)[0] - PERSON_R
            r['min_clear'] = min(r['min_clear'], gap)
            r['close'] |= math.hypot(*(ped - robot)) < 0.55
            if gap <= 0.0 and not r['touch']:
                r['touch'] = True
                rel = ped - robot
                r['touch_moving'] = float(v @ rel) / max(math.hypot(*rel), 1e-9) > 0.05
            if ep.speed > 0.0:
                off = ped - ep.p0
                r['ped_dev'] = max(r['ped_dev'], abs(float(off @ [-ep.head[1], ep.head[0]])))
        if ep.wall is not None and abs(robot[1]) + HALF[1] >= ep.wall:
            r['wall_touch'] = True
        far_x = max(far_x, robot[0])
        r['max_off'] = max(r['max_off'], abs(robot[1]) if not ep.parked else math.hypot(*robot))
        r['back'] = max(r['back'], far_x - robot[0])
        if not r['reached'] and dist < 0.15:
            r['reached'], r['t_goal'] = True, t
        if not r['reached'] and math.hypot(*v) < 0.03 and t > 1.0:
            r['freeze_s'] += DT
        if record:
            traj.append((t, robot[0], robot[1], ped[0] if present else np.nan,
                         ped[1] if present else np.nan, v[0], v[1]))
        past = present and (ep.speed == 0.0 or float((ped - ep.p0) @ ep.head)
                            > float(-ep.p0 @ ep.head) + GOAL_X + 1.0 or t > ep.t_meet + 5.0)
        if r['reached'] and (past or not present_person) and t > (ep.t_meet if ep.parked else 0.0) + 1.0:
            break
    if ep.speed > 0.0 and present_person:
        walked_for = max(i * DT - ep.t_start, DT)
        progress = float((ped - ep.p0) @ ep.head)
        r['ped_extra_m'] = max(r['ped_path'] - math.hypot(*(ped - ep.p0)), 0.0)
        r['ped_lost_s'] = max((ep.speed * walked_for - progress) / ep.speed, 0.0)
    else:
        r['ped_extra_m'] = r['ped_path']
    r['moved'] = r['max_off'] > 0.15 or r['back'] > 0.15
    if record:
        r['traj'] = np.array(traj)
    return r


VARIANTS = {                       # one change each from the main run
    'main': {},
    'legs at body centre': dict(LEG_POINT_R=0.0),
    'legs at 0.15 m': dict(LEG_POINT_R=0.15),
    'command delay 0.1 s': dict(DELAY_S=0.1),
    'perfect tracker': dict(TRACKER=CLEAN),
}


def _init_worker(overrides):
    logging.getLogger('cbf_filter').setLevel(logging.ERROR)     # one line per infeasible solve otherwise
    globals().update(overrides)


def run_one(job):
    scenario, env, reaction, parked, seed, cname = job
    c = next(x for x in CONTROLLERS if x.name == cname)
    ep = make_episode(scenario, env, reaction, parked, seed)
    r = simulate(ep, c, noise_seed=seed_of('noise', scenario, env, parked, seed))
    return dict(scenario=scenario, env=env, reaction=reaction, robot='parked' if parked else 'goal',
                seed=seed, controller=cname, **r)


def jobs(seeds):
    for scenario in SCENARIOS:
        for env in FLOORS[scenario]:
            for parked in (False, True):
                if parked and scenario not in PARKED:
                    continue
                for reaction in REACTIONS:
                    for c in CONTROLLERS:
                        if parked and c.kind == 'goal':
                            continue
                        for seed in seeds:
                            yield scenario, env, reaction, parked, seed, c.name


def run_grid(seeds, procs=30, variant='main'):
    todo = list(jobs(seeds))
    with Pool(procs, initializer=_init_worker, initargs=(VARIANTS[variant],)) as pool:
        return pool.map(run_one, todo, chunksize=40)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--design', action='store_true', help='seeds 0-49, printed only')
    ap.add_argument('--procs', type=int, default=30)
    a = ap.parse_args()
    import scenario_report
    seeds = range(50) if a.design else range(1000, 1200)
    rows = run_grid(seeds, a.procs)
    sensitivity = []
    for variant in VARIANTS:
        if variant == 'main' or a.design:
            continue
        for v in scenario_report.verdicts(run_grid(seeds, a.procs, variant)):
            sensitivity.append(dict(variant=variant, **v))
    scenario_report.report(rows, design=a.design, sensitivity=sensitivity)


if __name__ == '__main__':
    main()
