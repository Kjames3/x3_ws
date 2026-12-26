#!/usr/bin/env python3
"""A planner that uses the map and predicted walking paths, in the 2026-12-13 pedestrian simulator (offline).

    python3 src/tools/nav/aware_sim.py --design     # seeds 0-49
    python3 src/tools/nav/aware_sim.py              # seeds 3000-3199, for the result

Rules and arms: notes/plans/map_aware_planner_2026-12-25.md
"""
import os
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
import argparse
import csv
import json
import logging
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scenario_sim as S                                    # noqa: E402

S.SENSE['far'] = dict(radius=6.0)
H, STEP = 4.0, 0.1
TS = np.arange(1, int(H / STEP) + 1) * STEP


def _manoeuvres():
    """(first velocity, how long, then go on to the goal?), within the wheel limit |vx|+|vy|."""
    out = [(0.0, 0.0, H, False)]
    for a in np.radians(np.arange(0, 360, 15)):
        for f in (0.5, 1.0):
            v = f * S.MAX_WHEEL / (abs(np.cos(a)) + abs(np.sin(a)))
            for hold in (0.8, 1.6, 2.8):
                for on in (False, True):
                    out.append((v * np.cos(a), v * np.sin(a), hold, on))
    out.append((0.0, 0.0, 1.0, True))
    out.append((0.0, 0.0, 2.0, True))
    out.append((np.nan, np.nan, 0.0, True))                 # straight on to the goal
    return np.array(out, float)


MAN = _manoeuvres()
SPREAD, NEAR, ACT_S, SMOOTH_S, LEAVE = 0.25, 0.12, 9.0, 0.8, 0.0                       # width of the guesses, wanted gap (m), only react this close in time
HEAD = np.radians([-24.0, -10.0, 0.0, 10.0, 24.0])          # guesses of the person's direction
P_HEAD = np.array([0.1, 0.22, 0.36, 0.22, 0.1])
W = dict(touch=20.0, near=4.0, wall=50.0, goal=1.0, effort=0.15, turn=0.4, back=0.5)


if os.environ.get('AWARE'):                                 # tuning only: AWARE='{"SPREAD": 0.5, "W": {"near": 2}}'
    _o = json.loads(os.environ['AWARE'])
    W.update(_o.pop('W', {}))
    globals().update(_o)


class AwarePlanner:
    def __init__(self):
        self.last, self.t_plan, self.u = np.zeros(2), -9.0, np.zeros(2)
        self.pv = None                                       # the person's velocity, averaged over SMOOTH_S

    def __call__(self, t, u_nom, v_now, person, wall_gaps, parked):
        """wall_gaps: free room (left, right) of the robot's sides, from the map; None where there is no wall."""
        if person is None:
            self.pv = None
            self.t_plan, self.last = -9.0, np.asarray(u_nom, float)
            return self.last
        k = S.DT / max(SMOOTH_S, S.DT)
        self.pv = np.asarray(person[1], float) if self.pv is None else self.pv + k * (np.asarray(person[1]) - self.pv)
        if t - self.t_plan < 0.19:
            return self.u
        self.t_plan = t
        go = np.zeros(2) if parked else np.asarray(u_nom, float)
        m = MAN.copy()
        m[np.isnan(m[:, 0]), :2] = go
        want = np.where((TS[None] <= m[:, 2:3])[..., None], m[:, None, :2], (m[:, 3:4] * go)[:, None, :])
        # delay, then limited acceleration, then position
        v = np.empty_like(want)
        cur = np.broadcast_to(v_now, (len(m), 2)).copy()
        for k in range(len(TS)):
            if TS[k] > S.DELAY_S:
                d = want[:, k] - cur
                n = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)[:, None]
                cur = cur + d * np.minimum(1.0, S.ACCEL * STEP / n)
            v[:, k] = cur
        pos = np.cumsum(v, 1) * STEP
        p, pv = np.asarray(person[0], float), self.pv
        if np.hypot(*pv) < S.MOVER_MIN_SPEED:
            pv = np.zeros(2)
        p = p + pv * S.TRACKER.latency                      # the track is this old
        c, s = np.cos(SPREAD * HEAD), np.sin(SPREAD * HEAD)
        dirs = np.stack([c * pv[0] - s * pv[1], s * pv[0] + c * pv[1]], 1)
        guess = p + dirs[:, None] * TS[None, :, None]        # (guess, time, 2)
        q = np.abs(guess[None] - pos[:, None]) - S.HALF
        o = np.maximum(q, 0.0)
        gap = np.hypot(o[..., 0], o[..., 1]) - S.PERSON_R    # (manoeuvre, guess, time)
        gap = np.where(TS[None, None] <= ACT_S, gap, 9.0)
        low = gap.min(2)
        cost = W['touch'] * ((low < 0.05) @ P_HEAD) + W['near'] * (np.clip(NEAR - low, 0, NEAR) @ P_HEAD)
        # when a touch cannot be avoided, later and shallower is better
        cost += 2.0 * (np.clip(-gap, 0, None).sum(2) * STEP @ P_HEAD)
        for side, room in ((1.0, wall_gaps[0]), (-1.0, wall_gaps[1])):
            if room is not None:
                cost += W['wall'] * np.clip(0.08 - (room - (side * pos[..., 1]).max(1)), 0, None)
        if not parked:
            g = go / max(np.hypot(*go), 1e-9)
            cost += W['goal'] * (np.hypot(*go) * H - pos[:, -1] @ g)
        first = m[:, :2]
        cost += W['effort'] * np.hypot(*(first - go).T) / S.CRUISE
        cost += LEAVE * (np.hypot(*(first - go).T) > 0.05)
        cost += W['back'] * np.hypot(pos[:, -1, 0] * parked, pos[:, -1, 1])
        cost += W['turn'] * np.hypot(*(first - self.last).T)
        self.u = self.last = first[int(np.argmin(cost))]
        return self.u


class AwarePolicy:
    """Planner, then the CBF for walls and close points. The person's lidar point stays in the CBF."""

    def __init__(self, c):
        self.plan = AwarePlanner()
        self.f = S.HolonomicCBFFilter(gamma=S.GAMMA, footprint=S.FOOTPRINT, margin=S.MARGIN)
        self.robot, self.ep = None, None

    def __call__(self, t, u_nom, v_now, lidar, person):
        ep = self.ep
        rooms = (None, None) if ep.wall is None else (ep.wall - self.robot[1] - S.HALF[1], ep.wall + self.robot[1] - S.HALF[1])
        u = self.plan(t, u_nom, v_now, person, rooms, ep.parked)
        obs = [tuple(p) for p in lidar]
        if obs:
            vx, vy, _ = self.f.filter_twist(u[0], u[1], 0.0, (0.0, 0.0), obs, None, None, None, None)
            u = np.array(S.occ.limit_for_deadband(self.f, vx, vy, obs, None, None, None, None, deadband=0.0, cmd_min=S.CMD_MIN))
        if person is not None and ARM_CAP[0]:
            u = np.array(S.cap_velocity(u[0], u[1], [tuple(person[0])]))
        return np.asarray(u, float)


ARM_CAP = [not os.environ.get('NOCAP')]
ARMS = {c.name: c for c in (S.CONTROLLERS[1], S.CONTROLLERS[3], S.CONTROLLERS[4],
                            S.Controller('cone60', 'cone', 'far'), S.Controller('orca60', 'orca', 'far'),
                            S.Controller('aware35', 'aware', 'all'), S.Controller('aware60', 'aware', 'far'))}
_Policy, _lidar = S.Policy, S.lidar_points
_now = {}


def _policy(c):
    if c.kind != 'aware':
        _now['p'] = None
        return _Policy(c)
    _now['p'] = p = AwarePolicy(c)
    p.ep = _now['ep']
    return p


def _lidar_hook(robot, ped, present, wall):
    if _now['p'] is not None:
        _now['p'].robot = robot                              # the robot knows where it is on the map
    return _lidar(robot, ped, present, wall)


S.Policy, S.lidar_points = _policy, _lidar_hook


def one(job):
    logging.getLogger('cbf_filter').setLevel(logging.ERROR)
    scenario, env, reaction, parked, seed, name, rec = job
    _now['ep'] = ep = S.make_episode(scenario, env, reaction, parked, seed)
    r = S.simulate(ep, ARMS[name], noise_seed=S.seed_of('noise', scenario, env, parked, seed), record=rec)
    return dict(scenario=scenario, env=env, reaction=reaction, robot='parked' if parked else 'goal', seed=seed, controller=name, **r)


def table(rows, names):
    A = ('head_on', 'cross90', 'cross45', 'overtake', 'standing')
    def rate(key, **k):
        x = [r[key] for r in rows if all(r[a] == b if not isinstance(b, tuple) else r[a] in b for a, b in k.items())]
        return 100 * np.mean(x) if x else float('nan')
    out = []
    for n in names:
        g = dict(controller=n, robot='goal')
        d = dict(controller=n, **{f'touch_{k}': rate('touch', reaction=k, scenario=A, **g) for k in S.REACTIONS if any(r['reaction'] == k for r in rows)},
                 walking_partial=rate('touch', reaction='partial', scenario=A[:4], **g), needless=rate('moved', scenario='passers', **g),
                 reached=rate('reached', scenario=A, **g), wall=rate('wall_touch', scenario=A, **g),
                 parked_partial=rate('touch', reaction='partial', controller=n, robot='parked'))
        out.append(d)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--design', action='store_true')
    ap.add_argument('--arms', nargs='+', default=list(ARMS))
    ap.add_argument('--reactions', nargs='+', default=list(S.REACTIONS))
    ap.add_argument('--procs', type=int, default=16)
    ap.add_argument('--seeds', type=int, nargs=2)
    ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    seeds = range(*a.seeds) if a.seeds else range(50) if a.design else range(3000, 3200)
    jobs = [(sc, env, re, pk, sd, n, False) for sc in S.SCENARIOS for env in S.FLOORS[sc] for pk in (False, True) if not pk or sc in S.PARKED
            for re in a.reactions for sd in seeds for n in a.arms]
    with Pool(a.procs) as p:
        rows = p.map(one, jobs, chunksize=20)
    T = table(rows, a.arms)
    keys = list(T[0])
    print(' '.join(f'{k[:15]:>15}' for k in keys))
    for d in T:
        print(' '.join(f'{v:>15}' if isinstance(v, str) else f'{v:15.1f}' for v in d.values()))
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        with open(a.out / 'episodes.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows(rows)
        (a.out / 'table.json').write_text(json.dumps(T, indent=1))


if __name__ == '__main__':
    main()
