#!/usr/bin/env python3
"""Recorded walkers against a virtual robot running the real CBF stack, today's vs the cone row.

Walker data: lidar person tracks from the parked-robot runs artifacts/person-lidar-2026-12-0[234]/pose-*
(the same 620 approach episodes as the 2026-12-08 sidestep replay: a person tracked from >= 3.5 m out who
walks >= 0.6 m/s through a point). A virtual robot stands on that point, or 0.3 m beside it, facing the
direction they come from, with nothing asked of it (u_nom = 0, like the parked lab tests). Each tick the
tracker's position and velocity go through give_way_sim's stack: HolonomicCBFFilter with the server's
defaults, the 1.0 m lidar gate (the legs), cap_velocity, 0.3 s command delay and 1 m/s^2.

  today    radial person row, a person counts as moving inside 1.8 m
  cone     collision-cone row (give_way_sim.ConeFilter), moving inside 3.5 m, cone margin 0 / 10 / 20 deg

The tracker's velocity error is whatever the real tracker made, so the heading-noise sensitivity of the
synthetic tables is tested on real noise. Runs named p01 are for picking a variant, p02 for checking it
(p02 is held out: do not tune on it). The variants are fixed in this file before p02 was looked at.

NOT modelled: the person reacting to the robot (they were recorded walking past a parked, unmoving robot),
walls and furniture, the robot's own view of them (tracks are as seen from the real parked robot),
occlusion, the footprint's orientation relative to the walker (the robot always faces them).

  python3 src/tools/nav/give_way_replay.py --artifacts /home/kamren/x3_ws/artifacts --report
"""
import argparse
import glob
import math
import os
import sys
from pathlib import Path

import logging

import numpy as np

_SRC = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_SRC), str(_SRC / 'tools'), str(_SRC / 'tools' / 'nav'), str(_SRC / 'tools' / 'perception')]
import give_way_sim as gw  # noqa: E402
import trajectory_baselines as tb  # noqa: E402
from people_buffer import cap_velocity  # noqa: E402

CLEAR = gw.CONTACT_M          # centre distance below this = contact (also the 12-08 replay's figure)
START_M = 3.5
DT = 1.0 / tb.RATE_HZ
DELAY_S, ACCEL = gw.DELAY_S, gw.ACCEL
VARIANTS = [                  # fixed before the p02 runs were looked at
    ('today (radial row, 1.8 m)', dict(cone=False, mover_range=1.8)),
    ('cone, 3.5 m', dict(cone=True, mover_range=3.5, inflate=0.0)),
    ('cone +10 deg, 3.5 m', dict(cone=True, mover_range=3.5, inflate=10.0)),
    ('cone +20 deg, 3.5 m', dict(cone=True, mover_range=3.5, inflate=20.0)),
]


def segments(runs):
    for run in runs:
        try:
            tracks = tb.dedupe(tb.load_tracks(run, 'lidar'))
        except FileNotFoundError:
            continue
        for tr in tracks.values():
            for s in tb.segments(tr):
                if len(s) > 20:
                    yield Path(run).name, s


def episodes(runs):
    """(run, samples[t,x,y,vx,vy], target point, unit walking direction there)."""
    for run, s in segments(runs):
        p = s[:, 1:3]
        path = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        last = -1e9
        for i in range(10, len(s)):
            d = p[i] - p[i - 10]
            if np.linalg.norm(d) < 0.6 or path[i] - last < 2.0:
                continue
            far = np.nonzero(np.linalg.norm(p[:i] - p[i], axis=1) >= START_M)[0]
            if not len(far):
                continue
            j = far[-1]
            after = np.nonzero(np.linalg.norm(p[i:] - p[i], axis=1) > 1.0)[0]
            end = i + (after[0] if len(after) else len(s) - 1 - i) + 1
            last = path[i]
            yield run, s[j:end], p[i].copy(), d / np.linalg.norm(d)


def simulate(samples, start, face, variant):
    """One episode. face: unit vector the robot looks along (towards where the walker comes from).

    Returns dict: closest centre distance, outline-to-person-disc clearance, retreat along / travel across
    their line (body axes: x toward them, y left)."""
    filt = gw.make_filter(variant['cone'], **({'inflate_deg': variant['inflate']} if variant['cone'] else {}))
    ex = np.asarray(face, float)
    B = np.column_stack([ex, [-ex[1], ex[0]]])             # body -> world
    r, v = np.asarray(start, float).copy(), np.zeros(2)
    queue = []
    closest, clear = 1e9, 1e9
    r0 = r.copy()
    for k, (t, x, y, vx, vy) in enumerate(samples):
        p, pv = np.array([x, y]), np.array([vx, vy])
        filt.now = t - samples[0, 0]
        rel_b = B.T @ (p - r)
        pv_b = B.T @ pv
        d = float(np.hypot(*rel_b))
        closest = min(closest, d)
        q = np.abs(rel_b) - np.array([0.32, 0.293])
        clear = min(clear, math.hypot(max(q[0], 0.0), max(q[1], 0.0)) - gw.PERSON_R)
        obs, vels, radii, gams, soft = [], [], [], [], []
        if gw.SCAN_MIN < d < gw.SCAN_MAX:                    # the walker's legs, a firm static point
            obs.append(tuple(rel_b)); vels.append((0.0, 0.0)); radii.append(0.0); gams.append(gw.GAMMA); soft.append(False)
        if d < variant['mover_range'] and np.hypot(*pv) > gw.MOVER_MIN_SPEED:
            obs.append(tuple(rel_b)); vels.append(tuple(pv_b)); radii.append(gw.PERSON_R)
            gams.append(gw.PERSON_GAMMA); soft.append(True)
        cmd = np.zeros(2)
        if obs:
            cmd = np.array(filt.filter_twist(0.0, 0.0, 0.0, (0.0, 0.0), obs, vels, radii, gams, soft)[:2])
            cmd = np.array(cap_velocity(cmd[0], cmd[1], [tuple(rel_b)]))
        queue.append(B @ cmd)
        lag = int(round(DELAY_S / DT))
        want = queue[-1 - lag] if len(queue) > lag else np.zeros(2)
        dv = want - v
        n = np.hypot(*dv)
        v = want if n <= ACCEL * DT else v + dv / n * ACCEL * DT
        r = r + v * DT
    moved_b = B.T @ (r - r0)
    return dict(closest=closest, clear=clear, back=float(max(-moved_b[0], 0.0)),
                side=float(abs(moved_b[1])))


def is_straight(s, target, within=3.0, tol=0.3):
    """The 12-08 replay's label (known only afterwards): from 3 m out, the path stays within 0.3 m of the
    straight line to the point."""
    p = s[:, 1:3]
    d = np.linalg.norm(p - target, axis=1)
    at = np.nonzero(d <= within)[0]
    if not len(at):
        return False
    a = p[at[0]]
    reach = np.nonzero(d <= 0.2)[0]
    seg = p[at[0]:(reach[0] if len(reach) else len(p) - 1) + 1]
    line = target - a
    n = np.linalg.norm(line)
    if n < 1e-6:
        return False
    dev = np.abs(line[0] * (seg[:, 1] - a[1]) - line[1] * (seg[:, 0] - a[0])) / n
    return bool(dev.max() < tol)


def run_variant(eps, variant, offsets):
    rows = []
    for run, s, target, u in eps:
        perp = np.array([-u[1], u[0]])
        straight = is_straight(s, target)
        for off in offsets:
            res = simulate(s, target + off * perp, -u, variant)
            res['run'], res['straight'] = run, straight
            rows.append(res)
    return rows


def summarise(rows):
    if not rows:
        return None
    c = np.array([r['closest'] for r in rows])
    cl = np.array([r['clear'] for r in rows])
    sd = np.array([r['side'] for r in rows])
    bk = np.array([r['back'] for r in rows])
    return dict(n=len(rows), contact=100 * float((c < CLEAR).mean()), overlap=100 * float((cl < 0).mean()),
                gap=float(np.median(c)), side=float(np.median(sd)), back=float(np.median(bk)),
                moved=100 * float(((sd > 0.1) | (bk > 0.1)).mean()))


def heading_error_by_range(eps):
    """Tracker velocity heading vs the next 0.5 s of walking, by distance to the target point."""
    out = {}
    for run, s, target, u in eps:
        p, v = s[:, 1:3], s[:, 3:5]
        for i in range(len(s) - 5):
            true = (p[i + 5] - p[i]) / (5 * DT)
            sp, est = np.linalg.norm(true), np.linalg.norm(v[i])
            if sp < 0.6 or est < 0.15:
                continue
            ang = math.degrees(math.acos(float(np.clip(true @ v[i] / (sp * est), -1, 1))))
            d = float(np.linalg.norm(p[i] - target))
            for lo, hi in ((0, 1.8), (1.8, 3.0), (3.0, 4.5)):
                if lo <= d < hi:
                    out.setdefault((lo, hi), []).append(ang)
    return {k: (len(v), float(np.median(v)), float(np.quantile(v, 0.9))) for k, v in sorted(out.items())}


_CACHE = {}


def cached_rows(split, eps, var_name, var, offsets):
    """'all' is the p01 and p02 rows put together, not a second simulation."""
    key = (split, var_name, offsets)
    if key not in _CACHE:
        _CACHE[key] = run_variant(eps, var, offsets)
    return _CACHE[key]


def tables(eps_by_split):
    heads, near = (-0.3, 0.0, 0.3), (-1.2, 1.2)
    parts = [k for k in eps_by_split if k != 'all']
    print('Head-on: virtual robot on the walker\'s path or 0.3 m beside it, nothing asked of it.')
    print('contact = centre distance < %.2f m; overlap = person disc touches the outline; moved = travelled > 0.1 m;' % CLEAR)
    print('side / back = median travel across / along their line.\n')
    print('| split | policy | n | contact % | overlap % | median gap m | side m | back m |')
    print('|---|---|---|---|---|---|---|---|')
    for split, eps in eps_by_split.items():
        for name, var in VARIANTS:
            rows = (sum((cached_rows(k, eps_by_split[k], name, var, heads) for k in parts), [])
                    if split == 'all' else cached_rows(split, eps, name, var, heads))
            s = summarise(rows)
            if s:
                print('| %s | %s | %d | %3.0f | %3.0f | %.2f | %.2f | %.2f |' % (
                    split, name, s['n'], s['contact'], s['overlap'], s['gap'], s['side'], s['back']))
    print('\nHead-on, all episodes, by how the walker actually walked (straight = within 0.3 m of a line from 3 m out).')
    print('| policy | straight n | straight contact % | curved n | curved contact % |')
    print('|---|---|---|---|---|')
    for name, var in VARIANTS:
        rows = sum((cached_rows(k, eps_by_split[k], name, var, heads) for k in parts), [])
        st = [r for r in rows if r['straight']]
        cu = [r for r in rows if not r['straight']]
        print('| %s | %d | %3.0f | %d | %3.0f |' % (
            name, len(st), 100 * np.mean([r['closest'] < CLEAR for r in st]),
            len(cu), 100 * np.mean([r['closest'] < CLEAR for r in cu])))
    print('\nPerson passes 1.2 m to either side: the robot should stay put.')
    print('| split | policy | n | moved % | contact % | overlap % |')
    print('|---|---|---|---|---|---|')
    for split, eps in eps_by_split.items():
        for name, var in VARIANTS:
            rows = (sum((cached_rows(k, eps_by_split[k], name, var, near) for k in parts), [])
                    if split == 'all' else cached_rows(split, eps, name, var, near))
            s = summarise(rows)
            if s:
                print('| %s | %s | %d | %3.0f | %3.0f | %3.0f |' % (split, name, s['n'], s['moved'], s['contact'], s['overlap']))
    print('\nTracker velocity heading error vs the next 0.5 s of walking, by distance to the point they walk through.')
    print('| split | distance m | n | median deg | 90th deg |')
    print('|---|---|---|---|---|')
    for split, eps in eps_by_split.items():
        for (lo, hi), (n, med, p90) in heading_error_by_range(eps).items():
            print('| %s | %.1f-%.1f | %d | %.0f | %.0f |' % (split, lo, hi, n, med, p90))


def main():
    logging.getLogger('cbf_filter').setLevel(logging.ERROR)
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--artifacts', default='artifacts')
    ap.add_argument('--glob', default='person-lidar-2026-12-0[234]/pose-*')
    ap.add_argument('--report', action='store_true')
    ap.add_argument('--limit', type=int, default=0, help='only the first N episodes per split (quick look)')
    a = ap.parse_args()
    runs = sorted(glob.glob(os.path.join(a.artifacts, a.glob)))
    eps = list(episodes(runs))
    split = {'p01 (pick)': [e for e in eps if '-p01-' in e[0]],
             'p02 (check)': [e for e in eps if '-p02-' in e[0]],
             'free runs, both walkers': [e for e in eps if '-p01+p02-' in e[0]]}
    split['all'] = eps
    assert sum(len(v) for k, v in split.items() if k != 'all') == len(eps), 'an episode is in no split'
    if a.limit:
        split = {k: v[:a.limit] for k, v in split.items()}
    print('%d runs, %d episodes: %s' % (len(runs), len(eps), ', '.join('%s %d' % (k, len(v)) for k, v in split.items())))
    if a.report:
        import contextlib
        import io
        from tools.common.run_report import RunReport
        rep = RunReport('give_way_replay', dataset=os.path.join(a.artifacts, a.glob))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            tables(split)
        text = buf.getvalue()
        (rep.dir / 'tables.md').write_text(text)
        print(text)
        print('written', rep.finish(note='recorded walkers, virtual robot, no walls, walker does not react'))
    else:
        tables(split)


if __name__ == '__main__':
    main()
