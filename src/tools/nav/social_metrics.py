"""Social-navigation metrics with the definitions the RESONATE benchmark uses.

Written from the definitions, not from the GPL evaluation code:
  body gap      centre distance - robot radius - person radius (0.3 m)
  zones         Hall: intimate < 0.45, personal < 1.2, social < 3.6, public beyond
  contact       body gap < 0.02 m, counted once per touch
  not moving    speed < 0.08 m/s

Two differences, both on purpose:
  - Only ticks where a person is actually tracked count. Nothing is interpolated
    or held across a gap in a track, so read every share next to observed_s.
  - travel_dir_change_rad is the turning of the velocity direction, not of the
    robot's heading: a mecanum robot strafes without turning.
"""
import math

import numpy as np

PERSON_RADIUS = 0.3
ZONES = (('intimate', 0.0, 0.45), ('personal', 0.45, 1.2), ('social', 1.2, 3.6), ('public', 3.6, math.inf))
CONTACT_GAP = 0.02
MOVING = 0.08


def closest_gap(pos, people, robot_radius, person_radius=PERSON_RADIUS):
    """Body gap to the nearest person at each tick; NaN when nobody is tracked.
    pos (N, 2); people: N arrays (M, 2) in the same frame."""
    gap = np.full(len(pos), np.nan)
    for i, p in enumerate(people):
        p = np.asarray(p, float).reshape(-1, 2)
        if len(p):
            gap[i] = np.hypot(*(p - pos[i]).T).min() - robot_radius - person_radius
    return gap


def travel_direction_change(vel_body, yaw):
    """Summed change (rad) of the world-frame travel direction over the moving ticks.
    A stop is skipped: the direction before it is compared with the one after."""
    v = np.asarray(vel_body, float).reshape(-1, 2)
    moving = np.hypot(v[:, 0], v[:, 1]) > MOVING
    d = (np.asarray(yaw, float) + np.arctan2(v[:, 1], v[:, 0]))[moving]
    return float(np.abs((np.diff(d) + np.pi) % (2 * np.pi) - np.pi).sum())


def score(pos, vel_body, yaw, people, dt, robot_radius):
    pos, v = np.asarray(pos, float), np.asarray(vel_body, float)
    gap = closest_gap(pos, people, robot_radius)
    seen = np.isfinite(gap)
    speed = np.hypot(v[:, 0], v[:, 1])
    contact = seen & (gap < CONTACT_GAP)
    out = dict(
        observed_s=float(seen.sum() * dt),
        min_gap_m=float(gap[seen].min()) if seen.any() else None,
        mean_closest_gap_m=float(gap[seen].mean()) if seen.any() else None)
    for name, lo, hi in ZONES:
        inside = seen & (gap < hi) & ((gap >= lo) | (name == 'intimate'))
        out[name + '_pct'] = float(100.0 * inside.sum() / seen.sum()) if seen.any() else None
    out.update(
        contacts=int((contact & ~np.r_[False, contact[:-1]]).sum()),
        path_m=float(np.hypot(*np.diff(pos, axis=0).T).sum()) if len(pos) > 1 else 0.0,
        mean_speed=float(speed.mean()),
        not_moving_s=float((speed < MOVING).sum() * dt),
        travel_dir_change_rad=travel_direction_change(v, yaw))
    return out


def summarize(rows):
    """One row per controller over all runs: shares and mean gap weighted by
    observed_s, minimum of the minima, sums for the rest."""
    out = []
    for name in dict.fromkeys(r['controller'] for r in rows):
        rs = [r for r in rows if r['controller'] == name]
        seen = [r for r in rs if r['observed_s'] > 0]
        total = sum(r['observed_s'] for r in seen)
        wmean = lambda k: sum(r[k] * r['observed_s'] for r in seen) / total if total else None
        s = dict(controller=name, runs=len(rs), observed_s=total,
                 min_gap_m=min((r['min_gap_m'] for r in seen), default=None),
                 mean_closest_gap_m=wmean('mean_closest_gap_m'))
        for zone, _, _ in ZONES:
            s[zone + '_pct'] = wmean(zone + '_pct')
        for k in ('contacts', 'path_m', 'not_moving_s', 'travel_dir_change_rad'):
            s[k] = sum(r[k] for r in rs)
        s['mean_speed'] = sum(r['mean_speed'] for r in rs) / len(rs)
        out.append(s)
    return out
