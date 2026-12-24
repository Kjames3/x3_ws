#!/usr/bin/env python3
"""Doorways of known width across a hallway of the twin, to see which ones Nav2 gets through.

  gaps.py make MAP_YAML OUT_DIR --seed N        map with the doorways drawn in, doors.json for twin_nav.py --doors
          [--hall main|east|north] [--widths .75,.8] [--once]
  gaps.py report RUN_DIR SETTING_A SETTING_B    table over RUN_DIR/<setting>_s<seed>.json/.npz

Each doorway is tried twice: straight on (heading one way) and from the side (heading back, starting
0.7 m off the centre line). Every try starts fresh, so one failure does not spoil the next.
Which width stands where changes with the seed, because the 5 cm map cells can eat part of a gap.
"""
import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np

WIDTHS = [1.0, .9, .85, .8, .75, .7]
HALLS = dict(main=[(54.5, 19.4), (80.5, 18.05)], east=[(95.5, 16.95), (108.5, 16.25)], north=[(-1.5, 46.5), (9., 46.4)])    # ENG2 second floor
CORNER = dict(way='corner', start=[88.4, 12., 88.], goal=[93.5, 17.05, -3.])      # plain driving: lobby into the hallway, no doorway
THICK, REACH, SIDE = .12, 2.4, .7
HALF = np.array([.32, .30])             # twin_sim.HALF


def make(a):
    widths = [float(w) for w in a.widths.split(',')] if a.widths else WIDTHS
    y = a.map.read_text()
    res = float(re.search(r'resolution:\s*(\S+)', y)[1])
    o = np.array([float(v) for v in re.search(r'origin:\s*\[(.*?)\]', y)[1].split(',')[:2]])
    im = cv2.imread(str(a.map.parent / re.search(r'image:\s*(\S+)', y)[1]), cv2.IMREAD_UNCHANGED)
    row = lambda p: im.shape[0] - 1 - int(np.floor((p[1] - o[1]) / res))
    col = lambda p: int(np.floor((p[0] - o[0]) / res))
    p0, p1 = np.array(HALLS[a.hall])
    u = (p1 - p0) / np.hypot(*(p1 - p0))
    n, yaw = np.array([-u[1], u[0]]), np.arctan2(u[1], u[0])

    def side(p, s):                     # median of five rays: some walls have a one-cell slit
        return float(np.median([ray(p + d * u, s) for d in (-.2, -.1, 0, .1, .2)]))

    def ray(p, s):
        r = 0.
        while im[row(p + s * r * n), col(p + s * r * n)] > 90 and r < 3:
            r += .01
        return r
    rng = np.random.default_rng(a.seed)
    boxes, straight, slanted = [], [], []
    for w, t in zip(rng.permutation(widths), np.linspace(0, 1, len(widths))):
        c = p0 + t * (p1 - p0) + u * rng.uniform(-.1, .1)
        l, r = side(c, 1), side(c, -1)
        c, half = c + n * (l - r) / 2, (l + r) / 2
        if not 1.1 < half < 2.1:
            raise SystemExit(f'hallway half width {half:.2f} at {c.round(1)}: not a clean spot')
        for s in (1, -1):
            lo, hi = w / 2, half + .15
            boxes.append([*(c + s * n * (lo + hi) / 2), 1.05, THICK / 2, (hi - lo) / 2, 1.05, yaw])
            for i in np.arange(-THICK / 2, THICK / 2 + .001, .01):
                for j in np.arange(lo + .001, hi, .01):
                    q = c + i * u + s * j * n
                    im[row(q), col(q)] = 0
        d = np.degrees(yaw)
        straight.append(dict(width=float(w), way='straight', door=[*c, yaw], start=[*(c - REACH * u), d], goal=[*(c + REACH * u), d]))
        k = rng.choice([-1, 1])
        slanted.append(dict(width=float(w), way='from the side', door=[*c, yaw], start=[*(c + 1.6 * u + k * SIDE * n), d + 180], goal=[*(c - REACH * u), d + 180]))
    tries = straight + slanted
    if a.once:                          # one try per doorway: straight and from the side in turn, widest from the side
        order = sorted(range(len(widths)), key=lambda i: straight[i]['width'])
        tries = [(slanted if j % 2 else straight)[i] for j, i in enumerate(order)] + [CORNER]
    a.out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(a.out / 'map.pgm'), im)
    (a.out / 'map.yaml').write_text(re.sub(r'image:\s*\S+', 'image: map.pgm', y))
    (a.out / 'doors.json').write_text(json.dumps(dict(boxes=boxes, tries=tries), indent=1, default=float))
    print(a.out, [t['width'] for t in straight])


def passage(L, t):
    """Heading off the door's axis (deg) and smallest distance to the door posts while in the door."""
    c, yaw = np.array(t['door'][:2]), t['door'][2]
    R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    p, h = (L[:, 1:3] - c) @ R, L[:, 3] - yaw
    posts = np.array([[i, s * t['width'] / 2] for i in np.linspace(-THICK / 2, THICK / 2, 5) for s in (1, -1)])
    clear, ang = [], []
    for q, a in zip(p, h):
        if abs(q[0]) > .38:             # only while part of the robot is in the door
            continue
        r = (posts - q) @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        clear.append(np.hypot(*np.maximum(abs(r) - HALF, 0).T).min())
        ang.append(abs((np.degrees(a) + 90) % 180 - 90))
    crossed = len(p) and np.sign(p[0, 0]) != np.sign(p[-1, 0])
    return bool(crossed), (max(ang) if ang else np.nan), (min(clear) if clear else np.nan)


def report(a):
    rows = {}
    for s in a.settings:
        for f in sorted(a.runs.glob(f'{s}_s*.json')):
            R, L = json.loads(f.read_text()), np.load(f.with_suffix('.npz'))['log']
            for leg in R['legs']:
                M = L[(L[:, 0] >= leg['t'][0]) & (L[:, 0] <= leg['t'][1])]
                rows.setdefault((leg['width'], leg['way'], s), []).append((*passage(M, leg), leg['touching_s'], leg['seconds'], leg['ok']))
    widths = sorted({k[0] for k in rows}, reverse=True)
    print('width  approach       setting          through  touched  median s  max angle in door  closest (cm)')
    for w in widths:
        for way in ('straight', 'from the side'):
            for s in a.settings:
                if v := rows.get((w, way, s)):
                    ok = [x for x in v if x[0]]
                    med = lambda i, k=1: f'{np.median([x[i] for x in ok]) * k:.0f}' if ok else '-'
                    print(f'{w:.2f}   {way:14s} {s:16s} {len(ok)}/{len(v)}      {sum(x[3] > 0 for x in v)}        {med(4):>4}      {med(1):>4}               {med(2, 100):>4}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)
    m = sub.add_parser('make')
    m.add_argument('map', type=Path)
    m.add_argument('out', type=Path)
    m.add_argument('--seed', type=int, default=0)
    m.add_argument('--hall', choices=HALLS, default='main')
    m.add_argument('--widths', default='')
    m.add_argument('--once', action='store_true', help='one try per doorway plus one corner without a doorway')
    m.set_defaults(f=make)
    r = sub.add_parser('report')
    r.add_argument('runs', type=Path)
    r.add_argument('settings', nargs='+')
    r.set_defaults(f=report)
    a = ap.parse_args()
    a.f(a)


if __name__ == '__main__':
    main()
