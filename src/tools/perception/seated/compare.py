#!/usr/bin/env python3
"""Compare trained detectors with the current one over a range of confidence cutoffs.

compare.py NAME=weights.pt[@INPUT_SIZE] ... --out FILE.json
One cutoff can mislead: training shifts how confident a model is, so fewer false alarms at .35
may only mean it is less sure of everything.
"""
import argparse
import json
from collections import defaultdict

import cv2
import numpy as np
from ultralytics import YOLO

from common import COCO, STOCK, Tests, iou, visible

CUTS = [.1, .15, .2, .25, .3, .35, .4, .45, .5, .6]


def boxes(net, im):
    b = net.predict(im, imgsz=net.size, classes=[0], conf=.05, iou=.5, end2end=False, verbose=False)[0].boxes
    return b.xyxy.cpu().numpy(), b.conf.cpu().numpy()


def best(g, B, C, t):
    """Confidence of the best box that matches g, 0 if none."""
    m = iou(g, B) > t
    return float(C[m].max()) if m.any() else 0.


def collect(net, T, coco):
    found, false = defaultdict(list), defaultdict(list)     # confidences; false: one list per photo
    for clip, S in T.caf.items():
        for im, L in S:
            B, C = boxes(net, im)
            for k, g in visible(L):
                found[f'{clip}/{k}'].append(best(g, B, C, .4))
            A = np.array([q[1:] for q in L])
            false[clip].append([float(c) for b, c in zip(B, C) if iou(b, A).max(initial=0) < .1])
    for im, cam in T.desk:
        B, C = boxes(net, im)
        found[f'desk/{cam}'].append(max((float(c) for b, c in zip(B, C) if T.desk_ok(b[None], im)), default=0.))
    for im, cam in T.empty:
        false[f'empty/{cam}'].append([float(c) for c in boxes(net, im)[1]])
    for p, G in coco:
        im = cv2.imread(p)
        h, w = im.shape[:2]
        B, C = boxes(net, im)
        A = np.array([[(x - a / 2) * w, (y - b / 2) * h, (x + a / 2) * w, (y + b / 2) * h] for x, y, a, b in G]).reshape(-1, 4)
        for g in A:
            r = (g[3] - g[1]) / h
            found['everyday/' + ('large' if r > .5 else 'medium' if r > .2 else 'small')].append(best(g, B, C, .5))
        false['everyday'].append([float(c) for b, c in zip(B, C) if iou(b, A).max(initial=0) < .1])
    return found, false


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('models', nargs='+')
    ap.add_argument('--out')
    a = ap.parse_args()
    coco = []
    for l in (COCO / 'val2017.txt').read_text().split():
        p = l if l.startswith('/') else str(COCO / l)
        t = p.replace('/images/', '/labels/').rsplit('.', 1)[0] + '.txt'
        coco.append((p, [list(map(float, q.split()[1:5])) for q in open(t).read().splitlines()]))
    T, out = Tests(), {}
    for m in [f'current={STOCK}'] + a.models:
        n, p = m.split('=', 1)
        p, _, size = p.partition('@')
        net = YOLO(p)
        net.size = int(size or 640)
        out[n] = dict(zip(('found', 'false'), collect(net, T, coco)))
        print(n)
        for k, v in sorted(out[n]['found'].items()):
            print(f'  {k:24s} n={len(v):5d}', *(f'{100 * np.mean(np.array(v) >= c):5.0f}' for c in CUTS))
        for k, v in sorted(out[n]['false'].items()):
            print(f'  false {k:18s} n={len(v):5d}', *(f'{100 * np.mean([sum(x >= c for x in q) for q in v]):5.1f}' for c in CUTS))
    if a.out:
        json.dump(out, open(a.out, 'w'))


if __name__ == '__main__':
    main()
