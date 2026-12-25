#!/usr/bin/env python3
"""Training photos for seated.train: python3 prep.py

SiT: a large pose model (yolo26x-pose, 1280 px) draws tight boxes and joints; they count as people when a SiT label
agrees or the model is sure. Unsure ones without a label are blurred out, so they teach neither way.
COCO: seated people first, the rest random, and photos with nobody in them, so the detector keeps what it already knows.
"""
import random
import shutil
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from ultralytics import YOLO

from common import COCO, DATA, calib, clips, iou, labels, photo, W, H

STEP, N_COCO = 3, 14000
random.seed(0)


def sit():
    net, n = YOLO(DATA / 'teacher/yolo26x-pose.pt'), dict(photos=0, people=0, sitting=0, blurred=0, unmatched=0)
    pool = ThreadPoolExecutor(12)
    for c in clips():
        im_d, lb_d = DATA / 'images' / c, DATA / 'labels' / c
        for d in (im_d, lb_d):
            shutil.rmtree(d, ignore_errors=True)
            d.mkdir(parents=True)
        cal = calib(c)
        todo = [(f, cam) for f in range(0, 200, STEP) for cam in range(1, 6)]
        for i in range(0, len(todo), 8):
            part = todo[i:i + 8]
            ims = list(pool.map(lambda t: photo(c, t[1], t[0], cal), part))
            part, ims = zip(*[(p, m) for p, m in zip(part, ims) if m is not None])
            for (f, cam), im, r in zip(part, ims, net.predict(list(ims), imgsz=1280, conf=.15, iou=.6, half=True, verbose=False)):
                L = labels(c, f)[cam]
                A, rows, amb = np.array([q[1:] for q in L]).reshape(-1, 4), [], []
                B, S, K = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.keypoints.data.cpu().numpy()
                for b, s, k in zip(B, S, K):
                    o = iou(b, A)
                    m = o.max(initial=0) > .3
                    if b[3] - b[1] < 20:
                        continue
                    if not m and s < .6:
                        amb.append(b)
                        continue
                    n['sitting'] += bool(m and L[int(o.argmax())][0])
                    v = k[:, 2] > .3
                    row = [0, (b[0] + b[2]) / 2 / W, (b[1] + b[3]) / 2 / H, (b[2] - b[0]) / W, (b[3] - b[1]) / H]
                    for (x, y, _), ok in zip(k, v):
                        row += [min(max(x / W, 0), 1), min(max(y / H, 0), 1), 2] if ok else [0, 0, 0]
                    rows.append(row)
                if not rows and random.random() > .25:      # mostly bare walls
                    continue
                keep = np.zeros((H, W), bool)
                for q in rows:
                    x, y, w, h = q[1] * W, q[2] * H, q[3] * W, q[4] * H
                    keep[int(max(y - h / 2, 0)):int(y + h / 2), int(max(x - w / 2, 0)):int(x + w / 2)] = True
                for b in amb:
                    x1, y1, x2, y2 = np.clip(b, 0, [W, H, W, H]).astype(int)
                    if x2 - x1 > 2 and y2 - y1 > 2:
                        p = im[y1:y2, x1:x2]
                        p[~keep[y1:y2, x1:x2]] = np.repeat(np.repeat(cv2.resize(p, (2, 2), interpolation=cv2.INTER_AREA), 1, 0), 1, 1).mean((0, 1))
                        n['blurred'] += 1
                im = cv2.resize(im, (1280, 800), interpolation=cv2.INTER_AREA)
                if random.random() < .2:                    # two of the robot's cameras are black and white
                    im = cv2.cvtColor(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
                name = f'{c}_{cam}_{f}'
                cv2.imwrite(str(im_d / f'{name}.jpg'), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
                (lb_d / f'{name}.txt').write_text('\n'.join(' '.join(f'{v:.5g}' for v in q) for q in rows))
                n['photos'] += 1
                n['people'] += len(rows)
        print(c, n, flush=True)


def seated(line, ar):
    """Thigh clearly not vertical: knee less than half a torso below the hip."""
    v = np.array(line.split()[5:], float).reshape(17, 3)
    for s, h, k in ((5, 11, 13), (6, 12, 14)):
        if min(v[s, 2], v[h, 2], v[k, 2]) > 0:
            t = np.hypot((v[h, 0] - v[s, 0]) * ar, v[h, 1] - v[s, 1])
            if t > .08 and v[h, 1] > v[s, 1] and v[k, 1] - v[h, 1] < .5 * t:
                return True
    return False


def coco():
    im, L = COCO / 'images/train2017', sorted((COCO / 'labels/train2017').glob('*.txt'))
    sit_, rest = [], []
    for p in L:
        (sit_ if any(seated(l, 1.3) for l in p.read_text().splitlines()) else rest).append(p)
    random.shuffle(sit_)
    random.shuffle(rest)
    pick = sit_[:N_COCO * 2 // 3]
    pick += rest[:N_COCO - len(pick)]
    print('COCO: photos with someone seated', len(sit_), 'others', len(rest), 'used', len(pick), flush=True)
    return [str(im / f'{p.stem}.jpg') for p in pick]


def no_people(n=4000):
    """COCO photos where the large model sees nobody, even faintly: rooms, chairs, coats."""
    have = {p.stem for p in (COCO / 'labels/train2017').glob('*.txt')}
    P = [p for p in sorted((COCO / 'images/train2017').glob('*.jpg')) if p.stem not in have]
    random.shuffle(P)
    net, out = YOLO(DATA / 'teacher/yolo26x-pose.pt'), []
    for i in range(0, len(P), 16):
        out += [str(p) for p, r in zip(P[i:i + 16], net.predict([str(q) for q in P[i:i + 16]], imgsz=640, conf=.08, half=True, verbose=False)) if not len(r.boxes)]
        if len(out) >= n:
            break
    print('COCO: photos with nobody', len(out[:n]), flush=True)
    return out[:n]


if __name__ == '__main__':
    sit()
    co = coco() + no_people()
    for name, out in (('main', ('Cafeteria_3',)), ('strict', ('Cafeteria_1', 'Cafeteria_2', 'Cafeteria_3'))):
        s = [str(p) for c in clips() if c not in out for p in sorted((DATA / 'images' / c).glob('*.jpg'))]
        # cafeteria photos hold nearly all the seated people close up: show them twice
        s += [p for p in s if 'Cafeteria' in p]
        (DATA / f'{name}.txt').write_text('\n'.join(s + co))
        (DATA / f'{name}.yaml').write_text(
            f'path: {DATA}\ntrain: {name}.txt\nval: {COCO}/val2017.txt\nkpt_shape: [17, 3]\n'
            'flip_idx: [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]\nnames: {0: person}\n')
        print(name, 'SiT', len(s), 'COCO', len(co), flush=True)
