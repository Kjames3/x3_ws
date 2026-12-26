#!/usr/bin/env python3
"""The robot's own recordings as training photos: python3 prep_robot.py   (after prep.py)

A large pose model looks at each photo at several sizes and mirrored. Sure people become labels; unsure ones are
blurred out, so they teach neither way. A photo is dropped when someone is there just before and just after but not
in it: that is a miss of the large model, and as a label it would teach "a seated person is background".

Recordings in TEST_* are never written to the training lists:
  11-22 and 12-02 (desk, empty lab), 12-04 (the second walker), 12-21 parked runs of the same corner.
Lists: `robot` = main.txt + every other recording, `nolab` = main.txt + those outside the lab (the lab stays a new place).
"""
import json
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from common import ART, DATA, REPO, iou
from prep import seated

OUTSIDE = [f'person-lidar-2026-11-23/yard-{n}-r1' for n in ('circle', 'empty', 'stand', 'startstop', 'walkby')] + \
          ['person-lidar-2026-11-24/left-check-r1'] + \
          [f'person-lidar-2026-12-03/pose-{n}' for n in ('passby-p01-r1', 'startstop-p01-r1', 'trial-p01-r4', 'turns-p01-r1')] + ['twin-2026-12-22/eng2-r1']
LAB = [f'person-lidar-2026-11-24/crowd-r{i}' for i in (1, 2, 3, 4)] + \
      [f'person-lidar-2026-12-21/{n}' for n in ('cbf-empty-r1', 'cbf-off-r1', 'cbf-off-r2', 'cbf-on-r1', 'patrol-r1', 'patrol-r2', 'patrol-r3')] + ['twin-2026-12-21/lab-r1']
TEST_WALK = [f'person-lidar-2026-12-04/{n}' for n in ('pose-approach-p02-r1', 'pose-free-p01+p02-r1', 'pose-free-p01+p02-r2', 'pose-passby-p02-r1',
                                                      'pose-startstop-p02-r1', 'pose-turns-p02-r1', 'empty-court-r1')]


def frames(rec, every):
    """{camera: [(time, picture)]} about one every `every` seconds, without near copies."""
    d, out = ART / rec, {}
    index = {}
    if (f := d / 'cams/frames.ndjson').exists():
        for l in f.read_text().splitlines():
            try:
                q = json.loads(l)
            except ValueError:
                continue
            index.setdefault(q['role'], []).append((q['stamp'], q['offset'], q['len']))
    for cam in ('front', 'rear', 'left', 'right'):
        got, last, t0, skipped = [], None, -1e9, 0

        def pictures():
            if cam in index:
                with open(d / f'cams/{cam}.mjpg', 'rb') as f:
                    t = -1e9
                    for s, o, n in sorted(index[cam]):
                        if s - t >= every:
                            t = s
                            f.seek(o)
                            yield s, cv2.imdecode(np.frombuffer(f.read(n), np.uint8), 1)
            else:
                for p in sorted((d / 'side').glob(f'{cam}_*.jpg')):
                    yield float(p.stem.split('_')[1]), cv2.imread(str(p))

        for s, im in pictures():
            if im is None or s - t0 < every * .9:
                continue
            small = cv2.resize(im, (64, 40), interpolation=cv2.INTER_AREA).astype(float)
            if last is not None and np.abs(small - last).mean() < 1.5 and skipped < 7:
                skipped += 1
                continue
            got.append((s, im))
            last, t0, skipped = small, s, 0
        if got:
            out[cam] = got
    return out


class Teacher:
    def __init__(self):
        self.net = YOLO(DATA / 'teacher/yolo26x-pose.pt')

    def __call__(self, ims):
        """Per photo: (people [box, conf, joints], unsure boxes)."""
        h, w = ims[0].shape[:2]
        every = [[] for _ in ims]
        for size, flip in ((1280, 0), (1280, 1), (960, 0), (640, 1)):
            src = [cv2.flip(m, 1) for m in ims] if flip else ims
            for a, r in zip(every, self.net.predict(src, imgsz=size, conf=.1, iou=.6, half=True, verbose=False)):
                for b, s, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.keypoints.data.cpu().numpy()):
                    if flip:
                        b = np.array([w - b[2], b[1], w - b[0], b[3]])
                        k = k[[0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]]
                        k[:, 0] = w - k[:, 0]
                    a.append((b, float(s), k))
        out = []
        for a in every:
            a.sort(key=lambda q: -q[1])
            people, unsure = [], []
            while a:
                top = a[0]
                same = iou(top[0], np.array([q[0] for q in a])) > .45
                same[0] = True
                n = int(same.sum())
                (people if top[1] >= .6 or (top[1] >= .45 and n >= 3) else unsure).append(top)
                a = [q for q, s in zip(a, same) if not s]
            # a weak box mostly inside a sure one is the same person
            unsure = [u for u in unsure if not any(inside(u[0], p[0]) > .7 for p in people)]
            out.append((people, unsure))
        return out


def inside(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return max(w, 0) * max(h, 0) / ((a[2] - a[0]) * (a[3] - a[1]) + 1e-9)


def label(p, w, h):
    b, _, k = p
    row = [0, (b[0] + b[2]) / 2 / w, (b[1] + b[3]) / 2 / h, (b[2] - b[0]) / w, (b[3] - b[1]) / h]
    for x, y, v in k:
        row += [min(max(x / w, 0), 1), min(max(y / h, 0), 1), 2] if v > .3 else [0, 0, 0]
    return ' '.join(f'{v:.5g}' for v in row)


def main():
    teacher, lists, total = Teacher(), {'outside': [], 'lab': []}, Counter()
    for kind, recs in (('outside', OUTSIDE), ('lab', LAB)):
        for rec in recs:
            name, n = rec.replace('person-lidar-2026-', '').replace('twin-2026-', 'twin').replace('/', '_'), Counter()
            im_d, lb_d = DATA / 'images/robot' / name, DATA / 'labels/robot' / name
            for d in (im_d, lb_d):
                shutil.rmtree(d, ignore_errors=True)
                d.mkdir(parents=True)
            for cam, F in frames(rec, 4. if 'eng2' in rec else 2. if 'lab-r1' in rec else 1.).items():
                R = []
                for i in range(0, len(F), 8):
                    R += teacher([m for _, m in F[i:i + 8]])
                sure = [np.array([p[0] for p in q[0]]).reshape(-1, 4) for q in R]
                for i, ((s, im), (people, unsure)) in enumerate(zip(F, R)):
                    h, w = im.shape[:2]
                    here = np.array([p[0] for p in people + unsure]).reshape(-1, 4)
                    # someone sitting or standing still: nearly the same box shortly before and after
                    before, after = [np.concatenate(v) if v else np.zeros((0, 4)) for v in (sure[max(i - 4, 0):i], sure[i + 1:i + 5])]
                    if any(iou(b, after).max(initial=0) > .75 and iou(b, here).max(initial=0) < .3 for b in before):
                        n['dropped, likely missed'] += 1
                        continue
                    if sum((b[2] - b[0]) * (b[3] - b[1]) for b, _, _ in unsure) > .2 * w * h:
                        n['dropped, unsure'] += 1
                        continue
                    keep = np.zeros((h, w), bool)
                    for b, _, _ in people:
                        x1, y1, x2, y2 = np.clip(b, 0, [w, h, w, h]).astype(int)
                        keep[y1:y2, x1:x2] = True
                    im = im.copy()
                    for b, _, _ in unsure:
                        x1, y1, x2, y2 = np.clip(b, 0, [w, h, w, h]).astype(int)
                        if x2 - x1 > 2 and y2 - y1 > 2:
                            q = im[y1:y2, x1:x2]
                            q[~keep[y1:y2, x1:x2]] = q.mean((0, 1))
                            n['blurred'] += 1
                    rows = [label(p, w, h) for p in people if p[0][3] - p[0][1] > .03 * h]
                    sits = any(seated(r, w / h) for r in rows)
                    f = im_d / f'{cam}_{s:.2f}.jpg'
                    cv2.imwrite(str(f), im, [cv2.IMWRITE_JPEG_QUALITY, 93])
                    (lb_d / f'{f.stem}.txt').write_text('\n'.join(rows))
                    lists[kind] += [str(f)] * (3 if sits else 2 if rows else 1)
                    n.update({'photos': 1, 'with people': bool(rows), 'seated': sits})
            total += n
            print(f'{name:32s}', dict(n), flush=True)
    print('all', dict(total))

    # test: the second walker. Only sure people count as found or missed; only boxes far from any faint hit count as false.
    walk, d = [], DATA / 'tests_walk'
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir()
    for rec in TEST_WALK:
        for cam, F in frames(rec, 8.).items():
            for i in range(0, len(F), 8):
                for (s, im), (people, unsure) in zip(F[i:i + 8], teacher([m for _, m in F[i:i + 8]])):
                    f = f"{rec.split('/')[1]}_{cam}_{s:.2f}.jpg"
                    cv2.imwrite(str(d / f), im, [cv2.IMWRITE_JPEG_QUALITY, 97])
                    walk.append(dict(file=f, cam=cam, people=[[float(v) for v in p[0]] for p in people], unsure=[[float(v) for v in p[0]] for p in unsure]))
    (d / 'walk.json').write_text(json.dumps(walk))
    print('walker test', len(walk), 'photos', sum(len(q['people']) for q in walk), 'people')

    (DATA / 'robot_lists.json').write_text(json.dumps(lists))
    write_lists()


def write_lists():
    """Every second photo without people, and none where last night's model sees a small figure: some are real and far away."""
    lists = json.loads((DATA / 'robot_lists.json').read_text())
    net, bad = YOLO(REPO / 'artifacts/seated-train-2026-12-24/main/weights/last.pt'), set()
    for kind, L in lists.items():
        E = [f for f in dict.fromkeys(L) if not Path(f.replace('/images/', '/labels/')).with_suffix('.txt').read_text().strip()]
        for i in range(0, len(E), 32):
            for f, r in zip(E[i:i + 32], net.predict(E[i:i + 32], conf=.25, iou=.5, end2end=False, verbose=False)):
                if any(b[3] < .3 for b in r.boxes.xywhn.cpu().numpy()):
                    bad.add(f)
        skip = set(E[1::2]) | bad
        lists[kind] = [f for f in L if f not in skip]
    print('possible missed people, dropped', len(bad))
    base = (DATA / 'main.txt').read_text().split('\n')
    for name, extra in (('robot', lists['outside'] + lists['lab']), ('nolab', lists['outside'])):
        (DATA / f'{name}.txt').write_text('\n'.join(base + extra))
        (DATA / f'{name}.yaml').write_text((DATA / 'main.yaml').read_text().replace('train: main.txt', f'train: {name}.txt'))
        print(name, len(base), '+', len(extra), flush=True)


if __name__ == '__main__':
    main()
