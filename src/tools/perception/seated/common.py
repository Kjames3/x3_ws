"""Shared by prep.py, train.py: the SiT photos, their labels, and the scores."""
import glob
import json
import pickle
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[4]
SIT = Path.home() / 'datasets/sit'
COCO = Path.home() / 'datasets/coco-pose'
DATA = Path.home() / 'datasets/seated-pose'
STOCK = REPO / 'models/yolo26n-pose.pt'
CONF = .35                        # nn_conf of the live OAK detector
W, H = 1920, 1200
ART = REPO / 'artifacts'
# The robot's own cameras. Never used for training.
DESK = [('person-lidar-2026-12-02/desk-r1', 'rear', 0), ('person-lidar-2026-11-22/side-sit-left-r1', 'left', 0),
        ('person-lidar-2026-11-22/side-sit-right-r1', 'right', 0)]
EMPTY = [('person-lidar-2026-12-02/empty-lab-r1', c, 0) for c in ('rear', 'left', 'right')] + \
        [('person-lidar-2026-12-21/empty-r1', c, 12) for c in ('rear', 'left', 'right')]   # the user walks off in the first frames


def clips():
    return sorted(p.parent.name for p in SIT.glob('*/cam_img'))


def calib(clip):
    t = dict(l.split(': ') for l in next((SIT / clip / 'calib').glob('*.txt')).read_text().splitlines() if ': ' in l)
    v = lambda k: np.array(t[k].split(), float)
    return [(v(f'P{k}_intrinsic').reshape(3, 3), v(f'P{k}_distortion')) for k in range(5)]


def photo(clip, cam, f, cal):
    """Photo without lens distortion; the 2D labels are drawn in this view."""
    im = cv2.imread(str(SIT / clip / f'cam_img/{cam}/data_rgb/{f}.jpg'))
    return None if im is None else cv2.undistort(im, *cal[cam - 1])


def labels(clip, f):
    """{camera: [(sitting, x1, y1, x2, y2)]}, clipped to the photo. Includes people hidden behind something."""
    out, p = defaultdict(list), SIT / clip / f'label_2d/{f}.txt'
    for l in p.read_text().splitlines() if p.exists() else []:
        q = l.split()
        if q and q[0].startswith('Pedestr'):
            x, y, w, h = map(float, q[3:7])
            out[int(q[2])].append(('sit' in q[0], max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)))
    return out


def iou(a, B):
    """IoU of box a with every box in B."""
    if not len(B):
        return np.zeros(0)
    w = np.clip(np.minimum(a[2], B[:, 2]) - np.maximum(a[0], B[:, 0]), 0, None)
    h = np.clip(np.minimum(a[3], B[:, 3]) - np.maximum(a[1], B[:, 1]), 0, None)
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]) - w * h + 1e-9)


def visible(L):
    """Labelled people big enough and not mostly behind another labelled person: (kind, box)."""
    out = []
    for s, x1, y1, x2, y2 in L:
        if y2 - y1 < 150 or x2 - x1 < 50:
            continue
        area = (x2 - x1) * (y2 - y1)
        hid = max((max(min(x2, q[3]) - max(x1, q[1]), 0) * max(min(y2, q[4]) - max(y1, q[2]), 0) for q in L if q[4] > y2 + 5), default=0)
        if hid <= .4 * area:
            out.append((('sit' if s else 'stand') + ('_near' if y2 - y1 >= 400 else '_far'), np.array([x1, y1, x2, y2])))
    return out


class Tests:
    """All test photos in memory. score(net) -> dict of percentages."""

    def __init__(self):
        self.caf, self.walk = {}, []
        if not SIT.exists():                      # another computer: only the test photos were copied, see pack()
            P = pickle.loads((DATA / 'tests.pkl').read_bytes())
            im = lambda b: cv2.imdecode(np.frombuffer(b, np.uint8), 1)
            self.caf = {c: [(im(b), L) for b, L in S] for c, S in P['caf'].items()}
            self.desk, self.empty, self.walk = ([(im(b), k) for b, k in P[n]] for n in ('desk', 'empty', 'walk'))
            return
        for c in ('Cafeteria_1', 'Cafeteria_2', 'Cafeteria_3'):
            cal, S = calib(c), []
            for f in range(5, 200, 10 if c == 'Cafeteria_3' else 20):
                L = labels(c, f)
                S += [(photo(c, cam, f, cal), L[cam]) for cam in range(1, 6) if L[cam]]
            self.caf[c] = S
        rd = lambda sets, n: [(cv2.imread(p), cam) for d, cam, k in sets for fs in [sorted(glob.glob(str(ART / d / 'side' / f'{cam}_*.jpg')))[k:]]
                              for p in fs[::max(len(fs) // n, 1)]]
        self.desk, self.empty = rd(DESK, 55), rd(EMPTY, 45)
        w = DATA / 'tests_walk/walk.json'         # prep_robot.py
        self.walk = [(cv2.imread(str(w.parent / q['file'])), q) for q in json.loads(w.read_text())] if w.exists() else []

    def pack(self):
        j = lambda m: cv2.imencode('.jpg', m, [cv2.IMWRITE_JPEG_QUALITY, 97])[1].tobytes()
        (DATA / 'tests.pkl').write_bytes(pickle.dumps(dict(
            caf={c: [(j(m), L) for m, L in S] for c, S in self.caf.items()},
            **{n: [(j(m), k) for m, k in getattr(self, n)] for n in ('desk', 'empty', 'walk')})))

    @staticmethod
    def run(net, im, imgsz=640):
        # end2end=False: the robot's blob uses the plain output with overlap removal on the host
        r = net.predict(im, imgsz=imgsz, conf=CONF, iou=.5, end2end=False, verbose=False)[0]
        return r.boxes.xyxy.cpu().numpy()

    def score(self, net, imgsz=640):
        out, all_hit = {}, defaultdict(lambda: [0, 0])
        for c, S in self.caf.items():
            hit, extra = defaultdict(lambda: [0, 0]), 0
            for im, L in S:
                B = self.run(net, im, imgsz)
                for k, g in visible(L):
                    ok = bool((iou(g, B) > .4).any())
                    for D in (hit, all_hit):
                        D[k][0] += ok
                        D[k][1] += 1
                A = np.array([q[1:] for q in L])
                extra += sum(iou(b, A).max(initial=0) < .1 for b in B)
            out[c] = {k: round(100 * a / n, 1) for k, (a, n) in hit.items()} | {'extra_per_100': round(100 * extra / len(S), 1)}
        out['cafeterias'] = {k: round(100 * a / n, 1) for k, (a, n) in all_hit.items()}
        out['counts'] = {k: n for k, (_, n) in all_hit.items()}
        d = defaultdict(list)
        for im, cam in self.desk:
            d[cam].append(self.desk_ok(self.run(net, im, imgsz), im))
        out['desk'] = round(100 * np.mean([x for v in d.values() for x in v]), 1)
        out['desk_cam'] = {k: round(100 * np.mean(v), 1) for k, v in d.items()}
        out['empty_per_100'] = round(100 * np.mean([len(self.run(net, im, imgsz)) for im, _ in self.empty]), 1)
        if self.walk:
            hit, extra = [], 0
            for im, q in self.walk:
                B = self.run(net, im, imgsz)
                hit += [bool((iou(np.array(g), B) > .4).any()) for g in q['people']]
                A = np.array(q['people'] + q['unsure']).reshape(-1, 4)
                extra += sum(iou(b, A).max(initial=0) < .1 for b in B)
            out['walker'] = round(100 * np.mean(hit), 1)
            out['walker_extra_per_100'] = round(100 * extra / len(self.walk), 1)
        return out

    @staticmethod
    def desk_ok(B, im):
        """A box whose middle is on the desk chair: the person sits left of the monitor in all three views."""
        h, w = im.shape[:2]
        return bool(len(B)) and any(.42 < (b[0] + b[2]) / 2 / w < .72 and .3 < (b[1] + b[3]) / 2 / h < .75 and b[3] - b[1] > .2 * h for b in B)
