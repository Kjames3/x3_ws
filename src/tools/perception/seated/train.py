#!/usr/bin/env python3
"""Fine-tune the robot's pose detector on seated people: python3 train.py OUT --epochs 50

Runs `main` (everything but Cafeteria_3), then `strict` (no cafeteria at all, so its cafeteria score is a new place).
The last epoch is the result; the tests never pick a checkpoint. After every epoch it scores the tests and writes
OUT/state.json and OUT/shots/ for view.py. Started again, it carries on where it stopped. Nothing goes to the robot.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils import SETTINGS
from ultralytics.utils.loss import E2ELoss

from common import CONF, DATA, REPO, STOCK, Tests, iou, visible

# The robot uses the one-to-many output. Ultralytics fades its loss from 0.8 to 0.1; hold it.
E2ELoss.decay = lambda self, x: .8

BLUE, ORANGE, RED = (237, 140, 51), (36, 102, 231), (99, 98, 235)     # BGR


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out', type=lambda s: Path(s).resolve())
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--fraction', type=float, default=1., help='share of the photos, for a quick trial')
    ap.add_argument('--runs', nargs='+', default=['main', 'strict'], help='lists made by prep.py and prep_robot.py: main strict robot nolab')
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--workers', type=int, default=12)
    a = ap.parse_args()
    out = a.out
    (out / 'shots').mkdir(parents=True, exist_ok=True)
    for k in ('mlflow', 'wandb', 'comet', 'clearml', 'neptune', 'tensorboard'):
        if k in SETTINGS and SETTINGS[k]:
            SETTINGS.update({k: False})
    T = Tests()
    sf = out / 'state.json'
    st = json.loads(sf.read_text()) if sf.exists() else dict(started=time.time(), runs={}, epochs=a.epochs, order=a.runs)

    def save(**k):
        st.update(k, updated=time.time())
        t = sf.with_suffix('.tmp')
        t.write_text(json.dumps(st, default=float))
        t.replace(sf)

    # pictures for the viewer: the cafeteria photos with most seated people, the desk, and empty chairs
    caf = sorted(T.caf['Cafeteria_3'], key=lambda s: -sum(k.startswith('sit') for k, _ in visible(s[1])))
    pick, seen = [], []
    for s in caf:                                            # not five near copies of one moment
        small = cv2.resize(s[0], (32, 20)).astype(float)
        if all(np.abs(small - q).mean() > 25 for q in seen):
            pick.append(s)
            seen.append(small)
        if len(pick) == 4:
            break
    cam = lambda S, c, i: [m for m, k in S if k == c][i]
    scenes = [(f'cafe{i + 1}', f'Cafeteria {i + 1}', im, L) for i, (im, L) in enumerate(pick)]
    scenes += [('desk_rear', 'You at the desk, rear camera', cam(T.desk, 'rear', 25), None),
               ('desk_right', 'You at the desk, right camera', cam(T.desk, 'right', 25), None),
               ('empty_rear', 'Empty lab, rear camera', cam(T.empty, 'rear', 20), []),
               ('empty_left', 'Empty lab, left camera', cam(T.empty, 'left', 20), [])]

    def shots(net, tag):
        for key, _, im, L in scenes:
            r = net.predict(im, imgsz=640 if tag == 'stock' else a.imgsz, conf=CONF, iou=.5, end2end=False, verbose=False)[0]
            B, S, v, f = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), im.copy(), im.shape[1] / 1280
            if L:
                for k, g in visible(L):
                    if not (iou(g, B) > .4).any():
                        x1, y1, x2, y2 = g.astype(int)
                        cv2.rectangle(v, (x1, y1), (x2, y2), ORANGE, int(3 * f) or 1)
                        cv2.putText(v, 'missed', (x1 + 4, int(y1 + 24 * f)), 0, .7 * f, ORANGE, int(2 * f) or 1, cv2.LINE_AA)
            for b, s in zip(B.astype(int), S):
                c = RED if L == [] else BLUE
                cv2.rectangle(v, b[:2].tolist(), b[2:].tolist(), c, int(3 * f) or 1)
                cv2.putText(v, f'{100 * s:.0f}%', (int(b[0]) + 4, int(b[1] + 24 * f)), 0, .7 * f, c, int(2 * f) or 1, cv2.LINE_AA)
            p = out / 'shots' / f'{tag}_{key}.jpg'
            cv2.imwrite(str(p.with_suffix('.tmp.jpg')), cv2.resize(v, (1280, round(1280 * v.shape[0] / v.shape[1]))), [cv2.IMWRITE_JPEG_QUALITY, 88])
            p.with_suffix('.tmp.jpg').replace(p)

    st.update(scenes=[s[:2] for s in scenes], epochs=a.epochs, order=a.runs, conf=CONF)
    if 'stock' not in st:
        save(stage='Measuring the current model')
        net = YOLO(STOCK)
        shots(net, 'stock')
        st['stock'] = T.score(net)
        m = net.val(data=str(DATA / 'main.yaml'), imgsz=640, batch=16, plots=False, verbose=False, project=str(out), name='val', exist_ok=True)
        st['stock']['coco'] = 100 * m.pose.map
        st['stock']['coco_box'] = 100 * m.box.map
        save(stage='Measuring the large model')
        st['large'] = T.score(YOLO(DATA / 'teacher/yolo26x-pose.pt'), 1280)
        save()
        torch.cuda.empty_cache()

    for name in a.runs:
        R = st['runs'].setdefault(name, dict(epochs=[], done=False))
        if R['done']:
            continue
        last = out / name / 'weights/last.pt'
        resume = last.exists()
        net = YOLO(last if resume else STOCK)
        t = dict(e=time.time(), b=0.)

        def epoch_start(tr):
            t['e'] = time.time()

        def batch_end(tr):
            t['i'] = 0 if tr.epoch != t.get('ep') else t['i'] + 1
            t['ep'] = tr.epoch
            if time.time() - t['b'] > 3:
                t['b'] = time.time()
                save(stage='Training', run=name, epoch=tr.epoch + 1, part=(t['i'] + 1) / len(tr.train_loader),
                     epoch_for=time.time() - t['e'])

        def saved(tr):
            save(stage='Testing', part=1.)
            n = YOLO(tr.last)
            row = T.score(n, a.imgsz)
            row.update(epoch=tr.epoch + 1, seconds=time.time() - t['e'], coco=100 * tr.metrics.get('metrics/mAP50-95(P)', 0),
                       coco_box=100 * tr.metrics.get('metrics/mAP50-95(B)', 0))
            R['epochs'] = [r for r in R['epochs'] if r['epoch'] <= tr.epoch] + [row]
            shots(n, 'now')
            save()
            del n
            torch.cuda.empty_cache()

        net.add_callback('on_train_epoch_start', epoch_start)
        net.add_callback('on_train_batch_end', batch_end)
        net.add_callback('on_model_save', saved)
        if resume:
            net.train(resume=True)
        else:
            net.train(data=str(DATA / f'{name}.yaml'), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, optimizer='AdamW', lr0=a.lr, lrf=.02, cos_lr=True,
                      warmup_epochs=1, close_mosaic=max(a.epochs // 6, 1), hsv_s=.8, hsv_v=.5, scale=.5, degrees=5, workers=a.workers, seed=0,
                      fraction=a.fraction, project=str(out), name=name, exist_ok=True, plots=False, patience=0)
        R['done'] = True
        save()
    save(stage='Making the report')
    report(T, out, st, a.runs, a.imgsz)
    save(stage='Finished', finished=time.time())


def report(T, out, st, runs, size):
    sys.path.insert(0, str(REPO / 'src/tools/common'))
    from run_report import RunReport
    rep = RunReport('seated_train', dataset=DATA, model=STOCK.name)
    rows = []
    for tag, s in [('current', st['stock']), ('large', st['large'])] + [(r, st['runs'][r]['epochs'][-1]) for r in runs]:
        c = s['Cafeteria_3']
        rows.append(dict(model=tag, sit_near=c.get('sit_near'), sit_far=c.get('sit_far'), stand_near=c.get('stand_near'), stand_far=c.get('stand_far'),
                         extra_per_100=c['extra_per_100'], all_cafes_sit_near=s['cafeterias']['sit_near'], all_cafes_sit_far=s['cafeterias']['sit_far'],
                         desk=s['desk'], walker=s.get('walker'), walker_extra_per_100=s.get('walker_extra_per_100'), false_alarms_per_100_empty=s['empty_per_100'], coco_pose=s.get('coco'), coco_box=s.get('coco_box')))
    rep.write_table('scores', rows)
    # clip: current model on the left, trained on the right
    old, new = YOLO(STOCK), YOLO(out / runs[0] / 'weights/last.pt')
    ff = subprocess.Popen(['ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '1920x600', '-r', '6', '-i', '-',
                           '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(rep.dir / 'clip.mp4')], stdin=subprocess.PIPE)
    for im in [m for m, _ in T.caf['Cafeteria_3']] + [m for m, _ in T.desk[::2]] + [m for m, _ in T.empty[::6]]:
        v = [cv2.resize(n.predict(im, imgsz=z, conf=CONF, iou=.5, end2end=False, verbose=False)[0].plot(line_width=2), (960, 600)) for n, z in ((old, 640), (new, size))]
        for q, s in zip(v, ('current', 'trained')):
            cv2.putText(q, s, (12, 36), 0, 1.1, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(q, s, (12, 36), 0, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
        ff.stdin.write(np.hstack(v).tobytes())
    ff.stdin.close()
    ff.wait()
    st['report'] = str(rep.finish())


if __name__ == '__main__':
    main()
