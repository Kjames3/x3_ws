"""Redo the rear (or a side) camera's ray search on recorded boxes with the camera pitch changed.

For every recorded person box with the walker's lidar position known: where does
person_candidates.ray_candidates put the body, with the extrinsic as recorded and with it pitched DOWN by
DELTA degrees?  'walker': within 0.4 m of the walker; 'behind': farther than the walker by > 0.8 m.

    WALK_DATA=<day folder> python3 .../ray_repitch.py CAMERA DELTA_DEG
"""
import bisect, json, math, pathlib, sys, collections
import common as C
import numpy as np
import walker as W
import lidar_person_dataset as lpd
import side_person_rays as spr
from yahboomcar_bringup import person_candidates as pc


def pitched_down(R, deg):
    z = R[:, 2]
    axis = np.cross(z, [0.0, 0.0, 1.0]); axis /= np.linalg.norm(axis)   # + angle about this raises z
    a = math.radians(-deg)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return (np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K) @ R


def main(role, delta):
    cam = spr.load_camera(role)
    total = {k: collections.Counter() for k in ('as recorded', 'pitched')}
    for run in C.RUNS:
        f = C.DATA / run / 'side' / 'side_rays.ndjson'
        if not f.exists():
            continue
        w = W.walker(run); T = w['T']
        recs = [r for r in map(json.loads, open(f)) if r['cam'] == role and r['boxes']]
        want = {}
        for r in recs:
            i = bisect.bisect_left(T, r['stamp'])
            k = min((j for j in (i - 1, i) if 0 <= j < len(T)), key=lambda j: abs(T[j] - r['stamp']))
            if abs(T[k] - r['stamp']) < 0.15 and not np.isnan(w['xy'][k, 0]):
                want.setdefault(k, []).append(r)
        if not want:
            continue
        per = {k: collections.Counter() for k in total}
        err = {}
        for f_ in lpd.iter_frames(C.DATA / run):
            i = bisect.bisect_left(T, f_['end'])
            for k in (i - 1, i):
                if k not in want or abs(T[k] - f_['end']) >= 0.06 or k in err:
                    continue
                err[k] = 1
                walker = w['o'] + C.rot(w['th']) @ w['xy'][k]
                for r in want[k]:
                    R, t = np.array(r['ext'][0]), np.array(r['ext'][1])
                    K = spr.scaled_K(cam['K'], cam['wh'], tuple(r['wh']))
                    for b in r['boxes']:
                        for name, Rb in (('as recorded', R), ('pitched', pitched_down(R, delta))):
                            ray = spr.detection_ray(b[:4], tuple(r['wh']), K, cam['D'], Rb, t, r['pose'])
                            if ray is None:
                                continue
                            dx, dy = walker[0] - ray['ox'], walker[1] - ray['oy']
                            ws = dx * ray['ux'] + dy * ray['uy']
                            if not 0.4 < ws < 6 or abs(-dx * ray['uy'] + dy * ray['ux']) > 0.5:
                                continue    # the box is not the walker (or the path is elsewhere)
                            got = pc.ray_candidates(f_['wx'], f_['wy'], f_['z'], [spr.ray_row(ray)])
                            per[name]['boxes'] += 1
                            if not len(got):
                                per[name]['none'] += 1
                                continue
                            at = got[0][:2]
                            if math.hypot(*(at - walker)) < 0.4:
                                per[name]['walker'] += 1
                            elif math.hypot(at[0] - ray['ox'], at[1] - ray['oy']) > ws + 0.8:
                                per[name]['behind'] += 1
                            else:
                                per[name]['other'] += 1
        for name in total:
            total[name] += per[name]
            show(run, name, per[name])
    for name in total:
        show('ALL', name, total[name])


def show(run, name, c):
    n = max(c['boxes'], 1)
    print(f"{run:24} {name:12} boxes {c['boxes']:4}  " +
          '  '.join(f"{k} {c[k]:4} ({100 * c[k] / n:3.0f}%)" for k in ('walker', 'behind', 'other', 'none')))


if __name__ == '__main__':
    main(sys.argv[1], float(sys.argv[2]))
