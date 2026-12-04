"""Pitch of the side and rear cameras checked against the lidar: where the floor is under a walker's feet.

For every recorded person box whose bearing matches the walker's lidar position and whose bottom edge is
inside the image, the bottom ray should descend atan(camera height / walker range).  The median difference
is the extrinsic's pitch error (positive: the camera really points lower than the extrinsic says).

    WALK_DATA=<day folder> python3 .../camera_pitch.py
    WALK_DATA=<any day> python3 .../camera_pitch.py --all     every recorded day, no walker path needed:
                    a box is matched to the only classifier-scored person candidate on its bearing
"""
import json, math, bisect, pathlib, sys
import common as C
import numpy as np
import walker as W
import side_person_rays as spr


def all_days():
    """Per day and camera, from the live candidates (pn >= 0.9, alone on the bearing)."""
    out = {}
    for f in sorted(pathlib.Path('artifacts').glob('person-lidar-*/*/side/side_rays.ndjson')):
        run = f.parent.parent
        if not (run / 'lidar_persons.ndjson').exists():
            continue
        recs = [json.loads(x) for x in open(run / 'lidar_persons.ndjson') if x.strip()]
        T = [r['stamp'] for r in recs]
        for line in open(f):
            r = json.loads(line)
            i = bisect.bisect_left(T, r['stamp'])
            if i >= len(T) or abs(T[i] - r['stamp']) > 0.15 or not recs[i]['candidates']:
                continue
            names = recs[i].get('fields') or []
            for q in r['rays']:
                if q['bot_tan'] is None or not math.isfinite(q['bot_tan']):
                    continue
                on = []
                for c in recs[i]['candidates']:
                    dx, dy = c[0] - q['ox'], c[1] - q['oy']
                    s = dx * q['ux'] + dy * q['uy']
                    if 0.4 < s < 6 and abs(-dx * q['uy'] + dy * q['ux']) < 0.15 + 0.05 * s:
                        on.append((s, c[names.index('pn')] if 'pn' in names else None))
                if len(on) != 1 or not 1.0 < on[0][0] < 4.0 or (on[0][1] is not None and on[0][1] < 0.9):
                    continue
                e = math.degrees(math.atan(q['bot_tan']) - math.atan(-q['oz'] / on[0][0]))
                used = math.degrees(math.asin(r['ext'][0][2][2]))
                out.setdefault((r['cam'], run.parent.name[-10:]), []).append((e, used, on[0][1] is not None))
    print('camera day         boxes  pitch error median (IQR)      pitch used then, deg up   classifier filter')
    for (cam, day), v in sorted(out.items()):
        e = np.array([x[0] for x in v])
        print(f'{cam:6} {day} {len(e):6}  {np.median(e):+6.2f} ({np.percentile(e, 25):+.2f} to {np.percentile(e, 75):+.2f})'
              f'        {np.median([x[1] for x in v]):+6.2f}           {"yes" if v[0][2] else "no"}')


def main():
    if '--all' in sys.argv:
        return all_days()
    cams = {r: spr.load_camera(r) for r in spr.CAMERAS}
    err = {r: [] for r in cams}
    per_run = {}
    for run in C.RUNS:
        f = C.DATA / run / 'side' / 'side_rays.ndjson'
        if not f.exists():
            continue
        w = W.walker(run)
        for line in open(f):
            r = json.loads(line)
            i = bisect.bisect_left(w['T'], r['stamp'])
            if i >= len(w['T']) or abs(w['T'][i] - r['stamp']) > 0.15 or np.isnan(w['xy'][i, 0]):
                continue
            walker = w['o'] + C.rot(w['th']) @ w['xy'][i]
            for q in r['rays']:
                if not math.isfinite(q['bot_tan'] if q['bot_tan'] is not None else math.nan):
                    continue
                dx, dy = walker[0] - q['ox'], walker[1] - q['oy']
                s = dx * q['ux'] + dy * q['uy']
                if not 1.0 < s < 4.0 or abs(-dx * q['uy'] + dy * q['ux']) > 0.15 + 0.05 * s:
                    continue
                e = math.degrees(math.atan(q['bot_tan']) - math.atan(-q['oz'] / s))
                err[r['cam']].append(e)
                per_run.setdefault((r['cam'], run), []).append(e)
    for role, e in err.items():
        if not e:
            print(f'{role:6} no matching boxes')
            continue
        e = np.array(e)
        print(f"{role:6} n {len(e):5}  pitch error median {np.median(e):+.2f} deg (IQR {np.percentile(e, 25):+.2f} to "
              f"{np.percentile(e, 75):+.2f})")
    for (role, run), e in sorted(per_run.items()):
        print(f'   {role:6} {run:24} n {len(e):4} median {np.median(e):+.2f}')


if __name__ == '__main__':
    main()
