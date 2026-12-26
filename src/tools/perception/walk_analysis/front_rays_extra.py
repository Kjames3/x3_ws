"""Are the bodies the front rays pick people?  front_rays_extra.py FOLDER RUN_FILE...
Every body found on a front ray in a run, scored on the raw cloud by the lidar person classifier (Clean128, not used
by the ray search), grouped by place (0.6 m).  'there' = share of the run a lidar cluster stood there; 'moves' = spread."""
import collections, json, math, pathlib, sys
sys.path[:0] = ['src', 'src/tools/perception', 'src/tools/lidar', 'src/yahboomcar_bringup']
import numpy as np
import lidar_person_dataset as lpd
from yahboomcar_bringup import person_scorer_numpy as ps

for f in sys.argv[1:]:
    day, run = pathlib.Path(f).stem.split('__'); rd = pathlib.Path(f'artifacts/person-lidar-{day}/{run}')
    d = json.load(open(f)); T = np.array([json.loads(l)['stamp'] for l in open(rd / 'lidar_persons.ndjson')])
    cands = [np.array(json.loads(l)['candidates'], float) for l in open(rd / 'lidar_persons.ndjson')]
    clf = ps.PartEdgeNetNumpy('config/clean_partnet128_deploy.npz')
    cfg = {'sensor_z': lpd.livox_xyz_for(rd)[2], 'fov_top_tan': 1.28, 'fov_bottom_tan': 0.1317}; got = []
    for q in lpd.iter_frames(rd):
        k = int(np.argmin(np.abs(T - q['end'])))
        rows = d['rows'].get(str(k))
        if abs(T[k] - q['end']) > .06 or not rows: continue
        r = np.array(rows, np.float32)[:, :9]; pts, feat = ps.extract_cand_inputs(q['wx'], q['wy'], q['z'], r, (q['ox'], q['oy']), sensor=cfg)
        got += [(k, *x[:2], x[7], float(s), math.dist(x[:2], (q['ox'], q['oy']))) for x, s in zip(r, clf.predict_proba(pts, feat).ravel())]
    g = collections.OrderedDict()
    for x in got:
        c = next((c for c in g if math.dist(c, x[1:3]) < .6), None) or x[1:3]
        g.setdefault(c, []).append(x)
    s = np.array([x[4] for x in got]) if got else np.zeros(1)
    print(f'{day[5:]} {run}: {len(got)} bodies, classifier >= 0.5 for {100 * np.mean(s >= .5):.0f}%, >= 0.9 for {100 * np.mean(s >= .9):.0f}%')
    for c, v in sorted(g.items(), key=lambda q: -len(q[1]))[:7]:
        if len(v) < 5: continue
        a = np.array(v); there = np.mean([len(q) > 0 and np.min(np.hypot(q[:, 0] - c[0], q[:, 1] - c[1])) < .4 for q in cands])
        print(f'    ({c[0]:6.2f},{c[1]:6.2f}) {len(v):4d} frames {np.median(a[:, 5]):.1f} m away, top {np.median(a[:, 3]):.2f} m, score {np.median(a[:, 4]):.2f}, there {100 * there:.0f}%, moves {np.hypot(a[:, 1].std(), a[:, 2].std()):.2f} m')
