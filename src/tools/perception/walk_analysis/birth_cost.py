"""What lidar-started tracks add on recordings: birth_cost.py RUN_FOLDER [...]
Counts confirmed tracks with the option off and on; in an empty room every one is false."""
import json, math, pathlib, sys
sys.path[:0] = ['src', 'src/tools/perception', 'src/tools/lidar', 'src/yahboomcar_bringup', str(pathlib.Path(__file__).parent)]
import lidar_person_replay as R, lidar_person_tracker as lpt

for run in sys.argv[1:]:
    recs = [json.loads(l) for l in open(run + '/lidar_persons.ndjson') if l.strip()]
    org = R.bag_origin(run + '/lidar_persons.ndjson'); row = []
    for kw in ({}, dict(lidar_birth_th=.9)):
        make, keep = lpt.LidarPersonTracker, []
        lpt.LidarPersonTracker = lambda hold_s, kw=kw: keep.append(make(hold_s=hold_s, **kw)) or keep[0]
        fr = []
        try: R.replay(recs, origin_at=org, frames_out=fr)
        finally: lpt.LidarPersonTracker = make
        ids, span = set(), {}
        for f in fr:
            for t in f['tracks']:
                if t['confirmed']: span.setdefault(t['id'], []).append((f['stamp'], t['odom_x'], t['odom_y'], f['origin']))
        sec = sum(len(v) for v in span.values()) / 10
        row.append((len(span), round(sec), keep[0].stats['lidar_births']))
        last = span
    mins = (recs[-1]['stamp'] - recs[0]['stamp']) / 60
    print(f"{run[-38:]:38s} {mins:4.1f} min pn {'pn' in recs[-1]['fields']}  off: {row[0][0]:3d} tracks {row[0][1]:4d} s   on: {row[1][0]:3d} tracks {row[1][1]:4d} s, lidar-started {row[1][2]}", flush=True)
    if 'empty' in run:
        for i, v in last.items(): print('     ', i, f'{len(v)/10:.1f} s, moved {math.dist(v[0][1:3], v[-1][1:3]):.1f} m, range', round(math.dist(v[0][1:3], v[0][3]), 1) if v[0][3] else '?')
