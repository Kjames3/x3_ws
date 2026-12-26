"""Tables from front_camera_fix.py: front_camera_fix_report.py FOLDER"""
import glob, json, sys
import numpy as np

R = [json.load(open(f))[0] for f in sorted(glob.glob(sys.argv[1] + '/*.json'))]
B = [(1, 2), (2, 2.75), (2.75, 3.5), (3.5, 4.25), (4.25, 5), (5, 6), (6, 7), (7, 8)]
print('walker within 15 deg of the front camera axis, runs', len(R))
print('camera gives a position, % of pictures (median / p90 distance from the lidar position, m)')
for lo, hi in B:
    s = f'{lo}-{hi} m'.ljust(12)
    for arm in ('old', 'fixed'):
        q = [x for r in R for x in r['place'] if x['arm'] == arm and lo <= x['r'] < hi]; e = [x['err'] for x in q if x['err'] is not None]
        s += f"  {arm} n {len(q):3d}: {100*np.mean([x['placed'] for x in q]):3.0f}% ({np.median(e) if e else float('nan'):.2f} / {np.percentile(e, 90) if e else float('nan'):.2f})"
    print(s)
print('\nnew person reported within 1 s / 3 s')
for lo, hi in B:
    q = [x for r in R for x in r['find'] if lo <= x['r'] < hi]
    if q:
        print(f'{lo}-{hi} m'.ljust(12), f'n {len(q):3d}', '  '.join(f"{a} {100*np.mean([x[a] is not None and x[a] < 1 for x in q]):3.0f}/{100*np.mean([x[a] is not None for x in q]):3.0f}%" for a in ('live', 'old', 'fixed', 'fixed+ray')))
