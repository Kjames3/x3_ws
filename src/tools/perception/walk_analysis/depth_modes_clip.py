"""Clip of today's depth reading and near_part on the depth picture, with the distances over time.

    python3 .../depth_modes_clip.py RESULTS_FOLDER OUT.mp4 DAY/RUN:START_S:LENGTH_S [...]
RESULTS_FOLDER holds the depth_modes_check.py output (for the lidar distance).
"""
import bisect, json, math, os, subprocess, sys
import cv2, numpy as np
os.environ.setdefault('WALK_DATA', 'artifacts/person-lidar-2026-11-20'); os.environ.setdefault('WALK_RUNS', 'seated-r1')
import common, c3_live, c3_person_tracker as pt, front_camera_fix as F, oakd_driver
COL = {'window': (60, 140, 255), 'near_part': (120, 230, 60), 'lidar': (255, 255, 255)}; NAME = {'window': 'today', 'near_part': 'nearer part', 'lidar': 'lidar'}
res, out = sys.argv[1:3]; WH = (1120, 640); FPS = 10
ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '%dx%d' % WH, '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-crf', '23', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', out], stdin=subprocess.PIPE)
text = lambda im, s, x, y, c=(230, 230, 230), k=.6: cv2.putText(im, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, k, c, 1, cv2.LINE_AA)
for spec in sys.argv[3:]:
    name, a, n = spec.split(':'); a, n = float(a), float(n); day, run = name.split('/'); rd = f'artifacts/person-lidar-{day}/{run}/'
    P = [p for p in map(json.loads, open(rd + 'c3/c3.ndjson')) if p.get('k') == 'pkt' and p.get('cap')]; D = c3_live.read_depth_log(rd + 'c3/c3_depth.bin'); td = [d[0] for d in D]
    J = json.load(open(f'{res}/{run}.json')); lid = J['rows']; hist = []; t0 = P[0]['cap']; tc = [p['cap'] for p in P]
    import front_rays as FR
    off = FR.clock_offset([json.loads(l) for l in open(rd + 'lidar_persons.ndjson') if l.strip()], P)[0]; lt = [r['t'] - off for r in lid]
    for k in range(int(n * FPS)):
        t = t0 + a + k / FPS; p = P[min(max(bisect.bisect_right(tc, t) - 1, 0), len(P) - 1)]; im = np.full((WH[1], WH[0], 3), 24, np.uint8)
        d = p['depth_t'] or p['cap']; j = min(range(len(td)), key=lambda i: abs(td[i] - d)); st, dep = D[j][1:]; z = np.repeat(np.repeat(dep, st, 0), st, 1)
        g = np.where(z > 0, 235 - 45 * np.clip(z, .5, 5), 12).astype(np.uint8); pic = cv2.merge([g, g, g]); raw = [F.corners(b) if day >= '2026-11-20' else b for b in p['raw'] if b[4] >= p['nn_conf']]
        if raw: q = np.array(raw, np.float32); raw = [raw[i] for i in oakd_driver._nms(q[:, :4], q[:, 4], p['nn_iou'])]
        best = max(raw, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), default=None); now = {}
        for b in raw:
            cv2.rectangle(pic, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (200, 200, 200), 2 if b is best else 1)
        if best is not None:
            b = [int(v) for v in best[:4]]; x1, y1, x2, y2 = pt.clip_box_to_image(b, z.shape); w, h = x2 - x1, y2 - y1
            for m, v0, v1 in (('near_part', .2, .8), ('window', .2, .55)):
                r = pt.person_measurement(z, b, depth_mode=m); u0, u1, w0, w1 = int(x1 + .3 * w), int(x1 + .7 * w), int(y1 + v0 * h), int(y1 + v1 * h)
                if r: now[m] = r['z']
                if r and m == 'near_part':
                    s = z[w0:w1, u0:u1]; ok = (s >= .5) & (s <= 4); sel = ok & (s <= np.percentile(s[ok], 25) + .15); pic[w0:w1, u0:u1][sel] = (.5 * pic[w0:w1, u0:u1][sel] + .5 * np.array(COL[m])).astype(np.uint8)
                cv2.rectangle(pic, (u0, w0), (u1, w1), COL[m], 2)
            i = bisect.bisect_left(lt, p['cap']); c = [lid[x] for x in range(max(0, i - 4), min(len(lid), i + 4)) if abs(lt[x] - p['cap']) < .25 and abs(lid[x]['box'][0] - b[0]) < 30 and abs(lid[x]['box'][2] - b[2]) < 30]
            if c: now['lidar'] = c[0]['lidar']
        hist.append(now); s = min(560 / pic.shape[0], 420 / pic.shape[1]); pic = cv2.resize(pic, None, fx=s, fy=s); im[60:60 + pic.shape[0], 20:20 + pic.shape[1]] = pic
        text(im, f'{day}  {run}   (camera depth, brighter = nearer)', 20, 36, k=.65); X, Y, GW, GH = 520, 200, 570, 380
        for v in range(0, 5): y = Y + GH - int(v / 4.5 * GH); cv2.line(im, (X, y), (X + GW, y), (60, 60, 60), 1); text(im, f'{v} m', X - 45, y + 5, (170, 170, 170), .5)
        for i, m in enumerate(('lidar', 'window', 'near_part')):
            pts = [(X + int(x / (n * FPS) * GW), Y + GH - int(q[m] / 4.5 * GH)) for x, q in enumerate(hist) if m in q]
            for u in pts: cv2.circle(im, u, 2, COL[m], -1)
            cv2.rectangle(im, (X, 68 + 32 * i), (X + 18, 84 + 32 * i), COL[m], -1); text(im, f"{NAME[m]}: " + (f'{now[m]:.2f} m' if m in now else 'none'), X + 30, 82 + 32 * i)
        text(im, 'distance to the largest person box', X, Y + GH + 32, (170, 170, 170), .55); ff.stdin.write(im.tobytes())
ff.stdin.close(); sys.exit(ff.wait())
