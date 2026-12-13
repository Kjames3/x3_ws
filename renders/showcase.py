from common import *
from ultralytics import YOLO
import birdseye, lidar_person_replay as lpr
from traj_predictor import TrajPredictor
OUT = ROOT/'renders'; START, SECS, FPS = 91.0, 25.0, 10

path = RUN/'lidar_persons.ndjson'
lines = [json.loads(l) for l in open(path)]
frames = []
lpr.replay(lines, lpr.lpt.HOLD_S, live=True, origin_at=lpr.bag_origin(str(path)), frames_out=frames)
birdseye.attach_points(frames, RUN, START, SECS)
t0 = frames[0]['stamp']
sel = [i for i, f in enumerate(frames) if f['stamp'] >= t0+START][:int(SECS*FPS)]
view = birdseye.WorldView(frames)

# --- clip 1: four cameras (pose) + lidar tracker ---
m = YOLO(str(ROOT/'models/yolo26n-pose.pt')); cams = Cams()
enc = encoder(OUT/'01_courtyard_4cam_pose_plus_lidar_tracker.mp4', 1920, 720, FPS, 27)
for i in sel:
    bev = birdseye.draw_frame(cv2, view, frames, i, 'Livox lidar person tracker')
    res = m.predict([cams.at(r, frames[i]['stamp']) for r in ROLES], conf=0.4, verbose=False)
    tiles = [title(cv2.resize(x.plot(line_width=2 if x.orig_img.shape[1] < 1000 else 4), (640, 400)), f'{r} camera - YOLO26n-pose') for r, x in zip(ROLES, res)]
    grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])          # 1280x800
    full = np.hstack([bev, grid])                                           # 2080x800
    canvas = np.zeros((720, 1920, 3), np.uint8)
    small = cv2.resize(full, (1872, 720), interpolation=cv2.INTER_AREA)
    canvas[:, 24:24+1872] = small
    enc.stdin.write(canvas.tobytes())
enc.stdin.close(); enc.wait()

# --- clip 2: GRU path prediction on the lidar tracks ---
pred = TrajPredictor(str(ROOT/'config/traj_gru_person_paths.npz'))
assert pred.model is not None
truth = {}
for f in frames:
    for t in f['tracks']:
        truth.setdefault(t['id'], []).append((f['stamp'], t['odom_x'], t['odom_y']))
enc = encoder(OUT/'03_trajectory_gru_prediction.mp4', view.size, view.size, FPS, 24)
first = sel[0]
for i in range(max(0, first-30), sel[-1]+1):
    f = frames[i]
    for t in f['tracks']:
        if t['confirmed']:
            pred.observe(t['id'], f['stamp'], t['odom_x'], t['odom_y'], t['odom_vx'], t['odom_vy'])
    pred.forget_stale(f['stamp'])
    if i < first: continue
    g = dict(f, camera=[])
    img = birdseye.draw_frame(cv2, view, frames[:i]+[g], i, '')
    over = img.copy(); paths = []
    for t in f['tracks']:
        if not t['confirmed']: continue
        o = pred.predict(t['id'])
        if not o or not o['used_model']: continue
        if o['sigma'] is not None:
            for k in (9, 19):
                if k < len(o['path']):
                    cv2.circle(over, view.to_px(*o['path'][k]), max(2, int(o['sigma'][k]*view.px_per_m)), (0, 200, 255), -1, cv2.LINE_AA)
        paths.append((t['id'], o['path']))
    img = cv2.addWeighted(over, 0.22, img, 0.78, 0)
    for tid, p in paths:
        act = [view.to_px(x, y) for s, x, y in truth[tid] if f['stamp'] <= s <= f['stamp'] + len(p)*0.1]
        for a, b in zip(act, act[1:]): cv2.line(img, a, b, (255, 0, 255), 2, cv2.LINE_AA)
        px = [view.to_px(x, y) for x, y in p]
        for a, b in zip(px, px[1:]): cv2.line(img, a, b, (0, 220, 255), 2, cv2.LINE_AA)
        for k in (9, 19):
            if k < len(px): cv2.circle(img, px[k], 4, (0, 220, 255), -1, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (view.size, 122), (0, 0, 0), -1)
    for n, (s, col) in enumerate([('Trajectory GRU: 2 s path prediction on lidar tracks', (255,255,255)),
                                  ('orange = predicted (dots at 1 s and 2 s, discs = 1 sigma)', (0,220,255)),
                                  ('magenta = where the person actually went', (255,0,255)),
                                  (f"t={f['stamp']-t0:6.1f} s   run held out from the model's training", (180,180,180))]):
        cv2.putText(img, s, (8, 24+28*n), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 1, cv2.LINE_AA)
    enc.stdin.write(img.tobytes())
enc.stdin.close(); enc.wait()
