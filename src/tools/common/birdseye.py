"""Top-down (odom frame) clip of what a lidar/camera person tracker sees.

Input is a list of per-frame dicts, each:
  stamp   float seconds
  origin  (x, y) robot in odom, or None
  cands   [(x, y, x_lo, x_hi, y_lo, y_hi, n_points), ...]   lidar person candidates
  camera  [(id, x, y), ...]                                  fresh camera (C3) people
  tracks  [{'id','odom_x','odom_y','odom_vx','odom_vy','confidence','mode',
            'confirmed','pos_sigma_m'}, ...]                 tracker output

Candidates may carry two extra fields, (..., n, score, label): classifier probability
(box colour + 'p=') and the dataset label (1 person, 2 seated, 0 not person, -1 unknown).
A frame may also carry 'points': (N, 3) odom x, y, z of the raw Livox frame (see
attach_points), drawn as a height-coloured background,
and may carry 'heading' (robot yaw, drawn as an oriented triangle) and 'hud'
(extra text lines), and 'marks': [(label, x, y)] for reference points such as an
independently extracted walker path (drawn as magenta crosses with a short trail).

The geometry and track summaries are numpy/stdlib only (testable anywhere);
cv2 is imported only when a frame is drawn. Odom +x is drawn up, +y left, so
the picture reads like looking down with the robot's initial heading forward.
"""
import math
from collections import defaultdict

import numpy as np

import run_report as rr

TRAIL_S = 3.0


class WorldView:
    """Fixed world->pixel mapping covering all the data, with a margin."""

    def __init__(self, frames, size=800, margin_m=1.0, min_span_m=6.0):
        pts = []
        for f in frames:
            if f.get('origin'):
                pts.append(f['origin'])
            pts += [(c[0], c[1]) for c in f['cands']]
            pts += [(c[1], c[2]) for c in f['camera']]
            pts += [(t['odom_x'], t['odom_y']) for t in f['tracks']]
            pts += [(m[1], m[2]) for m in f.get('marks', [])]
        pts = np.asarray(pts, float).reshape(-1, 2)
        if not len(pts):
            pts = np.zeros((1, 2))
        # 1st-99th percentile so one stray cluster does not shrink everything.
        lo = np.percentile(pts, 1, axis=0) - margin_m
        hi = np.percentile(pts, 99, axis=0) + margin_m
        c = (lo + hi) / 2
        span = max(hi[0] - lo[0], hi[1] - lo[1], min_span_m)
        self.size, self.centre, self.span = size, c, span
        self.px_per_m = size / span

    def to_px(self, x, y):
        """odom (x fwd, y left) -> image (col, row); +x up, +y left."""
        col = self.size / 2 - (y - self.centre[1]) * self.px_per_m
        row = self.size / 2 - (x - self.centre[0]) * self.px_per_m
        return int(round(col)), int(round(row))


def _to_px_arr(view, x, y):
    col = np.rint(view.size / 2 - (y - view.centre[1]) * view.px_per_m).astype(int)
    row = np.rint(view.size / 2 - (x - view.centre[0]) * view.px_per_m).astype(int)
    return col, row


Z_LO, Z_HI = 0.1, 2.3     # the dataset loader keeps points in this height band
POINT_ACCUM = 3           # Livox frames drawn together (about 0.3 s) for a denser picture


def attach_points(frames, run_dir, start_s=0.0, seconds=20.0, max_points=4000, tol_s=0.06):
    """Add 'points' (raw Livox, odom frame, subsampled) to the frames inside the clip window.

    Reads the run's bag through lidar_person_dataset.iter_frames, so it needs the bag next to
    lidar_persons.ndjson. Returns the number of frames given points (0 and a warning if the bag
    or topic is missing; the clip is then drawn without a point background).
    """
    import sys
    stamps = np.array([f['stamp'] for f in frames])
    lo = frames[0]['stamp'] + start_s - 0.3
    hi = frames[0]['stamp'] + start_s + seconds + 0.3
    rng = np.random.default_rng(0)
    n = 0
    run_dir = __import__('pathlib').Path(run_dir)
    if not (run_dir / 'bag' / 'bag_0.db3').exists() or not (run_dir / 'lidar_persons.ndjson').exists():
        print(f'birdseye: no bag + lidar_persons.ndjson in {run_dir}, clip without raw points',
              file=sys.stderr)
        return 0
    try:
        import lidar_person_dataset as lpd
        for lf in lpd.iter_frames(run_dir):
            if lf['end'] < lo:
                continue
            if lf['end'] > hi:
                break
            i = int(np.argmin(np.abs(stamps - lf['end'])))
            if abs(stamps[i] - lf['end']) > tol_s:
                continue
            pts = np.column_stack([lf['wx'], lf['wy'], lf['z']]).astype(np.float32)
            if len(pts) > max_points:
                pts = pts[rng.choice(len(pts), max_points, replace=False)]
            frames[i]['points'] = pts
            n += 1
    except Exception as e:           # no bag / no /livox/lidar / import trouble: clip without points
        print(f'birdseye: raw points unavailable for {run_dir} ({e})', file=sys.stderr)
    return n


def _draw_points(cv2, img, view, frames, i):
    pts = [frames[j]['points'] for j in range(max(0, i - POINT_ACCUM + 1), i + 1) if frames[j].get('points') is not None]
    if not pts:
        return
    p = np.concatenate(pts)
    col, row = _to_px_arr(view, p[:, 0].astype(float), p[:, 1].astype(float))
    ok = (col >= 0) & (col < view.size) & (row >= 0) & (row < view.size)
    level = np.clip((p[ok, 2] - Z_LO) / (Z_HI - Z_LO) * 255, 0, 255).astype(np.uint8)
    img[row[ok], col[ok]] = cv2.applyColorMap(level.reshape(-1, 1), cv2.COLORMAP_VIRIDIS).reshape(-1, 3)


def camera_fresh(rec, now, max_age_s=0.65):
    """Camera (C3) people fresh at `now`: [(id, odom_x, odom_y)]."""
    out = []
    for c in rec.get('camera') or []:
        st, age = c.get('state_stamp_s'), c.get('obs_age_s')
        if c.get('measured') is False or st is None or age is None or c.get('odom_x') is None:
            continue
        if now - (st - age) <= max_age_s:
            out.append((str(c.get('id')), c['odom_x'], c['odom_y']))
    return out


def frame_from_record(rec, origin=None, heading=None, hud=()):
    """A birdseye frame from one recorded lidar_persons.ndjson line (its live 'results')."""
    names = rec.get('fields') or ['x', 'y', 'x_lo', 'x_hi', 'y_lo', 'y_hi', 'z_lo', 'z_hi', 'n']
    cands = []
    for row in rec['candidates']:
        c = dict(zip(names, row))
        cands.append((c['x'], c['y'], c.get('x_lo', c['x']), c.get('x_hi', c['x']),
                      c.get('y_lo', c['y']), c.get('y_hi', c['y']), c.get('n', 0)))
    keys = ('id', 'odom_x', 'odom_y', 'odom_vx', 'odom_vy', 'confidence', 'mode', 'confirmed',
            'pos_sigma_m')
    tracks = [{k: r.get(k, 0.0 if k != 'mode' else '') for k in keys} for r in rec.get('results') or []]
    return dict(stamp=rec['stamp'], origin=origin, heading=heading, cands=cands,
                camera=camera_fresh(rec, rec['stamp']), tracks=tracks, hud=list(hud))


def frames_from_scored(t, xy, score, label, half_m=0.3, hud=()):
    """One frame per distinct stamp from per-candidate arrays (classifier datasets)."""
    t, xy = np.asarray(t, float), np.asarray(xy, float)
    frames = []
    for stamp in np.unique(t):
        k = np.where(t == stamp)[0]
        frames.append(dict(stamp=float(stamp), origin=None, camera=[], tracks=[], hud=list(hud),
                           cands=[(float(xy[i, 0]), float(xy[i, 1]), xy[i, 0] - half_m, xy[i, 0] + half_m,
                                   xy[i, 1] - half_m, xy[i, 1] + half_m, 0,
                                   float(score[i]), int(label[i])) for i in k]))
    return frames


def summarize_tracks(frames):
    """One row per tracker id: how long, how confident, how far it moved."""
    d = defaultdict(list)
    for f in frames:
        for t in f['tracks']:
            d[t['id']].append((f['stamp'], t))
    rows = []
    for tid, obs in sorted(d.items(), key=lambda kv: str(kv[0])):
        st = [o[0] for o in obs]
        xy = np.array([(o[1]['odom_x'], o[1]['odom_y']) for o in obs])
        conf = [o[1]['confidence'] for o in obs]
        modes = defaultdict(int)
        for _, t in obs:
            modes[t['mode']] += 1
        rows.append(dict(
            id=tid, first_s=st[0] - frames[0]['stamp'], last_s=st[-1] - frames[0]['stamp'],
            frames=len(obs), confirmed_frames=sum(bool(o[1]['confirmed']) for o in obs),
            mean_conf=float(np.mean(conf)), min_conf=float(np.min(conf)),
            path_m=float(np.sum(np.hypot(*np.diff(xy, axis=0).T))) if len(xy) > 1 else 0.0,
            main_mode=max(modes, key=modes.get)))
    return rows


def coverage_series(frames):
    """Per frame: camera person present, confirmed lidar track present (for a plot)."""
    t0 = frames[0]['stamp']
    return ([f['stamp'] - t0 for f in frames], [bool(f['camera']) for f in frames],
            [any(t['confirmed'] for t in f['tracks']) for f in frames])


def draw_frame(cv2, view, frames, i, name='', threshold=0.5):
    """Render frames[i] (with a short trail from earlier frames) to a BGR image."""
    img = np.full((view.size, view.size, 3), 30, np.uint8)
    f = frames[i]
    step = 1.0 if view.span <= 20 else 5.0
    lo = view.centre - view.span / 2
    for v in np.arange(math.floor(lo[0] / step) * step, lo[0] + view.span + step, step):
        cv2.line(img, view.to_px(v, lo[1]), view.to_px(v, lo[1] + view.span), (55, 55, 55), 1)
    for v in np.arange(math.floor(lo[1] / step) * step, lo[1] + view.span + step, step):
        cv2.line(img, view.to_px(lo[0], v), view.to_px(lo[0] + view.span, v), (55, 55, 55), 1)
    _draw_points(cv2, img, view, frames, i)
    for c in f['cands']:                                   # lidar clusters
        x, y, xl, xh, yl, yh, n = c[:7]
        if len(c) >= 9 and np.isfinite(c[7]):                # classifier score + dataset label
            col = rr.conf_colour(c[7], threshold)
            cv2.rectangle(img, view.to_px(xh, yh), view.to_px(xl, yl), col, 2)
            gt = {1: 'P', 2: 'sit', 0: 'neg'}.get(int(c[8]), '?')
            cv2.putText(img, f'p={c[7]:.2f} [{gt}]', (view.to_px(xh, yh)[0] + 3, view.to_px(xl, yl)[1] - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
        else:
            cv2.rectangle(img, view.to_px(xh, yh), view.to_px(xl, yl), (150, 150, 150), 1)
    # trails
    by_id = defaultdict(list)
    for g in frames[max(0, i - int(TRAIL_S * 10)):i + 1]:
        if f['stamp'] - g['stamp'] > TRAIL_S:
            continue
        for t in g['tracks']:
            by_id[t['id']].append(view.to_px(t['odom_x'], t['odom_y']))
    for pts in by_id.values():
        for a, b in zip(pts, pts[1:]):
            cv2.line(img, a, b, (200, 200, 200), 1, cv2.LINE_AA)
    for t in f['tracks']:                                   # tracker output
        p = view.to_px(t['odom_x'], t['odom_y'])
        col = rr.conf_colour(t['confidence'], threshold)
        r = max(4, int(t.get('pos_sigma_m', 0.2) * view.px_per_m))
        cv2.circle(img, p, r, col, -1 if t['confirmed'] else 1, cv2.LINE_AA)
        tip = view.to_px(t['odom_x'] + t['odom_vx'], t['odom_y'] + t['odom_vy'])
        cv2.arrowedLine(img, p, tip, (255, 255, 255), 1, tipLength=0.25)
        cv2.putText(img, f"#{t['id']} {t['confidence']:.2f} {t['mode']}", (p[0] + 8, p[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    mark_trail = [view.to_px(m[1], m[2]) for g in frames[max(0, i - int(TRAIL_S * 10)):i]
                  for m in g.get('marks', []) if f['stamp'] - g['stamp'] <= TRAIL_S]
    for a, b in zip(mark_trail, mark_trail[1:]):
        cv2.line(img, a, b, (255, 0, 255), 1, cv2.LINE_AA)
    for label, x, y in f.get('marks', []):
        p = view.to_px(x, y)
        cv2.drawMarker(img, p, (255, 0, 255), cv2.MARKER_TILTED_CROSS, 18, 2)
        cv2.putText(img, label, (p[0] + 10, p[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (255, 0, 255), 1, cv2.LINE_AA)
    for cid, x, y in f['camera']:                           # camera people
        p = view.to_px(x, y)
        cv2.drawMarker(img, p, (255, 160, 0), cv2.MARKER_DIAMOND, 14, 2)
        cv2.putText(img, f'cam {cid}', (p[0] + 8, p[1] + 14), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (255, 160, 0), 1, cv2.LINE_AA)
    if f.get('origin'):
        p = view.to_px(*f['origin'])
        if f.get('heading') is not None:
            h = f['heading']
            ox, oy = f['origin']
            pts = [(0.35, 0.0), (-0.2, 0.2), (-0.2, -0.2)]      # nose, then rear corners (robot frame)
            poly = np.array([view.to_px(ox + a * math.cos(h) - b * math.sin(h),
                                        oy + a * math.sin(h) + b * math.cos(h)) for a, b in pts], np.int32)
            cv2.fillPoly(img, [poly], (0, 255, 255), cv2.LINE_AA)
        else:
            cv2.drawMarker(img, p, (0, 255, 255), cv2.MARKER_TRIANGLE_UP, 16, 2)
    hud = [name, f"t={f['stamp'] - frames[0]['stamp']:7.2f}s  frame {i}",
           f"clusters {len(f['cands'])}  camera {len(f['camera'])}  tracks {len(f['tracks'])}",
           'filled=confirmed hollow=tentative; colour=confidence; arrow=1 s of velocity',
           'grey box=lidar cluster  blue diamond=camera person  yellow=robot  magenta x=reference path',
           *(['raw Livox points: dark = low, bright = 2.3 m'] if 'points' in f else []),
           *f.get('hud', [])]
    wmax = max(cv2.getTextSize(l, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0][0] for l in hud)
    cv2.rectangle(img, (0, 0), (wmax + 12, 18 * len(hud) + 6), (0, 0, 0), -1)   # backing box
    for k, line in enumerate(hud):
        cv2.putText(img, line, (6, 16 + 18 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return img


def write_clip(path, frames, name='', start_s=0.0, seconds=20.0, fps=10, threshold=0.5,
               points_from=None):
    """Write the clip (mp4, falling back to avi). Returns the path or None.
    points_from: run directory (bag + lidar_persons.ndjson) to draw the raw Livox points from."""
    import sys
    try:
        import cv2
    except ImportError:
        print('birdseye: cv2 missing, clip skipped', file=sys.stderr)
        return None
    view = WorldView(frames)
    t0 = frames[0]['stamp'] + start_s
    sel = [i for i, f in enumerate(frames) if f['stamp'] >= t0][:int(seconds * fps)]
    if points_from is not None and sel:
        got = attach_points(frames, points_from, start_s, seconds)
        print(f'birdseye: raw points on {got}/{len(sel)} frames of {path.name}')
    # Source is ~10 Hz; keep every frame and play at fps.
    writer = None
    for suffix, fourcc in (('.mp4', 'mp4v'), ('.avi', 'MJPG')):
        p = path.with_suffix(suffix)
        w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*fourcc), fps, (view.size, view.size))
        if w.isOpened():
            writer, path = w, p
            break
    if writer is None:
        print('birdseye: no usable video codec, clip skipped', file=sys.stderr)
        return None
    for i in sel:
        writer.write(draw_frame(cv2, view, frames, i, name, threshold))
    writer.release()
    return path if sel else None
