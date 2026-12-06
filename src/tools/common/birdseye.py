"""Top-down (odom frame) clip of what a lidar/camera person tracker sees.

Input is a list of per-frame dicts, each:
  stamp   float seconds
  origin  (x, y) robot in odom, or None
  cands   [(x, y, x_lo, x_hi, y_lo, y_hi, n_points), ...]   lidar person candidates
  camera  [(id, x, y), ...]                                  fresh camera (C3) people
  tracks  [{'id','odom_x','odom_y','odom_vx','odom_vy','confidence','mode',
            'confirmed','pos_sigma_m'}, ...]                 tracker output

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
    for c in f['cands']:                                   # lidar clusters
        x, y, xl, xh, yl, yh, n = c[:7]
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
    for cid, x, y in f['camera']:                           # camera people
        p = view.to_px(x, y)
        cv2.drawMarker(img, p, (255, 160, 0), cv2.MARKER_DIAMOND, 14, 2)
        cv2.putText(img, f'cam {cid}', (p[0] + 8, p[1] + 14), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (255, 160, 0), 1, cv2.LINE_AA)
    if f.get('origin'):
                pts.append(f['origin'])
            pts += [(c[0], c[1]) for c in f['cands']]
            pts += [(c[1], c[2]) for c in f['camera']]
            pts += [(t['odom_x'], t['odom_y']) for t in f['tracks']]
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
    for c in f['cands']:                                   # lidar clusters
        x, y, xl, xh, yl, yh, n = c[:7]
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
    for cid, x, y in f['camera']:                           # camera people
        p = view.to_px(x, y)
        cv2.drawMarker(img, p, (255, 160, 0), cv2.MARKER_DIAMOND, 14, 2)
        cv2.putText(img, f'cam {cid}', (p[0] + 8, p[1] + 14), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (255, 160, 0), 1, cv2.LINE_AA)
    for t in f['tracks']:                                   # tracker output
        p = view.to_px(t['odom_x'], t['odom_y'])
        col = rr.conf_colour(t['confidence'], threshold)
        r = max(4, int(t.get('pos_sigma_m', 0.2) * view.px_per_m))
        cv2.circle(img, p, r, col, -1 if t['confirmed'] else 1, cv2.LINE_AA)
        tip = view.to_px(t['odom_x'] + t['odom_vx'], t['odom_y'] + t['odom_vy'])
        cv2.arrowedLine(img, p, tip, (255, 255, 255), 1, tipLength=0.25)
        cv2.putText(img, f"#{t['id']} {t['confidence']:.2f} {t['mode']}", (p[0] + 8, p[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    if f.get('origin'):
        p = view.to_px(*f['origin'])
        cv2.drawMarker(img, p, (0, 255, 255), cv2.MARKER_TRIANGLE_UP, 16, 2)
    hud = [name, f"t={f['stamp'] - frames[0]['stamp']:7.2f}s  frame {i}",
           f"clusters {len(f['cands'])}  camera {len(f['camera'])}  tracks {len(f['tracks'])}",
           'filled=confirmed hollow=tentative; colour=confidence; arrow=1 s of velocity',
           'grey box=lidar cluster  blue diamond=camera person  cyan=robot']
    for w, c in ((3, (0, 0, 0)), (1, (255, 255, 255))):   # all outlines first, then fills
        for k, line in enumerate(hud):
            cv2.putText(img, line, (6, 16 + 18 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, w, cv2.LINE_AA)
    return img


def write_clip(path, frames, name='', start_s=0.0, seconds=20.0, fps=10, threshold=0.5):
    """Write the clip (mp4, falling back to avi). Returns the path or None."""
    import sys
    try:
        import cv2
    except ImportError:
        print('birdseye: cv2 missing, clip skipped', file=sys.stderr)
        return None
    view = WorldView(frames)
    t0 = frames[0]['stamp'] + start_s
    sel = [i for i, f in enumerate(frames) if f['stamp'] >= t0][:int(seconds * fps)]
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
