"""Timestamped run folders with tables, plots and a short annotated clip.

Every evaluation tool that adopts this writes to
``artifacts/runs/YYYY-MM-DD_HHMMSS_<tool>/`` (laptop local time):

  meta.json      start/end, argv, git sha + dirty flag, host, dataset, model
  *.csv / *.md   tables (``write_table``)
  *.png          plots (``save_plot``; needs matplotlib)
  clip.mp4       boxes + confidence over the data (``ClipWriter``; needs cv2)

Import time needs only numpy and the stdlib; matplotlib and cv2 load lazily
and their absence only skips that output.
"""
import csv
import json
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
RUNS_DIR = REPO_ROOT / 'artifacts' / 'runs'


def _git(*args):
    try:
        return subprocess.run(['git', '-C', str(REPO_ROOT), *args], capture_output=True,
                              text=True, timeout=10).stdout.strip()
    except Exception:
        return ''


class RunReport:
    def __init__(self, tool, base=None, dataset=None, model=None, now=None):
        now = now or datetime.now().astimezone()
        base = Path(base) if base else RUNS_DIR
        self.dir = base / f'{now:%Y-%m-%d_%H%M%S}_{tool}'
        n = 1
        while self.dir.exists():
            n += 1
            self.dir = base / f'{now:%Y-%m-%d_%H%M%S}_{tool}-{n}'
        self.dir.mkdir(parents=True)
        self.meta = dict(
            tool=tool, started=now.isoformat(timespec='seconds'), timezone=str(now.tzname()),
            argv=list(sys.argv), git_sha=_git('rev-parse', 'HEAD'),
            git_dirty=bool(_git('status', '--porcelain')), host=socket.gethostname(),
            dataset=str(dataset) if dataset else None, model=str(model) if model else None)
        self._t0 = time.time()
        self.write_meta()

    def write_meta(self, **extra):
        self.meta.update(extra)
        (self.dir / 'meta.json').write_text(json.dumps(self.meta, indent=2) + '\n')

    def finish(self, **extra):
        self.write_meta(finished=datetime.now().astimezone().isoformat(timespec='seconds'),
                        elapsed_s=round(time.time() - self._t0, 1), **extra)
        return self.dir

    def write_table(self, name, rows, columns=None):
        """rows: list of dicts. Writes <name>.csv and <name>.md; returns the csv path."""
        rows = list(rows)
        cols = columns or list(dict.fromkeys(k for r in rows for k in r))
        path = self.dir / f'{name}.csv'
        with path.open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
            w.writeheader()
            w.writerows(rows)
        fmt = lambda v: f'{v:.4g}' if isinstance(v, float) else ('' if v is None else str(v))
        md = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
        md += ['| ' + ' | '.join(fmt(r.get(c)) for c in cols) + ' |' for r in rows]
        (self.dir / f'{name}.md').write_text('\n'.join(md) + '\n')
        return path

    def save_plot(self, name, draw):
        """draw(ax) fills one axes. Skipped with a warning if matplotlib is missing."""
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
        except ImportError:
            print('run_report: matplotlib missing, plot skipped', file=sys.stderr)
            return None
        fig, ax = plt.subplots(figsize=(7, 4))
        draw(ax)
        fig.tight_layout()
        path = self.dir / f'{name}.png'
        fig.savefig(path, dpi=120)
        plt.close(fig)
        return path


def conf_colour(conf, threshold=0.5):
    """BGR: red below the detector's threshold-ish band, amber mid, green high."""
    if conf < threshold:
        return (0, 0, 255)
    if conf < min(0.8, threshold + 0.25):
        return (0, 165, 255)
    return (0, 200, 0)


def box_label(box, track_id=None):
    """Text above a box: class, confidence, optional track id."""
    s = f"{box.get('cls', 'person')} {box['conf']:.2f}"
    return s if track_id is None else f'{s} #{track_id}'


def clamp_box(xyxy, width, height):
    x0, y0, x1, y1 = (float(v) for v in xyxy)
    return (int(max(0, min(width - 1, round(x0)))), int(max(0, min(height - 1, round(y0)))),
            int(max(0, min(width - 1, round(x1)))), int(max(0, min(height - 1, round(y1)))))


def label_anchor(x0, y0, text_h=14):
    """Label baseline: above the box, or just inside when the box touches the top."""
    return (x0, y0 - 4) if y0 - text_h >= 0 else (x0 + 2, y0 + text_h)


class ClipWriter:
    """Annotated video. cv2 is imported on first use; open() returns False if unusable."""

    def __init__(self, path, fps=10, max_frames=300, model_name='', threshold=0.5):
        self.path, self.fps, self.max_frames = Path(path), fps, max_frames
        self.model_name, self.threshold = model_name, threshold
        self.count, self._w, self._cv2 = 0, None, None

    def draw(self, frame_bgr, boxes, hud_lines=(), track_ids=None, ref_boxes=()):
        cv2 = self._cv2 or __import__('cv2')
        self._cv2 = cv2
        img = frame_bgr.copy()
        h, w = img.shape[:2]
        for k, b in enumerate(boxes):
            x0, y0, x1, y1 = clamp_box(b['xyxy'], w, h)
            col = conf_colour(b['conf'], self.threshold)
            cv2.rectangle(img, (x0, y0), (x1, y1), col, 2)
            cv2.putText(img, box_label(b, None if not track_ids else track_ids[k]),
                        label_anchor(x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
        for b in ref_boxes:   # independent reference: thin white, drawn under the label text
            x0, y0, x1, y1 = clamp_box(b['xyxy'], w, h)
            cv2.rectangle(img, (x0, y0), (x1, y1), (255, 255, 255), 1)
            cv2.putText(img, f"ref {b['conf']:.2f}", (x0 + 2, min(h - 4, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        lines = (self.model_name, *hud_lines)
        wmax = max(cv2.getTextSize(l, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0][0] for l in lines)
        cv2.rectangle(img, (0, 0), (wmax + 12, 16 * len(lines) + 6), (0, 0, 0), -1)  # backing box
        for i, line in enumerate(lines):
            cv2.putText(img, line, (6, 16 + 16 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 255), 1, cv2.LINE_AA)
        return img

    def write(self, frame_bgr, boxes, hud_lines=(), track_ids=None, ref_boxes=()):
        """Returns False once the cap is hit or no codec works."""
        if self.count >= self.max_frames:
            return False
        img = self.draw(frame_bgr, boxes, hud_lines, track_ids, ref_boxes)
        if self._w is None:
            h, w = img.shape[:2]
            for suffix, fourcc in (('.mp4', 'mp4v'), ('.avi', 'MJPG')):
                p = self.path.with_suffix(suffix)
                wr = self._cv2.VideoWriter(str(p), self._cv2.VideoWriter_fourcc(*fourcc),
                                           self.fps, (w, h))
                if wr.isOpened():
                    self._w, self.path = wr, p
                    break
            if self._w is None:
                print('run_report: no usable video codec, clip skipped', file=sys.stderr)
                self.max_frames = 0
                return False
        self._w.write(img)
        self.count += 1
        return True

    def close(self):
        if self._w is not None:
            self._w.release()
        return self.path if self.count else None
