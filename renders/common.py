import json, sys, math
from pathlib import Path
import numpy as np, cv2
ROOT = Path('/home/kamren/x3_ws')
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'src/tools/common'), str(ROOT/'src/tools/perception')]
RUN = ROOT/'artifacts/person-lidar-2026-12-04/pose-free-p01+p02-r1'
ROLES = ['front', 'left', 'right', 'rear']

def cam_index(run=RUN):
    idx = {r: [] for r in ROLES}
    for line in open(run/'cams/frames.ndjson'):
        f = json.loads(line)
        if f.get('role') in idx: idx[f['role']].append((f['stamp'], f['offset'], f['len']))
    for r in idx: idx[r].sort()
    return idx

class Cams:
    def __init__(self, run=RUN):
        self.idx = cam_index(run)
        self.fh = {r: open(run/f'cams/{r}.mjpg', 'rb') for r in ROLES}
        self.st = {r: np.array([x[0] for x in v]) for r, v in self.idx.items()}
    def at(self, role, t):
        i = max(0, int(np.searchsorted(self.st[role], t, 'right')) - 1)
        _, off, n = self.idx[role][i]
        self.fh[role].seek(off)
        return cv2.imdecode(np.frombuffer(self.fh[role].read(n), np.uint8), cv2.IMREAD_COLOR)

def encoder(path, w, h, fps, crf=26):
    import subprocess
    return subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{w}x{h}','-r',str(fps),'-i','-',
        '-c:v','libx264','-preset','slow','-crf',str(crf),'-pix_fmt','yuv420p','-movflags','+faststart',str(path)], stdin=subprocess.PIPE)

def title(img, text, scale=0.7):
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv2.rectangle(img, (0, img.shape[0]-h-16), (w+16, img.shape[0]), (0,0,0), -1)
    cv2.putText(img, text, (8, img.shape[0]-8), cv2.FONT_HERSHEY_SIMPLEX, scale, (255,255,255), 2, cv2.LINE_AA)
    return img
