"""Points for nksr_mesh.py, building frame: python3 nksr_points.py WORK TWIN OUT.npz [voxel]
Keyframes held out of TWIN are left out here too. Only points near the twin's solid cells, so no passers-by."""
import sys, json; from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_twin import level, RMAX, SENSOR, RES, DZ, Z0
from scipy import ndimage
W, T, O = map(Path, sys.argv[1:4]); v = float(sys.argv[4]) if len(sys.argv) > 4 else .025
m = json.loads((T/'meta.json').read_text()); g = np.load(T/'grid.npz'); shape = tuple(g['shape'])
near = ndimage.binary_dilation(np.unpackbits(g['solid'])[:np.prod(shape)].reshape(shape).astype(bool))
lo, yaw, tilt, h = g['lo'], float(g['yaw']), np.array(m['tilt']), m['holdout']
z = np.load(W/'kf.npz'); P = z['p']; off = np.r_[0, np.cumsum(z['n'])]; X = np.load(W/'X.npy')
c, s = np.cos(yaw), np.sin(yaw); XB = np.c_[X[:,:2] @ np.array([[c, -s], [s, c]]), X[:,2]-yaw]
Q, S = [], []
for i in range(len(X)):
    if h and i % h == h//2: continue
    p = level(P[off[i]:off[i+1]], tilt); r = np.hypot(p[:,0], p[:,1])
    p = p[(r < RMAX) & ~((abs(p[:,0]) < .37) & (abs(p[:,1]) < .34)) & (p[:,2] > Z0) & (p[:,2] < 4.2)]
    c, s = np.cos(XB[i,2]), np.sin(XB[i,2]); w = np.c_[p[:,:2] @ np.array([[c, s], [-s, c]]) + XB[i,:2], p[:,2]]
    k = np.floor((w - [*lo, Z0])/[RES, RES, DZ]).astype(int); ok = ((k >= 0) & (k < np.array(shape)[[1,0,2]])).all(1)
    ok[ok] = near[k[ok,1], k[ok,0], k[ok,2]]
    Q.append(w[ok].astype('f4')); S.append(np.full(ok.sum(), i, 'i4'))
Q, S = torch.from_numpy(np.vstack(Q)), np.concatenate(S); print('points', len(Q), flush=True)
sen = torch.from_numpy(np.c_[XB[:,:2] + 0*SENSOR[:2], np.full(len(X), SENSOR[2])].astype('f4'))[torch.from_numpy(S).long()]
k = torch.floor((Q - Q.min(0)[0])/v).long(); key = (k[:,0]*4_000_000 + k[:,1])*1000 + k[:,2]
u, inv, n = torch.unique(key, return_inverse=True, return_counts=True)
mean = lambda a: torch.zeros(len(u), 3, dtype=torch.float64).index_add_(0, inv, a.double())/n[:,None]
q, o = mean(Q), mean(sen); keep = n >= 3
np.savez(O, p=q[keep].numpy().astype('f4'), s=o[keep].numpy().astype('f4'), n=n[keep].numpy().astype('i4')); print('kept', int(keep.sum()), 'of', len(u))
