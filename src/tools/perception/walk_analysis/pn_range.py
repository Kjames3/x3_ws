"""Classifier score on the walker by range, from candidates re-extracted offline to 12 m."""
import math
import common as C
import numpy as np
import walker as W
bins=[(0,2.5),(2.5,5),(5,7),(7,8),(8,10),(10,12)]; pool={b:[] for b in bins}
for run in C.RUNS:
    w=W.walker(run); _,T,P,o,th=W.load_far(run)
    for k,p in enumerate(P):
        q=w['xy'][k]
        if np.isnan(q[0]) or not len(p): continue
        d=np.hypot(*((p[:,:2]-o)@C.rot(th)-q).T); j=int(np.argmin(d))
        if d[j]>.1: continue
        r=math.hypot(*q)
        for b in bins:
            if b[0]<=r<b[1]: pool[b].append(p[j,2])
print('walker pn (offline candidates to 12 m)')
for b,v in pool.items():
    v=np.array(v)
    if len(v): print(f'  {b[0]:4}-{b[1]:4} m  n {len(v):5}  median {np.median(v):.3f}  below 0.15: {100*np.mean(v<.15):3.0f}%')
