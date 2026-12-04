"""The walker's path from raw Livox candidates (robot parked), independent of the live tracker:
drop fixed clutter, link clusters into tracklets, keep a consistent chain of the moving ones."""
import json, math, sys, numpy as np
import common as C
from common import D, OUT, RUNS

def load(run):
    L=[json.loads(l) for l in open(D+run+'/lidar_persons.ndjson')]
    T=np.array([r['stamp'] for r in L])
    P=[np.array([[x[r['fields'].index(k)] for k in ('x','y','pn')] for x in r['candidates']]).reshape(-1,3) for r in L]
    o,th=C.pose(run)
    return L,T,P,o,th

def load_far(run,r_max=12.0):
    """Same, but candidates re-extracted offline from the raw cloud out to r_max (live stops at 8 m)."""
    import os, bisect
    L,T,P,o,th=load(run); f=OUT+'far_'+run+'.npy'
    if not os.path.exists(f):
        sys.path[:0]=['src','src/tools/perception','src/tools/lidar','src/yahboomcar_bringup']
        import lidar_person_dataset as lpd
        from yahboomcar_bringup import person_candidates as pc, person_scorer_numpy as ps
        clf=ps.PartEdgeNetNumpy('config/clean_partnet128_deploy.npz'); _,_,lz=lpd.livox_xyz_for(D+run) if False else lpd.livox_xyz_for(__import__('pathlib').Path(D+run))
        cfg={'sensor_z':lz,'fov_top_tan':1.28,'fov_bottom_tan':0.1317}; Q=[None]*len(T); err={}
        for fr in lpd.iter_frames(__import__('pathlib').Path(D+run)):
            i=bisect.bisect_left(T,fr['end'])
            for k in (i-1,i):
                if 0<=k<len(T) and abs(T[k]-fr['end'])<.06 and (k not in err or abs(T[k]-fr['end'])<err[k]):
                    err[k]=abs(T[k]-fr['end'])
                    got=pc.extract(fr['wx'],fr['wy'],fr['z'],(fr['ox'],fr['oy']),range_max=r_max)
                    rows=np.asarray(got[0] if isinstance(got,tuple) else got,np.float32)
                    if len(rows):
                        pts,feat=ps.extract_cand_inputs(fr['wx'],fr['wy'],fr['z'],rows[:,:9],(fr['ox'],fr['oy']),sensor=cfg)
                        Q[k]=np.column_stack([rows[:,:2],clf.predict_proba(pts,feat).ravel()])
                    else: Q[k]=np.zeros((0,3))
        np.save(f,np.array([q if q is not None else np.zeros((0,3)) for q in Q],dtype=object),allow_pickle=True)
    return L,T,[np.asarray(q,float).reshape(-1,3) for q in np.load(f,allow_pickle=True)],o,th

def static_spots(P,cell=0.15,frac=0.15):
    all_=np.concatenate([p[:,:2] for p in P]); n=len(P)
    keys,inv=np.unique(np.round(all_/cell).astype(int),axis=0,return_inverse=True)
    count=np.bincount(inv.ravel())
    return keys[count>frac*n]*cell

def tracklets(T,P,spots):
    live=[]; done=[]
    for k,(t,p) in enumerate(zip(T,P)):
        c=[row for row in p if not len(spots) or np.min(np.hypot(*(spots-row[:2]).T))>.35]
        keep=[]
        for tr in live:
            (done if t-tr[-1][0]>1.0 else keep).append(tr)
        live=keep; pairs=[]
        for i,tr in enumerate(live):
            tl,x,y,_,_=tr[-1]; dt=t-tl
            if len(tr)>3:
                a=tr[-4]; vx,vy=(x-a[1])/(tl-a[0]),(y-a[2])/(tl-a[0])
            else: vx=vy=0
            for j,r in enumerate(c):
                d=math.hypot(r[0]-x-vx*min(dt,.4),r[1]-y-vy*min(dt,.4))
                if d<.3+1.0*dt: pairs.append((d,i,j))
        ui=set(); uj=set()
        for d,i,j in sorted(pairs):
            if i in ui or j in uj: continue
            ui.add(i); uj.add(j); live[i].append((t,c[j][0],c[j][1],c[j][2],k))
        live+= [[(t,r[0],r[1],r[2],k)] for j,r in enumerate(c) if j not in uj]
    return done+live

def chain(trs,o,max_speed=2.2):
    """Best non-overlapping sequence of moving tracklets: long, near the robot, reachable one from the next."""
    m=[]
    for tr in trs:
        a=np.array([r[1:4] for r in tr])
        span=np.hypot(*np.ptp(a[:,:2],0))
        if len(tr)<5 or span<.8 or (np.median(a[:,2])<.3 and not (len(tr)>30 and span>2)): continue
        w=(tr[-1][0]-tr[0][0])/(1+np.median(np.hypot(*(a[:,:2]-o).T))/8)
        m.append((tr[0][0],tr[-1][0],tr,w))
    m.sort(key=lambda s:s[1]); best=[]; back=[]
    for i,(s,e,tr,w) in enumerate(m):
        b,p=w,None
        for j in range(i):
            s2,e2,tr2,_=m[j]
            if e2<s:
                gap=s-e2; d=math.hypot(tr[0][1]-tr2[-1][1],tr[0][2]-tr2[-1][2])
                if d<=.5+max_speed*gap:
                    v=best[j]+w-.05*min(gap,20)
                    if v>b: b,p=v,j
        best.append(b); back.append(p)
    if not m: return []
    i=int(np.argmax(best)); out=[]
    while i is not None: out.append(m[i][2]); i=back[i]
    return out[::-1]

def walker(run,far=True):
    L,T,P,o,th=(load_far if far else load)(run); spots=static_spots(P); ch=chain(tracklets(T,P,spots),o)
    xy=np.full((len(T),2),np.nan)
    for tr in ch:
        for r in tr: xy[r[4]]=r[1:3]
    R=C.rot(th); rel=(xy-o)@R   # base axes: +x ahead, +y left
    return dict(L=L,T=T,xy=rel,spots=(spots-o)@R if len(spots) else spots,n=len(ch),o=o,th=th)

if __name__=='__main__':
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig,ax=plt.subplots(len(RUNS),2,figsize=(14,3.5*len(RUNS)),squeeze=False)
    for row,run in enumerate(RUNS):
        w=walker(run); t=w['T']-w['T'][0]; ok=~np.isnan(w['xy'][:,0]); r=np.hypot(*w['xy'].T)
        tracked=[]; R=C.rot(w['th'])
        if not ok.any(): print(f'{run:22} no moving walker found'); continue
        for k,rec in enumerate(w['L']):
            if not ok[k]: continue
            ox,oy=w['xy'][k]; res=[x for x in rec['results'] if x.get('confirmed',True)]
            d=[math.hypot(*((np.array([x['odom_x'],x['odom_y']])-w['o'])@R-w['xy'][k])) for x in res]
            tracked.append(bool(d) and min(d)<.5)
        print(f"{run:22} path in {100*ok.mean():5.1f}% of frames, {w['n']} pieces; range median {np.nanmedian(r):.1f} p90 {np.nanpercentile(r,90):.1f} m; beyond 7 m {100*np.mean(r[ok]>7):.0f}%; live track within 0.5 m on {100*np.mean(tracked):.0f}% of path frames")
        print('   fixed spots (base):',[(round(float(a),1),round(float(b),1)) for a,b in w['spots']])
        ax[row,0].scatter(w['xy'][ok,0],w['xy'][ok,1],c=t[ok],s=3); ax[row,0].plot(0,0,'ks'); ax[row,0].set_aspect('equal'); ax[row,0].set_title(run)
        ax[row,1].plot(t,np.where(ok,r,np.nan),'.',ms=2); ax[row,1].set_ylabel('range m'); ax[row,1].set_xlim(0,t[-1])
    plt.tight_layout(); plt.savefig(OUT+'walker.png',dpi=80)
