"""Two body measures from the raw Livox points on the walker. Definitions fixed before any timing test.

Points: within 0.5 m (horizontal) of the walker path, z 0.1-1.9 m, with their own point times.
De-skew: per frame, least-squares slope of x,y on point time over z 0.3-1.6 m, clipped to 2.5 m/s,
         subtracted.  Never uses the path velocity.
torso:   z 1.30-1.48 m, p90-p10 of the points projected across the robot->walker ray (visible width);
         signal = width minus the width expected from range and from the angle between the ray and the
         walking direction 1.2 s EARLIER (so a later path turn cannot enter it).  Secondary: raw width.
legs:    z 0.15-0.50 m, p90-p10 along the points' principal axis; signal = trailing max-min over 0.6 s.
Range cutoff: chosen from the point-count table only.
For recordings from 2026-12-04 on (fixed 12-03, not run on 12-03 data): the torso shoulder band is pooled
over 2 consecutive de-skewed frames (the older frame's shoulder points are shifted by the difference of
the two frames' body-point medians; chosen 12-03 before any such recording); everything else unchanged.
run_all.sh sets WALK_TORSO_POOL from the folder's date.
"""
import bisect, json, math, os, pathlib, sqlite3, struct, sys
import numpy as np
import common as C
import walker as W, events as E
POOL=int(os.environ.get('WALK_TORSO_POOL','1'))
assert POOL in (1,2)

def cache(run):
    f=pathlib.Path(C.OUT+f'body_{run}.npy')
    if f.exists(): return list(np.load(f,allow_pickle=True))
    import lidar_person_dataset as lpd
    w=W.walker(run); O=w['o']; T=w['T']; xy=w['xy']@C.rot(w['th']).T+O; rd=pathlib.Path(W.D+run)
    db=sqlite3.connect(str(rd/'bag'/'bag_0.db3')); tid={n:i for i,n in db.execute('select id,name from topics')}
    poses=lpd.Poses([lpd.parse_odom(d) for (d,) in db.execute('select data from messages where topic_id=?',(tid['/odom'],))])
    lx,ly,lz=lpd.livox_xyz_for(rd); out=[None]*len(T); err={}
    for (data,) in db.execute('select data from messages where topic_id=? order by timestamp',(tid['/livox/lidar'],)):
        p=lpd.decode_points(data)
        if p is None or not len(p): continue
        sec,nsec=struct.unpack_from('<iI',data,4); start=sec+nsec*1e-9; end=start+int(p['t'].max())*1e-9
        i=bisect.bisect_left(T,end); near=[k for k in (i-1,i) if 0<=k<len(T) and abs(T[k]-end)<.06]
        if not near: continue
        k=min(near,key=lambda k:abs(T[k]-end))
        if np.isnan(xy[k,0]) or (k in err and err[k]<=abs(T[k]-end)): continue
        p=p[(np.abs(p['x'])+np.abs(p['y'])+np.abs(p['z']))>0]
        sx,sy,z=p['x']+lx,p['y']+ly,p['z']+lz; pose=poses.at(start+p['t'].astype(np.float64)*1e-9)
        if pose is None: continue
        px,py,pa=pose; c,s=np.cos(pa),np.sin(pa); wx,wy=c*sx-s*sy+px,s*sx+c*sy+py
        m=(np.hypot(wx-xy[k,0],wy-xy[k,1])<.5)&(z>.1)&(z<1.9)
        err[k]=abs(T[k]-end)
        out[k]=np.column_stack([wx[m]-O[0],wy[m]-O[1],z[m],start+p['t'][m]*1e-9-end]).astype(np.float32)
    np.save(f,np.array(out,dtype=object),allow_pickle=True); return out

def _velocity(P):
    body=P[(P[:,2]>.3)&(P[:,2]<1.6)]; v=np.zeros(2)
    if len(body)>=20 and np.ptp(body[:,3])>.04:
        t=body[:,3]-body[:,3].mean()
        v=t@(body[:,:2]-body[:,:2].mean(0))/(t@t)
        n=np.linalg.norm(v)
        if n>2.5: v*=2.5/n
    return v

def _shoulders(P,deskew):
    xy=P[:,:2]-(P[:,3:4]*_velocity(P) if deskew else 0)
    return xy[(P[:,2]>=1.30)&(P[:,2]<1.48)],xy

def frame(P,deskew=True,prev=None):
    """prev: the previous frame's points, pooled into the shoulder band only (each de-skewed on its own).
    P (n,4): x,y odom axes from the robot, z, time before frame end. -> (torso width, leg spread, de-skew velocity, counts)"""
    v=_velocity(P)
    xy=P[:,:2]-(P[:,3:4]*v if deskew else 0)
    mid=np.median(xy,0); ray=mid/max(np.linalg.norm(mid),1e-6); across=np.array([-ray[1],ray[0]])
    sh=(P[:,2]>=1.30)&(P[:,2]<1.48); lg=(P[:,2]>=.15)&(P[:,2]<.50)
    width=spread=np.nan; band=xy[sh]
    if prev is not None:
        old,oxy=_shoulders(prev,deskew); step=np.median(xy,0)-np.median(oxy,0) if len(old) else 0
        if len(old): band=np.concatenate([band,old+step])   # moved onto this frame's body centre
    if len(band)>=8: q=band@across; width=np.percentile(q,90)-np.percentile(q,10)
    if lg.sum()>=10:
        L=xy[lg]-xy[lg].mean(0); axis=np.linalg.eigh(L.T@L)[1][:,1]; q=L@axis; spread=np.percentile(q,90)-np.percentile(q,10)
    return width,spread,v,(len(band),int(lg.sum()),len(P))

def run_features(run,deskew=True):
    """10 Hz grid of the path (events.path10), causal sampling."""
    w=W.walker(run); g,p=E.path10(w); T=w['T']-w['T'][0]; frames=cache(run)
    F=[]; last=None
    for k,P in enumerate(frames):
        if P is None or len(P)<10: continue
        P=np.asarray(P,float)
        prev=last[1] if POOL==2 and last and T[k]-last[0]<0.15 else None
        F.append((T[k],)+frame(P,deskew,prev)); last=(T[k],P)
    t=np.array([f[0] for f in F]); n=len(g)
    width=np.full(n,np.nan); spread=np.full(n,np.nan); vel=np.full((n,2),np.nan); cnt=np.zeros((n,3))
    for i,tg in enumerate(g):
        j=np.searchsorted(t,tg+0.05,'right')-1
        if j<0 or tg-t[j]>0.15: continue
        width[i],spread[i],vel[i],cnt[i]=F[j][1],F[j][2],F[j][3],F[j][4]
    return dict(g=g,p=p,width=width,spread=spread,vel=vel@C.rot(w['th']),cnt=cnt)   # vel back in base axes

def rel_angle(p,lag=0):
    """cos^2 of the angle between the walking direction (causal, `lag` samples ago) and the current ray."""
    n=len(p); out=np.full(n,np.nan)
    for i in range(4+lag,n):
        d=p[i-lag]-p[i-lag-4]
        if np.hypot(*d)>0.2 and not np.isnan(p[i,0]): out[i]=(d@p[i]/(np.linalg.norm(d)*np.linalg.norm(p[i])))**2
    return out

def straight(g,p,v):
    out=np.zeros(len(p),bool)
    for i in range(10,len(p)-10):
        s=p[i-10:i+11]
        if np.isnan(s).any(): continue
        a,b=p[i]-p[i-10],p[i+10]-p[i]
        out[i]=v[i]>0.6 and min(np.hypot(*a),np.hypot(*b))>0.4 and abs(math.degrees(math.atan2(a[0]*b[1]-a[1]*b[0],a@b)))<15
    return out

def width_model(R,rmax):
    X=[];y=[]
    for r in R:
        v=E.speed(r['p']); st=straight(r['g'],r['p'],v); c=rel_angle(r['p']); d=np.hypot(*r['p'].T)
        m=st&~np.isnan(r['width'])&~np.isnan(c)&(d<rmax)
        X.append(np.column_stack([np.ones(m.sum()),c[m],d[m]])); y.append(r['width'][m])
    X=np.concatenate(X); y=np.concatenate(y); return np.linalg.lstsq(X,y,rcond=None)[0],X,y

if __name__=='__main__':
    R=[run_features(r) for r in W.RUNS]; R0=[run_features(r,False) for r in W.RUNS]
    cat=lambda f:np.concatenate([f(r) for r in R])
    d=cat(lambda r:np.hypot(*r['p'].T)); cnt=cat(lambda r:r['cnt']); width=cat(lambda r:r['width']); spread=cat(lambda r:r['spread'])
    print('range   frames  shoulder-band pts median (>=8 in)   leg-band pts median (>=10 in)')
    for lo,hi in ((0,1.5),(1.5,2.5),(2.5,4),(4,5),(5,7),(7,9),(9,12)):
        m=(d>=lo)&(d<hi)&(cnt[:,2]>0)
        if m.sum(): print(f'  {lo}-{hi} m {m.sum():5}   {np.median(cnt[m,0]):4.0f} ({100*np.mean(~np.isnan(width[m])):3.0f}%)   {np.median(cnt[m,1]):4.0f} ({100*np.mean(~np.isnan(spread[m])):3.0f}%)')
    v=cat(lambda r:E.speed(r['p'])); near=(d>1)&(d<5)
    stand=near&(v<0.15); walk=near&(v>0.6)
    print('\ncheck 1, de-skew velocity (from point times only) against path velocity, 1-5 m')
    pv=[];dv=[]
    for r in R:
        p=r['p']; q=np.full_like(p,np.nan); q[4:-4]=(p[8:]-p[:-8])/0.8; pv.append(q); dv.append(r['vel'])
    pv=np.concatenate(pv); dv=np.concatenate(dv); m=walk&~np.isnan(pv[:,0])&~np.isnan(dv[:,0]); s=stand&~np.isnan(dv[:,0])
    print(f"  walking n {m.sum()}: corr x {np.corrcoef(pv[m,0],dv[m,0])[0,1]:.2f} y {np.corrcoef(pv[m,1],dv[m,1])[0,1]:.2f}; error median {np.median(np.linalg.norm(pv[m]-dv[m],axis=1)):.2f} m/s (no correction would be {np.median(np.linalg.norm(pv[m],axis=1)):.2f}); standing |v| median {np.median(np.linalg.norm(dv[s],axis=1)):.2f}")
    print('\ncheck 2, legs, 1-5 m')
    for name,RR in (('de-skewed',R),('not de-skewed',R0)):
        sp=np.concatenate([r['spread'] for r in RR]); env=[]
        for r in RR:
            x=r['spread']; e=np.full(len(x),np.nan)
            for i in range(5,len(x)):
                s_=x[i-5:i+1]; s_=s_[~np.isnan(s_)]
                if len(s_)>=4: e[i]=np.ptp(s_)
            env.append(e)
        e=np.concatenate(env)
        for lab,x in (('raw spread',sp),('envelope',e)):
            a=x[stand&~np.isnan(x)]; b=x[walk&~np.isnan(x)]
            auc=np.mean(np.random.default_rng(0).choice(b,20000)>np.random.default_rng(1).choice(a,20000))
            print(f'  {name:13} {lab:10} standing median {np.median(a):.3f}  walking {np.median(b):.3f}  separation AUC {auc:.2f}')
        # stride rhythm in straight walking
        P=[];
        for r in RR:
            vv=E.speed(r['p']); st=straight(r['g'],r['p'],vv)&(np.hypot(*r['p'].T)<5)&~np.isnan(r['spread'])
            i=0
            while i<len(st)-32:
                if st[i:i+32].all():
                    x=r['spread'][i:i+32]; P.append(np.abs(np.fft.rfft((x-x.mean())*np.hanning(32),128))**2/max(x.var(),1e-9)); i+=32
                else: i+=1
        if P:
            P=np.mean(P,0); f=np.fft.rfftfreq(128,0.1); band=(f>0.5)&(f<4.9)
            print(f'  {name:13} rhythm over {sum(1 for _ in [0])and len(R)} runs: spectrum peak {f[band][np.argmax(P[band])]:.2f} Hz, peak/median {P[band].max()/np.median(P[band]):.1f}')
    print('\ncheck 3, torso width on straight walking, by angle between walking direction and ray')
    for rmax in (5,):
        c,X,y=width_model(R,rmax)
        for lo,hi,lab in ((0,0.25,'side-on'),(0.25,0.75,'oblique'),(0.75,1.01,'toward/away')):
            m=(X[:,1]>=lo)&(X[:,1]<hi)
            if m.sum(): print(f'  {lab:12} n {m.sum():4} width median {np.median(y[m]):.3f} m  IQR {np.percentile(y[m],25):.3f}-{np.percentile(y[m],75):.3f}')
        res=y-X@c; print(f'  fit: width = {c[0]:.3f} + {c[1]:.3f}*cos^2 + {c[2]:.4f}*range; residual sd {res.std():.3f} vs raw sd {y.std():.3f}')
