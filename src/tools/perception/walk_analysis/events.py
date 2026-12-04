"""Starts, stops and turns on the walker's Livox path, and whether any camera saw the walker's body then.
Thresholds were fixed before the first run."""
import json, math, sys, collections, numpy as np
import common as C
import walker as W
CAMS={'front':0.,'left':math.pi/2,'rear':math.pi,'right':-math.pi/2}
V_GO,V_STOP,HOLD,TURN_DEG,TURN_T,TURN_MIN=0.5,0.2,0.8,45,1.0,0.4

def path10(w):
    """10 Hz grid, gaps up to 0.5 s filled."""
    T=w['T']-w['T'][0]; ok=~np.isnan(w['xy'][:,0]); g=np.arange(0,T[-1],0.1)
    if ok.sum()<2: return g,np.full((len(g),2),np.nan)
    p=np.column_stack([np.interp(g,T[ok],w['xy'][ok,i]) for i in (0,1)])
    near=np.min(np.abs(g[:,None]-T[ok][None,:]),axis=1); p[near>0.5]=np.nan
    return g,p

def speed(p,half=4):
    v=np.full(len(p),np.nan); k=np.arange(-half,half+1)*0.1
    for i in range(half,len(p)-half):
        s=p[i-half:i+half+1]
        if not np.isnan(s).any(): v[i]=np.hypot(*(k@(s-s.mean(0))/(k@k)))
    return v

def events(g,p):
    v=speed(p); ev=[]; state=None; n=int(HOLD*10)
    last_hi=last_lo=None
    for i in range(len(g)):
        if np.isnan(v[i]): state=None; last_hi=last_lo=None; continue
        if v[i]<=0.25: last_lo=i
        if v[i]>=V_GO: last_hi=i
        seg=v[max(i-n+1,0):i+1]
        if len(seg)<n or np.isnan(seg).any(): continue
        if np.all(seg>V_GO) and state!='go':
            if state=='stop' and last_lo is not None and (i-n+1-last_lo)<=20: ev.append(('start',g[last_lo],last_lo))
            state='go'
        elif np.all(seg<V_STOP) and state!='stop':
            if state=='go' and last_hi is not None and (i-n+1-last_hi)<=20: ev.append(('stop',g[last_hi],last_hi))
            state='stop'
    k=int(TURN_T*10); ang=np.zeros(len(g))
    for i in range(k,len(g)-k):
        s=p[i-k:i+k+1]
        if np.isnan(s).any(): continue
        a,b=p[i]-p[i-k],p[i+k]-p[i]
        if min(np.hypot(*a),np.hypot(*b))<TURN_MIN: continue
        ang[i]=abs(math.degrees(math.atan2(a[0]*b[1]-a[1]*b[0],a@b)))
    taken=[]
    for i in np.argsort(-ang):
        if ang[i]<TURN_DEG: break
        if all(abs(i-j)>15 for j in taken): taken.append(i); ev.append(('turn',g[i],int(i)))
    return sorted(ev,key=lambda e:e[1]),v

def kp_rows(run):
    return list(np.load(C.OUT+f'kp_{run}.npy',allow_pickle=True))

def bearing_at(g,p,t):
    i=int(round(t*10))
    if i<0 or i>=len(g) or np.isnan(p[i,0]): return None
    return math.atan2(p[i,1],p[i,0]),math.hypot(*p[i])

def fit_cameras(data):
    """u/width = c0 + c1*b + c2*b^3 per camera, b = walker bearing off the camera axis; robust to other people."""
    rng=np.random.default_rng(0); fit={}
    for role,yaw in CAMS.items():
        S=[]
        for g,p,t0,K in data:
            for f in K:
                if f['role']!=role or not len(f['box']): continue
                b=bearing_at(g,p,f['t']-t0)
                if b is None: continue
                rel=(b[0]-yaw+math.pi)%(2*math.pi)-math.pi
                if abs(rel)<1.3 and 1.5<b[1]<9:
                    for box in f['box']: S.append((rel,(box[0]+box[2])/2/f['wh'][0]))
        if len(S)<60: continue
        S=np.array(S); X=np.column_stack([np.ones(len(S)),S[:,0],S[:,0]**3]); best=None
        for _ in range(1500):
            ix=rng.choice(len(S),3,replace=False)
            try: c=np.linalg.solve(X[ix],S[ix,1])
            except np.linalg.LinAlgError: continue
            if not (-1.2<c[1]<-0.25 and 0.35<c[0]<0.65): continue
            n=(np.abs(X@c-S[:,1])<0.05).sum()
            if best is None or n>best[0]: best=(n,c)
        if best is None: continue
        inl=np.abs(X@best[1]-S[:,1])<0.05; c=np.linalg.lstsq(X[inl],S[inl,1],rcond=None)[0]
        fit[role]=(c,int(inl.sum()),len(S),float(np.median(np.abs(X[inl]@c-S[inl,1]))))
    return fit

def match(g,p,t0,K,fit):
    """per frame: the walker's detection (or None) for cameras whose view holds the walker's bearing."""
    out=[]
    for f in K:
        role=f['role']
        if role not in fit: continue
        b=bearing_at(g,p,f['t']-t0)
        if b is None: continue
        rel=(b[0]-CAMS[role]+math.pi)%(2*math.pi)-math.pi
        if abs(rel)>1.3: continue
        c=fit[role][0]; u=c[0]+c[1]*rel+c[2]*rel**3
        if not 0.02<u<0.98: continue
        W_,H=f['wh']; best=None
        for box,kp in zip(f['box'],f['kp']):
            err=abs((box[0]+box[2])/2/W_-u); half=0.5*(box[2]-box[0])/W_
            cut=box[1]<=3 or box[3]>=H-3
            tall=(box[3]-box[1])/H*b[1]
            if err<max(0.07,half) and (cut or tall>0.7) and (best is None or err<best[0]): best=(err,box,kp)
        out.append(dict(role=role,t=f['t']-t0,d=b[1],det=best is not None,box=None if best is None else best[1],kp=None if best is None else best[2],wh=f['wh']))
    return out

def vis(kp,groups):
    return all(max(kp[i,2] for i in g)>=0.5 for g in groups)
TORSO=[(5,6),(11,12)]; FULL=TORSO+[(13,14),(15,16)]
FPS={'front':13,'left':14.7,'rear':10,'right':15}

def load_all():
    data=[]
    for run in C.cam_runs():
        w=W.walker(run); g,p=path10(w); data.append((g,p,w['T'][0],kp_rows(run),w,run))
    fit=fit_cameras([d[:4] for d in data])
    return data,fit

if __name__=='__main__':
    data,fit=load_all()
    print('camera fits  u = c0 + c1*b + c2*b^3 (inliers/boxes, median error of width)')
    for r,(c,n,m,e) in fit.items(): print(f'  {r:6} c0 {c[0]:.3f} c1 {c[1]:.3f} c2 {c[2]:.3f}  {n}/{m}  {e:.3f}')
    tot=collections.Counter(); table=[]
    for g,p,t0,K,w,run in data:
        ev,v=events(g,p); M=match(g,p,t0,K,fit)
        have=~np.isnan(p[:,0]); dur=g[-1]
        cnt=collections.Counter(e[0] for e in ev)
        bins=collections.defaultdict(lambda:[False,False])
        for m in M:
            b=bins[int(m['t']*5)]
            if m['det']: b[0]|=True; b[1]|=vis(m['kp'],FULL)
        nb=int(have.sum()/2)
        print(f"\n== {run}: path {100*have.mean():.0f}% of {dur:.0f} s; events {dict(cnt)}; walker's body found in {100*sum(b[0] for b in bins.values())/nb:.0f}% of path time, full body {100*sum(b[1] for b in bins.values())/nb:.0f}%")
        for kind,t,i in ev:
            d=math.hypot(*p[i]); res={}
            for name,gr in (('torso',TORSO),('full',FULL)):
                good=[]
                for role in CAMS:
                    mm=[m for m in M if m['role']==role and abs(m['t']-t)<=1.0]
                    s=sum(m['det'] and vis(m['kp'],gr) for m in mm)
                    if s>=0.7*2*FPS[role]: good.append(role)
                res[name]=good
            table.append(dict(run=run,kind=kind,t=float(t),d=d,**res))
        cues=[json.loads(l) for l in open(C.D+run+'/cues.ndjson')]
        want={'walk':'start','stop':'stop','turn left':'turn','turn right':'turn','turn around':'turn'}
        hit=collections.defaultdict(lambda:[0,0])
        for c in cues:
            tc=c['stamp']-t0; i=int(tc*10)
            kind=want.get(c['cue']) or ('(keep straight)' if c['cue']=='keep straight' else None)
            if not kind or not (0<i<len(g)-40) or np.isnan(p[i:i+35,0]).mean()>0.1: continue
            k='turn' if kind=='(keep straight)' else kind
            hit[kind][1]+=1; hit[kind][0]+=any(e[0]==k and 0<=e[1]-tc<=3.5 for e in ev)
        if hit: print('   cues followed within 3.5 s by that event (path present):',{k:f'{a}/{b}' for k,(a,b) in hit.items()})
    json.dump(table,open(C.OUT+'events.json','w'))
    print('\nevents, and whether one camera had the body for 70% of the 2 s around them')
    for lo,hi in ((0,99),(0,2.5),(2.5,5),(5,7),(7,99)):
        s=[e for e in table if lo<=e['d']<hi]
        print(f"  {lo}-{hi} m: "+'  '.join(f"{k} {len(x)} (torso {sum(bool(e['torso']) for e in x)}, full {sum(bool(e['full']) for e in x)})" for k in ('start','stop','turn') for x in [[e for e in s if e['kind']==k]]))
    print('per run')
    for run in C.cam_runs():
        s=[e for e in table if e['run']==run]
        print(f"  {run:22} "+'  '.join(f"{k} {len(x)} (torso {sum(bool(e['torso']) for e in x)}, full {sum(bool(e['full']) for e in x)})" for k in ('start','stop','turn') for x in [[e for e in s if e['kind']==k]]))
