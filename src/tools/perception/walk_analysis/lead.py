"""Exploratory, one person: does a pose signal leave its baseline before the lidar path does?
Both signals get the same causal 0.5 s trailing mean, the same baseline [-2.5,-1.2] s and a threshold
set to fire in 10% of control windows (same activity, no event nearby)."""
import json, math, sys, numpy as np
import common as C
import walker as W, events as E
BASE=(-25,-12); SEARCH=(-12,10); FA=0.90
data,fit=E.load_all()

def causal_mean(x,n=5):
    out=np.full(len(x),np.nan)
    for i in range(len(x)):
        s=x[max(i-n+1,0):i+1]; s=s[~np.isnan(s)]
        if len(s)>=3: out[i]=s.mean()
    return out

def signals(g,p,M,role):
    """10 Hz, each sample using only the past."""
    mm=sorted((m for m in M if m['role']==role and m['det'] and E.vis(m['kp'],E.FULL)),key=lambda m:m['t'])
    t=np.array([m['t'] for m in mm]); n=len(g)
    leg=np.full(n,np.nan); sh=np.full(n,np.nan); head=np.full(n,np.nan); have=np.zeros(n,bool)
    if len(t)<10: return None
    def feat(m):
        k=m['kp']; h=m['box'][3]-m['box'][1]; hip=(k[11,:2]+k[12,:2])/2; sm=(k[5,:2]+k[6,:2])/2
        torso=max(np.linalg.norm(sm-hip),1)
        return (k[[13,14,15,16],:2]-hip)/h, (k[5,0]-k[6,0])/torso, (k[0,0]-sm[0])/torso if k[0,2]>=.5 else np.nan
    F=[feat(m) for m in mm]
    for i,tg in enumerate(g):
        j=np.searchsorted(t,tg,'right')-1
        if j<1 or tg-t[j]>0.2: continue
        have[i]=True; sh[i]=F[j][1]; head[i]=F[j][2]
        i0=np.searchsorted(t,t[j]-0.15,'right')-1
        if i0>=0 and 0.1<=t[j]-t[i0]<=0.35: leg[i]=np.linalg.norm(F[j][0]-F[i0][0],axis=1).mean()/(t[j]-t[i0])
    sp=np.full(n,np.nan); hd=np.full(n,np.nan)
    for i in range(4,n):
        d=p[i]-p[i-3]; sp[i]=np.hypot(*d)/0.3
        d=p[i]-p[i-4]
        if np.hypot(*d)>0.1: hd[i]=math.atan2(d[1],d[0])
    ok=~np.isnan(hd); hd[ok]=np.unwrap(hd[ok])
    return dict(have=have,leg=causal_mean(leg),shoulder=causal_mean(sh),head=causal_mean(head),speed=causal_mean(sp),heading=causal_mean(hd))

def window(S,key,i):
    x=S[key]
    if i+BASE[0]<0 or i+SEARCH[1]>=len(x): return None
    if S['have'][i+BASE[0]:i+SEARCH[1]].mean()<0.8: return None
    b=x[i+BASE[0]:i+BASE[1]]; s=x[i+SEARCH[0]:i+SEARCH[1]+1]
    if np.isnan(b).mean()>0.4 or np.isnan(s).mean()>0.3: return None
    d=s-np.nanmean(b)
    if key=='heading': d=(d+math.pi)%(2*math.pi)-math.pi
    return np.nan_to_num(np.abs(d))

KINDS={'start':(['leg'],'speed'),'stop':(['leg'],'speed'),'turn':(['shoulder','head'],'heading')}
ev={k:[] for k in KINDS}; ctl={k:[] for k in KINDS}
for g,p,t0,K,w,run in data:
    M=E.match(g,p,t0,K,fit); evs,v=E.events(g,p)
    S={r:signals(g,p,M,r) for r in E.CAMS if r in fit}; S={r:s for r,s in S.items() if s}
    def best(i):
        c=[(s['have'][max(i+BASE[0],0):i+SEARCH[1]].mean(),r) for r,s in S.items()]
        return S[max(c)[1]] if c else None
    for kind,t,i in evs:
        # an earlier event inside the baseline would make it meaningless
        if any(j!=i and -25<=j-i<-5 for _,_,j in evs): continue
        s=best(i)
        if s: ev[kind].append((s,i))
    idx=[j for _,_,j in evs]
    starts=[j for k,_,j in evs if k=='start']
    for i in range(25,len(g)-11,3):        # standing controls: still throughout, no start just after
        span=v[i+BASE[0]:i+SEARCH[1]]
        if not np.isnan(span).any() and np.all(span<0.2) and not any(0<=j-i<=15 for j in starts):
            s=best(i)
            if s: ctl['start'].append((s,i))
    for i in range(25,len(g)-11,3):
        if any(-30<=j-i<=15 for j in idx): continue
        span=v[i+BASE[0]:i+SEARCH[1]]
        if np.isnan(span).any(): continue
        s=best(i)
        if not s: continue
        if np.all(span>0.5): ctl['stop'].append((s,i)); ctl['turn'].append((s,i))
rng=np.random.default_rng(0)
TAUS=[-8,-5,-3,0,3,5,10]
for kind,(pose,path) in KINDS.items():
    print(f'\n== {kind}: {len(ev[kind])} events with a usable baseline, {len(ctl[kind])} control windows')
    for key in pose+[path]:
        C=[w for s,i in ctl[kind] if (w:=window(s,key,i)) is not None]
        # both signals are scored on the same events
        use=[(s,i) for s,i in ev[kind] if all(window(s,k,i) is not None for k in pose[:1]+[path])]
        if len(C)<10 or len(use)<5: print(f'  {key:8} too few: {len(C)} controls, {len(use)} events'); continue
        thr=np.quantile([c.max() for c in C],FA)
        first=[]
        for s,i in use:
            d=window(s,key,i)
            if d is None: first.append(None); continue
            over=d>thr; hit=np.where(over[:-1]&over[1:])[0]
            first.append((hit[0]+1+SEARCH[0]) if len(hit) else 99)
        f=[x for x in first if x is not None]
        row='  '.join(f"{t/10:+.1f}s {100*np.mean([x<=t for x in f]):3.0f}%" for t in TAUS)
        print(f'  {key:8} events {len(f):2} controls {len(C):3}  fired by: {row}')
        if key!=path: ev.setdefault(('f',kind),{})[key]=first
        else:
            for k,other in ev.get(('f',kind),{}).items():
                pr=[(a,b) for a,b in zip(other,first) if a is not None and b is not None and (a<99 or b<99)]
                if pr:
                    lead=np.array([min(b,15)-min(a,15) for a,b in pr])/10
                    print(f'           {k} vs {path}: pose first {sum(lead>0)}, path first {sum(lead<0)}, same {sum(lead==0)}; median lead {np.median(lead):+.2f} s (n {len(pr)})')
