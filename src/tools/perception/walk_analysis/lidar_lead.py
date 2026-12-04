"""lead.py's test, unchanged (events, baseline, windows, 10%-of-controls threshold, two samples, path signals),
on the lidar body measures of lidar_body.py.  Range cutoffs from the point-count table: legs < 7 m, torso < 5 m.
Declared: legs = envelope (stop, start); torso = width residual (turn, primary) and raw width (turn, secondary)."""
import contextlib, io, json, math, sys
import numpy as np
import common as C
import pathlib
import walker as W, events as E, lidar_body as B

# the camera test, run as it was, noting which events it used
src=(pathlib.Path(__file__).parent/'lead.py').read_text()
for a,b in (("        if s: ev[kind].append((s,i))","        if s: s['run']=run; ev[kind].append((s,i))"),):
    assert a in src; src=src.replace(a,b)
cam={}
with contextlib.redirect_stdout(io.StringIO()): exec(compile(src,'lead','exec'),cam)
camera_events={k:{(s['run'],i) for s,i in cam['ev'][k] if all(cam['window'](s,q,i) is not None for q in (cam['KINDS'][k][0][0],cam['KINDS'][k][1]))} for k in cam['KINDS']}
causal_mean,window,BASE,SEARCH,FA=(cam[k] for k in ('causal_mean','window','BASE','SEARCH','FA'))

R={r:B.run_features(r) for r in W.RUNS}
coef,_,_=B.width_model(list(R.values()),5)

def sources(run):
    r=R[run]; g,p=r['g'],r['p']; n=len(g); d=np.hypot(*p.T)
    sp=np.full(n,np.nan); hd=np.full(n,np.nan)
    for i in range(4,n):
        q=p[i]-p[i-3]; sp[i]=np.hypot(*q)/0.3
        q=p[i]-p[i-4]
        if np.hypot(*q)>0.1: hd[i]=math.atan2(q[1],q[0])
    ok=~np.isnan(hd); hd[ok]=np.unwrap(hd[ok])
    path=dict(speed=causal_mean(sp),heading=causal_mean(hd))
    spread=np.where(d<7,r['spread'],np.nan); env=np.full(n,np.nan)
    for i in range(5,n):
        s=spread[i-5:i+1]; s=s[~np.isnan(s)]
        if len(s)>=4: env[i]=np.ptp(s)
    width=np.where(d<5,r['width'],np.nan)
    res=width-(coef[0]+coef[1]*B.rel_angle(p,12)+coef[2]*d)
    return dict(leg=dict(path,run=run,have=~np.isnan(spread),legenv=causal_mean(env)),
                torso=dict(path,run=run,have=~np.isnan(width),torso=causal_mean(res),width=causal_mean(width)))

KINDS={'start':('leg',['legenv'],'speed'),'stop':('leg',['legenv'],'speed'),'turn':('torso',['torso','width'],'heading')}
ev={k:[] for k in KINDS}; ctl={k:[] for k in KINDS}
for run in W.RUNS:
    S=sources(run); g,p=R[run]['g'],R[run]['p']; evs,v=E.events(g,p)
    idx=[j for _,_,j in evs]; starts=[j for k,_,j in evs if k=='start']
    for kind,t,i in evs:
        if any(j!=i and -25<=j-i<-5 for j in idx): continue
        ev[kind].append((S[KINDS[kind][0]],i))
    for i in range(25,len(g)-11,3):
        span=v[i+BASE[0]:i+SEARCH[1]]
        if np.isnan(span).any(): continue
        if np.all(span<0.2) and not any(0<=j-i<=15 for j in starts): ctl['start'].append((S['leg'],i))
        if any(-30<=j-i<=15 for j in idx): continue
        if np.all(span>0.5): ctl['stop'].append((S['leg'],i)); ctl['turn'].append((S['torso'],i))

TAUS=[-8,-5,-3,0,3,5,10]
def score(kind,subset,label):
    src_,poses,path=KINDS[kind]
    base=[(s,i) for s,i in ev[kind] if subset is None or (s['run'],i) in subset]
    use=[(s,i) for s,i in base if window(s,poses[0],i) is not None and window(s,path,i) is not None]
    print(f'\n== {kind}, {label}: {len(use)} events' + ('' if subset is None else f' of the camera test\'s {len(subset)}'))
    firsts={}
    for key in poses+[path]:
        C=[w for s,i in ctl[kind] if (w:=window(s,key,i)) is not None]
        if len(C)<10 or len(use)<5: print(f'  {key:8} too few: {len(C)} controls, {len(use)} events'); continue
        thr=np.quantile([c.max() for c in C],FA); first=[]
        for s,i in use:
            d=window(s,key,i)
            if d is None: first.append(None); continue
            o=d>thr; h=np.where(o[:-1]&o[1:])[0]; first.append((h[0]+1+SEARCH[0]) if len(h) else 99)
        f=[x for x in first if x is not None]
        print(f'  {key:8} events {len(f):2} controls {len(C):3}  fired by: '+'  '.join(f"{t/10:+.1f}s {100*np.mean([x<=t for x in f]):3.0f}%" for t in TAUS))
        firsts[key]=first
    for key in poses:
        if key in firsts and path in firsts:
            pr=[(a,b) for a,b in zip(firsts[key],firsts[path]) if a is not None and b is not None and (a<99 or b<99)]
            lead=np.array([min(b,15)-min(a,15) for a,b in pr])/10
            if len(pr): print(f'           {key} vs {path}: body first {sum(lead>0)}, path first {sum(lead<0)}, same {sum(lead==0)}; median lead {np.median(lead):+.2f} s (n {len(pr)})')
for kind in KINDS: score(kind,None,'every event where the lidar measure is valid')
for kind in ('stop','turn'): score(kind,camera_events[kind],'the camera test\'s events')
