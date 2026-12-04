"""Where each veto drop (3 s gap) happens, what that track does with the veto off, and the camera frames."""
import sys, json, math, pickle, glob, pathlib
import common as C
import numpy as np, cv2
import full_replay as FR
tiles=[]
for path in sorted(glob.glob(sys.argv[1]+'/'+C.DATA.name+'__*.pkl')):
    d=pickle.load(open(path,'rb')); recs=d['recs']; t0=recs[0]['stamp']; name=path.split('__')[1][:-4]; run=C.D+name
    o=next(r['_o'] for r in recs if r['_o'])
    _,off=FR.replay(recs,FR.ARMS[0][1],None)
    tr=FR.mod.LidarPersonTracker.from_env(FR.ARMS[1][1]); orig=tr.update; seen=[]
    def up(now,*a,**k):
        before=tr.stats['veto_drops']; res=orig(now,*a,**k)
        seen.append((now,{x['id']:x for x in res if x['confirmed']},tr.stats['veto_drops']-before)); return res
    tr.update=up; real=FR.mod.LidarPersonTracker.from_env
    FR.mod.LidarPersonTracker.from_env=classmethod(lambda c,e:tr); FR.replay(recs,FR.ARMS[1][1],None); FR.mod.LidarPersonTracker.from_env=real
    for k,(now,res,n) in enumerate(seen):
        if not n: continue
        gone=[x for i,x in seen[k-1][1].items() if i not in res]
        for x in gone:
            p=(x['odom_x'],x['odom_y'])
            # follow the nearest no-veto track from here
            near=[y for y in off[k][1] if math.hypot(y['odom_x']-p[0],y['odom_y']-p[1])<1]
            txt='no matching track with veto off'
            if near:
                i=near[0]['id']; fut=[(t,y) for t,f in off[k:] for y in f if y['id']==i]
                moved=max(math.hypot(y['odom_x']-p[0],y['odom_y']-p[1]) for _,y in fut)
                back=next((t-now for t,y in fut if (y.get('camera_age_s') or 99)<0.5),None)
                txt=f"veto off: lives {fut[-1][0]-now:5.1f} s more, moves up to {moved:4.1f} m, camera again after {'never' if back is None else f'{back:.1f} s'}"
            ret=next((t-now for t,f,_ in seen[k:] if any(math.hypot(y['odom_x']-p[0],y['odom_y']-p[1])<1 for y in f.values())),None)
            print(f"{name:22} t={now-t0:6.1f}s {x['id']:4} rel({p[0]-o[0]:5.1f},{p[1]-o[1]:5.1f}) {txt}; veto on: a track there again after {'never' if ret is None else f'{ret:.1f} s'}")
            if not pathlib.Path(run+'/cams/frames.ndjson').exists(): continue
            F=[json.loads(l) for l in open(run+'/cams/frames.ndjson')]; row=[]
            for role in ('front','left','rear','right'):
                f=min((f for f in F if f['role']==role),key=lambda f:abs(f['stamp']-now-0.5))
                with open(f'{run}/cams/{role}.mjpg','rb') as h: h.seek(f['offset']); im=cv2.imdecode(np.frombuffer(h.read(f['len']),np.uint8),1)
                c=np.zeros((300,480,3),np.uint8); im=cv2.resize(im,(480,int(480*im.shape[0]/im.shape[1]))); c[:im.shape[0]]=im
                cv2.putText(c,f'{role} {name.split("-")[1]} {now-t0:.0f}s ({p[0]-o[0]:.1f},{p[1]-o[1]:.1f})',(6,20),0,.55,(0,255,255),2); row.append(c)
            tiles.append(np.hstack(row))
if tiles: cv2.imwrite(C.OUT+'drops.jpg',np.vstack(tiles))
