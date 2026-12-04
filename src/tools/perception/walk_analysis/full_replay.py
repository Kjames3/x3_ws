"""Replay with Clean128 + Siamese (deploy weights) under several veto settings.

    WALK_DATA=<day folder> python3 .../full_replay.py CACHE_DIR [--corpus]

Runs with live pn/kf/se in the bag use them; others are scored from raw bag points.  --corpus adds every
other recorded run under artifacts/.  Range arms (declared 12-03 before running: 7 m primary, 6 and 8 m
sensitivity): beyond that distance from the robot a candidate's classifier score is ignored and no veto
streak is carried.  Offline only; src/lidar_person_tracker.py has no such setting.
"""
import bisect, json, math, os, pathlib, pickle, sys
from concurrent.futures import ProcessPoolExecutor
import common as C
import numpy as np, sqlite3
import lidar_person_replay as R, lidar_person_tracker as lpt, lidar_person_dataset as lpd
import overnight_tracker_bench as otb
from yahboomcar_bringup import person_scorer_numpy as ps
CACHE=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else '/tmp/c'); TODAY=C.DATA.name
mod=lpt   # camera gap is X3_PERSON_VETO_GAP_S / veto_gap_s

def cache(run):
    run=pathlib.Path(run); out=CACHE/f'{run.parent.name}__{run.name}.pkl'
    if out.exists(): return str(out)
    recs=[json.loads(l) for l in open(run/'lidar_persons.ndjson') if l.strip()]
    if not recs: return None
    origin=R.bag_origin(run/'lidar_persons.ndjson')
    clf=ps.PartEdgeNetNumpy('config/clean_partnet128_deploy.npz'); siam=ps.SiameseAssocNumpy('config/assoc_scorer_v2_deploy.npz')
    _,_,lz=lpd.livox_xyz_for(run); cfg={'sensor_z':lz,'fov_top_tan':1.28,'fov_bottom_tan':0.1317}
    T=[r['stamp'] for r in recs]; match={}
    for f in lpd.iter_frames(run):
        i=bisect.bisect_left(T,f['end'])
        for k in (i-1,i):
            if 0<=k<len(T) and abs(T[k]-f['end'])<.06 and (k not in match or abs(T[k]-f['end'])<match[k][0]): match[k]=(abs(T[k]-f['end']),f)
    live={}
    db=sqlite3.connect(f"file:{run/'bag'/'bag_0.db3'}?mode=ro",uri=True); tid={n:i for i,n in db.execute('select id,name from topics')}
    if '/livox/person_candidates' in tid:
        from rclpy.serialization import deserialize_message
        from sensor_msgs.msg import PointCloud2
        for (d,) in db.execute('select data from messages where topic_id=?',(tid['/livox/person_candidates'],)):
            m=deserialize_message(bytes(d),PointCloud2); n=[x.name for x in m.fields]
            if 'se0' not in n: break
            live[round(m.header.stamp.sec+m.header.stamp.nanosec*1e-9,3)]=(n,np.frombuffer(bytes(m.data),'<f4').reshape(-1,len(n)))
    check=[]; used_live=0
    for k,rec in enumerate(recs):
        f=match.get(k,(None,None))[1]; names=list(rec.get('fields') or otb.FIELDS)
        cands=[dict(zip(names,row)) for row in rec['candidates']]
        lv=live.get(round(rec['stamp'],3))
        def score(rows,fields,want_siam):
            if not len(rows) or f is None: return None
            c=np.array([r[:len(fields)] for r in rows],np.float32)
            pts,feat=ps.extract_cand_inputs(f['wx'],f['wy'],f['z'],c[:,:9],(f['ox'],f['oy']),sensor=cfg)
            return clf.predict_proba(pts,feat).ravel(), (siam.encode(pts),feat[:,ps.KF_INDICES].astype(np.float32)) if want_siam else None
        if lv and len(lv[1])==len(cands) and (not cands or abs(lv[1][0,0]-cands[0]['x'])<.01):
            n,rows=lv; se=n.index('se0'); kf=n.index('kf0'); used_live+=1
            for c,row in zip(cands,rows): c['_siam']=row[se:se+64].copy(); c['_kf']=row[kf:kf+5].copy()
            if 'pn' in names and k%10==0:
                s=score(rec['candidates'],names,False)
                if s: check+=list(zip([c['pn'] for c in cands],s[0]))
        else:
            s=score(rec['candidates'],names,True)
            if s:
                for j,c in enumerate(cands): c['pn']=float(s[0][j]) if 'pn' not in names else c['pn']; c['_siam']=s[1][0][j]; c['_kf']=s[1][1][j]
        if 'pn' not in names:
            names=names+['pn']
            for c in cands: c.setdefault('pn',float('nan'))
            for key,fk in (('seeded','fields'),('side','side_fields')):
                rows=rec.get(key)
                if rows:
                    base=names[:-1] if key=='seeded' else rec['side_fields']
                    s=score(rows,base,False)
                    if s is None: rec[key]=None; continue
                    rec[key]=[list(r[:len(base)])+[float(p)] for r,p in zip(rows,s[0])]
                    if key=='side': rec['side_fields']=list(base)+['pn']
        rec['_c']=cands; rec['_names']=names; rec['_o']=origin(rec['stamp']) if origin else None
    pickle.dump(dict(recs=recs,check=check,used_live=used_live,matched=len(match)),open(out,'wb'))
    return str(out)

S={'X3_TRACKER_SWEEP_TOP':'1','X3_SIAM_REVIVE':'1'}; V={**S,'X3_PERSON_VETO':'1'}
ARMS=[('no veto',S,None,None),('veto 3s',V,None,None),('veto 6s',V,6,None),('veto 10s',V,10,None),('veto 15s',V,15,None),
      ('3s <7m',V,None,7.0),('3s <6m',V,None,6.0),('3s <8m',V,None,8.0),('15s <7m',V,15,7.0)]

def limit_range(tr,cands,origin,vr):
    """Classifier evidence counts only within vr of the robot."""
    if origin is None: return cands
    far=lambda x,y:math.hypot(x-origin[0],y-origin[1])>vr
    for t in tr.tracks:
        if far(t.x,t.y): t.clf_low_streak=0
    return [{**c,'pn':None} if far(c['x'],c['y']) else c for c in cands]

def replay(recs,env,gap,vr=None):
    tr=mod.LidarPersonTracker.from_env(env); assert tr.siam_scorer is not None
    if gap: tr.veto_gap_s=gap
    seeded=None; frames=[]
    for rec in recs:
        now=rec['stamp']; cands=rec['_c']; names=rec['_names']; side=None; age=rec.get('packet_age')
        if rec.get('seeded'): seeded=(rec['seeded'],now)
        if seeded: cands=lpt.merge_seeded(cands,seeded[0],names,seeded[1],now)
        sf,ss=rec.get('side_fields'),rec.get('side_stamp')
        if rec.get('side') and sf and ss is not None and abs(ss-now)<R.SIDE_ROWS_MAX_AGE_S:
            cands=lpt.merge_seeded(cands,rec['side'],sf,ss,now); f={k:i for i,k in enumerate(sf)}
            side=[{'id':f"{R.CAMERA_ROLES[int(r[f['cam']])]}:{int(r[f['tid']])}",'x':float(r[f['ax']]),'y':float(r[f['ay']]),'last_seen':ss-float(r[f['age']])} for r in rec['side']]
        if vr: cands=limit_range(tr,cands,rec['_o'],vr)
        res=tr.update(now,cands,rec['camera'],math.inf if age is None else age,origin=rec['_o'],side=side)
        frames.append((now,[x for x in res if x['confirmed']]))
    return tr,frames

def evaluate(path):
    d=pickle.load(open(path,'rb')); recs=d['recs']
    sights=[]
    for r in recs:
        i={k:n for n,k in enumerate(r.get('side_fields') or [])}
        for row in r.get('side') or []: sights.append((r['stamp']-row[i['age']],row[i['ax']],row[i['ay']]))
        for c in r.get('camera') or []:
            if 'odom_x' in c and c.get('measured') is not False: sights.append((r['stamp']-(c.get('obs_age_s') or 0),c['odom_x'],c['odom_y']))
    people=[]
    for r in recs:
        i={k:n for n,k in enumerate(r.get('side_fields') or [])}
        for row in r.get('side') or []: people.append((r['stamp']-row[i['age']],f"s{int(row[i['cam']])}:{int(row[i['tid']])}",row[i['ax']],row[i['ay']]))
        for c in r.get('camera') or []:
            if 'odom_x' in c and c.get('measured') is not False: people.append((r['stamp']-(c.get('obs_age_s') or 0),f"c{c['id']}",c['odom_x'],c['odom_y']))
    people.sort(); pt=[q[0] for q in people]
    sights.sort(); st=[s[0] for s in sights]; out={}
    for name,env,gap,vr in ARMS:
        tr,frames=replay(recs,env,gap,vr); n=hit=held=0; ids=set()
        pn_=ph_=0
        for now,res in frames:
            last={}
            for q in people[bisect.bisect_right(pt,now-2):bisect.bisect_right(pt,now)]: last[q[1]]=q[2:]
            for a,b in last.values():
                pn_+=1; ph_+=any(math.hypot(x['odom_x']-a,x['odom_y']-b)<.5 for x in res)
            recent=sights[bisect.bisect_right(st,now-2):bisect.bisect_right(st,now)]
            if recent:
                n+=1; hit+=any(math.hypot(x['odom_x']-a,x['odom_y']-b)<.5 for x in res for _,a,b in recent)
            for x in res:
                ids.add(x['id']); held+=(x.get('camera_age_s') or 0)>10
        out[name]=dict(n=n,hit=hit,held=held/10,ids=len(ids),drops=tr.stats['veto_drops'],frames=len(frames),any=sum(bool(r) for _,r in frames),pn=pn_,ph=ph_)
    return pathlib.Path(path).stem, out, d['check'], d['used_live']

if __name__=='__main__':
    CACHE.mkdir(exist_ok=True)
    runs=[C.D+n for n in C.ALL_RUNS]
    if '--corpus' in sys.argv:
        runs+=sorted(str(p.parent) for p in pathlib.Path('artifacts').glob('person-lidar-*/*/lidar_persons.ndjson')
                     if p.parent.parent.name!=TODAY and C.has_run(p.parent) and p.parent.name not in otb.EXCLUDE_RUNS)
    with ProcessPoolExecutor(20) as ex:
        paths=[p for p in ex.map(cache,runs) if p]
        res=list(ex.map(evaluate,paths))
    def total(label,sel):
        if not sel: return
        print(f'\n== {label}: {len(sel)} runs')
        for name,*_ in ARMS:
            t={k:sum(o[name][k] for _,o,_,_ in sel) for k in ('n','hit','held','ids','drops','frames','any','pn','ph')}
            print(f"  {name:9} sighted hit {100*t['hit']/max(t['n'],1):5.2f}%  per-id recall {100*t['ph']/max(t['pn'],1):5.2f}%  any-track {100*t['any']/t['frames']:5.2f}%  ids {t['ids']:4}  veto drops {t['drops']:3}  track-s without camera >10 s {t['held']:7.0f}")
    today=[r for r in res if TODAY in r[0]]; older=[r for r in res if TODAY not in r[0]]
    for r in sorted(today): total(r[0].split('__')[1]+f' (live rows used {r[3]})',[r])
    c=np.array([x for r in today for x in r[2]])
    if len(c): print(f'\nrecomputed vs live pn on today: n {len(c)} median |diff| {np.median(abs(c[:,0]-c[:,1])):.4f}  agree on <0.15 {100*np.mean((c[:,0]<.15)==(c[:,1]<.15)):.1f}%')
    total('today, all',today)
    nm=lambda r:r[0].split('__')[1]
    older=[r for r in older]
    total('older, all',older); total('older, empty',[r for r in older if nm(r) in otb.EMPTY_RUNS or nm(r).startswith('empty')])
    total('older, seated/desk',[r for r in older if otb.is_seated(nm(r)) and nm(r) not in otb.EMPTY_RUNS]); total('older, crowd',[r for r in older if nm(r) in otb.CROWD_RUNS])
    for r in sorted(older):
        if r[0].startswith('person-lidar-2026-12-0'): total(r[0].replace('person-lidar-','')+f' (live rows used {r[3]})',[r])

    print('\n== gate: live vs replay (robot veto setting in brackets); unseen >10 s per arm')
    for path in [p for p in paths if pathlib.Path(p).stem.startswith(TODAY+'__')]:
        d=pickle.load(open(path,'rb')); recs=d['recs']; t0=recs[0]['stamp']
        live=[[x for x in r['results'] if x.get('confirmed',True)] for r in recs]
        sights=[]
        for r in recs:
            i={k:n for n,k in enumerate(r.get('side_fields') or [])}
            for row in r.get('side') or []: sights.append((r['stamp']-row[i['age']],row[i['ax']],row[i['ay']]))
            for c in r.get('camera') or []:
                if 'odom_x' in c and c.get('measured') is not False: sights.append((r['stamp']-(c.get('obs_age_s') or 0),c['odom_x'],c['odom_y']))
        sights.sort(); st=[s[0] for s in sights]
        run=pathlib.Path(path).stem.split('__')[1]; meta=C.DATA/run/'meta.json'
        env_=json.loads(meta.read_text()).get('env',[]) if meta.exists() else []
        print(run, 'frames',len(recs),'live rows used',d['used_live'],f"[{next((e for e in env_ if e.startswith('X3_PERSON_VETO=')),'veto setting unknown')}]")
        print(f"  live      ids {len({x['id'] for f in live for x in f}):3} any-track {100*np.mean([bool(f) for f in live]):5.1f}%")
        for name,env,gap,vr in ARMS:
            tr,frames=replay(recs,env,gap,vr); far={}; spans=[]
            for now,res in frames:
                recent=sights[bisect.bisect_right(st,now-2):bisect.bisect_right(st,now)]
                for x in res:
                    if any(math.hypot(x['odom_x']-a,x['odom_y']-b)<=1 for _,a,b in recent): far.pop(x['id'],None); continue
                    s=far.get(x['id'])
                    if s is None: s=far[x['id']]=[now,now,x['odom_x'],x['odom_y'],x['id']]; spans.append(s)
                    s[1]=now
            o=next((r['_o'] for r in recs if r['_o']),(0,0))
            long=[f"{s[4]} {s[0]-t0:.0f}-{s[1]-t0:.0f}s rel({s[2]-o[0]:.1f},{s[3]-o[1]:.1f})" for s in spans if s[1]-s[0]>10]
            same=np.mean([bool(f)==bool(l) for (_,f),l in zip(frames,live)])
            print(f"  {name:9} ids {len({x['id'] for _,f in frames for x in f}):3} any-track {100*np.mean([bool(f) for _,f in frames]):5.1f}% agrees-with-live {100*same:5.1f}%  unseen>10s: {'; '.join(long) or 'none'}")
