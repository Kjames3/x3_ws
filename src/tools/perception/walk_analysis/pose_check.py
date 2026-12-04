"""Which body keypoints each camera sees in the pose trial, by lidar-track distance."""
import json, sys, math, bisect, collections
import common as C
import numpy as np, cv2
from ultralytics import YOLO
import lidar_person_replay as R
run=C.D+sys.argv[1]; model=YOLO('models/yolo26n-pose.pt')
L=[json.loads(l) for l in open(run+'/lidar_persons.ndjson')]; origin=R.bag_origin(run+'/lidar_persons.ndjson')
T=[r['stamp'] for r in L]
def dist(t):
    i=min(bisect.bisect_left(T,t),len(T)-1)
    res=[x for x in L[i]['results'] if x.get('confirmed',True)]
    o=origin(T[i]) if origin else (0,0)
    if abs(T[i]-t)>.3 or len(res)!=1 or o is None: return None
    return math.hypot(res[0]['odom_x']-o[0],res[0]['odom_y']-o[1])
frames=[json.loads(l) for l in open(run+'/cams/frames.ndjson')]
groups={'head':range(0,5),'shoulder':(5,6),'hip':(11,12),'knee':(13,14),'ankle':(15,16)}
rows=[]; samples=collections.defaultdict(list)
for role in ['front','left','right','rear']:
    data=open(f'{run}/cams/{role}.mjpg','rb').read(); fr=[f for f in frames if f['role']==role]
    for k in range(0,len(fr),32):
        batch=fr[k:k+32]; ims=[cv2.imdecode(np.frombuffer(data[f['offset']:f['offset']+f['len']],np.uint8),1) for f in batch]
        for f,im,r in zip(batch,ims,model.predict(ims,imgsz=640,conf=.4,verbose=False)):
            row={'role':role,'t':f['stamp'],'d':dist(f['stamp']),'det':len(r.boxes)>0}
            if row['det']:
                j=int(np.argmax((r.boxes.xywh[:,2]*r.boxes.xywh[:,3]).cpu().numpy()))
                c=r.keypoints.conf[j].cpu().numpy()
                for g,ix in groups.items(): row[g]=bool(max(c[i] for i in ix)>=.5)
                row['top']=bool(r.boxes.xyxy[j,1]<=3)
                row['full']=all(row[g] for g in ('shoulder','hip','knee','ankle'))
                if len(samples[role])<400: samples[role].append(r.plot(line_width=2) if int(f['stamp']*2)%7==0 else None)
            rows.append(row)
    s=[x for x in samples[role] if x is not None]
    if s:
        pick=[cv2.resize(s[i],(426,int(426*s[i].shape[0]/s[i].shape[1]))) for i in np.linspace(0,len(s)-1,4).astype(int)]
        cv2.imwrite(C.OUT+f'pose_{sys.argv[1]}_{role}.jpg',np.hstack(pick))
json.dump(rows,open(C.OUT+f'pose_rows_{sys.argv[1]}.json','w'))
def show(label,sel):
    det=[x for x in sel if x['det']]
    if not det: print(f'  {label:16} frames {len(sel):4}  detections 0'); return
    p=lambda k:100*sum(x[k] for x in det)/len(det)
    print(f"  {label:16} frames {len(sel):4}  detections {len(det):4}  head {p('head'):3.0f}% shoulder {p('shoulder'):3.0f}% hip {p('hip'):3.0f}% knee {p('knee'):3.0f}% ankle {p('ankle'):3.0f}%  full body {p('full'):3.0f}%  box at top edge {p('top'):3.0f}%")
for role in ['front','left','right','rear']:
    s=[x for x in rows if x['role']==role]; print(role); show('all',s)
    for lo,hi in [(0,1.5),(1.5,2.5),(2.5,4),(4,12)]: show(f'{lo}-{hi} m',[x for x in s if x['d'] is not None and lo<=x['d']<hi])
# time coverage: 0.2 s bins with a tracked person
bins=collections.defaultdict(lambda:[None,False,False])
for x in rows:
    b=bins[int(x['t']*5)]
    if x['d'] is not None: b[0]=x['d']
    b[1]|=x['det']; b[2]|=x.get('full',False)
print('any camera, 0.2 s bins with a lidar track:')
for lo,hi in [(0,1.5),(1.5,2.5),(2.5,4),(4,12),(0,12)]:
    s=[b for b in bins.values() if b[0] is not None and lo<=b[0]<hi]
    if s: print(f'  {lo}-{hi} m  n {len(s):3}  person detected {100*sum(b[1] for b in s)/len(s):3.0f}%  full body {100*sum(b[2] for b in s)/len(s):3.0f}%')
