"""yolo26n-pose on every recorded frame; keeps all boxes and the 17x3 keypoints."""
import json, sys
import common as C
import numpy as np, cv2
from ultralytics import YOLO
model=YOLO('models/yolo26n-pose.pt')
for name in (sys.argv[1:] or C.cam_runs()):
    run=C.D+name
    F=[json.loads(l) for l in open(run+'/cams/frames.ndjson')]; out=[]
    for role in ('front','left','right','rear'):
        data=open(f'{run}/cams/{role}.mjpg','rb').read(); fr=[f for f in F if f['role']==role]
        for k in range(0,len(fr),32):
            b=fr[k:k+32]; ims=[cv2.imdecode(np.frombuffer(data[f['offset']:f['offset']+f['len']],np.uint8),1) for f in b]
            for f,r in zip(b,model.predict(ims,imgsz=640,conf=.3,verbose=False)):
                out.append(dict(role=role,t=f['stamp'],wh=f['wh'],box=r.boxes.xyxy.cpu().numpy().astype(np.float32),conf=r.boxes.conf.cpu().numpy(),
                    kp=r.keypoints.data.cpu().numpy().astype(np.float32) if len(r.boxes) else np.zeros((0,17,3),np.float32)))
    np.save(C.OUT+f'kp_{name}.npy',np.array(out,dtype=object),allow_pickle=True)
    print(run,len(out),'frames',sum(len(o['box'])>0 for o in out),'with a detection',flush=True)
