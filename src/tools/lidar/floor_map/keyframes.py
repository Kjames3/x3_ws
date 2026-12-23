"""Step 1: deskewed keyframes from a closed bag, using odometry only (no SLAM poses).

python3 keyframes.py BAG_DIR WORK_DIR [SCALE=1.0] [ANGLE_DEG=0]   (sourced X3 ROS environment)
"""
import sys,struct,time,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from build_lab_map import messages,transforms,move,interp
from yahboomcar_bringup.livox_scan_node import decode_points
bag=Path(sys.argv[1]); S=Path(sys.argv[2]); S.mkdir(parents=True,exist_ok=True)
t0=time.time(); mount,corr,od=transforms(bag); print('mount',mount,'odom',od.shape,od[0,0],od[0,-1],'maxgap',np.diff(od[0]).max(),time.time()-t0,flush=True)
K=float(sys.argv[3]) if len(sys.argv)>3 else 1.; A=np.radians(float(sys.argv[4]) if len(sys.argv)>4 else 0.)
dx,dy=np.diff(od[1]),np.diff(od[2]); c,s_=np.cos(A)*K,np.sin(A)*K
od[1]=np.r_[0,np.cumsum(c*dx-s_*dy)]; od[2]=np.r_[0,np.cumsum(s_*dx+c*dy)]
np.save(S/'od.npy',od)
d=np.r_[0,np.cumsum(np.hypot(np.diff(od[1]),np.diff(od[2]))+0.5*abs(np.diff(od[3])))]
ks=np.arange(0,d[-1],.3); kt=np.interp(ks,d,od[0]); kt=np.unique(kt.round(3)); print('keyframes',len(kt),flush=True)
def vox(p,v):
    k=np.floor(p/v).astype(np.int64)+100000; k=(k[:,0]*1000000+k[:,1])*1000000+k[:,2]
    return p[np.unique(k,return_index=True)[1]]
buf={};out=[];nscan=0
for _,data in messages(bag,{'/livox/lidar'}):
    sec,ns=struct.unpack_from('<iI',data,4);t=sec+ns*1e-9;nscan+=1
    if t<od[0,0] or t+.1>od[0,-1]: continue
    js=[j for j in range(np.searchsorted(kt,t-.25),np.searchsorted(kt,t+.25)) ]
    if not js: continue
    i=np.searchsorted(od[0],t); 
    if od[0,min(i+1,od.shape[1]-1)]-od[0,i-1]>.2: continue
    p=decode_points(data)
    if p is None: continue
    x=np.column_stack([p[k] for k in 'xyz']).astype(float); r=np.linalg.norm(x,axis=1); g=(r>.35)&(r<30)
    tt=t+p['t'][g]*1e-9; x=x[g]@mount[:3,:3].T+mount[:3,3]
    ox,oy=move(x[:,0],x[:,1],interp(od,tt))
    for j in js:
        px,py,h=interp(od,kt[j]); c,s=np.cos(h),np.sin(h); dx,dy=ox-px,oy-py
        buf.setdefault(j,[]).append(np.c_[c*dx+s*dy,-s*dx+c*dy,x[:,2]].astype('f4'))
    for j in [j for j in buf if kt[j]<t-.4]: out.append((j,vox(np.vstack(buf.pop(j)),.03)))
for j in list(buf): out.append((j,vox(np.vstack(buf.pop(j)),.03)))
out.sort(key=lambda a:a[0]); J=np.array([a[0] for a in out]); n=np.array([len(a[1]) for a in out])
np.savez(S/'kf.npz',t=kt[J],pose=np.array([interp(od,kt[j]) for j in J]),n=n,p=np.vstack([a[1] for a in out]))
print('scans',nscan,'kf',len(J),'missing',len(kt)-len(J),'pts',n.sum(),'median',np.median(n),time.time()-t0)
