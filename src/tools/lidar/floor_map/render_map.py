"""Step 3: 5 cm map, 3 cm cloud and poses. NOT safe to drive with until seal_drops.py has run.

python3 render_map.py WORK_DIR OUT_DIR
"""
import sys,json,numpy as np,cv2
S,O=sys.argv[1:3]; z=np.load(S+'/kf.npz'); X=np.load(S+'/X.npy'); n=z['n'];off=np.r_[0,np.cumsum(n)];pts=z['p'];N=len(X);t=z['t']
def ap(T,p):
    c,s=np.cos(T[2]),np.sin(T[2]); return p@np.array([[c,s],[-s,c]])+T[:2]
# floor check
fl=[]
for i in range(0,N,10):
    p=pts[off[i]:off[i+1]];r=np.hypot(p[:,0],p[:,1]);m=(abs(p[:,2])<.12)&(r>1)&(r<6)
    if m.sum()>300:
        A=np.c_[p[m][:,:2],np.ones(m.sum())];w=np.ones(m.sum())
        for _ in range(5): c=np.linalg.lstsq(A*w[:,None],p[m][:,2]*w,rcond=None)[0];e=A@c-p[m][:,2];w=1/(1+(e/.015)**2)
        fl.append(c)
fl=np.array(fl);print('floor pitch/roll deg med',np.degrees(np.median(fl[:,:2],0)).round(3),'iqr',np.degrees(np.percentile(fl[:,:2],[25,75],axis=0)).round(3).tolist(),'z0',np.median(fl[:,2]).round(4),len(fl))
tilt=np.median(fl,0); np.save(S+'/tilt.npy',tilt)
res=.05; lo=X[:,:2].min(0)-15; lo=np.floor(lo/res)*res; hi=X[:,:2].max(0)+15; sz=np.ceil((hi-lo)/res).astype(int)
hit=np.zeros(sz[::-1],np.int32);free=np.zeros_like(hit); nb=720
for i in range(N):
    p=pts[off[i]:off[i+1]]; h=p[:,2]-p[:,:2]@tilt[:2]-tilt[2]; r=np.hypot(p[:,0],p[:,1]); m=(h>.20)&(h<.36)&(r<12)&~((abs(p[:,0])<.37)&(abs(p[:,1])<.34)); q=p[m,:2]; r=r[m]
    if len(q)<20: continue
    b=((np.arctan2(q[:,1],q[:,0])+np.pi)/(2*np.pi)*nb).astype(int)%nb; mn=np.full(nb,np.inf); np.minimum.at(mn,b,r); ok=np.isfinite(mn)
    g=np.unique(np.floor((ap(X[i],q)-lo)/res).astype(int),axis=0); hit[g[:,1],g[:,0]]+=1
    a=(np.arange(nb+1))/nb*2*np.pi-np.pi; rr=np.where(ok,np.maximum(mn-.06,0),0); poly=np.empty((2*nb,2)); poly[0::2]=np.c_[rr*np.cos(a[:-1]),rr*np.sin(a[:-1])];poly[1::2]=np.c_[rr*np.cos(a[1:]),rr*np.sin(a[1:])]
    G=(ap(X[i],poly)-lo)/res-.5; l=np.floor(G.min(0)).astype(int)-1;u=np.ceil(G.max(0)).astype(int)+2;k=np.zeros((u-l)[::-1],np.uint8); cv2.fillPoly(k,[np.round((G-l)*16).astype(np.int32)],1,shift=4)
    free[l[1]:u[1],l[0]:u[0]]+=k
occ=(hit>=2)&(hit>.3*(hit+free)); fr=(free>=2)&~occ
# drop occupied specks not next to known space / single cells
c,lab,st,_=cv2.connectedComponentsWithStats(occ.astype(np.uint8),connectivity=8); occ&=st[lab,4]>=3
# keep free area connected to the drive
c,lab=cv2.connectedComponents(fr.astype(np.uint8),connectivity=4); g=np.floor((X[:,:2]-lo)/res).astype(int); ids=np.unique(lab[g[:,1],g[:,0]]); ids=ids[ids>0]; big=max(ids,key=lambda v:(lab==v).sum()); reach=lab==big
print('drive poses in main free area',(lab[g[:,1],g[:,0]]==big).mean().round(4),'other',len(ids)-1)
fr=reach
img=np.full(hit.shape,205,np.uint8);img[fr]=254;img[occ]=0
ys,xs=np.where(img!=205);y0,y1,x0,x1=ys.min(),ys.max()+1,xs.min(),xs.max()+1; img=img[y0:y1,x0:x1]; org=lo+np.array([x0,y0])*res
cv2.imwrite(O+'/floor.pgm',img[::-1]); open(O+'/floor.yaml','w').write(f'image: floor.pgm\nmode: trinary\nresolution: {res}\norigin: [{org[0]:.3f}, {org[1]:.3f}, 0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n')
big_=cv2.cvtColor(img[::-1],cv2.COLOR_GRAY2BGR); cv2.imwrite(O+'/floor.png',big_)
print('map',img.shape,'m',np.array(img.shape[::-1])*res,'free m2',(img==254).sum()*res**2)
np.savetxt(O+'/poses.csv',np.c_[t,X],delimiter=',',header='time,x,y,yaw',fmt='%.6f')
# 3D cloud
v=.03; keys=[];xyz=[]
for i in range(N):
    p=pts[off[i]:off[i+1]].astype(float); h=p[:,2]-p[:,:2]@tilt[:2]-tilt[2]; m=(np.hypot(p[:,0],p[:,1])<12)&(h>-.1)&(h<4.5); q=np.c_[ap(X[i],p[m,:2]),h[m]]
    k=np.floor((q-[lo[0],lo[1],-1])/v).astype(np.int64); k=(k[:,0]*20000+k[:,1])*1000+k[:,2]; u,ix=np.unique(k,return_index=True); keys.append(u);xyz.append(q[ix].astype('f4'))
keys=np.concatenate(keys);xyz=np.vstack(xyz); o=np.argsort(keys,kind='stable');keys=keys[o];xyz=xyz[o]; st=np.r_[0,np.flatnonzero(np.diff(keys))+1]; ct=np.diff(np.r_[st,len(keys)]); M=np.add.reduceat(xyz.astype(float),st,axis=0)/ct[:,None]; M=M[ct>=3].astype('<f4')
with open(O+'/floor.ply','wb') as f: f.write(f'ply\nformat binary_little_endian 1.0\nelement vertex {len(M)}\nproperty float x\nproperty float y\nproperty float z\nend_header\n'.encode()); M.tofile(f)
hh=np.histogram(M[:,2],np.arange(-.1,4.5,.1));print('cloud',len(M),'z hist',dict(zip(hh[1].round(1).tolist(),hh[0].tolist())))
# wall repeatability between separate visits
from scipy.spatial import cKDTree
z2=np.load(S+'/r2.npz')['ij'];d=[]
for i,j in z2:
    a,b=[ap(X[k],p[(p[:,2]>.5)&(p[:,2]<2)&(np.hypot(p[:,0],p[:,1])<8)][:,:2]) if False else (lambda p:np.c_[ap(X[k],p[:,:2]),p[:,2]])((lambda p:p[(p[:,2]>.5)&(p[:,2]<2)&(np.hypot(p[:,0],p[:,1])<8)])(pts[off[k]:off[k+1]])) for k in(i,j)]
    q=cKDTree(a).query(b)[0]; d.append(q[q<.5])
d=np.concatenate(d);print('cloud-to-cloud between visits p50/90',np.percentile(d,[50,90]).round(3))
