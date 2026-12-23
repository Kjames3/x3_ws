"""Step 4: find places the lidar saw below floor level (open drops, stairs) and draw solid
barriers in front of them. The planner has allow_unknown on, so marking them unknown is not enough.
Check the barriers in person: the robot has no cliff detection.

python3 seal_drops.py WORK_DIR OUT_DIR   (once, after each render_map.py)
"""
import sys,re,os,shutil,numpy as np,cv2
S,O=sys.argv[1:3]; z=np.load(S+'/kf.npz');X=np.load(S+'/X.npy');off=np.r_[0,np.cumsum(z['n'])];pts=z['p'];N=len(X)
img=cv2.imread(O+'/floor.pgm',0)[::-1].copy(); org=np.array([float(v) for v in re.search(r'origin: \[(.*?), (.*?),',open(O+'/floor.yaml').read()).groups()]); res=.05
fl=np.zeros(img.shape,np.int32);dn=np.zeros_like(fl); tilt=np.load(S+'/tilt.npy')
allz=[]
for i in range(N):
    p=pts[off[i]:off[i+1]]; h=p[:,2]-p[:,0]*tilt[0]-p[:,1]*tilt[1]-tilt[2]; r=np.hypot(p[:,0],p[:,1]); c,s=np.cos(X[i,2]),np.sin(X[i,2])
    for m,G in(((abs(h)<.04+.012*r)&(r<14),fl),((h<-.35-.02*r),dn)):
        q=p[m];xy=np.c_[c*q[:,0]-s*q[:,1],s*q[:,0]+c*q[:,1]]+X[i,:2]; g=np.floor((xy-org)/res).astype(int); ok=((g>=0)&(g<img.shape[::-1])).all(1); g=np.unique(g[ok],axis=0); G[g[:,1],g[:,0]]+=1
        if G is dn: allz.append(h[m])
allz=np.concatenate(allz);print('below-floor returns',len(allz),np.percentile(allz,[5,50,95]).round(2))
k=lambda r:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
# where a downward ray crosses floor height from the sensor: direct proof of a hole
cross=np.zeros_like(fl)
for i in range(N):
    p=pts[off[i]:off[i+1]]; h=p[:,2]-p[:,0]*tilt[0]-p[:,1]*tilt[1]-tilt[2]; r=np.hypot(p[:,0],p[:,1]); m=h<-.35-.02*r; q=p[m]; f=(.273/(.273-h[m]))[:,None]
    c,s=np.cos(X[i,2]),np.sin(X[i,2])
    for ff in (f,f+(1-f)*.15): 
        u=q[:,:2]*ff; xy=np.c_[c*u[:,0]-s*u[:,1],s*u[:,0]+c*u[:,1]]+X[i,:2]; g=np.floor((xy-org)/res).astype(int); ok=((g>=0)&(g<img.shape[::-1])).all(1); g=np.unique(g[ok],axis=0); cross[g[:,1],g[:,0]]+=1
np.savez_compressed(S+'/void.npz',fl=fl,dn=dn,cross=cross)
free=img==254; floor=cv2.morphologyEx((fl>=2).astype(np.uint8),cv2.MORPH_CLOSE,k(6))>0
v=cv2.cvtColor(img,cv2.COLOR_GRAY2BGR); v[free&floor]=(200,255,200); v[free&~floor]=(120,220,255); v[(cross>=2)]=(0,0,255)
g=np.floor((X[:,:2]-org)/res).astype(int); v[g[:,1],g[:,0]]=(255,0,0); print('drive poses on floor-evidence',floor[g[:,1],g[:,0]].mean(),'on crossing',(cross[g[:,1],g[:,0]]>=2).mean()); cv2.imwrite(O+'/floor_vs_drops.png',v[::-1])
raw=O+'/floor_raw.pgm'
import os
shutil.move(O+'/floor.pgm',raw)
img=cv2.imread(raw,0)[::-1].copy(); org=np.array([float(v) for v in re.search(r'origin: \[(.*?), (.*?),',open(O+'/floor.yaml').read()).groups()]);res=.05
V=np.load(S+'/void.npz');X=np.load(S+'/X.npy'); k=lambda r:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1)); g=np.floor((X[:,:2]-org)/res).astype(int)
floor=cv2.morphologyEx((V['fl']>=2).astype(np.uint8),cv2.MORPH_CLOSE,k(6))>0; hole=V['cross']>=2
f=(img==254)&floor; c,lab=cv2.connectedComponents(f.astype(np.uint8),connectivity=4); ids=np.unique(lab[g[:,1],g[:,0]]);ids=ids[ids>0]; main=max(ids,key=lambda v:(lab==v).sum()); f=lab==main
out=img.copy(); bad=(img==254)&~f; ring=cv2.dilate(f.astype(np.uint8),np.ones((5,5)))>0
out[bad]=205; seal=bad&ring; out[seal]=0
# big void next to unknown: also seal floor edge facing unknown cells within 1.5 m of a hole
nh=cv2.dilate(cv2.morphologyEx(hole.astype(np.uint8),cv2.MORPH_OPEN,np.ones((2,2))),k(30))>0; s2=(out==205)&ring&nh; out[s2]=0
pth=np.zeros(out.shape,np.uint8); cv2.polylines(pth,[g.astype(np.int32)[:,None]],False,1,1); pth=cv2.dilate(pth,k(5))>0; print('ghost cells cleared on the driven path',(pth&(out==0)).sum(),'of them barrier',(pth&(seal|s2)).sum()); out[pth]=254
def reach(m): 
    c,l=cv2.connectedComponents(m.astype(np.uint8),connectivity=4); i=np.unique(l[g[:,1],g[:,0]]); return np.isin(l,i[i>0])
H=cv2.morphologyEx(hole.astype(np.uint8),cv2.MORPH_OPEN,np.ones((2,2)))>0
for nm,M in(('raw',img),('sealed',out)):
    R=reach(M!=0); D=cv2.distanceTransform((M!=0).astype(np.uint8),cv2.DIST_L2,5)*res; Rr=reach((D>.15)&(M!=0)); Rw=reach((D>.29)&(M!=0)); print(nm,'hole cells reachable: any gap',(R&H).sum(),'| 0.30 m wide',(Rr&H).sum(),'| robot width 0.58 m',(Rw&H).sum(),'| of',H.sum(),'| drive poses blocked',(M[g[:,1],g[:,0]]==0).sum(),'drive clearance min',D[g[:,1],g[:,0]].min().round(2))
print('barrier cells',seal.sum()+s2.sum(),'free m2',(out==254).sum()*res**2)
cv2.imwrite(O+'/floor.pgm',out[::-1]); v=cv2.cvtColor(out,cv2.COLOR_GRAY2BGR); cv2.imwrite(O+'/floor.png',v[::-1]); v[seal|s2]=(0,0,255); v=cv2.dilate(v,np.ones((1,1))); cv2.imwrite(O+'/floor_barriers.png',v[::-1])
