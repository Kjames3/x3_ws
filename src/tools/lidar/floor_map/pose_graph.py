"""Step 2: planar pose graph from keyframes.npz: scan matching, loop closure, held-out loop check.

python3 pose_graph.py WORK_DIR scale   print the wheel-odometry scale and direction error, then stop
python3 pose_graph.py WORK_DIR         solve; writes X.npy, r2.npz and cmp.png
"""
import os; os.environ['OMP_NUM_THREADS']='1'; os.environ['OPENBLAS_NUM_THREADS']='1'
import sys,time,numpy as np
from multiprocessing import Pool
from scipy.spatial import cKDTree
import scipy.sparse as sp, scipy.sparse.linalg as sl
S=sys.argv[1]; MODE=sys.argv[2] if len(sys.argv)>2 else 'solve'; z=np.load(S+'/kf.npz'); P=z['pose']; n=z['n']; off=np.r_[0,np.cumsum(n)]; pts=z['p']; N=len(P)
wrap=lambda a:(a+np.pi)%(2*np.pi)-np.pi
def rel(a,b):  # pose of b in a
    d=b[...,:2]-a[...,:2];c,s=np.cos(a[...,2]),np.sin(a[...,2])
    return np.stack([c*d[...,0]+s*d[...,1],-s*d[...,0]+c*d[...,1],wrap(b[...,2]-a[...,2])],-1)
def ap(T,p):
    c,s=np.cos(T[2]),np.sin(T[2]); return p@np.array([[c,s],[-s,c]])+T[:2]
def walls(i):
    p=pts[off[i]:off[i+1]]; return p[(p[:,2]>.35)&(p[:,2]<2.3)&(np.hypot(p[:,0],p[:,1])<22)]
def sub(i,h=4):
    a=[]
    for j in range(max(0,i-h),min(N,i+h+1)):
        w=W[j]; a.append(np.c_[ap(rel(P[i],P[j]),w[:,:2]),w[:,2]])
    q=np.vstack(a).astype(float); k=np.floor(q[:,:2]/.05).astype(np.int64)
    _,inv,c=np.unique(k[:,0]*100000+k[:,1],return_inverse=True,return_counts=True); inv=inv.ravel()
    h=np.zeros((len(c),8),bool); h[inv,np.clip(((q[:,2]-.35)/.25).astype(int),0,7)]=1
    m=h.sum(1)>=3; q=np.c_[np.bincount(inv,q[:,0])/c,np.bincount(inv,q[:,1])/c][m]
    t=cKDTree(q); d,nn=t.query(q,k=10); g=q[nn]-q[nn].mean(1,keepdims=True); C=np.einsum('nki,nkj->nij',g,g)
    w,v=np.linalg.eigh(C); ok=(w[:,0]<.1*w[:,1])&(d[:,-1]<.6)
    return q[ok],v[ok][:,:,0]
def subn(i): return sub(i,1)
def icp(i,j,T,rs):   # pose of j in i, point to line
    q,nq=SB[i]; p,np_=SB[j]; tr=TR[i]; T=np.array(T,float)
    if len(p)>5000: s=np.random.default_rng(j).choice(len(p),5000,replace=False); p,np_=p[s],np_[s]
    for r in rs:
        for _ in range(6):
            x=ap(T,p); d,k=tr.query(x,distance_upper_bound=r); m=np.isfinite(d)
            if m.sum()<150: return None
            c,s=np.cos(T[2]),np.sin(T[2]); nr=np_[m]@np.array([[c,s],[-s,c]]); nn=nq[k[m]]
            good=abs((nr*nn).sum(1))>.85; xm=x[m][good]; nn=nn[good]; e=((q[k[m]][good]-xm)*nn).sum(1)
            if len(e)<150: return None
            a=xm-T[:2]; J=np.c_[nn,-nn[:,0]*a[:,1]+nn[:,1]*a[:,0]]; w=1/(1+(e/.04)**2)
            H=(J.T*w)@J; dx=np.linalg.solve(H+np.eye(3)*1e-2*len(e)*.01,(J.T*w)@e); T+=dx
            if abs(dx).max()<2e-4: break
    # overlap: of j's points that fall in i's observed range, fraction explained
    x=ap(T,p); d,_=tr.query(x); near=d<1.0
    return T,H,(d<.08).mean(),(d<.08).sum()/max(near.sum(),1),np.sqrt((w*e*e).sum()/w.sum())
def seq(a):
    i,j=a; T0=rel(P[i],P[j]); r=icp(i,j,T0,[.3,.15])
    return None if r is None else (i,j,*r,T0)
def loop(a):
    i,j,T0=a; best=None
    R=np.hypot(*T0[:2])
    for dx in (-1,0,1):
        for dy in (-1,0,1):
            for dh in (-.035,0,.035):
                r=icp(i,j,T0+[dx*WIN,dy*WIN,dh],[.6])
                if r and (best is None or r[2]>best[2]): best=r
    if best is None: return None
    r=icp(i,j,best[0],[.25,.12]); return None if r is None else (i,j,*r,T0)
def solve(X,E,it=25):
    # E: i,j,T,Info(3x3 in frame i), robust flag
    I=np.array([e[0] for e in E]);J=np.array([e[1] for e in E]);T=np.array([e[2] for e in E]);L=np.array([np.linalg.cholesky(e[3]).T for e in E]);rb=np.array([e[4] for e in E])
    X=X.copy();M=len(E)
    for _ in range(it):
        r=rel(X[I],X[J])-T; r[:,2]=wrap(r[:,2]); c,s=np.cos(X[I,2]),np.sin(X[I,2]); d=X[J,:2]-X[I,:2]
        A=np.zeros((M,3,3));B=np.zeros((M,3,3)); B[:,0,0]=c;B[:,0,1]=s;B[:,1,0]=-s;B[:,1,1]=c;B[:,2,2]=1
        A=-B; A[:,0,2]=-s*d[:,0]+c*d[:,1];A[:,1,2]=-c*d[:,0]-s*d[:,1]
        lr=np.einsum('nij,nj->ni',L,r); chi=(lr**2).sum(1); w=np.where(rb,1/(1+chi/9),1); sw=np.sqrt(w)[:,None,None]
        LA=(L@A)*sw;LB=(L@B)*sw; row=np.repeat(np.arange(3*M),3)
        ci=(3*I[:,None,None]+np.arange(3)[None,None])+np.zeros((M,3,1),int); cj=(3*J[:,None,None]+np.arange(3)[None,None])+np.zeros((M,3,1),int)
        K=sp.csr_matrix((np.r_[LA.ravel(),LB.ravel()],(np.r_[row,row],np.r_[ci.ravel(),cj.ravel()])),(3*M,3*N)); 
        H=(K.T@K).tolil(); 
        for q in range(3): H[q,q]+=1e8
        dx=sl.spsolve(H.tocsc(),-K.T@(lr*np.sqrt(w)[:,None]).ravel()).reshape(-1,3); X+=dx
        if abs(dx).max()<1e-4: break
    return X,w,np.sqrt(chi)
def info(H,rms,k):  # correlated points: count only a small share
    return H/(.03**2)/k+np.diag([.5,.5,20.])
t0=time.time()
with Pool(30) as p: W=p.map(walls,range(N),16)
with Pool(30) as p: SB=p.map(sub,range(N),16)
TR=[cKDTree(a[0]) for a in SB]; print('submaps',np.median([len(a[0]) for a in SB]),min(len(a[0]) for a in SB),time.time()-t0,flush=True)
with Pool(30) as p: sq=[r for r in p.map(seq,[(i,i+g) for g in (3,8) for i in range(N-g)],16) if r]
sq=[r for r in sq if np.hypot(*(r[2]-r[7])[:2])<.25 and abs(wrap(r[2][2]-r[7][2]))<.06]
print('seq',len(sq),'fit p5/50',np.percentile([r[5] for r in sq],[5,50]),'corr med',np.median([np.hypot(*(r[2]-r[7])[:2]) for r in sq]),time.time()-t0,flush=True)
if MODE=='scale':
    with Pool(30) as p: SB=p.map(subn,range(N),16)
    TR=[cKDTree(a[0]) for a in SB]; print('narrow submaps',np.median([len(a[0]) for a in SB]))
    for gg in (4,8,14):
        with Pool(30) as p: R=[r for r in p.map(seq,[(i,i+gg) for i in range(N-gg)],16) if r]
        T0=np.array([r[7] for r in R]);T=np.array([r[2] for r in R]);f=np.array([r[4] for r in R]); 
        lam=np.array([np.linalg.eigvalsh(r[3][:2,:2])[0]/np.trace(r[3][:2,:2]) for r in R])
        st=(abs(T0[:,2])<.05)&(T0[:,0]>.2*gg)&(f>.5)
        for lo,hi in ((0,.08),(.08,.5)):
            m=st&(lam>=lo)&(lam<hi)
            if m.sum()>4: print('gap',gg,'lam',lo,hi,'n',m.sum(),'scale med',np.median(T[m,0]/T0[m,0]).round(4),'iqr',np.percentile(T[m,0]/T0[m,0],[25,75]).round(4),'angle deg',np.degrees(np.median((T[m,1]-T0[m,1])/T0[m,0])).round(3))
    sys.exit()
D=np.array([r[2]-r[7] for r in sq]);T0=np.array([r[7] for r in sq]);g=np.array([r[1]-r[0] for r in sq])
for gg in (3,8):
    m=g==gg; print('gap',gg,'corr mean',D[m].mean(0).round(4),'std',D[m].std(0).round(4),'median',np.median(D[m],0).round(4),'move mean',T0[m].mean(0).round(3))
E=[(i,i+1,rel(P[i],P[i+1]),np.diag([1/.012**2,1/.012**2,1/.004**2]),False) for i in range(N-1)]
E+=[(r[0],r[1],r[2],info(r[3],r[6],100),True) for r in sq]
X,_,_=solve(P,E); print('after seq: start-end',rel(X[0],X[-1]),'odom',rel(P[0],P[-1]),flush=True)
np.save(S+'/x_seq.npy',X); allL={}
for rnd,(rad,WIN) in enumerate([(3,1.2),(4,.6),(5,.4)]):
    t=cKDTree(X[:,:2]); C=[]
    for i in range(0,N,3):
        js=[j for j in t.query_ball_point(X[i,:2],rad) if i-j>50]
        # best per visit: split js into runs
        js.sort(); run=[]
        for a in js+[10**9]:
            if run and a-run[-1]>10:
                b=min(run,key=lambda q:np.hypot(*(X[q,:2]-X[i,:2]))); C.append((b,i,rel(X[b],X[i]))); run=[]
            run.append(a)
    with Pool(30) as p: R=[r for r in p.imap_unordered(loop,C,8) if r]
    G=[r for r in R if r[4]>.45 and r[5]>.72 and r[6]<.05]
    L=[(r[0],r[1],r[2],info(r[3],r[6],100),True) for r in G]
    X,w,chi=solve(X,E+L); wl=w[len(E):]
    print('round',rnd,'cand',len(C),'accepted',len(G),'down-weighted',(wl<.3).sum(),'start-end',rel(X[0],X[-1]).round(3),'max move',np.hypot(*(X-P)[:,:2].T).max().round(2),time.time()-t0,flush=True)
    np.savez(S+f'/r{rnd}.npz',X=X,ij=np.array([r[:2] for r in G]),w=wl,fit=np.array([r[4:7] for r in G]),cand=np.array([c[:2] for c in C]),T=np.array([r[2] for r in G]))
z=np.load(S+'/r2.npz'); ij=z['ij']; Tt=z['T']
X=z['X']; WIN=.3
with Pool(30) as p: R=[r for r in p.map(loop,[(i,j,rel(X[i],X[j])) for i,j in ij],4) if r]
L=[(r[0],r[1],r[2],info(r[3],r[6],100),True) for r in R]
# held-out: whole 60 m stretches of loops by later-keyframe index
J=np.array([l[1] for l in L]); blk=J//200; res=[]
for f in range(5):
    te=blk%5==f; X1,_,_=solve(P,E+[l for l,t in zip(L,te) if not t])
    for l,t in zip(L,te):
        if t: d=rel(X1[l[0]],X1[l[1]])-l[2]; res.append((np.hypot(d[0],d[1]),abs(np.degrees(wrap(d[2]))),l[1]))
res=np.array(res); print('held-out loops',len(res),'pos p50/90/max',np.percentile(res[:,0],[50,90,100]).round(3),'yaw deg',np.percentile(res[:,1],[50,90,100]).round(2))
X2,w,_=solve(P,E+L); d=np.array([rel(X2[l[0]],X2[l[1]])-l[2] for l in L]); print('all-in loop resid',np.percentile(np.hypot(d[:,0],d[:,1]),[50,90,100]).round(3)); np.save(S+'/X.npy',X2)
print('unlooped stretches (kf w/o loop within 40):',[int(k) for k in range(0,N,40) if not ((abs(ij-k)<40).any())])
g=np.load(S+'/r2.npz')['cand']; print('cand',len(g),'acc',len(ij))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig,ax=plt.subplots(1,2,figsize=(26,14))
for a,Y,nm in((ax[0],P,'odometry corrected'),(ax[1],X2,'with loop closure')):
    q=np.vstack([ap(Y[i],SB[i][0]) for i in range(0,N,3)]); a.plot(q[:,0],q[:,1],'k,',alpha=.4); a.plot(Y[:,0],Y[:,1],'r-',lw=.6); a.set_aspect('equal'); a.set_title(nm); a.plot(*Y[0,:2],'go');a.plot(*Y[-1,:2],'b^')
for i,j in ij: ax[1].plot(X2[[i,j],0],X2[[i,j],1],'c-',lw=.5)
plt.tight_layout(); plt.savefig(S+'/cmp.png',dpi=65); print('path m',np.hypot(*np.diff(X2[:,:2],axis=0).T).sum())
