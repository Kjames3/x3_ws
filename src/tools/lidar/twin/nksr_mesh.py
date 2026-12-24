"""Surface from lidar points with NKSR (github.com/nv-tlabs/NKSR), in the conda env nksr:
python nksr_mesh.py POINTS.npz OUT.npz [voxel_m] [chunk_m]. Then: build_twin.py ... --surface OUT.npz"""
import sys, time, numpy as np, torch, nksr
z = np.load(sys.argv[1]); v = float(sys.argv[3]) if len(sys.argv) > 3 else .05; chunk = float(sys.argv[4]) if len(sys.argv) > 4 else 8.
k = .1/v; dev = torch.device('cuda:0'); t = time.time()
r = nksr.Reconstructor(dev); r.chunk_tmp_device = torch.device('cpu')
p, s = (torch.from_numpy(z[a]*k).float() for a in 'ps')
if len(sys.argv) > 5:                                   # quick test on part of the floor: x0,x1
    a, b = (float(q)*k for q in sys.argv[5].split(',')); m = (p[:,0] > a) & (p[:,0] < b); p, s = p[m], s[m]
print(len(p), 'points', flush=True)
import open3d as o3d                                   # NKSR's own normal estimate crashes on chunks with few points
c = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(p.numpy().astype(float))); c.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(.12*k, 40))
n = torch.from_numpy(np.asarray(c.normals)).float(); d = s - p; n *= torch.where((n*d).sum(1) < 0, -1., 1.)[:, None]
ok = (n*d).sum(1)/d.norm(dim=1) > np.cos(np.radians(87)); p, n = p[ok], n[ok]; print(len(p), 'with normals', round(time.time()-t), 's', flush=True)
f = r.reconstruct(p.to(dev), normal=n.to(dev), chunk_size=chunk*k)
f.to_('cpu'); r.network.to('cpu'); torch.cuda.empty_cache()
m = f.extract_dual_mesh(mise_iter=0, max_points=2**22)
V, F = m.v.cpu().numpy()/k, m.f.cpu().numpy(); np.savez(sys.argv[2], V=V.astype('f4'), F=F.astype('i4')); print(len(F), 'triangles,', round(time.time()-t), 's, GPU peak GB', torch.cuda.max_memory_allocated()/1e9)
