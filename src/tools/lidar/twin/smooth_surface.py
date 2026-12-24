"""Smooth wall and ceiling surface for build_twin.py.

1. Every 5 cm cell near a solid cell keeps the weighted mean of its lidar points and, with its
   neighbours, the direction the surface faces: one small flat patch per cell.
2. Around the patches, each grid point gets the blended signed distance to the patches that face
   the same way. Opposite faces of a thin wall are never blended.
3. The zero level of that distance is the surface (marching cubes), thinned to MAX_ERR.

Cells whose neighbourhood is not flat (railings, legs, plants) get no patch. build_twin.py keeps
those as blocks, because smoothing would erase them.
"""
import numpy as np
import torch
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkImageData, vtkPolyData
from vtkmodules.vtkFiltersCore import vtkDecimatePro, vtkFlyingEdges3D

H = .05                 # cell size, metres
SIGMA = .05             # blending distance
MAX_ERR = .004          # surface may move this much when triangles are thinned out
EDGE = 3.               # patches needed around a spot: about 6 inside a wall, 3 at its edge
FLOOR_LAYERS = 2        # extra layers below the first cell, so walls reach the floor


def neighbours(r, dev):
    a = torch.arange(-r, r + 1, device=dev)
    return torch.stack(torch.meshgrid(a, a, a, indexing='ij'), -1).reshape(-1, 3)          # y, x, z


class Patches:
    def __init__(self, near, lo, z0, dev):
        """near: bool (ny, nx, nz) of 5 cm cells worth describing."""
        self.shape, self.dev = near.shape, dev
        self.lo = torch.tensor([lo[0], lo[1], z0], dtype=torch.float32, device=dev)
        flat = np.flatnonzero(near)
        self.cells = torch.from_numpy(np.stack(np.unravel_index(flat, near.shape), 1)).to(dev)
        self.index = torch.full((near.size,), -1, dtype=torch.int32, device=dev)
        self.index[torch.from_numpy(flat).to(dev)] = torch.arange(len(flat), dtype=torch.int32, device=dev)
        n = len(flat)
        self.w, self.p = torch.zeros(n, device=dev), torch.zeros(n, 3, device=dev)
        self.pp, self.view = torch.zeros(n, 6, device=dev), torch.zeros(n, 3, device=dev)

    def find(self, k):
        ok = ((k >= 0) & (k < torch.tensor(self.shape, device=self.dev))).all(-1)
        k = k.clamp_min(0)
        f = (k[..., 0] * self.shape[1] + k[..., 1]) * self.shape[2] + k[..., 2]
        return torch.where(ok, self.index[torch.where(ok, f, 0)].long(), -1)

    def add(self, w, o):
        """Points and lidar position (building frame) of one keyframe."""
        W = torch.tensor(w, dtype=torch.float32, device=self.dev)
        O = torch.tensor(o, dtype=torch.float32, device=self.dev)
        g = (W - self.lo) / H
        k = torch.floor(g).long()
        i = self.find(k[:, [1, 0, 2]])
        ok = i >= 0
        i, q = i[ok], (g[ok] - k[ok] - .5) * H                  # offset from the cell centre
        d = O - W[ok]
        r = d.norm(dim=1)
        wt = 1 / (1 + (r / 4) ** 2)                             # far returns carry more heading error
        self.w.index_add_(0, i, wt)
        self.p.index_add_(0, i, q * wt[:, None])
        self.pp.index_add_(0, i, torch.stack([q[:, 0] ** 2, q[:, 1] ** 2, q[:, 2] ** 2, q[:, 0] * q[:, 1], q[:, 0] * q[:, 2], q[:, 1] * q[:, 2]], 1) * wt[:, None])
        self.view.index_add_(0, i, d / r[:, None] * wt[:, None])

    def fit(self, radius=2, noise=.045, flatness=2.5, least=.2):
        """Normal, centre and validity of every cell's patch."""
        nb = neighbours(radius, self.dev)
        off = nb[:, [1, 0, 2]].float() * H
        N, good = torch.zeros_like(self.p), torch.zeros(len(self.w), dtype=torch.bool, device=self.dev)
        view = torch.nn.functional.normalize(self.view, dim=1)
        for a in range(0, len(self.w), 200000):
            c = self.cells[a:a + 200000]
            j = self.find(c[:, None] + nb)
            # cells seen from the other side belong to another face
            use = (j >= 0) & ((view[j.clamp_min(0)] * view[a:a + 200000, None]).sum(-1) > -.2)
            w = torch.where(use, self.w[j.clamp_min(0)], 0.)
            p, pp = self.p[j.clamp_min(0)], self.pp[j.clamp_min(0)] * (use[..., None])
            p = p * use[..., None]
            W = w.sum(1).clamp_min(1e-6)
            m = (p + off * w[..., None]).sum(1) / W[:, None]
            C = torch.empty(len(c), 3, 3, device=self.dev)
            for s, (x, y) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))):
                v = (pp[..., s] + p[..., x] * off[:, y] + p[..., y] * off[:, x] + w * off[:, x] * off[:, y]).sum(1) / W - m[:, x] * m[:, y]
                C[:, x, y] = C[:, y, x] = v
            e, V = (v.to(self.dev) for v in torch.linalg.eigh(C.double().cpu()))        # CUDA wants 0.5 MB per 3x3 matrix
            n = V[:, :, 0].float()
            n = n * torch.where((n * self.view[a:a + 200000]).sum(1) < 0, -1., 1.)[:, None]
            N[a:a + 200000] = n
            good[a:a + 200000] = (self.w[a:a + 200000] > least) & (e[:, 0] < noise ** 2) & (e[:, 1] > flatness * e[:, 0]) & (e[:, 1] > (.02) ** 2)
        zc = (self.cells[:, 2].float() + .5) * H + self.lo[2]
        good &= ~((N[:, 2] > .7) & (zc < .13))                  # floor returns
        self.N, self.good = N, good
        self.C = self.p / self.w.clamp_min(1e-6)[:, None]
        return good

    def field(self, near):
        """Signed distance at cell centres (positive in the room) for cells in `near`; NaN where no patch is close."""
        out = np.full(self.shape, np.nan, np.float32)
        nb = neighbours(2, self.dev)
        off = nb[:, [1, 0, 2]].float() * H
        cells = torch.from_numpy(np.stack(np.nonzero(near), 1))
        for a in range(0, len(cells), 200000):
            c = cells[a:a + 200000].to(self.dev)
            j = self.find(c[:, None] + nb)
            use = (j >= 0) & self.good[j.clamp_min(0)]
            j = j.clamp_min(0)
            d = off + self.C[j]                                 # from this grid point to the patch centre
            n = self.N[j]
            w = torch.where(use, torch.exp(-(d ** 2).sum(-1) / (2 * SIGMA ** 2)) * self.w[j].clamp_max(20.), 0.)
            ref = n[torch.arange(len(c), device=self.dev), w.argmax(1)]
            w = w * ((n * ref[:, None]).sum(-1) > .3)
            W = w.sum(1)
            f = -((d * n).sum(-1) * w).sum(1) / W.clamp_min(1e-9)
            f[(W < .15)] = float('nan')
            dn = (d * n).sum(-1)                                # patches around this spot, ignoring height above them
            around = (torch.exp(-((d ** 2).sum(-1) - dn ** 2) / (2 * SIGMA ** 2)) * (w > 0) * (dn.abs() < .08)).sum(1)
            f[around < EDGE] = float('nan')                     # do not run on past the edge of an object
            k = c.cpu().numpy()
            out[k[:, 0], k[:, 1], k[:, 2]] = f.cpu().numpy()
        return out


def polydata(V, F):
    pd, p, c = vtkPolyData(), vtkPoints(), vtkCellArray()
    p.SetData(numpy_to_vtk(V.astype(np.float64), deep=True))
    c.SetCells(len(F), numpy_to_vtkIdTypeArray(np.c_[np.full(len(F), 3), F].astype(np.int64).ravel(), deep=True))
    pd.SetPoints(p)
    pd.SetPolys(c)
    return pd


def arrays(pd):
    if not pd.GetNumberOfPolys():
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    return vtk_to_numpy(pd.GetPoints().GetData()).astype(float), vtk_to_numpy(pd.GetPolys().GetData()).reshape(-1, 4)[:, 1:]


def contour(f):
    """Zero surface of a block of the field, only where all 8 corners are known. Units: cells (y, x, z)."""
    known = np.isfinite(f)
    cell = known[:-1, :-1, :-1].copy()
    for dy in (0, 1):
        for dx in (0, 1):
            for dz in (0, 1):
                cell &= known[dy:f.shape[0] - 1 + dy, dx:f.shape[1] - 1 + dx, dz:f.shape[2] - 1 + dz]
    if not cell.any():
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    im = vtkImageData()
    im.SetDimensions(f.shape[2], f.shape[1], f.shape[0])
    im.GetPointData().SetScalars(numpy_to_vtk(np.where(known, f, 1.).ravel(), deep=True))
    fe = vtkFlyingEdges3D()
    fe.SetInputData(im)
    fe.SetValue(0, 0.)
    fe.ComputeNormalsOff()
    fe.ComputeGradientsOff()
    fe.Update()
    V, F = arrays(fe.GetOutput())
    if not len(F):
        return V, F
    k = np.floor(V[F].mean(1)).astype(int)                      # z, x, y
    k = np.minimum(k, np.array(cell.shape)[[2, 1, 0]] - 1)
    F = F[cell[k[:, 2], k[:, 1], k[:, 0]]]
    return V[:, [2, 1, 0]], F[:, ::-1]                          # -> y, x, z; wound to face the room in x, y, z (PhysX ignores back faces)


def thin(V, F, reduce=.95):
    """Fewer triangles on flat parts. The outline stays, so neighbouring pieces still meet."""
    d = vtkDecimatePro()
    d.SetInputData(polydata(V, F))
    d.SetTargetReduction(reduce)
    d.PreserveTopologyOn()
    d.SplittingOff()
    d.BoundaryVertexDeletionOff()
    d.SetErrorIsAbsolute(1)
    d.SetAbsoluteError(MAX_ERR)
    d.SetMaximumError(1.)
    d.Update()
    V, F = arrays(d.GetOutput())
    u, inv = np.unique(F, return_inverse=True)
    return V[u], inv.reshape(-1, 3)


def build(solid, hits, swept, frames, lo, z0, tile, dev, through=None, flat=True, ready=None, reach=.03):
    """Mesh pieces of the smooth surface and the solid cells it accounts for.

    solid, hits: (ny, nx, nz) at 5 x 5 x 10 cm. frames(): yields (points, lidar position).
    flat: snap to planes (planes.py). through: cells that many rays went through, never filled.
    ready: surface from nksr_mesh.py to use instead of the blended patches (mesh_pieces.py).
    Returns {(ty, tx): (V metres, F)}, a bool array like solid, and the planes found.
    """
    from scipy import ndimage
    assert solid.shape[2] * 2 * H < 10
    up = lambda a: np.concatenate([np.zeros((*a.shape[:2], FLOOR_LAYERS), bool), np.repeat(a, 2, 2)], 2)
    box = np.ones((3, 3, 3), bool)
    near = up(ndimage.binary_dilation(solid, box) & hits & ~swept[:, :, None])
    base = z0 - FLOOR_LAYERS * H
    P = Patches(near, lo, base, dev)
    for w, o in frames():
        P.add(w, o)
    good = P.fit()
    print(f'patches: {int(good.sum())} of {len(good)} cells are locally flat', flush=True)
    snap, info = None, None
    if flat:
        import planes
        i = torch.nonzero(good)[:, 0]
        o = (P.cells[i][:, [1, 0, 2]].float() + .5) * H + P.lo
        C, N = (o + P.C[i]).cpu().numpy().astype(float), P.N[i].cpu().numpy().astype(float)
        pl, lab = planes.find(C, N, dev)
        print(f'planes: {len(pl)}, holding {(lab >= 0).mean():.0%} of the flat cells', flush=True)
        info = dict(planes=pl, label=lab, centre=C, normal=N)
        on = torch.from_numpy(lab >= 0).to(dev)                 # patches move onto their plane, then blend as usual
        q = torch.tensor(pl[lab[lab >= 0]], device=dev)
        c = torch.tensor(C[lab >= 0], device=dev)
        c = c + q[:, :3] * (q[:, 3] - (q[:, :3] * c).sum(1))[:, None]
        P.C[i[on]] = (c - o[on]).float()
        P.N[i[on]] = q[:, :3].float()
        full = np.full(len(good), -1, np.int32)
        full[i.cpu().numpy()] = lab
        snap = planes.Snapper(pl, full, P.find, lo, base, dev)
    if ready is not None:
        import mesh_pieces
        out, covered = mesh_pieces.build(ready, solid, snap, info, lo, z0, H, 2 * H, tile, reach)
        return out, covered, info
    f = P.field(ndimage.binary_dilation(up(solid), box, iterations=2))
    if flat and through is not None:
        shut = lambda a: np.concatenate([np.zeros((*a.shape[:2], FLOOR_LAYERS), bool), np.repeat(a, 2, 2)], 2)
        print(f'grid points added in gaps: {planes.fill(f, pl, lab, C, shut(through | swept[:, :, None]), lo, base)}', flush=True)
    if dev != 'cpu':
        torch.cuda.empty_cache()
    foot = ndimage.binary_dilation(solid[:, :, 0], np.ones((5, 5), bool))
    L = FLOOR_LAYERS
    low = f[:, :, L].copy()
    for k in (L + 1, L + 2, L + 3):
        low = np.where(np.isfinite(low), low, f[:, :, k])
    for k in range(L + 3):
        f[:, :, k] = np.where(np.isfinite(f[:, :, k]), f[:, :, k], np.where(foot, low, np.nan))
    hit = np.zeros((*solid.shape[:2], solid.shape[2] + 1), bool)
    out, raw = {}, 0
    for y in range(0, solid.shape[0], tile):
        for x in range(0, solid.shape[1], tile):
            V, F = contour(f[y:y + tile + 1, x:x + tile + 1])
            if not len(F):
                continue
            raw += len(F)
            c = V[F].mean(1) + [y, x, 0] + .5                    # cell units, field sits at cell centres
            hit[np.minimum(c[:, 0].astype(int), hit.shape[0] - 1), np.minimum(c[:, 1].astype(int), hit.shape[1] - 1), np.maximum((c[:, 2] - L) / 2, 0).astype(int)] = True
            V = np.c_[(V[:, 1] + x + .5) * H + lo[0], (V[:, 0] + y + .5) * H + lo[1], (V[:, 2] + .5) * H + base]
            out[y // tile, x // tile] = V, F
    covered = ndimage.binary_dilation(hit)[:, :, :-1]
    print(f'smooth surface: {raw} triangles before thinning', flush=True)
    if snap is not None:
        print('surface points on 0, 1, 2, 3 planes:', planes.snap_mesh(out, snap).tolist(), flush=True)
    return out, covered, info
