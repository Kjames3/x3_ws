"""Flat walls and sharp corners for smooth_surface.py.

1. find(): the most common (direction, offset) among the lidar patches is a plane. Its connected
   parts bigger than MIN_AREA become planes of their own, so a long wall may bend a little.
2. Patches move onto their plane before the surface is blended (in smooth_surface.py).
3. fill(): small gaps in a plane are closed, unless lidar rays went through them.
4. snap_mesh(): surface points near two or three planes move onto the line or corner where those meet.
"""
import numpy as np
import torch
from scipy import ndimage

H = .05
TOL = .03               # patches this close to a plane belong to it
ANGLE = np.cos(np.radians(15))
MIN_AREA = .4           # m2
REACH = .045            # surface points move at most about this much
DEG = 3.                # direction bins of the search
OFF = .02               # offset bins, metres


def direction_bins():
    """Roughly even directions on the sphere, with the six axis directions included."""
    out = [[0, 0, 1], [0, 0, -1]]
    for el in np.radians(np.arange(-90 + DEG, 90, DEG)):
        n = max(4, int(round(360 / DEG * np.cos(el) / 4)) * 4)
        a = np.arange(n) * 2 * np.pi / n
        out += np.c_[np.cos(el) * np.cos(a), np.cos(el) * np.sin(a), np.full(n, np.sin(el))].tolist()
    return np.array(out, np.float32)


def frame(n):
    """Two directions along the plane: level and up for a wall."""
    u = np.cross([0, 0, 1], n) if abs(n[2]) < .9 else np.array([1., 0, 0]) - n[0] * n
    u /= np.linalg.norm(u)
    return u, np.cross(n, u)


def lsq(p):
    c = p.mean(0)
    _, V = np.linalg.eigh(np.cov((p - c).T))
    return V[:, 0], c


def find(C, N, dev):
    """C, N: patch centres and directions (n, 3). Returns (planes (k, 4): n, d with n.p = d, label per patch)."""
    B = direction_bins()
    Bt = torch.tensor(B, device=dev)
    Ct, Nt = torch.tensor(C, dtype=torch.float32, device=dev), torch.tensor(N, dtype=torch.float32, device=dev)
    b = torch.empty(len(C), dtype=torch.long, device=dev)
    for a in range(0, len(C), 100000):
        b[a:a + 100000] = (Nt[a:a + 100000] @ Bt.T).argmax(1)
    span = float(np.abs(C).max() * 2 + 1)
    no = int(2 * span / OFF)
    key = b * no + ((Ct * Bt[b]).sum(1) / OFF + no / 2).long()
    count = torch.bincount(key, minlength=len(B) * no).cpu().numpy()
    key = key.cpu().numpy()
    label = np.full(len(C), -1, np.int32)
    free = np.ones(len(C), bool)
    least = int(MIN_AREA / H ** 2)
    planes, idx = [], np.arange(len(C))
    while True:
        k = int(count.argmax())
        if count[k] < least // 4:
            break
        n, d = B[k // no].astype(float), (k % no - no / 2 + .5) * OFF
        # refine on everything free that agrees; the search bin is coarse
        ok = False
        for tol in (.05, TOL, TOL):
            near = (abs(Ct @ torch.tensor(n, dtype=torch.float32, device=dev) - d) < tol) & (Nt @ torch.tensor(n, dtype=torch.float32, device=dev) > ANGLE)
            i = idx[near.cpu().numpy() & free[idx]]
            if len(i) < least // 2:
                break
            # follow the densest part of a long plane, not the average of far-apart walls
            u, v = frame(n)
            q = np.floor(np.c_[C[i] @ u, C[i] @ v] / 1.).astype(int)
            q -= q.min(0)
            g = np.bincount(q[:, 0] * (q[:, 1].max() + 1) + q[:, 1])
            top = g.argmax()
            c = np.array([top // (q[:, 1].max() + 1), top % (q[:, 1].max() + 1)])
            w = np.hypot(*(q - c).T) < 6
            if w.sum() < least // 4:
                break
            m, c = lsq(C[i[w]])
            m = m if m @ n > 0 else -m
            if m @ n < .9:
                break
            n, d, ok = m, float(m @ c), True
        took = 0
        if ok and len(i) >= least // 2:
            near = (abs(Ct @ torch.tensor(n, dtype=torch.float32, device=dev) - d) < TOL) & (Nt @ torch.tensor(n, dtype=torch.float32, device=dev) > ANGLE)
            i = idx[near.cpu().numpy() & free[idx]]
        if ok and len(i) >= least:
            u, v = frame(n)
            q = np.floor(np.c_[C[i] @ u, C[i] @ v] / H).astype(int)
            q -= q.min(0) - 4
            g = np.zeros(q.max(0) + 5, bool)
            g[q[:, 0], q[:, 1]] = True
            lab, _ = ndimage.label(ndimage.binary_dilation(g, np.ones((3, 3)), iterations=2), np.ones((3, 3)))
            area = np.bincount(lab.ravel(), g.ravel())
            l = lab[q[:, 0], q[:, 1]]
            for r in np.unique(l):
                j = i[l == r]
                if area[r] < least:
                    continue
                m, c = lsq(C[j])
                m = m if m @ n > 0 else -m
                if m @ n < .97:
                    m, c = n, C[j].mean(0)
                j = j[abs((C[j] - c) @ m) < TOL]
                if len(j) < least:
                    continue
                label[j] = len(planes)
                planes.append([*m, float(m @ c)])
                free[j] = False
                np.subtract.at(count, key[j], 1)
                took += len(j)
        if not took:
            count[k] = 0
        elif free[idx].mean() < .7:                                 # keep only what is still free: faster
            keep = free[idx]
            idx = idx[keep]
            t = torch.from_numpy(keep).to(dev)
            Ct, Nt = Ct[t], Nt[t]
    planes = np.array(planes).reshape(-1, 4)
    absorb(planes, label, C, N)
    return planes, label


def absorb(planes, label, C, N, reach=REACH, close=3):
    """Bumpy patches inside a plane's outline and close to it join it."""
    left = np.flatnonzero(label < 0)
    order = np.argsort(label, kind='stable')
    start = np.searchsorted(label[order], np.arange(len(planes) + 1))
    best = np.full(len(left), np.inf)
    for k, (nx, ny, nz, d) in enumerate(planes):
        n = np.array([nx, ny, nz])
        i = order[start[k]:start[k + 1]]
        lo, hi = C[i].min(0) - .15, C[i].max(0) + .15
        j = np.flatnonzero(((C[left] >= lo) & (C[left] <= hi)).all(1))
        e = abs(C[left[j]] @ n - d)
        m = (e < np.minimum(reach, best[j])) & (N[left[j]] @ n > .6)
        j, e = j[m], e[m]
        if not len(j):
            continue
        u, v = frame(n)
        q = np.floor(np.c_[C[i] @ u, C[i] @ v] / H).astype(int)
        q0 = q.min(0) - close - 2
        g = np.zeros(q.max(0) - q0 + close + 3, bool)
        g[tuple((q - q0).T)] = True
        g = ndimage.binary_closing(g, np.ones((3, 3)), iterations=close)
        r = np.floor(np.c_[C[left[j]] @ u, C[left[j]] @ v] / H).astype(int) - q0
        ok = ((r >= 0) & (r < g.shape)).all(1)
        ok[ok] = g[tuple(r[ok].T)]
        label[left[j[ok]]] = k
        best[j[ok]] = e[ok]


def fill(field, planes, label, C, seen_through, lo, base, gap=4):
    """Close holes up to about 2 * gap cells wide in each plane. seen_through: bool like field.
    Only grid points that had no surface get one. Returns how many were set."""
    order = np.argsort(label, kind='stable')
    start = np.searchsorted(label[order], np.arange(len(planes) + 1))
    done = 0
    for k, (nx, ny, nz, d) in enumerate(planes):
        n = np.array([nx, ny, nz])
        i = order[start[k]:start[k + 1]]
        u, v = frame(n)
        q = np.c_[C[i] @ u, C[i] @ v] / H
        q0 = np.floor(q.min(0)).astype(int) - gap - 2
        q = np.floor(q).astype(int) - q0
        g = np.zeros(q.max(0) + gap + 3, bool)
        g[q[:, 0], q[:, 1]] = True
        new = ndimage.binary_closing(g, ndimage.iterate_structure(ndimage.generate_binary_structure(2, 1), gap)) & ~g
        if not new.any():
            continue
        c = (np.argwhere(new) + q0 + .5) * H
        p = c[:, :1] * u + c[:, 1:] * v + d * n                    # hole centres on the plane
        ix = np.floor((p - [lo[0], lo[1], base]) / H).astype(int)
        ok = ((ix >= 2) & (ix < np.array(field.shape)[[1, 0, 2]] - 3)).all(1)
        ix = ix[ok]
        ix = ix[~seen_through[ix[:, 1], ix[:, 0], ix[:, 2]]]
        if not len(ix):
            continue
        o = np.stack(np.meshgrid(*[np.arange(-1, 3)] * 3, indexing='ij'), -1).reshape(-1, 3) - 1
        j = np.unique((ix[:, None] + o).reshape(-1, 3), axis=0)
        s = ((j + .5) * H + [lo[0], lo[1], base]) @ n - d
        m = (abs(s) < 1.8 * H) & np.isnan(field[j[:, 1], j[:, 0], j[:, 2]])
        j = j[m]
        field[j[:, 1], j[:, 0], j[:, 2]] = s[m]
        done += len(j)
    return done


class Snapper:
    def __init__(self, planes, label, find_cell, lo, base, dev):
        """find_cell: (y, x, z) cells -> patch index or -1, from smooth_surface.Patches."""
        self.P = torch.tensor(planes, dtype=torch.float64, device=dev)
        self.label = torch.tensor(label, dtype=torch.long, device=dev)
        self.find, self.dev = find_cell, dev
        self.org = torch.tensor([lo[0], lo[1], base], dtype=torch.float64, device=dev)
        a = torch.arange(-2, 3, device=dev)
        self.nb = torch.stack(torch.meshgrid(a, a, a, indexing='ij'), -1).reshape(-1, 3)

    def __call__(self, V, facing=None, reach=REACH):
        """Points (n, 3) in metres -> moved points, and how many planes each one was put on.
        facing: which way the surface faces at each point; planes facing elsewhere are then ignored."""
        out, used = np.array(V, float), np.zeros(len(V), np.int8)
        for a in range(0, len(V), 50000):
            p = torch.tensor(V[a:a + 50000], dtype=torch.float64, device=self.dev)
            k = torch.floor((p - self.org) / H).long()[:, [1, 0, 2]]
            j = self.find(k[:, None] + self.nb)
            l = torch.where(j >= 0, self.label[j.clamp_min(0)], -1)
            face = None if facing is None else torch.tensor(facing[a:a + 50000], dtype=torch.float64, device=self.dev)
            on = []                                                 # up to three planes per point
            taken = torch.zeros_like(l, dtype=torch.bool)
            for step in range(3):
                pl = self.P[l.clamp_min(0)]
                dist = ((pl[..., :3] * p[:, None]).sum(-1) - pl[..., 3]).abs()
                near = (self.nb.abs().sum(1) / 60.)[None]           # among equals, the closer patch wins
                fits = (l >= 0) & ~taken & (dist < reach)
                if face is not None:
                    fits &= (pl[..., :3] * face[:, None]).sum(-1) > .3
                cost = torch.where(fits, dist + near * .03, torch.inf)
                c, i = cost.min(1)
                q = pl[torch.arange(len(p)), i]
                on.append((q, torch.isfinite(c)))
                taken |= (pl[..., :3] * q[:, None, :3]).sum(-1).abs() > .7
            N = torch.stack([q[:, :3] * ok[:, None] for q, ok in on], 1)
            r = torch.stack([(q[:, 3] - (q[:, :3] * p).sum(-1)) * ok for q, ok in on], 1)
            G = N @ N.transpose(1, 2) + torch.diag_embed(torch.stack([(~ok).double() for _, ok in on], 1)) + 1e-9 * torch.eye(3, device=self.dev, dtype=torch.float64)
            move = (N.transpose(1, 2) @ torch.linalg.solve(G, r[..., None]))[..., 0]
            far = move.norm(dim=1) > .065
            q, ok = on[0]                                           # shallow meeting: use the nearest plane alone
            alone = q[:, :3] * ((q[:, 3] - (q[:, :3] * p).sum(-1)) * ok)[:, None]
            move = torch.where(far[:, None], alone, move)
            out[a:a + 50000] = (p + move).cpu().numpy()
            used[a:a + 50000] = sum(ok.long() for _, ok in on).cpu().numpy()
        return out, used


def snap_mesh(pieces, snapper, rings=3, fade=.6):
    """Move points near two or three planes onto their corner. All pieces {key: (V, F)} move together,
    so shared borders stay closed. The move fades out over the neighbouring points."""
    from scipy import sparse
    keys = list(pieces)
    n = np.cumsum([0] + [len(pieces[k][0]) for k in keys])
    A = np.vstack([pieces[k][0] for k in keys])
    U, inv = np.unique(np.round(A, 5), axis=0, return_inverse=True)
    inv = inv.ravel()
    F = np.vstack([inv[pieces[k][1] + a] for k, a in zip(keys, n)])
    M, used = snapper(U)
    D = np.where(used[:, None] > 1, M - U, 0.)
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e = np.vstack([e, e[:, ::-1]])
    G = sparse.csr_matrix((np.ones(len(e), np.float32), (e[:, 0], e[:, 1])), (len(U), len(U)))
    deg = np.maximum(np.asarray(G.sum(1)).ravel(), 1)
    free = used < 2
    for _ in range(rings):
        D[free] = (G @ D / deg[:, None])[free] * fade
    V = U + D
    for k, a, b in zip(keys, n[:-1], n[1:]):
        pieces[k] = V[inv[a:b]], pieces[k][1]
    return np.bincount(used, minlength=4)
