#!/usr/bin/env python3
"""Step 2 of painting the scene: photos from twin_photos.py -> one picture per mesh piece.

python3 paint_twin.py PHOTOS_DIR TWIN_DIR [--tex 0.015]

1. Every mesh piece is unfolded into flat charts, TEX metres per pixel.
2. Each pixel looks for the photos that saw it best: close, straight on, robot not turning, and
   nothing in front of it. People are masked out, and photos that disagree with the rest are left out.
3. The cameras set their own exposure, so each photo first gets one brightness correction that
   makes it agree with its neighbours.
4. Brightness comes from all four cameras. Three are grey, so color comes from the rear one.
Spots no camera saw are filled in from around them.

Writes TWIN_DIR/paint/ and scene_painted.xml, scene_painted_barriers.xml. Shapes are unchanged.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy import sparse
from scipy.sparse.csgraph import connected_components

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
ROLES = ('front', 'left', 'right', 'rear')
KG, KC = 5, 6                   # photos kept per pixel for brightness and for color
RANGE = 14.


def read_obj(p):
    v, f = [], []
    for ln in open(p):
        if ln[0] == 'v':
            v.append(ln[2:])
        elif ln[0] == 'f':
            f.append(ln[2:])
    return np.loadtxt(v, ndmin=2), np.loadtxt(f, dtype=int, ndmin=2) - 1


def unfold(V, F, tex, skip=None):
    """Chart per connected group of triangles facing the same way. Returns uv in pixels (nF, 3, 2), atlas size."""
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    ax = abs(n).argmax(1)
    side = ax * 2 + (n[np.arange(len(n)), ax] > 0)
    _, vid = np.unique(np.round(V, 4), axis=0, return_inverse=True)
    f = vid.ravel()[F]
    nodes = f + side[:, None] * (vid.max() + 1)                         # a point belongs to one chart per direction
    u, k = np.unique(nodes, return_inverse=True)
    k = k.reshape(-1, 3)
    g = sparse.coo_matrix((np.ones(2 * len(k)), (np.r_[k[:, 0], k[:, 0]], np.r_[k[:, 1], k[:, 2]])), (len(u), len(u)))
    ch = connected_components(g, directed=False)[1][k[:, 0]]
    if skip is not None:
        ch = np.where(skip, -1, ch)
    ch = np.unique(ch, return_inverse=True)[1].ravel()                  # skipped triangles all share chart 0
    uv = np.empty((len(F), 3, 2))
    for a in range(3):
        m = ax == a
        uv[m] = V[F[m]][:, :, [k for k in range(3) if k != a]] / tex
    nc = ch.max() + 1
    lo, hi = np.full((nc, 2), np.inf), np.full((nc, 2), -np.inf)
    np.minimum.at(lo, ch, uv.min(1))
    np.maximum.at(hi, ch, uv.max(1))
    if skip is not None and skip.any():
        uv[skip], lo[0], hi[0] = 1., 0., 2.
    size = np.ceil(hi - lo).astype(int) + 4
    turn = size[:, 1] > size[:, 0]                                      # lay charts flat: wide, low
    s = np.where(turn[:, None], size[:, ::-1], size)
    W = int(np.clip(2 ** np.ceil(np.log2(np.sqrt(s.prod(1).sum()) * 1.05)), max(64, 2 ** np.ceil(np.log2(s[:, 0].max()))), 8192))
    pos, x, y, row = np.zeros((nc, 2), int), 0, 0, 0
    for c in np.lexsort((-s[:, 0], -s[:, 1])):
        if x + s[c, 0] > W:
            x, y, row = 0, y + row, 0
        pos[c] = x, y
        x, row = x + s[c, 0], max(row, s[c, 1])
    p = uv - lo[ch][:, None] + 2
    t = turn[ch]
    p[t] = p[t][:, :, ::-1]
    return p + pos[ch][:, None], (W, int(np.ceil((y + row) / 4) * 4))


def raster(uv, tri, size, chunk=12_000_000):
    """Position and facing of every atlas pixel. uv (n,3,2), tri (n,3,3) tensors."""
    W, H = size
    P = torch.zeros(H * W, 3, device=DEV)
    N = torch.zeros(H * W, 3, device=DEV)
    have = torch.zeros(H * W, dtype=torch.bool, device=DEV)
    nrm = torch.nn.functional.normalize(torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), dim=1)
    lo = (uv.amin(1) - 1).floor().long().clamp_min(0)
    hi = (uv.amax(1) + 1).ceil().long()
    hi = torch.minimum(hi, torch.tensor([W, H], device=DEV))
    n = (hi - lo).clamp_min(0)
    cnt = n.prod(1)
    d00, d01 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    det = d00[:, 0] * d01[:, 1] - d00[:, 1] * d01[:, 0]
    ok = det.abs() > 1e-6
    for grow in (1., 0.):                                               # a rim around each chart first, then the real pixels
        a = 0
        cs = torch.cumsum(cnt, 0)
        while a < len(uv):
            b = max(a + 1, int(torch.searchsorted(cs, (cs[a - 1] if a else 0) + chunk)))
            t = torch.repeat_interleave(torch.arange(a, b, device=DEV), cnt[a:b])
            k = torch.arange(len(t), device=DEV) - (cs[t] - cnt[t] - (cs[a - 1] if a else 0))
            px = torch.stack([k % n[t, 0].clamp_min(1), k // n[t, 0].clamp_min(1)], 1) + lo[t]
            q = px + .5 - uv[t, 0]
            l1 = (q[:, 0] * d01[t, 1] - q[:, 1] * d01[t, 0]) / det[t]
            l2 = (q[:, 1] * d00[t, 0] - q[:, 0] * d00[t, 1]) / det[t]
            # distance outside each edge, in pixels
            h1 = det[t].abs() / d01[t].norm(dim=1).clamp_min(1e-6)
            h2 = det[t].abs() / d00[t].norm(dim=1).clamp_min(1e-6)
            h0 = det[t].abs() / (d01[t] - d00[t]).norm(dim=1).clamp_min(1e-6)
            m = ok[t] & (l1 * h1 >= -grow - .01) & (l2 * h2 >= -grow - .01) & ((1 - l1 - l2) * h0 >= -grow - .01)
            t, l1, l2, px = t[m], l1[m], l2[m], px[m]
            j = px[:, 1] * W + px[:, 0]
            P[j] = tri[t, 0] + l1[:, None] * (tri[t, 1] - tri[t, 0]) + l2[:, None] * (tri[t, 2] - tri[t, 0])
            N[j] = nrm[t]
            have[j] = True
            a = b
    return P, N, have


class Photos:
    def __init__(self, d):
        self.im, self.z, self.ok, self.pose, self.f, self.turn, self.role = [], [], [], [], [], [], []
        for r in ROLES:
            m = np.load(d / f'{r}_meta.npz')
            im, z, ok = (np.load(d / f'{r}_{k}.npy', mmap_mode='r') for k in ('im', 'z', 'ok'))
            for i in range(len(im)):
                self.im.append((im, i))
                self.z.append((z, i))
                self.ok.append((ok, i))
            self.pose.append(m['pose'])
            self.f += [float(m['f'])] * len(im)
            self.turn.append(m['turn'])
            self.role += [r] * len(im)
        self.pose, self.turn, self.role = np.vstack(self.pose), np.concatenate(self.turn), np.array(self.role)
        self.gain = np.zeros(len(self.role))
        self.tint = np.zeros((len(self.role), 3))

    def see(self, i, P, N):
        """Value, color and weight of points P in photo i. Points that are not visible are left out."""
        M = torch.tensor(self.pose[i], dtype=torch.float32, device=DEV)
        f, im = self.f[i], self.im[i][0]
        h, w = im.shape[1:3]
        d = P - M[:3, 3]
        c = d @ M[:3, :3]
        z = c[:, 2]
        near = torch.nonzero((z > .15) & (z < RANGE) & (c[:, 0].abs() * f < z * w / 2) & (c[:, 1].abs() * f < z * h / 2))[:, 0]
        if len(near) < 4:
            return None
        c, d, z = c[near], d[near], z[near]
        r = d.norm(dim=1)
        cos = (d * N[near]).sum(1).abs() / r
        x, y = c[:, 0] / z * f + w / 2, c[:, 1] / z * f + h / 2
        Z = torch.from_numpy(np.array(self.z[i][0][self.z[i][1]], np.float32)).to(DEV)
        ok = torch.from_numpy(np.array(self.ok[i][0][self.ok[i][1]])).to(DEV)
        Zn = -torch.nn.functional.max_pool2d(-Z[None, None], 3, 1, 1)[0, 0]
        a, b = (y / 2).long().clamp(0, h // 2 - 1), (x / 2).long().clamp(0, w // 2 - 1)
        slack = .05 + .015 * z + 3 * z / f / cos.clamp_min(.05) * 2         # one depth pixel on a slanted surface
        vis = ok[a, b] & (z < Zn[a, b] + torch.minimum(slack, .08 + .1 * z)) & (cos > .06)
        if not vis.any():
            return None
        near, x, y, z, cos, r = near[vis], x[vis], y[vis], z[vis], cos[vis], r[vis]
        I = torch.from_numpy(np.array(im[self.im[i][1]])).to(DEV).permute(2, 0, 1)[None].float()
        g = torch.stack([x / w * 2 - 1, y / h * 2 - 1], 1)[None, None]
        v = torch.nn.functional.grid_sample(I, g, align_corners=False)[0, :, 0].T       # BGR or grey
        edge = torch.minimum(torch.minimum(x, w - x) / w, torch.minimum(y, h - y) / h)
        wt = torch.minimum(f / r * cos, torch.tensor(90., device=DEV)) / 90 * (edge / .08).clamp(0, 1) * float(np.exp(-(self.turn[i] / .2) ** 2))
        grey = v[:, 0] if v.shape[1] == 1 else v @ torch.tensor([.114, .587, .299], device=DEV)
        wt = wt * ((grey - 4) / 36).clamp(.01, 1) ** 2 * ((252 - v.amax(1)) / 30).clamp(.01, 1)      # badly exposed pixels hardly count
        keep = wt > 1e-7
        L = torch.log(grey.clamp_min(2.)) - float(self.gain[i])
        C = None if v.shape[1] == 1 else torch.log(v.clamp_min(2.)) - torch.log(grey.clamp_min(2.))[:, None] - torch.tensor(self.tint[i], dtype=torch.float32, device=DEV)
        return near[keep], L[keep], None if C is None else C[keep], wt[keep]


def agree(ph, P, N, near):
    """One brightness correction per photo, from points many photos share."""
    rows = []
    for i in range(len(ph.role)):
        m = near(ph.pose[i, :3, 3])
        if not len(m):
            continue
        s = ph.see(i, P[m], N[m])
        if s is None:
            continue
        rows.append((m[s[0]].cpu().numpy(), np.full(len(s[0]), i), s[1].cpu().numpy(), s[3].cpu().numpy(),
                     np.zeros((len(s[0]), 3), np.float32) if s[2] is None else s[2].cpu().numpy()))
    p, i, L, w, C = (np.concatenate([r[k] for r in rows]) for k in range(5))
    n, k = len(ph.role), len(P)
    g, base = np.zeros(n), np.zeros(k)
    solve = lambda idx, v, ww, m: np.bincount(idx, v * ww, m) / np.maximum(np.bincount(idx, ww, m), 1e-9)
    for it in range(60):
        base = solve(p, L - g[i], w, k)
        e = L - g[i] - base[p]
        rob = w / (1 + (e / .25) ** 2)
        tot = np.bincount(i, rob, n)
        g += np.bincount(i, rob * e, n) / (tot + .02 * np.median(tot[tot > 0]))         # few shared points: stay near zero
        g -= np.average(g, weights=tot + 1e-9)
    r = np.isin(i, np.flatnonzero(ph.role == 'rear'))
    q = np.zeros((n, 3))
    for it in range(30):
        for c in range(3):
            b = solve(p[r], (C[r, c] - q[i[r], c]), w[r], k)
            e = C[r, c] - q[i[r], c] - b[p[r]]
            ww = w[r] / (1 + (e / .1) ** 2)
            tot = np.bincount(i[r], ww, n)
            q[:, c] += np.bincount(i[r], ww * e, n) / (tot + .05 * np.median(tot[tot > 0]))
            q[:, c] -= np.average(q[:, c], weights=tot + 1e-9)
    ph.gain, ph.tint = g, q
    before, after = np.average(abs(L - solve(p, L, w, k)[p]), weights=w), np.average(abs(L - g[i] - base[p]), weights=w)
    print(f'photos disagree by {np.expm1(before):.0%} in brightness before the correction, {np.expm1(after):.0%} after', flush=True)
    known = np.bincount(p, minlength=k) > 0
    return known, base


class Light:
    """Average brightness around a place, to tone down sun and lift dark corridors a little."""

    def __init__(self, p, v, cell=1.):
        from scipy import ndimage
        self.lo, self.cell = p.min(0) - 3, cell
        k = tuple(((p - self.lo) / cell).astype(int).T)
        shape = tuple(np.ceil((p.max(0) + 4 - self.lo) / cell).astype(int))
        s, n = np.zeros(shape), np.zeros(shape)
        np.add.at(s, k, v)
        np.add.at(n, k, 1.)
        blur = lambda a: ndimage.gaussian_filter(a, 1.5) + 1e-3 * ndimage.gaussian_filter(a, 6)
        g = blur(s) + 1e-7 * np.median(v)
        self.g = torch.tensor(g / (blur(n) + 1e-7), dtype=torch.float32, device=DEV)

    def at(self, P):
        q = (P - torch.tensor(self.lo, dtype=torch.float32, device=DEV)) / self.cell - .5
        size = torch.tensor(self.g.shape, device=DEV)
        g = (2 * q / (size - 1) - 1)[:, [2, 1, 0]]
        return torch.nn.functional.grid_sample(self.g[None, None], g[None, None, None], align_corners=True, padding_mode='border')[0, 0, 0, 0]


def spread(img, known):
    """Fill unknown pixels from ever coarser averages of the known ones."""
    lv = [(img * known[..., None], known.astype(np.float32))]
    while min(lv[-1][0].shape[:2]) > 1:
        a, w = lv[-1]
        s = (max(1, a.shape[1] // 2), max(1, a.shape[0] // 2))
        lv.append((cv2.resize(a, s, interpolation=cv2.INTER_AREA).reshape(s[1], s[0], -1), cv2.resize(w, s, interpolation=cv2.INTER_AREA).reshape(s[1], s[0])))
    out = lv[-1][0] / np.maximum(lv[-1][1], 1e-6)[..., None]
    for a, w in lv[-2::-1]:
        up = cv2.resize(out, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_LINEAR).reshape(a.shape)
        k = np.clip(w * 4, 0, 1)[..., None]
        out = np.where(w[..., None] > 1e-6, a / np.maximum(w, 1e-6)[..., None] * k + up * (1 - k), up)
    return np.where(known[..., None], img, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('photos', type=Path)
    ap.add_argument('twin', type=Path)
    ap.add_argument('--tex', type=float, default=.015)
    ap.add_argument('--only', help='pieces whose name matches this (regular expression), for a quick look')
    a = ap.parse_args()
    import re
    yaw = np.radians(json.loads((a.twin / 'meta.json').read_text())['building_yaw_deg'])
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])                    # row vectors: map = building @ R
    ph = Photos(a.photos)
    cam = torch.tensor(ph.pose[:, :3, 3], dtype=torch.float32, device=DEV)
    names = sorted(p.stem for p in (a.twin / 'mesh').glob('*.obj') if f'"{p.stem}"' in (a.twin / f"{p.stem.split('_')[0]}.xml").read_text() and not p.stem.startswith('barrier'))
    print(len(ph.role), 'photos,', len(names), 'pieces', flush=True)
    mesh = {n: read_obj(a.twin / 'mesh' / f'{n}.obj') for n in names}

    # points for the brightness correction, spread evenly over what the robot could see
    rng = np.random.default_rng(0)
    pp, nn = [], []
    for n, (V, F) in mesh.items():
        T = V[F] @ R
        x = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        ar = np.linalg.norm(x, axis=1) / 2
        k = rng.choice(len(F), max(1, int(ar.sum() * 40)), p=ar / ar.sum())
        b = rng.dirichlet((1, 1, 1), len(k))
        pp.append((T[k] * b[:, :, None]).sum(1))
        nn.append(x[k] / (2 * ar[k] + 1e-12)[:, None])
    P, N = (torch.tensor(np.vstack(q), dtype=torch.float32, device=DEV) for q in (pp, nn))

    def near(o):
        o = torch.tensor(o, dtype=torch.float32, device=DEV)
        return torch.nonzero(((P - o)[:, :2].abs() < 7).all(1))[:, 0]
    known, base = agree(ph, P, N, near)
    light = Light(P.cpu().numpy()[known], base[known])
    mid = float(np.median(base[known]))
    np.savez(a.photos / 'gain.npz', gain=ph.gain, tint=ph.tint)
    del P, N

    out = a.twin / 'paint'
    out.mkdir(exist_ok=True)
    done = seen = 0
    for n in names:
        if a.only and not re.search(a.only, n):
            continue
        V, F = mesh[n]
        skip = None
        if n.startswith('floor'):
            t = V[F]
            skip = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])[:, 2] <= 0
        uv, (W, H) = unfold(V, F, a.tex, skip)
        Pm, Nm, have = raster(torch.tensor(uv, dtype=torch.float32, device=DEV), torch.tensor(V[F] @ R, dtype=torch.float32, device=DEV), (W, H))
        idx = torch.nonzero(have)[:, 0]
        P, N = Pm[idx], Nm[idx]
        del Pm, Nm
        m = len(idx)
        gw, gv = torch.zeros(m, KG, device=DEV), torch.zeros(m, KG, device=DEV)
        cw, cv = torch.zeros(m, KC, device=DEV), torch.zeros(m, KC, 3, device=DEV)
        lo, hi = P.amin(0), P.amax(0)
        dist = (cam - cam.clamp(lo, hi)).norm(dim=1)
        for i in torch.nonzero(dist < 9.)[:, 0].tolist():
            s_ = ph.see(i, P, N)
            if s_ is None:
                continue
            j, L, C, w = s_
            old, slot = gw[j].min(1)
            b = w > old
            gw[j[b], slot[b]], gv[j[b], slot[b]] = w[b], L[b]
            if C is not None:
                old, slot = cw[j].min(1)
                b = w > old
                cw[j[b], slot[b]], cv[j[b], slot[b]] = w[b], C[b]
        # photos that disagree with the middle one do not count (people, carts, reflections)
        vv = torch.where(gw > 0, gv, torch.nan)
        med = vv.nanmedian(1).values[:, None]
        w = gw ** 5 * torch.where((gw > 0).sum(1, keepdim=True) > 2, ((gv - med).abs() < .35).float() + 1e-3, 1.)
        L = (w * gv).sum(1) / w.sum(1).clamp_min(1e-20)
        L = L - .75 * (light.at(P) - mid)
        kg = gw.amax(1) > 0
        w = cw[..., None] * torch.where((cw > 0).sum(1)[:, None, None] > 2, ((cv - torch.where(cw[..., None] > 0, cv, torch.nan).nanmedian(1).values[:, None]).abs() < .12).float() + 1e-3, 1.)
        C = (w * cv).sum(1) / w.sum(1).clamp_min(1e-20)
        kc = cw.amax(1) > 0
        ij = idx.cpu().numpy()

        def atlas(v, k):
            im, kn = np.zeros((H * W, v.shape[1]), np.float32), np.zeros(H * W, bool)
            im[ij], kn[ij] = v.cpu().numpy(), k.cpu().numpy()
            return im.reshape(H, W, -1), kn.reshape(H, W)
        im, kn = atlas(L[:, None], kg)
        im = spread(im, kn) if kn.any() else np.full_like(im, mid)
        cc, kc_ = atlas(C, kc)
        cc = spread(cc, kc_) if kc_.any() else np.zeros_like(cc)
        rgb = np.exp(im - mid + cc) * 118
        rgb = np.where(rgb < 180, rgb, 255 - 75 * np.exp(-(rgb - 180) / 75))     # ease into white
        ground = n.startswith('floor')
        if ground:
            rgb[0, :] = rgb[:2, :2].mean((0, 1)) if not kn.any() else np.median(rgb[kn], 0)
        cv2.imwrite(str(out / f'{n}.png'), np.clip(rgb, 0, 255).astype(np.uint8))
        t = uv.reshape(-1, 2) / [W, H]
        with open(out / f'{n}.obj', 'w') as o:
            np.savetxt(o, V, 'v %.3f %.3f %.3f')
            np.savetxt(o, np.c_[t[:, 0], 1 - t[:, 1]], 'vt %.6f %.6f')
            k = np.arange(len(F) * 3).reshape(-1, 3) + 1
            np.savetxt(o, np.stack([F + 1, k], 2).reshape(-1, 6), 'f %d/%d %d/%d %d/%d')
        done += m
        seen += int(kg.sum())
        print(f'{n}: {W}x{H}, {float(kg.float().mean()):.0%} seen, {float(kc.float().mean()):.0%} in color', flush=True)
    print(f'{seen / max(done, 1):.0%} of {done / 1e6:.1f} million pixels seen by a camera')

    for k in ('floor', 'wall', 'ceiling'):
        s = (a.twin / f'{k}.xml').read_text()
        s = re.sub(r'<mesh name="(\w+)" file="(\w+)\.obj"([^>]*)/>', r'<mesh name="\1" file="../paint/\2.obj"\3/>\n<texture name="\1" type="2d" file="../paint/\2.png"/>\n<material name="\1" texture="\1" specular="0" shininess="0"/>', s)
        s = re.sub(r'(<geom class="look" type="mesh" mesh="(\w+)" group="\d") rgba="[^"]*"', r'\1 material="\2"', s)
        (a.twin / f'{k}_painted.xml').write_text(s)
    for k in ('', '_barriers'):
        s = (a.twin / f'scene{k}.xml').read_text()
        s = re.sub(r'<include file="(floor|wall|ceiling)\.xml"/>', r'<include file="\1_painted.xml"/>', s)
        s = s.replace('<headlight ambient=".45 .45 .45"/>', '<headlight ambient="1 1 1" diffuse="0 0 0" specular="0 0 0"/>')
        s = s.replace('</mujoco>', '<asset><texture type="skybox" builtin="gradient" rgb1=".45 .62 .85" rgb2=".85 .9 .95" width="256" height="1536"/></asset>\n</mujoco>')
        s = s.replace('meshdir="mesh"', 'meshdir="mesh" texturedir="mesh"')
        (a.twin / f'scene_painted{k}.xml').write_text(s)


if __name__ == '__main__':
    main()
