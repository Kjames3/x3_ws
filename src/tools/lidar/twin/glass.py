#!/usr/bin/env python3
"""Find window panes and glass doors and add them to a finished scene.

python3 glass.py WORK_DIR TWIN_DIR [--holdout 0] [--drop 12,40] [--keep 7]

Lidar mostly goes through glass, so panes were missing from the scene. What gives them away:
spots in line with a wall that some rays hit and many pass. That is also true of railings and
wire mesh, so each candidate is tested by angle: glass answers only when it is hit nearly
straight on, a railing answers from any direction. Where hardly anything answers straight on, it
was a person walking in line with the wall, and the way is open.

Panes stop the robot (collision boxes) and are drawn see-through (geom group 4). Lidar rays
ignore group 4; meta.json has the measured share of rays that glass returns, by angle, for
simulated lidars that want it. Look at glass.json / the photos and use --drop / --keep to correct.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from scipy.spatial.transform import Rotation

import planes as pl
from build_twin import BODY, DEV, DZ, RES, RMAX, SENSOR, Z0, level, rectangles

BINS = np.arange(0, 91, 5)
ZR = np.arange(Z0, 4.2, DZ)         # lower edge of the height rows


def cut(n, g, lo, shape, solid, partial, thru, taken, swept):
    """The scene along an upright plane, as pictures (along the wall, height)."""
    across = (np.abs(n[:2]) > .7).astype(int)
    if not across.any():
        across[np.abs(n[:2]).argmax()] = 1
    ix, iy = (np.floor((g[:, j] - lo[j]) / RES).astype(int) for j in (0, 1))
    ok = (ix > 3) & (iy > 3) & (ix < shape[1] - 4) & (iy < shape[0] - 4)
    ix, iy = ix.clip(3, shape[1] - 4), iy.clip(3, shape[0] - 4)
    s, p, t, used, sw = (np.zeros((len(g), len(ZR)), b) for b in (bool, bool, np.int32, bool, bool))
    for o in range(-2, 3):
        j = iy + o * across[1], ix + o * across[0]
        used |= taken[j][:, :len(ZR)]
        sw |= swept[j][:, None]
        if abs(o) < 2:
            s |= solid[j][:, :len(ZR)]
            p |= partial[j][:, :len(ZR)]
            t = np.maximum(t, thru[j][:, :len(ZR)])

    def put(mask):
        ii, zz = np.nonzero(mask)
        for o in range(-2, 3):
            taken[iy[ii] + o * across[1], ix[ii] + o * across[0], zz] = True
    return s, p, t, used, sw, ok, put


def beside(panes, lo, hit, thru, solid, swept, taken, reach=4.):
    """Openings framed on at least three quarters of their edge, in the same wall as confirmed glass
    and near it: the other half of a double door, the panes above and below."""
    out, todo = [], list(panes)
    while todo:
        q = todo.pop(0)
        k = np.flatnonzero(q['mask'].any(1))
        a0 = q['u0'] + k[0] * RES - reach
        U = np.arange(a0, q['u0'] + k[-1] * RES + reach, RES)
        g = (U[:, None] + RES / 2) * q['u'] + q['n'] * q['d']
        s, p, t, used, sw, ok, put = cut(q['n'], g, lo, hit.shape, solid, hit >= 3, thru, taken, swept)
        s = ndimage.binary_closing(s, np.ones((3, 1))) | s
        lb, m = ndimage.label(ndimage.binary_opening(~s & (t >= 3) & ok[:, None] & ~sw & ~used, np.ones((3, 2))))
        for c in range(1, m + 1):
            w = lb == c
            area = w.sum() * RES * DZ
            if not .15 < area < 6 or w[0].any() or w[-1].any():
                continue
            rim = ndimage.binary_dilation(np.pad(w, 1)) & ~np.pad(w, 1)
            frame = np.pad(s | used, 1)
            frame[:, 0] = True                                       # the floor
            if (rim & frame).sum() < .75 * rim.sum():
                continue
            put(w)
            r = dict(n=q['n'], d=q['d'], u=q['u'], u0=float(U[0]), seen=w, mask=w, plane=q['plane'], near=q['id'])
            out.append(r)
    return out


def candidates(P, lab, C, lo, hit, thru, solid, swept):
    """Partly seen-through areas on upright planes, biggest first, no spot used twice."""
    order = np.argsort(lab, kind='stable')
    st = np.searchsorted(lab[order], np.arange(len(P) + 1))
    partial = (hit >= 3) & (thru >= hit)
    taken = np.zeros(hit.shape, bool)
    size = np.diff(st)
    out = []
    for k in np.argsort(-size):
        n, d = P[k, :3], P[k, 3]
        if abs(n[2]) > .1 or size[k] * RES ** 2 < .4:
            continue
        n = np.r_[n[:2], 0] / np.hypot(*n[:2])
        i = order[st[k]:st[k + 1]]
        d = float(np.median(C[i] @ n))
        u, _ = pl.frame(n)
        a = C[i] @ u
        U = np.arange(np.floor((a.min() - 2.) / RES) * RES, a.max() + 2., RES)
        g = (U[:, None] + RES / 2) * u + n * d
        s, p, t, used, sw, ok, put = cut(n, g, lo, hit.shape, solid, partial, thru, taken, swept)
        open_ = ~s & (t >= 3) & ok[:, None] & ~sw & ~used
        q = ndimage.binary_closing(p & open_, np.ones((5, 3))) & open_
        q = ndimage.binary_opening(q, np.ones((4, 2)))
        lb, m = ndimage.label(q, np.ones((3, 3)))
        for c in range(1, m + 1):
            w = lb == c
            if w.sum() * RES * DZ < .25:
                continue
            full = ndimage.binary_dilation(w, np.ones((3, 3)), iterations=8, mask=open_)     # the hole it sits in
            full = ndimage.binary_opening(ndimage.binary_closing(full, np.ones((5, 3))) & ~s & ~sw, np.ones((3, 2)))
            full &= ~used
            used |= full
            if full.sum() * RES * DZ < .25:
                continue
            put(full)
            out.append(dict(n=n, d=d, u=u, u0=float(U[0]), seen=w, mask=full, plane=int(k)))
    return out, taken


def taken_by(panes, rows, lo, shape):
    """Cells of the areas that are settled. Guesses stay free, so they can be claimed beside real glass."""
    t = np.zeros(shape, bool)
    none = np.zeros(shape[:2], bool)
    for p, r in zip(panes, rows):
        if r['kind'] != 'unsure':
            g = (p['u0'] + (np.arange(len(p['mask']))[:, None] + .5) * RES) * p['u'] + p['n'] * p['d']
            cut(p['n'], g, lo, shape, t, t, t, t, none)[-1](p['mask'])
    return t


def angles(panes, pts, off, XB, use, tilt):
    """Rays that stopped at, and went through, each pane, by angle from straight on."""
    A = max(len(p['mask']) for p in panes)
    M = torch.zeros(len(panes), A, len(ZR), dtype=torch.bool, device=DEV)
    for i, p in enumerate(panes):
        M[i, :len(p['mask'])] = torch.from_numpy(p['seen']).to(DEV)
    T = lambda k: torch.tensor(np.array([p[k] for p in panes]), dtype=torch.float32, device=DEV)
    n, d, u, u0 = T('n'), T('d'), T('u'), T('u0')
    mid = n * d[:, None] + u * (u0 + torch.tensor([len(p['mask']) * RES / 2 for p in panes], device=DEV))[:, None]
    half = torch.tensor([len(p['mask']) * RES / 2 for p in panes], device=DEV)
    stop, go = (torch.zeros(len(panes), len(BINS) - 1, device=DEV) for _ in range(2))
    for i in use:
        q = level(pts[off[i]:off[i + 1]], tilt)
        r = np.hypot(q[:, 0], q[:, 1])
        q = q[(r > .5) & (r < 25)]
        c, s = np.cos(XB[i, 2]), np.sin(XB[i, 2])
        R = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        W = torch.tensor(q @ R + np.r_[XB[i, :2], 0], dtype=torch.float32, device=DEV)
        O = torch.tensor(SENSOR @ R + np.r_[XB[i, :2], 0], dtype=torch.float32, device=DEV)
        k = torch.nonzero((mid - O)[:, :2].norm(dim=1) < half + 7)[:, 0]
        if not len(k):
            continue
        D = W - O
        L = D.norm(dim=1)
        dn = D @ n[k].T
        t = (d[k] - O @ n[k].T) / dn                                # share of the way at which the plane is met
        t = torch.where(t.isfinite(), t, -1.)
        at = O + t[..., None] * D[:, None]
        a = torch.floor(((at * u[k]).sum(-1) - u0[k]) / RES).long()
        z = torch.floor((at[..., 2] - Z0) / DZ).long()
        ok = (t > 0) & (a >= 0) & (a < A) & (z >= 0) & (z < len(ZR)) & (t * L[:, None] < 8)
        ok &= M[k[None].expand_as(a), a.clamp(0, A - 1), z.clamp(0, len(ZR) - 1)]
        off_ = (1 - t) * dn.abs()                                   # how far beyond the plane the ray ended
        b = torch.floor(torch.rad2deg(torch.acos((dn.abs() / L[:, None]).clamp(0, 1))) / 5).long().clamp(0, len(BINS) - 2)
        for acc, m in ((stop, ok & (off_.abs() < .07)), (go, ok & (off_ > .15))):
            ray, j = m.nonzero(as_tuple=True)
            acc.index_put_((k[j], b[ray, j]), torch.ones(len(j), device=DEV), accumulate=True)
    return stop.cpu().numpy(), go.cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('work', type=Path)
    ap.add_argument('twin', type=Path)
    ap.add_argument('--holdout', type=int, default=0)
    ap.add_argument('--drop', default='', help='pane numbers that are not glass')
    ap.add_argument('--keep', default='', help='pane numbers that are glass although the angle test says no')
    a = ap.parse_args()
    meta = json.loads((a.twin / 'meta.json').read_text())
    yaw = np.radians(meta['building_yaw_deg'])
    c = np.load(a.work / f"counts_{a.holdout}_{RES}_{DZ}_{meta['building_yaw_deg']:.2f}.npz")
    hit, thru = c['hit'], c['thru']
    g, z = np.load(a.twin / 'grid.npz'), np.load(a.twin / 'planes.npz')
    lo, shape = g['lo'], tuple(g['shape'])
    solid = np.unpackbits(g['solid'])[:np.prod(shape)].reshape(shape).astype(bool)
    X = np.load(a.work / 'X.npy')
    cy, sy = np.cos(yaw), np.sin(yaw)
    XB = np.c_[X[:, :2] @ np.array([[cy, -sy], [sy, cy]]), X[:, 2] - yaw]
    from build_twin import driven_cells
    swept = driven_cells(XB, lo, shape[:2])
    panes, taken = candidates(z['planes'].astype(float), z['label'], z['centre'].astype(float), lo, hit, thru, solid, swept)
    kf = np.load(a.work / 'kf.npz')
    use = [i for i in range(0, len(X)) if not a.holdout or i % a.holdout != a.holdout // 2]
    stop, go = angles(panes, kf['p'], np.r_[0, np.cumsum(kf['n'])], XB, use, np.array(meta['tilt']))
    drop, keep = ({int(v) for v in s.split(',') if v} for s in (a.drop, a.keep))
    rows = []

    def judge(first, stop, go):
        for i, p in enumerate(panes[first:], first):
            p['id'] = i
            rn, rw = stop[i - first, near].sum(), stop[i - first, wide].sum()
            tn, tw = rn + go[i - first, near].sum(), rw + go[i - first, wide].sum()
            fn, fw = (rn / tn if tn >= 20 else np.nan), (rw / tw if tw >= 50 else np.nan)
            kind = 'unsure' if not (np.isfinite(fn) and np.isfinite(fw)) else 'glass' if fw < .12 and fn > 3 * fw + .05 else 'grid' if fw >= .12 and fn >= .1 else 'unsure'       # next to nothing straight on: people walked there
            if 'near' in p:
                kind = 'glass' if not fw >= .2 else 'grid'
            kind = 'unsure' if i in drop else 'glass' if i in keep else kind
            k = np.argwhere(p['mask'])
            m = p['n'] * p['d'] + p['u'] * (p['u0'] + (k[:, 0].mean() + .5) * RES)
            m = [m[0] * cy - m[1] * sy, m[0] * sy + m[1] * cy]       # map frame
            rows.append(dict(id=i, kind=kind, how=f"beside {p['near']}" if 'near' in p else 'angle', area_m2=round(len(k) * RES * DZ, 2), x=round(m[0], 2), y=round(m[1], 2),
                             z=[round(Z0 + k[:, 1].min() * DZ, 2), round(Z0 + (k[:, 1].max() + 1) * DZ, 2)],
                             width=round((np.ptp(k[:, 0]) + 1) * RES, 2), return_straight=round(float(fn), 3), return_slanted=round(float(fw), 3)))
    near, wide = BINS[:-1] < 10, (BINS[:-1] >= 25) & (BINS[:-1] < 70)
    judge(0, stop, go)
    more = beside([p for p, r in zip(panes, rows) if r['kind'] == 'glass'], lo, hit, thru, solid, swept, taken_by(panes, rows, lo, hit.shape))
    if more:
        first = len(panes)
        panes += more
        s2, g2 = angles(more, kf['p'], np.r_[0, np.cumsum(kf['n'])], XB, use, np.array(meta['tilt']))
        judge(first, s2, g2)
        stop, go = np.vstack([stop, s2]), np.vstack([go, g2])
    is_glass = np.array([r['kind'] == 'glass' and r['how'] == 'angle' for r in rows])
    curve = stop[is_glass].sum(0) / np.maximum(stop[is_glass].sum(0) + go[is_glass].sum(0), 1)
    for kd in ('glass', 'grid', 'unsure'):
        s = np.array([r['kind'] == kd for r in rows])
        print(f"{kd:7s}{s.sum():5d} areas {sum(r['area_m2'] for r in rows if r['kind'] == kd):8.1f} m2   returned by angle:", np.round(stop[s].sum(0) / np.maximum(stop[s].sum(0) + go[s].sum(0), 1), 2)[:16])
    (a.twin / 'glass.json').write_text(json.dumps(rows, indent=0))
    np.savez_compressed(a.twin / 'glass_masks.npz', **{f'm{i}': p['mask'] for i, p in enumerate(panes)}, n=[p['n'] for p in panes], d=[p['d'] for p in panes], u=[p['u'] for p in panes], u0=[p['u0'] for p in panes])

    nb = 0
    with open(a.twin / 'glass.xml', 'w') as o:
        o.write(f'<mujocoinclude>\n<worldbody>\n<body name="glass" quat="{np.cos(yaw / 2):.8f} 0 0 {np.sin(yaw / 2):.8f}">\n')
        for r, p in zip(rows, panes):
            if r['kind'] == 'unsure':
                continue
            q = Rotation.from_matrix(np.c_[p['u'], np.cross([0, 0, 1], p['u']), [0, 0, 1]]).as_quat()
            low = p['mask'].copy()
            low[:, int(round((BODY - Z0) / DZ)):] = False
            for look, mask in ((True, p['mask']), (False, low)):
                if look and r['kind'] != 'glass':
                    continue                                          # railings are already drawn as blocks
                for u0, u1, z0, z1 in rectangles(mask):
                    if (u1 - u0) * (z1 - z0) < 4:
                        continue
                    m = p['n'] * p['d'] + p['u'] * (p['u0'] + (u0 + u1) / 2 * RES) + [0, 0, Z0 + (z0 + z1) / 2 * DZ]
                    o.write('<geom class="%s" pos="%.3f %.3f %.3f" quat="%.6f %.6f %.6f %.6f" size="%.3f %.3f %.3f"/>\n' % (
                        'glass' if look else 'solid', *m, q[3], *q[:3], (u1 - u0) / 2 * RES, .004 if look else .02, (z1 - z0) / 2 * DZ))
                    nb += 1
        o.write('</body>\n</worldbody>\n</mujocoinclude>\n')
    for nm in ('scene', 'scene_barriers'):
        f = a.twin / f'{nm}.xml'
        s = f.read_text()
        if 'glass.xml' not in s:
            s = s.replace('<default class="solid">', '<default class="glass"><geom type="box" group="4" contype="0" conaffinity="0" rgba=".6 .8 .9 .09"/></default><default class="solid">')
            s = s.replace('</mujoco>', '<include file="glass.xml"/>\n</mujoco>')
            f.write_text(s)
    meta['glass_return'] = dict(angle_deg=(BINS[:-1] + 2.5).tolist(), share=np.round(curve, 4).tolist())
    (a.twin / 'meta.json').write_text(json.dumps(meta, indent=1))
    print(f'{nb} pane and collision boxes written')


if __name__ == '__main__':
    main()
