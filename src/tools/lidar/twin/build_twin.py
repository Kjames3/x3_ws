#!/usr/bin/env python3
"""Turn a rebuilt floor map into a MuJoCo scene (plus an OBJ mesh for Isaac Sim).

python3 build_twin.py WORK_DIR MAP_YAML OUT_DIR [--holdout 10] [--yaw DEG]

WORK_DIR is the floor_map work folder (kf.npz, X.npy, void.npz). MAP_YAML is the sealed
map; its *_raw.pgm neighbour is used to tell drop barriers from real walls.

Space is cut into 5 x 5 x 10 cm cells, lined up with the building's walls. A cell is solid
when enough keyframes hit it and not many looked straight through it, which is what removes
people who walked past. The scene holds two versions of the result: surface meshes in
TILE-sized pieces, for lidar rays and looks, and boxes up to BODY high, for collisions
(MuJoCo turns a mesh into its convex hull for collisions, which would fill the rooms).
The floor exists only where the lidar saw floor, so an open drop is a real hole.
"""
import argparse
import json
import os
import re
from pathlib import Path

import cv2
import numpy as np
import torch

RES, DZ = float(os.environ.get('TWIN_RES', .05)), float(os.environ.get('TWIN_DZ', .10))
Z0, Z1 = .05, 4.25              # solid cells; below Z0 is floor
CEIL = 2.45                     # flat overhead surfaces above this go in the ceiling group
BODY = .85                      # collision boxes reach this high
TILE = round(8 / RES)           # cells per 8 m mesh piece
RMAX = 12.
SENSOR = np.array([0., 0., .2731])
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'


def floor_tilt(pts, off, step=10):
    """Same fit as floor_map/render_map.py: small constant lean of the lidar frame."""
    out = []
    for i in range(0, len(off) - 1, step):
        p = pts[off[i]:off[i + 1]].astype(float)
        r = np.hypot(p[:, 0], p[:, 1])
        p = p[(abs(p[:, 2]) < .12) & (r > 1) & (r < 6)]
        if len(p) < 300:
            continue
        A, w = np.c_[p[:, :2], np.ones(len(p))], np.ones(len(p))
        for _ in range(5):
            c = np.linalg.lstsq(A * w[:, None], p[:, 2] * w, rcond=None)[0]
            w = 1 / (1 + ((A @ c - p[:, 2]) / .015) ** 2)
        out.append(c)
    return np.median(out, 0)


def level(p, tilt):
    q = p.astype(np.float32).copy()
    q[:, 2] -= p[:, :2] @ tilt[:2].astype(np.float32) + np.float32(tilt[2])
    return q


def building_yaw(ply_xy):
    """Angle (rad) that makes the walls line up with the grid: sharpest x and y histograms."""
    def score(a):
        c, s = np.cos(a), np.sin(a)
        u, v = ply_xy[:, 0] * c + ply_xy[:, 1] * s, -ply_xy[:, 0] * s + ply_xy[:, 1] * c
        return sum((np.histogram(k, np.arange(k.min(), k.max(), RES))[0].astype(float) ** 2).sum() for k in (u, v))
    g = np.radians(np.arange(-45, 45, .5))
    a = g[np.argmax([score(x) for x in g])]
    g = a + np.radians(np.arange(-.6, .6, .05))
    return g[np.argmax([score(x) for x in g])]


def count_cells(pts, off, X, use, tilt, lo, shape):
    """Keyframes that hit each cell, looked through it, or saw floor there."""
    ny, nx, nz = shape
    hit = torch.zeros(ny * nx * nz, dtype=torch.int16, device=DEV)
    thru = torch.zeros_like(hit)
    floor = torch.zeros(ny * nx, dtype=torch.int16, device=DEV)
    H = int(np.ceil((RMAX + .3) / RES))
    n = 2 * H + 1
    steps = torch.arange(.35, RMAX, .8 * RES, device=DEV)
    cell = torch.tensor([RES, RES, DZ], device=DEV)
    for i in use:
        p = level(pts[off[i]:off[i + 1]], tilt)
        r = np.hypot(p[:, 0], p[:, 1])
        body = (abs(p[:, 0]) < .37) & (abs(p[:, 1]) < .34)
        p = p[(r < RMAX) & ~body & (p[:, 2] > -.2)]
        c, s = np.cos(X[i, 2]), np.sin(X[i, 2])
        R = np.array([[c, s], [-s, c]])
        w = np.c_[p[:, :2] @ R + X[i, :2], p[:, 2]]
        o = np.r_[SENSOR[:2] @ R + X[i, :2], SENSOR[2]]
        base = np.floor((X[i, :2] - lo) / RES).astype(int) - H
        org = torch.tensor(np.r_[lo + base * RES, Z0], dtype=torch.float32, device=DEV)
        W = torch.tensor(w, dtype=torch.float32, device=DEV)
        O = torch.tensor(o, dtype=torch.float32, device=DEV)

        def local(q):
            k = torch.floor((q - org) / cell).long()
            ok = ((k >= 0) & (k < torch.tensor([n, n, nz], device=DEV))).all(-1)
            k = k[ok]
            return (k[:, 1] * n + k[:, 0]) * nz + k[:, 2]
        h = torch.zeros(n * n * nz, dtype=torch.bool, device=DEV)
        h[local(W[W[:, 2] >= Z0])] = True
        D = W - O
        L = D.norm(dim=1)
        U = D / L[:, None]
        t = torch.zeros_like(h)
        for a in range(0, len(W), 20000):
            u, l = U[a:a + 20000], L[a:a + 20000]
            m = steps[None] < (l[:, None] - .15)
            ray, st = m.nonzero(as_tuple=True)
            t[local(O + u[ray] * steps[st][:, None])] = True
        t &= ~h
        yy, xx = np.arange(n) + base[1], np.arange(n) + base[0]
        y0, x0 = max(0, -base[1]), max(0, -base[0])
        y1, x1 = min(n, ny - base[1]), min(n, nx - base[0])
        ys, xs = slice(yy[y0], yy[y1 - 1] + 1), slice(xx[x0], xx[x1 - 1] + 1)
        hit.view(ny, nx, nz)[ys, xs] += h.view(n, n, nz)[y0:y1, x0:x1]
        thru.view(ny, nx, nz)[ys, xs] += t.view(n, n, nz)[y0:y1, x0:x1]
        rr = torch.hypot(W[:, 0] - O[0], W[:, 1] - O[1])
        F = W[W[:, 2].abs() < .03 + .008 * rr]
        k = torch.floor((F[:, :2] - org[:2]) / RES).long()
        f = torch.zeros(n * n, dtype=torch.bool, device=DEV)
        f[k[:, 1] * n + k[:, 0]] = True
        floor.view(ny, nx)[ys, xs] += f.view(n, n)[y0:y1, x0:x1]
    return hit.view(shape).cpu().numpy(), thru.view(shape).cpu().numpy(), floor.view(ny, nx).cpu().numpy()


def drop_specks(solid, least=6):
    from scipy import ndimage
    lab, _ = ndimage.label(solid, np.ones((3, 3, 3)))
    size = np.bincount(lab.ravel())
    size[0] = 0
    return size[lab] >= least


def rectangles(mask):
    """Greedy cover of a 2D mask by rectangles (y0, y1, x0, x1), longest run first."""
    m = mask.copy()
    out = []
    ys, xs = np.nonzero(m)
    for y, x in zip(ys, xs):
        if not m[y, x]:
            continue
        def grow(first_x):
            y1, x1 = y + 1, x + 1
            for axis in ((1, 0) if first_x else (0, 1)):
                if axis:
                    while x1 < m.shape[1] and m[y:y1, x1].all():
                        x1 += 1
                else:
                    while y1 < m.shape[0] and m[y1, x:x1].all():
                        y1 += 1
            return y1, x1
        y1, x1 = max((grow(True), grow(False)), key=lambda e: (e[0] - y) * (e[1] - x))
        m[y:y1, x:x1] = False
        out.append((y, y1, x, x1))
    return out


def boxes3d(solid):
    """Cells -> boxes. Columns with the same vertical span are merged across the floor plan."""
    ny, nx, nz = solid.shape
    pad = np.zeros((ny, nx, 1), bool)
    d = np.diff(np.concatenate([pad, solid, pad], 2).astype(np.int8), axis=2)
    y, x, a = np.nonzero(d == 1)
    b = np.nonzero(d == -1)[2]
    out = []
    key = a * 1000 + b
    for k in np.unique(key):
        s = key == k
        yy, xx = y[s], x[s]
        oy, ox = yy.min(), xx.min()
        m = np.zeros((yy.max() - oy + 1, xx.max() - ox + 1), bool)
        m[yy - oy, xx - ox] = True
        out += [(r[0] + oy, r[1] + oy, r[2] + ox, r[3] + ox, k // 1000, k % 1000) for r in rectangles(m)]
    return np.array(out)


def driven_cells(XB, lo, shape, half=(.34, .32)):
    """Cells the robot body has covered. Nothing solid can stand there, so what is left is a person."""
    m = np.zeros(shape, np.uint8)
    box = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]]) * half
    for a, b in zip(XB[:-1], XB[1:]):
        turn = (b[2] - a[2] + np.pi) % (2 * np.pi) - np.pi
        n = 1 if np.hypot(*(b[:2] - a[:2])) > 1. else 8
        for f in np.linspace(0, 1, n, endpoint=False):
            x, y, h = a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]), a[2] + f * turn
            c, s = np.cos(h), np.sin(h)
            q = (box @ np.array([[c, s], [-s, c]]) + [x, y] - lo) / RES - .5
            cv2.fillConvexPoly(m, np.round(q * 16).astype(np.int32), 1, shift=4)
    return m > 0


def smooth_columns(solid, seen):
    """Fill vertical gaps up to 20 cm that no ray went through, so walls merge into tall boxes."""
    s = solid.copy()
    for g in (1, 2):
        for z in range(1, s.shape[2] - g):
            gap = s[:, :, z - 1] & s[:, :, z + g] & ~s[:, :, z:z + g].any(2) & (seen[:, :, z:z + g].max(2) < 2)
            s[:, :, z:z + g] |= gap[:, :, None]
    return s


def split_ceiling(solid):
    """Overhead cells -> one smoothed height per column. Tall overhead columns stay as walls."""
    k = int(round((CEIL - Z0) / DZ))
    up = solid[:, :, k:]
    flat = up.any(2) & (up.sum(2) <= 3)
    h = np.where(flat, up.argmax(2) + 1, 0).astype(np.uint8)
    med = cv2.medianBlur(h, 7)
    wall = solid.copy()
    wall[:, :, k:] &= ~flat[:, :, None]
    ceil = np.zeros_like(solid)
    y, x = np.nonzero(med)
    ceil[y, x, k + med[y, x] - 1] = True
    return wall, ceil & ~wall


def surface(solid):
    """Exposed cell faces merged into rectangles: vertices (n, 4, 3) in cell units, outward."""
    s = np.pad(solid, 1)
    quads = []
    for ax in range(3):
        for side in (0, 1):
            face = s & ~np.roll(s, 1 if side == 0 else -1, ax)
            face = np.moveaxis(face[1:-1, 1:-1, 1:-1], ax, 0)
            for p in np.flatnonzero(face.any((1, 2))):
                r = np.array(rectangles(face[p]))
                a, b, c, d = r.T.astype(float)
                w = np.full(len(r), p + side, float)
                q = np.stack([np.c_[a, c], np.c_[a, d], np.c_[b, d], np.c_[b, c]], 1)
                v = np.empty((len(r), 4, 3))
                v[:, :, ax] = w[:, None]
                v[:, :, [k for k in range(3) if k != ax]] = q
                quads.append(v)
    v = np.concatenate(quads)[:, :, [1, 0, 2]]           # (y, x, z) -> (x, y, z)
    return v


def quad_triangles(q, inside):
    """Two triangles per quad, wound to face away from the solid cells."""
    f = np.array([[0, 1, 2], [0, 2, 3]])
    n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    k = np.floor(q.mean(1) - .5 * n / np.linalg.norm(n, axis=1)[:, None] + 1e-4).astype(int)
    ok = ((k >= 0) & (k < np.array(inside.shape)[[1, 0, 2]])).all(1)
    good = np.zeros(len(q), bool)
    # centre of a merged face may sit on a cell edge; the nudge above picks one of its cells
    good[ok] = inside[k[ok, 1], k[ok, 0], k[ok, 2]]
    F = f[None] + 4 * np.arange(len(q))[:, None, None]
    F[~good] = F[~good][:, :, ::-1]
    return F.reshape(-1, 3)


def write_obj(path, V, F):
    with open(path, 'w') as o:
        np.savetxt(o, V, 'v %.3f %.3f %.3f')
        np.savetxt(o, F + 1, 'f %d %d %d')


def write_tiles(out, name, solid, lo, rel_z=Z0, dz=DZ, extra=None):
    """One OBJ per occupied tile, plus the joined mesh; returns the piece names.
    extra: {(ty, tx): (V, F)} smooth surface to join with the blocks of that tile."""
    extra = extra or {}
    names, VV, FF, nv = [], [], [], 0
    for y in range(0, solid.shape[0], TILE):
        for x in range(0, solid.shape[1], TILE):
            s = solid[y:y + TILE, x:x + TILE]
            more = extra.get((y // TILE, x // TILE))
            if s.sum() < 4 and more is None:
                continue
            V, F = np.zeros((0, 3)), np.zeros((0, 3), int)
            if s.any():
                q = surface(s)
                F = quad_triangles(q, s)
                V = q.reshape(-1, 3) * [RES, RES, dz] + [x * RES + lo[0], y * RES + lo[1], rel_z]
            if rel_z == Z0:
                V[V[:, 2] < Z0 + 1e-6, 2] = 0.          # no slit between walls and floor
            if more is not None:
                F = np.vstack([F, more[1] + len(V)])
                V = np.vstack([V, more[0]])
            if np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1).sum() < .02:
                continue                            # MuJoCo refuses a mesh with next to no surface
            n = f'{name}_{y // TILE}_{x // TILE}'
            write_obj(out / 'mesh' / f'{n}.obj', V, F)
            names.append(n)
            VV.append(V)
            FF.append(F + nv)
            nv += len(V)
    write_obj(out / f'{name}.obj', np.vstack(VV), np.vstack(FF))
    return names, sum(map(len, FF))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('work', type=Path)
    ap.add_argument('map_yaml', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--holdout', type=int, default=0, help='leave out every Nth keyframe (0 = use all)')
    ap.add_argument('--yaw', type=float, help='building angle in degrees (default: measured)')
    ap.add_argument('--min-hits', type=int, default=3)
    ap.add_argument('--blocks', action='store_true', help='plain 5 cm blocks, no smooth surface')
    ap.add_argument('--no-planes', action='store_true', help='smooth surface without flat walls and sharp corners')
    ap.add_argument('--surface', type=Path, help='ready-made surface from nksr_mesh.py instead of our own')
    ap.add_argument('--reach', type=float, default=.03, help='with --surface: points this close to a wall plane move onto it')
    ap.add_argument('--no-rest', action='store_true', help='with --surface: no blocks where the surface has nothing')
    ap.add_argument('--ratio', type=float, default=.5, help='hits / (hits + looked through)')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    z = np.load(a.work / 'kf.npz')
    X = np.load(a.work / 'X.npy')
    pts = z['p']
    off = np.r_[0, np.cumsum(z['n'])]
    use = np.array([i for i in range(len(X)) if not a.holdout or i % a.holdout != a.holdout // 2])
    tilt = floor_tilt(pts, off)
    if a.yaw is None:
        sm = []
        for i in range(0, len(X), 6):
            p = pts[off[i]:off[i + 1]]
            p = p[(p[:, 2] > .5) & (p[:, 2] < 2)][::4]
            c, s = np.cos(X[i, 2]), np.sin(X[i, 2])
            sm.append(p[:, :2] @ np.array([[c, s], [-s, c]]) + X[i, :2])
        yaw = building_yaw(np.vstack(sm))
    else:
        yaw = np.radians(a.yaw)
    # b-frame: map frame turned by -yaw
    c, s = np.cos(yaw), np.sin(yaw)
    M2B = np.array([[c, -s], [s, c]])          # row vectors: b = m @ M2B
    XB = np.c_[X[:, :2] @ M2B, X[:, 2] - yaw]
    lo = np.floor((XB[:, :2].min(0) - RMAX - 1) / RES) * RES
    nx, ny = np.ceil((XB[:, :2].max(0) + RMAX + 1 - lo) / RES).astype(int)
    nz = int(round((Z1 - Z0) / DZ))
    print(f'keyframes used {len(use)} of {len(X)}, building angle {np.degrees(yaw):.2f} deg, grid {ny}x{nx}x{nz}', flush=True)
    cache = a.work / f'counts_{a.holdout}_{RES}_{DZ}_{np.degrees(yaw):.2f}.npz'
    if cache.exists():
        hit, thru, fl = (np.load(cache)[k] for k in ('hit', 'thru', 'fl'))
    else:
        hit, thru, fl = count_cells(pts, off, XB, use, tilt, lo, (ny, nx, nz))
        np.savez(cache, hit=hit, thru=thru, fl=fl)
    solid = (hit >= a.min_hits) & (hit > a.ratio * (hit.astype(np.int32) + thru))
    print('cells hit', int((hit >= a.min_hits).sum()), 'dropped as seen-through', int(((hit >= a.min_hits) & ~solid).sum()))
    swept = driven_cells(XB, lo, (ny, nx))
    k2 = int(round((2. - Z0) / DZ))
    print('cells cleared on the driven path', int(solid[swept][:, :k2].sum()))
    solid[swept, :k2] = False
    solid = drop_specks(solid)
    solid = smooth_columns(solid, thru)

    # masks from the sealed 2D map, looked up at each b-frame cell
    txt = a.map_yaml.read_text()
    org = np.array([float(v) for v in re.search(r'origin:\s*\[(.*?),(.*?),', txt).groups()])
    mres = float(re.search(r'resolution:\s*(\S+)', txt).group(1))
    img = cv2.imread(str(a.map_yaml.parent / re.search(r'image:\s*(\S+)', txt).group(1)), 0)[::-1]
    raw = cv2.imread(str(a.map_yaml.with_name(a.map_yaml.stem + '_raw.pgm')), 0)[::-1]
    void = np.load(a.work / 'void.npz')['cross']
    gy, gx = np.mgrid[0:ny, 0:nx]
    mp = (np.c_[gx.ravel(), gy.ravel()] + .5) * RES + lo
    k = np.floor((mp @ M2B.T - org) / mres).astype(int)
    ok = ((k >= 0) & (k < img.shape[::-1])).all(1)

    def look(im, fill):
        o = np.full(len(k), fill, im.dtype)
        o[ok] = im[k[ok, 1], k[ok, 0]]
        return o.reshape(ny, nx)
    cross = cv2.morphologyEx((void >= 2).astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2)))
    hole = look(cross, 0) > 0
    bar = look(((img == 0) & (raw != 0)).astype(np.uint8), 0)
    bar = cv2.morphologyEx(bar, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0

    disc = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    seen = cv2.morphologyEx((fl >= 2).astype(np.uint8), cv2.MORPH_CLOSE, disc(round(.3 / RES))) > 0
    g = np.floor((XB[:, :2] - lo) / RES).astype(int)
    path = np.zeros((ny, nx), np.uint8)
    cv2.polylines(path, [g.astype(np.int32)[:, None]], False, 1, 1)
    path = cv2.dilate(path, disc(round(.3 / RES))) > 0
    floor = (seen | path) & ~(hole & ~path)
    n, lab, st, _ = cv2.connectedComponentsWithStats((~floor).astype(np.uint8), connectivity=4)
    holey = np.bincount(lab.ravel(), hole.ravel(), n) > 0
    small = (st[:, 4] * RES ** 2 < 4.) & ~holey      # unseen patches under furniture
    small[0] = False
    floor |= small[lab]

    solid[:, :, 0] |= solid[:, :, 1] & (thru[:, :, 0] < 2)      # skirting the lidar cannot see
    walls, ceil = split_ceiling(solid)
    look_wall, look_ceil, sm_wall, sm_ceil = walls, ceil, {}, {}
    if not a.blocks:
        import smooth_surface as ss

        def frames():
            for i in use:
                p = level(pts[off[i]:off[i + 1]], tilt)
                r = np.hypot(p[:, 0], p[:, 1])
                p = p[(r < RMAX) & ~((abs(p[:, 0]) < .37) & (abs(p[:, 1]) < .34)) & (p[:, 2] > Z0)]
                c, s = np.cos(XB[i, 2]), np.sin(XB[i, 2])
                R = np.array([[c, s], [-s, c]])
                yield np.c_[p[:, :2] @ R + XB[i, :2], p[:, 2]], np.r_[SENSOR[:2] @ R + XB[i, :2], SENSOR[2]]
        through = (thru >= 3) & (thru > hit)
        pieces, covered, info = ss.build(solid, hit >= a.min_hits, swept, frames, lo, Z0, TILE, DEV, through, not a.no_planes, a.surface, a.reach)
        if info:
            np.savez_compressed(a.out / 'planes.npz', **{k: v.astype('f4') if v.dtype.kind == 'f' else v for k, v in info.items()}, yaw=yaw, lo=lo)
        rest = drop_specks(solid & ~covered, 4)
        if a.no_rest:
            rest[:] = False
        look_wall, look_ceil = split_ceiling(rest)
        for k, (V, F) in pieces.items():
            n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
            top = (V[F].mean(1)[:, 2] > CEIL) & (abs(n[:, 2]) > .7 * np.linalg.norm(n, axis=1))
            for m, d in ((~top, sm_wall), (top, sm_ceil)):
                if m.sum() > 8:
                    d[k] = ss.thin(V, F[m])
        print(f'cells left as blocks: {int(rest.sum())} of {int(solid.sum())}')
    (a.out / 'mesh').mkdir(exist_ok=True)
    for old in (a.out / 'mesh').glob('*.obj'):
        old.unlink()
    tiles, tris = {}, {}
    for name, cells, kw in (('wall', look_wall, dict(extra=sm_wall)), ('ceiling', look_ceil, dict(extra=sm_ceil)), ('floor', floor[:, :, None], dict(rel_z=-.1, dz=.1)),
                            ('barrier', bar[:, :, None], dict(rel_z=0., dz=1.))):
        tiles[name], tris[name] = write_tiles(a.out, name, cells, lo, **kw)
    nb = int(round((BODY - Z0) / DZ))
    low = walls[:, :, :nb]
    col = {'wall': boxes3d(low), 'floor': np.array([(*r, 0, 1) for r in rectangles(floor)]), 'barrier': np.array([(*r, 0, 1) for r in rectangles(bar)])}
    zr = {'wall': (Z0, DZ), 'floor': (-.1, .1), 'barrier': (0., 1.)}
    q = f'{np.cos(yaw / 2):.8f} 0 0 {np.sin(yaw / 2):.8f}'
    group = {'floor': 0, 'wall': 1, 'ceiling': 2, 'barrier': 3}
    rgba = {'floor': '.55 .55 .52 1', 'wall': '.80 .82 .86 1', 'ceiling': '.6 .7 .8 1', 'barrier': '.9 .2 .2 1'}
    for name in tiles:
        with open(a.out / f'{name}.xml', 'w') as o:
            o.write('<mujocoinclude>\n<asset>\n')
            o.writelines(f'<mesh name="{n}" file="{n}.obj" inertia="shell"/>\n' for n in tiles[name])
            o.write('</asset>\n<worldbody>\n')
            o.writelines(f'<body name="{n}" quat="{q}"><geom class="look" type="mesh" mesh="{n}" group="{group[name]}" rgba="{rgba[name]}"/></body>\n' for n in tiles[name])
            if name in col:
                z0, dz = zr[name]
                o.write(f'<body name="{name}_solid" quat="{q}">\n')
                for b in col[name].astype(float):
                    if name == 'wall' and b[4] == 0:
                        b[4] = -Z0 / DZ                     # reach the floor
                    o.write('<geom class="solid" pos="%.3f %.3f %.3f" size="%.3f %.3f %.3f"/>\n' % (
                        (b[2] + b[3]) / 2 * RES + lo[0], (b[0] + b[1]) / 2 * RES + lo[1], (b[4] + b[5]) / 2 * dz + z0,
                        (b[3] - b[2]) / 2 * RES, (b[1] - b[0]) / 2 * RES, (b[5] - b[4]) / 2 * dz))
                o.write('</body>\n')
            o.write('</worldbody>\n</mujocoinclude>\n')
        print(f'{name}: {len(tiles[name])} mesh pieces, {tris[name]} triangles, {len(col.get(name, []))} collision boxes')
    # The joined OBJ files stay square to the building; meta.json has the turn back to the map frame.
    for nm, inc in (('scene', ('floor', 'wall', 'ceiling')), ('scene_barriers', ('floor', 'wall', 'ceiling', 'barrier'))):
        (a.out / f'{nm}.xml').write_text(
            f'<mujoco model="{a.map_yaml.stem}">\n<compiler meshdir="mesh"/>\n<option timestep="0.005"/>\n'
            '<visual><map znear="0.001" zfar="4"/><headlight ambient=".45 .45 .45"/><global offwidth="1920" offheight="1080"/></visual>\n'
            f'<statistic center="{X[0, 0]:.2f} {X[0, 1]:.2f} 0" extent="40"/>\n'
            '<default><default class="look"><geom contype="0" conaffinity="0"/></default>'
            '<default class="solid"><geom type="box" group="5" contype="1" conaffinity="0" rgba=".9 .5 .2 1"/></default></default>\n'
            + ''.join(f'<include file="{k}.xml"/>\n' for k in inc) + '</mujoco>\n')
    (a.out / 'meta.json').write_text(json.dumps(dict(
        map=a.map_yaml.name, building_yaw_deg=float(np.degrees(yaw)), res=[RES, RES, DZ], z_range=[Z0, Z1], range_used=RMAX,
        holdout=a.holdout, smooth=not a.blocks, surface=a.surface.name if a.surface else None, tilt=tilt.tolist(), sensor=SENSOR.tolist(), start=X[0].tolist(),
        triangles=tris, collision_boxes={k: len(v) for k, v in col.items()}, floor_m2=float(floor.sum() * RES ** 2)), indent=1))
    np.savez_compressed(a.out / 'grid.npz', solid=np.packbits(solid), shape=solid.shape, floor=floor, hole=hole, barrier=bar, lo=lo, yaw=yaw)


if __name__ == '__main__':
    main()
