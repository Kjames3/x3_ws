"""Turn a ready-made surface (nksr_mesh.py) into mesh pieces for build_twin.py, with our flat walls and sharp corners.

1. Triangles away from solid cells and small loose flakes are removed.
2. Points near the planes of planes.py move onto them; the move fades out over the neighbouring points.
3. Open lower edges close to the floor are extended down to it.
"""
import numpy as np
import scipy.sparse.csgraph
from scipy import ndimage, sparse

SPECK = 40              # loose pieces with fewer triangles are removed


def normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    m = np.zeros_like(V)
    for k in range(3):
        np.add.at(m, F[:, k], n)
    return n, m / np.maximum(np.linalg.norm(m, axis=1), 1e-12)[:, None]


def tidy(V, F):
    u, i = np.unique(F, return_inverse=True)
    return V[u], i.reshape(-1, 3)


def flatten(V, F, snapper, reach, rings=4, fade=.6):
    N = normals(V, F)[1]
    M, used = snapper(V, N, reach)
    D = np.where(used[:, None] > 0, M - V, 0.)
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e = np.vstack([e, e[:, ::-1]])
    G = sparse.csr_matrix((np.ones(len(e), np.float32), (e[:, 0], e[:, 1])), (len(V), len(V)))
    deg = np.maximum(np.asarray(G.sum(1)).ravel(), 1)
    free = used == 0
    for _ in range(rings):
        D[free] = (G @ D / deg[:, None])[free] * fade
    return V + D, np.bincount(used, minlength=4)


def skirt(V, F, below=.16):
    """Straight strips from open edges near the floor down to z = 0."""
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    key = np.sort(e, 1)
    _, i, n = np.unique(key[:, 0] * len(V) + key[:, 1], return_index=True, return_counts=True)
    e = e[i[n == 1]]
    e = e[(V[e, 2] < below).all(1) & (V[e, 2] > 0).all(1)]
    u, k = np.unique(e, return_inverse=True)
    k = k.reshape(-1, 2) + len(V)
    foot = V[u].copy()
    foot[:, 2] = 0.
    return np.vstack([V, foot]), np.vstack([F, np.c_[e[:, 1], e[:, 0], k[:, 0]], np.c_[e[:, 1], k[:, 0], k[:, 1]]])


def build(path, solid, snapper, planes_info, lo, z0, res, dz, tile, reach=.03):
    z = np.load(path)
    V, F = z['V'].astype(float), z['F'].astype(np.int64)
    # wind the triangles to face the room: PhysX ignores back faces
    from scipy.spatial import cKDTree
    c, on = planes_info['centre'], planes_info['label'] >= 0
    pick = np.random.default_rng(0).choice(np.flatnonzero(on), 20000)
    d, i = cKDTree(V).query(c[pick], distance_upper_bound=.05)
    s = (normals(V, F)[1][np.minimum(i, len(V) - 1)] * planes_info['normal'][pick]).sum(1)[np.isfinite(d)]
    print(f'triangles facing the room: {(s > 0).mean():.0%}' + (', turned around' if (s > 0).mean() < .5 else ''), flush=True)
    assert abs((s > 0).mean() - .5) > .4, 'triangles face both ways'
    if (s > 0).mean() < .5:
        F = F[:, ::-1]
    near = ndimage.binary_dilation(solid, np.ones((3, 3, 3), bool))
    k = np.floor((V[F].mean(1) - [lo[0], lo[1], z0]) / [res, res, dz]).astype(int)
    k[:, 2] = np.clip(k[:, 2], 0, solid.shape[2] - 1)
    ok = ((k[:, :2] >= 0) & (k[:, :2] < [solid.shape[1], solid.shape[0]])).all(1)
    ok[ok] = near[k[ok, 1], k[ok, 0], k[ok, 2]]
    print(f'triangles away from solid cells removed: {(~ok).mean():.1%} of {len(F)}', flush=True)
    V, F = tidy(V, F[ok])
    G = sparse.coo_matrix((np.ones(2 * len(F), np.int8), (np.r_[F[:, 0], F[:, 0]], np.r_[F[:, 1], F[:, 2]])), (len(V), len(V)))
    part = sparse.csgraph.connected_components(G, directed=False)[1][F[:, 0]]
    ok = np.bincount(part)[part] >= SPECK
    print(f'loose flakes removed: {(~ok).mean():.1%}', flush=True)
    V, F = tidy(V, F[ok])
    if reach > 0:
        V, used = flatten(V, F, snapper, reach)
        print('surface points on 0, 1, 2, 3 planes:', used.tolist(), flush=True)
    V, F = skirt(V, F)
    V[:, 2] = np.maximum(V[:, 2], 0)
    F = F[np.linalg.norm(normals(V, F)[0], axis=1) > 1e-9]          # VTK crashes on triangles without area
    c = V[F].mean(1)
    k = np.floor((c - [lo[0], lo[1], z0]) / [res, res, dz]).astype(int)
    k = np.clip(k, 0, np.array(solid.shape)[[1, 0, 2]] - 1)
    hit = np.zeros(solid.shape, bool)
    hit[k[:, 1], k[:, 0], k[:, 2]] = True
    t = k[:, :2] // tile
    key = t[:, 1] * 100000 + t[:, 0]
    order = np.argsort(key, kind='stable')
    out = {}
    for part in np.split(order, np.flatnonzero(np.diff(key[order])) + 1):
        out[int(t[part[0], 1]), int(t[part[0], 0])] = tidy(V, F[part])
    return out, ndimage.binary_dilation(hit, np.ones((3, 3, 3), bool))
