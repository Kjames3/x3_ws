#!/usr/bin/env python3
"""Pure-NumPy inference for runtime Livox person scoring and pairwise revival.

Zero PyTorch dependency at runtime:
  - PartEdgeNetNumpy: Clean128 (config/clean_partnet128_deploy.npz, ~8.9 ms @ B=8 on Orin CPU)
  - PointNet96Numpy: legacy PointNet-96 (pointnet96_deploy.npz)
  - SiameseAssocNumpy: Siamese-v2 (config/assoc_scorer_v2_deploy.npz, ~1.1 ms @ B=8 + 0.1 ms/pairs)
"""
import math
import os
import pathlib

import numpy as np

try:
    from yahboomcar_bringup import cluster_features as cf
except ImportError:
    import cluster_features as cf  # type: ignore

KF_INDICES = (0, 2, 5, 14, 15)  # [r_cand, log1p_n, z_hi, width, depth] in cluster_features.NAMES
KF_FIELDS = tuple(f'kf{i}' for i in range(5))
SIAM_EMB_DIM = 64
SIAM_FIELDS = tuple(f'se{i}' for i in range(SIAM_EMB_DIM))
DEFAULT_SENSOR_CFG = {'sensor_z': 0.31, 'fov_top_tan': 1.28, 'fov_bottom_tan': 0.1317}


def resolve_model_path(env_var, default_name):
    """Resolve explicit env override or search repo/install config/<default_name>."""
    explicit = os.environ.get(env_var, '').strip()
    if explicit:
        return explicit
    here = pathlib.Path(__file__).resolve()
    for base in [pathlib.Path.cwd(), *here.parents]:
        cand = base / 'config' / default_name
        if cand.is_file():
            return str(cand)
        cand2 = base / 'share' / 'yahboomcar_bringup' / 'config' / default_name
        if cand2.is_file():
            return str(cand2)
    return str(here.parents[3] / 'config' / default_name)


def _silu(x):
    return x / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _conv1d_bn_silu(x, w, b, mean, var, gamma, beta, eps=1e-5):
    """x: (B, N, C_in) -> (B, N, C_out) for kernel_size=1 Conv1d + BatchNorm1d + SiLU."""
    y = x @ w[:, :, 0].T
    if b is not None:
        y = y + b[None, None, :]
    scale = gamma / np.sqrt(var + eps)
    y = (y - mean[None, None, :]) * scale[None, None, :] + beta[None, None, :]
    return _silu(y)


def _linear_bn_silu(x, w, b, mean, var, gamma, beta, eps=1e-5):
    """x: (B, D_in) -> (B, D_out)."""
    y = x @ w.T + b[None, :]
    scale = gamma / np.sqrt(var + eps)
    y = (y - mean[None, :]) * scale[None, :] + beta[None, :]
    return _silu(y)


def _load_bn_linear(d, lin_prefix, bn_prefix):
    return (
        d[f'{lin_prefix}__weight'].astype(np.float32),
        d[f'{lin_prefix}__bias'].astype(np.float32) if f'{lin_prefix}__bias' in d else None,
        d[f'{bn_prefix}__running_mean'].astype(np.float32),
        d[f'{bn_prefix}__running_var'].astype(np.float32),
        d[f'{bn_prefix}__weight'].astype(np.float32),
        d[f'{bn_prefix}__bias'].astype(np.float32),
    )


def sample_cand_pts(wx, wy, z, mask, cx, cy, ox, oy, n_pts=96, rng=None):
    """Build deterministic or random (n_pts, 4) ray-aligned crop for one candidate."""
    px, py, pz = wx[mask], wy[mask], z[mask]
    n_raw = len(px)
    out = np.zeros((n_pts, 4), dtype=np.float32)
    if n_raw == 0:
        return out
    dx_s, dy_s = cx - ox, cy - oy
    r = max(float(np.hypot(dx_s, dy_s)), 1e-3)
    ux, uy = dx_s / r, dy_s / r
    dx, dy = px - cx, py - cy
    along = dx * ux + dy * uy
    across = -dx * uy + dy * ux
    rc = np.hypot(px - ox, py - oy) - r
    if n_raw >= n_pts:
        if rng is None:
            idx = np.linspace(0, n_raw - 1, n_pts, dtype=np.int64)
        else:
            idx = rng.choice(n_raw, size=n_pts, replace=False)
    else:
        if rng is None:
            idx = np.arange(n_pts, dtype=np.int64) % n_raw
        else:
            idx = rng.choice(n_raw, size=n_pts, replace=True)
    out[:, 0] = along[idx]
    out[:, 1] = across[idx]
    out[:, 2] = pz[idx]
    out[:, 3] = rc[idx]
    return out


def extract_cand_inputs(wx, wy, z, cands, origin, sensor=None, n_pts=96):
    """Extract (B, n_pts, 4) point crops and (B, 24) cluster_features for candidate rows."""
    n = len(cands)
    if n == 0:
        return np.zeros((0, n_pts, 4), dtype=np.float32), np.zeros((0, len(cf.NAMES)), dtype=np.float32)
    ox, oy = float(origin[0]), float(origin[1])
    sensor_cfg = DEFAULT_SENSOR_CFG if sensor is None else sensor
    pts_b = np.zeros((n, n_pts, 4), dtype=np.float32)
    feat_b = np.zeros((n, len(cf.NAMES)), dtype=np.float32)
    for j in range(n):
        r = cands[j]
        cand9 = r[:9]
        m = cf.crop(wx, wy, z, cand9)
        pts_b[j] = sample_cand_pts(wx, wy, z, m, float(cand9[0]), float(cand9[1]), ox, oy, n_pts=n_pts)
        feat_b[j] = cf.features(wx[m], wy[m], z[m], origin=(ox, oy), sensor=sensor_cfg)
    return pts_b, feat_b


def _batch_knn_features(pts, k=6):
    """pts: (B, N, 4) float32 -> (B, N, 8) adding local k-NN geometry."""
    b, n, _ = pts.shape
    xyz = pts[:, :, :3].astype(np.float32)
    diff = xyz[:, :, None, :] - xyz[:, None, :, :]
    d = np.sqrt(np.maximum(0.0, np.sum(diff * diff, axis=-1)))
    idx_diag = np.arange(n)
    d[:, idx_diag, idx_diag] = -1.0
    part = np.argpartition(d, k, axis=2)[:, :, :k + 1]
    part_d = np.take_along_axis(d, part, axis=2)
    order = np.argsort(part_d, axis=2)[:, :, 1:k + 1]
    nbr_idx = np.take_along_axis(part, order, axis=2)
    nbr_d = np.take_along_axis(part_d, order, axis=2)

    b_idx = np.arange(b)[:, None, None]
    nbr_xyz = xyz[b_idx, nbr_idx]
    dz = nbr_xyz[:, :, :, 2] - xyz[:, :, 2:3]
    mean_d = nbr_d.mean(axis=2, keepdims=True)
    mean_abs_dz = np.abs(dz).mean(axis=2, keepdims=True)
    std_z = nbr_xyz[:, :, :, 2].std(axis=2, ddof=1, keepdims=True)
    mean_dxy = np.hypot(
        nbr_xyz[:, :, :, 0] - xyz[:, :, 0:1],
        nbr_xyz[:, :, :, 1] - xyz[:, :, 1:2],
    ).mean(axis=2, keepdims=True)
    return np.concatenate([pts.astype(np.float32), mean_d, mean_abs_dz, std_z, mean_dxy], axis=2)


def _masked_pool_np(h, mask):
    """h: (B, N, C), mask: (B, N, 1) -> (B, 2*C) [max, mean]."""
    m = mask.astype(np.float32)
    cnt = np.maximum(m.sum(axis=1), 1.0)
    mean_p = (h * m).sum(axis=1) / cnt
    h_masked = np.where(m > 0.5, h, -1e4)
    max_p = h_masked.max(axis=1)
    empty = m.sum(axis=1) < 0.5
    max_p = np.where(empty, 0.0, max_p)
    return np.concatenate([max_p, mean_p], axis=1)


class PointNet96Numpy:
    """Loads pointnet96_deploy.npz and runs pure-NumPy batch inference."""

    def __init__(self, npz_path):
        d = dict(np.load(npz_path))
        self.layers = [_load_bn_linear(d, f'enc__mlp__{ci}', f'enc__mlp__{bi}') for ci, bi in ((0, 1), (3, 4), (6, 7))]
        self.h0_w = d['head__0__weight'].astype(np.float32)
        self.h0_b = d['head__0__bias'].astype(np.float32)
        self.bn_h = (
            d['head__1__running_mean'].astype(np.float32),
            d['head__1__running_var'].astype(np.float32),
            d['head__1__weight'].astype(np.float32),
            d['head__1__bias'].astype(np.float32),
        )
        self.h4_w = d['head__4__weight'].astype(np.float32)
        self.h4_b = d['head__4__bias'].astype(np.float32)
        self.h6_w = d['head__6__weight'].astype(np.float32)
        self.h6_b = d['head__6__bias'].astype(np.float32)

    def predict_logits(self, pts):
        if len(pts) == 0:
            return np.zeros(0, dtype=np.float32)
        x = pts.astype(np.float32)
        for w, b, m, v, g, bt in self.layers:
            x = _conv1d_bn_silu(x, w, b, m, v, g, bt)
        z = np.concatenate([x.max(axis=1), x.mean(axis=1)], axis=1)
        h = _linear_bn_silu(z, self.h0_w, self.h0_b, *self.bn_h)
        h = _silu(h @ self.h4_w.T + self.h4_b[None, :])
        return (h @ self.h6_w.T + self.h6_b[None, :])[:, 0].astype(np.float32)

    def predict_proba(self, pts):
        return _sigmoid(self.predict_logits(pts))


class PartEdgeNetNumpy:
    """Pure-NumPy inference for PartEdgeNet / Clean128 / PurePointPartNet (.npz)."""

    def __init__(self, npz_path):
        d = dict(np.load(npz_path))
        self.conv_layers = [_load_bn_linear(d, f'conv__{ci}', f'conv__{bi}') for ci, bi in ((0, 1), (3, 4), (6, 7))]
        self.has_feat = 'feat_net__1__weight' in d
        if self.has_feat:
            self.feat_mean = d['feat_mean'].astype(np.float32)
            self.feat_std = d['feat_std'].astype(np.float32)
            self.feat_layer = _load_bn_linear(d, 'feat_net__1', 'feat_net__2')
        self.fc1 = _load_bn_linear(d, 'fc1__0', 'fc1__1')
        self.fc_emb = _load_bn_linear(d, 'fc_emb__0', 'fc_emb__1')
        self.out_w = d['out__weight'].astype(np.float32)
        self.out_b = d['out__bias'].astype(np.float32)

    def predict_logits(self, pts, feat=None, chunk=256, p8=None):
        n = len(pts)
        if n == 0:
            return np.zeros(0, dtype=np.float32)
        out = np.zeros(n, dtype=np.float32)
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            h = _batch_knn_features(pts[s:e], k=6) if p8 is None else p8[s:e]
            for w, b, m, v, g, bt in self.conv_layers:
                h = _conv1d_bn_silu(h, w, b, m, v, g, bt)
            z = pts[s:e, :, 2:3]
            g_pool = np.concatenate([h.max(axis=1), h.mean(axis=1)], axis=1)
            leg_pool = _masked_pool_np(h, z < 0.80)
            tor_pool = _masked_pool_np(h, (z >= 0.80) & (z < 1.30))
            head_pool = _masked_pool_np(h, z >= 1.30)
            parts = [g_pool, leg_pool, tor_pool, head_pool]
            if self.has_feat:
                fn = ((feat[s:e].astype(np.float32) - self.feat_mean) / self.feat_std).astype(np.float32)
                parts.append(_linear_bn_silu(fn, *self.feat_layer))
            z_all = np.concatenate(parts, axis=1)
            e1 = _linear_bn_silu(z_all, *self.fc1)
            emb = _linear_bn_silu(e1, *self.fc_emb)
            out[s:e] = (emb @ self.out_w.T + self.out_b[None, :])[:, 0].astype(np.float32)
        return out

    def predict_proba(self, pts, feat=None, chunk=256, p8=None):
        return _sigmoid(self.predict_logits(pts, feat=feat, chunk=chunk, p8=p8))


class SiameseAssocNumpy:
    """Pure-NumPy inference for SiameseAssocNet (assoc_scorer_v2_deploy.npz)."""

    def __init__(self, npz_path):
        d = dict(np.load(npz_path))
        self.kin_mean = d['kin_mean'].astype(np.float32)
        self.kin_std = d['kin_std'].astype(np.float32)
        self.enc_layers = [_load_bn_linear(d, f'enc__{ci}', f'enc__{bi}') for ci, bi in ((0, 1), (3, 4))]
        self.h0 = _load_bn_linear(d, 'head__0', 'head__1')
        self.h4_w = d['head__4__weight'].astype(np.float32)
        self.h4_b = d['head__4__bias'].astype(np.float32)
        self.h6_w = d['head__6__weight'].astype(np.float32)
        self.h6_b = d['head__6__bias'].astype(np.float32)

    def encode(self, pts):
        if len(pts) == 0:
            return np.zeros((0, SIAM_EMB_DIM), dtype=np.float32)
        h = pts.astype(np.float32)
        for w, b, m, v, g, bt in self.enc_layers:
            h = _conv1d_bn_silu(h, w, b, m, v, g, bt)
        e = h.max(axis=1)
        norm = np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)
        return (e / norm).astype(np.float32)

    @staticmethod
    def pair_kinematics(kf_a, kf_b, dist, dt):
        """kf_*: [r_cand, log1p_n, z_hi, width, depth] -> 9-dim kinematics vector."""
        dt_s = max(0.05, float(dt))
        return [
            float(dist),
            dt_s,
            min(4.0, float(dist) / dt_s),
            abs(float(kf_b[2] - kf_a[2])),
            abs(float(kf_b[3] - kf_a[3])),
            abs(float(kf_b[4] - kf_a[4])),
            abs(float(kf_b[1] - kf_a[1])),
            float(kf_a[0]),
            float(kf_b[0]),
        ]

    def score_embeddings(self, ea, eb, kin):
        if len(kin) == 0:
            return np.zeros(0, dtype=np.float32)
        kn = ((np.asarray(kin, dtype=np.float32) - self.kin_mean) / self.kin_std).astype(np.float32)
        ea = np.asarray(ea, dtype=np.float32)
        eb = np.asarray(eb, dtype=np.float32)
        cos_sim = np.sum(ea * eb, axis=1, keepdims=True)
        z = np.concatenate([np.abs(ea - eb), ea * eb, cos_sim, kn], axis=1)
        h = _linear_bn_silu(z, *self.h0)
        h = _silu(h @ self.h4_w.T + self.h4_b[None, :])
        lg = (h @ self.h6_w.T + self.h6_b[None, :])[:, 0]
        return _sigmoid(lg).astype(np.float32)
