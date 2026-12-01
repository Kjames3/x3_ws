#!/usr/bin/env python3
"""Run 1: 3D PointNet + Temporal Tracklet GRU Lidar Person Classifier (Python 3.8 + CUDA).

Compares 4 models on 5-fold run-grouped cross-validation (never splitting a run):
  1. HGB-24        -- sklearn HistGradientBoostingClassifier on 24 scalar features
  2. PointNet-96   -- lightweight PointNet directly on 96-pt ray-aligned 3D crops
  3. FusionNet     -- PointNet-96 + 24 scalar features fused MLP
  4. TrackletGRU   -- causal GRU over tracklet windows (up to 10 frames) combining
                      FusionNet embeddings + ego-compensated motion features

Also trains final deployable full-dataset models and exports pure-numpy .npz weights.
"""
import argparse
import json
import os
import pathlib
import time

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

BANDS = ((0, 2), (2, 4), (4, 6), (6, 8))
CROWD_RUNS = {'busy-r1', 'busy-r2', 'group-r1', 'crowd-r1', 'crowd-r2', 'crowd-r3', 'crowd-r4'}
EMPTY_RUNS = {'empty-r1', 'yard-empty-r1', 'seeded-empty-r1', 'seededlive-empty-r1', 'seeded-couch-empty-r1'}
SEATED_SUBSTRS = ('seated', 'desk', 'furniture-r1', 'goal-on-r4', 'side-sit')


def is_seated_run(rname):
    return any(s in rname for s in SEATED_SUBSTRS)


def make_run_folds(runs, y, is_empty, n_folds=5, seed=42):
    """Assign each unique run to one of n_folds, balancing crowd/seated/empty/other."""
    rng = np.random.default_rng(seed)
    uniq = sorted(set(runs.tolist()))
    buckets = {'crowd': [], 'seated': [], 'empty': [], 'other': []}
    for r in uniq:
        if r in EMPTY_RUNS:
            buckets['empty'].append(r)
        elif r in CROWD_RUNS:
            buckets['crowd'].append(r)
        elif is_seated_run(r):
            buckets['seated'].append(r)
        else:
            buckets['other'].append(r)
    fold_of_run = {}
    for bname, rlist in buckets.items():
        rng.shuffle(rlist)
        for i, r in enumerate(rlist):
            fold_of_run[r] = i % n_folds
    return np.array([fold_of_run[r] for r in runs], dtype=np.int32), fold_of_run


class PointCandDataset(Dataset):
    def __init__(self, pts, feat, y, feat_mean, feat_std, augment=False):
        self.pts = pts
        self.feat = ((feat - feat_mean) / feat_std).astype(np.float32)
        self.y = y.astype(np.float32)
        self.augment = augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        p = self.pts[idx].astype(np.float32).copy()  # (96, 4): along, across, z, r_cand
        f = self.feat[idx]
        if self.augment:
            # Mirror across sensor line-of-sight (across -> -across)
            if np.random.rand() < 0.5:
                p[:, 1] = -p[:, 1]
            # Small yaw jitter around candidate center
            ang = np.random.uniform(-0.18, 0.18)
            ca, sa = np.cos(ang), np.sin(ang)
            ax0, ay0 = p[:, 0].copy(), p[:, 1].copy()
            p[:, 0] = ca * ax0 - sa * ay0
            p[:, 1] = sa * ax0 + ca * ay0
            # Point coordinate jitter (1.2 cm std) + vertical jitter (2 cm)
            p[:, :2] += np.random.normal(0.0, 0.012, size=(p.shape[0], 2)).astype(np.float32)
            p[:, 2] += np.random.normal(0.0, 0.015, size=(p.shape[0],)).astype(np.float32)
            # Random point dropout (replace up to 20% of points with point 0)
            if np.random.rand() < 0.5:
                drop = np.random.rand(p.shape[0]) < np.random.uniform(0.05, 0.25)
                if not drop.all():
                    keep_idx = np.flatnonzero(~drop)
                    repl = np.random.choice(keep_idx, size=int(drop.sum()), replace=True)
                    p[drop] = p[repl]
        return torch.from_numpy(p), torch.from_numpy(f), torch.tensor(self.y[idx], dtype=torch.float32)


class PointNetEncoder(nn.Module):
    def __init__(self, in_ch=4, emb_dim=128):
        super(PointNetEncoder, self).__init__()
        self.mlp = nn.Sequential(
            nn.Conv1d(in_ch, 48, 1),
            nn.BatchNorm1d(48),
            nn.SiLU(),
            nn.Conv1d(48, 96, 1),
            nn.BatchNorm1d(96),
            nn.SiLU(),
            nn.Conv1d(96, emb_dim, 1),
            nn.BatchNorm1d(emb_dim),
            nn.SiLU(),
        )

    def forward(self, pts):
        # pts: (B, N, 4) -> (B, 4, N)
        x = pts.transpose(1, 2).contiguous()
        h = self.mlp(x)
        h_max = h.max(dim=2)[0]
        h_mean = h.mean(dim=2)
        return torch.cat([h_max, h_mean], dim=1)  # (B, 2*emb_dim)


class PointNetClassifier(nn.Module):
    def __init__(self, feat_dim=24, emb_dim=128, use_feat=True):
        super(PointNetClassifier, self).__init__()
        self.use_feat = use_feat
        self.enc = PointNetEncoder(4, emb_dim)
        in_head = 2 * emb_dim + (64 if use_feat else 0)
        if use_feat:
            self.feat_net = nn.Sequential(
                nn.Linear(feat_dim, 64),
                nn.BatchNorm1d(64),
                nn.SiLU(),
            )
        self.head = nn.Sequential(
            nn.Linear(in_head, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward_emb(self, pts, feat):
        pe = self.enc(pts)
        if self.use_feat:
            fe = self.feat_net(feat)
            return torch.cat([pe, fe], dim=1)
        return pe

    def forward(self, pts, feat):
        z = self.forward_emb(pts, feat)
        return self.head(z).squeeze(-1)


class TrackletSeqDataset(Dataset):
    """Build per-tracklet causal sequences up to seq_len frames."""
    def __init__(self, seq_x, seq_y, seq_len_valid):
        self.seq_x = seq_x
        self.seq_y = seq_y
        self.seq_len_valid = seq_len_valid

    def __len__(self):
        return len(self.seq_y)

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.seq_x[idx]),
            torch.tensor(self.seq_y[idx], dtype=torch.float32),
            torch.tensor(self.seq_len_valid[idx], dtype=torch.long),
        )


class TrackletGRU(nn.Module):
    def __init__(self, in_dim, hidden=96):
        super(TrackletGRU, self).__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.gru = nn.GRU(hidden, hidden, num_layers=1, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, 64),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 1),
        )

    def forward(self, x, lengths):
        # x: (B, T, D), lengths: (B,)
        h = self.proj(x)
        out, _ = self.gru(h)
        idx = (lengths - 1).clamp(min=0)
        b = torch.arange(x.size(0), device=x.device)
        last_gru = out[b, idx]
        last_cur = h[b, idx]
        return self.head(torch.cat([last_gru, last_cur], dim=1)).squeeze(-1)


def compute_pos_weight(y):
    npos = max(1, int((y == 1).sum()))
    nneg = max(1, int((y == 0).sum()))
    return float(nneg) / float(npos)


def train_pointnet_fold(pts_tr, X_tr, y_tr, pts_va, X_va, y_va, use_feat, dev, epochs=18, batch=512, lr=1.5e-3):
    fmean = X_tr.mean(axis=0)
    fstd = X_tr.std(axis=0) + 1e-4
    ds_tr = PointCandDataset(pts_tr, X_tr, y_tr, fmean, fstd, augment=True)
    ds_va = PointCandDataset(pts_va, X_va, y_va, fmean, fstd, augment=False)
    dl_tr = DataLoader(ds_tr, batch_size=batch, shuffle=True, num_workers=4, pin_memory=True, drop_last=False)
    dl_va = DataLoader(ds_va, batch_size=1024, shuffle=False, num_workers=2, pin_memory=True)

    model = PointNetClassifier(feat_dim=X_tr.shape[1], emb_dim=128, use_feat=use_feat).to(dev)
    pw = torch.tensor([min(8.0, compute_pos_weight(y_tr))], dtype=torch.float32, device=dev)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_ap = -1.0
    best_state = None
    for ep in range(epochs):
        model.train()
        for bp, bf, by in dl_tr:
            bp = bp.to(dev, non_blocking=True)
            bf = bf.to(dev, non_blocking=True)
            by = by.to(dev, non_blocking=True)
            opt.zero_grad()
            logits = model(bp, bf)
            loss = crit(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        preds = []
        with torch.no_grad():
            for bp, bf, _ in dl_va:
                bp = bp.to(dev, non_blocking=True)
                bf = bf.to(dev, non_blocking=True)
                preds.append(torch.sigmoid(model(bp, bf)).cpu().numpy())
        p_va = np.concatenate(preds) if preds else np.zeros(0)
        if len(np.unique(y_va)) == 2:
            ap = average_precision_score(y_va, p_va)
        else:
            ap = 0.0
        if ap > best_ap:
            best_ap = ap
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return model, fmean, fstd


def predict_pointnet(model, pts, X, fmean, fstd, dev):
    ds = PointCandDataset(pts, X, np.zeros(len(X)), fmean, fstd, augment=False)
    dl = DataLoader(ds, batch_size=1024, shuffle=False, num_workers=2, pin_memory=True)
    probs = []
    embs = []
    model.eval()
    with torch.no_grad():
        for bp, bf, _ in dl:
            bp = bp.to(dev, non_blocking=True)
            bf = bf.to(dev, non_blocking=True)
            z = model.forward_emb(bp, bf)
            lg = model.head(z).squeeze(-1)
            probs.append(torch.sigmoid(lg).cpu().numpy())
            embs.append(z.cpu().numpy())
    return np.concatenate(probs), np.vstack(embs)


def build_tracklet_windows(indices, track, t, xy, robot_xy, robot_speed, X, probs, seq_len=10):
    """Build causal sliding windows of length <= seq_len per tracklet.
    Returns: seq_x (M, seq_len, D), seq_len_valid (M,), orig_idx (M,)
    """
    # Map each candidate index to its tracklet sorted by time
    by_tr = {}
    for idx in indices:
        tr = int(track[idx])
        if tr < 0:
            by_tr.setdefault(-1000000 - int(idx), []).append(int(idx))
        else:
            by_tr.setdefault(tr, []).append(int(idx))

    # Feature per step: [24 standardized-later X, single_frame_logit_prob, d_x, d_y, dt, step_speed, robot_speed]
    d_feat = X.shape[1] + 6
    seq_x = np.zeros((len(indices), seq_len, d_feat), dtype=np.float32)
    seq_valid = np.zeros(len(indices), dtype=np.int64)
    out_orig = np.zeros(len(indices), dtype=np.int64)

    p_clamped = np.clip(probs, 1e-4, 1.0 - 1e-4)
    logits = np.log(p_clamped / (1.0 - p_clamped)).astype(np.float32)

    cur = 0
    for tr, id_list in by_tr.items():
        id_list.sort(key=lambda i: t[i])
        n = len(id_list)
        step_feats = np.zeros((n, d_feat), dtype=np.float32)
        for j, i in enumerate(id_list):
            step_feats[j, :X.shape[1]] = X[i]
            step_feats[j, X.shape[1]] = logits[i]
            if j > 0:
                ip = id_list[j - 1]
                dt = max(1e-3, min(2.0, float(t[i] - t[ip])))
                dx = float(xy[i, 0] - xy[ip, 0])
                dy = float(xy[i, 1] - xy[ip, 1])
                spd = min(3.5, float(np.hypot(dx, dy) / dt))
                # Ego-relative displacement magnitude & direction in sensor frame
                step_feats[j, X.shape[1] + 1] = dx
                step_feats[j, X.shape[1] + 2] = dy
                step_feats[j, X.shape[1] + 3] = dt
                step_feats[j, X.shape[1] + 4] = spd
            step_feats[j, X.shape[1] + 5] = min(2.0, float(robot_speed[i]))
        for j, i in enumerate(id_list):
            s = max(0, j - seq_len + 1)
            w = step_feats[s:j + 1]
            L = len(w)
            seq_x[cur, :L] = w
            seq_valid[cur] = L
            out_orig[cur] = i
            cur += 1
    return seq_x[:cur], seq_valid[:cur], out_orig[:cur]


def train_gru_fold(sx_tr, sl_tr, y_tr, sx_va, sl_va, y_va, dev, epochs=22, batch=512, lr=1.5e-3):
    # Normalize features over valid steps
    mask_tr = np.zeros(sx_tr.shape[:2], dtype=bool)
    for k, L in enumerate(sl_tr):
        mask_tr[k, :L] = True
    vals = sx_tr[mask_tr]
    mu = vals.mean(axis=0)
    sd = vals.std(axis=0) + 1e-4

    sx_tr_n = ((sx_tr - mu) / sd).astype(np.float32)
    sx_va_n = ((sx_va - mu) / sd).astype(np.float32)
    for k, L in enumerate(sl_tr):
        sx_tr_n[k, L:] = 0.0
    for k, L in enumerate(sl_va):
        sx_va_n[k, L:] = 0.0

    ds_tr = TrackletSeqDataset(sx_tr_n, y_tr, sl_tr)
    ds_va = TrackletSeqDataset(sx_va_n, y_va, sl_va)
    dl_tr = DataLoader(ds_tr, batch_size=batch, shuffle=True, num_workers=2, pin_memory=True)
    dl_va = DataLoader(ds_va, batch_size=1024, shuffle=False, num_workers=2, pin_memory=True)

    model = TrackletGRU(sx_tr.shape[2], hidden=96).to(dev)
    pw = torch.tensor([min(8.0, compute_pos_weight(y_tr))], dtype=torch.float32, device=dev)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_ap = -1.0
    best_state = None
    for ep in range(epochs):
        model.train()
        for bx, by, bl in dl_tr:
            bx = bx.to(dev, non_blocking=True)
            by = by.to(dev, non_blocking=True)
            bl = bl.to(dev, non_blocking=True)
            opt.zero_grad()
            loss = crit(model(bx, bl), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        model.eval()
        preds = []
        with torch.no_grad():
            for bx, _, bl in dl_va:
                bx = bx.to(dev, non_blocking=True)
                bl = bl.to(dev, non_blocking=True)
                preds.append(torch.sigmoid(model(bx, bl)).cpu().numpy())
        p_va = np.concatenate(preds) if preds else np.zeros(0)
        ap = average_precision_score(y_va, p_va) if len(np.unique(y_va)) == 2 else 0.0
        if ap > best_ap:
            best_ap = ap
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return model, mu, sd


def predict_gru(model, sx, sl, mu, sd, dev):
    sx_n = ((sx - mu) / sd).astype(np.float32)
    for k, L in enumerate(sl):
        sx_n[k, L:] = 0.0
    ds = TrackletSeqDataset(sx_n, np.zeros(len(sx)), sl)
    dl = DataLoader(ds, batch_size=1024, shuffle=False, num_workers=2, pin_memory=True)
    probs = []
    model.eval()
    with torch.no_grad():
        for bx, _, bl in dl:
            bx = bx.to(dev, non_blocking=True)
            bl = bl.to(dev, non_blocking=True)
            probs.append(torch.sigmoid(model(bx, bl)).cpu().numpy())
    return np.concatenate(probs)


def eval_subset(name, y, p, rng, runs, src, robot_speed):
    def _ap(m):
        if m.sum() < 20 or len(np.unique(y[m])) < 2:
            return float('nan')
        return float(average_precision_score(y[m], p[m]))

    def _pr(m):
        if m.sum() < 10 or (y[m] == 1).sum() < 5:
            return float('nan'), float('nan')
        pr = float(((p[m] >= 0.5) & (y[m] == 1)).sum() / max(1, (p[m] >= 0.5).sum()))
        rc = float(((p[m] >= 0.5) & (y[m] == 1)).sum() / max(1, (y[m] == 1).sum()))
        return pr, rc

    m_all = np.ones(len(y), dtype=bool)
    m_cam = src != 'persistent'
    m_crowd = np.isin(runs, list(CROWD_RUNS))
    m_seated = np.array([is_seated_run(r) for r in runs], dtype=bool)
    m_mov = robot_speed > 0.05
    m_still = ~m_mov
    m_emp = np.isin(runs, list(EMPTY_RUNS))

    bands = {}
    for lo, hi in BANDS:
        mb = (rng >= lo) & (rng < hi)
        pr, rc = _pr(mb)
        bands[f'{lo}-{hi}m'] = dict(ap=_ap(mb), p=pr, r=rc, n_pos=int((y[mb] == 1).sum()))

    # Empty FP rate at 0.5
    emp_fp = float((p[m_emp] >= 0.5).sum()) / max(1, int(m_emp.sum())) if m_emp.any() else float('nan')
    res = dict(
        name=name,
        ap_all=_ap(m_all),
        ap_camneg=_ap(m_cam),
        ap_crowd=_ap(m_crowd),
        ap_seated=_ap(m_seated),
        ap_moving_robot=_ap(m_mov),
        ap_parked_robot=_ap(m_still),
        empty_fp_rate=emp_fp,
        bands=bands,
    )
    bstr = ' | '.join(
        f'{k}:{v["ap"]:.3f}({v["p"]:.2f}/{v["r"]:.2f})'
        for k, v in bands.items()
    )
    line = (
        f'{name:16s} AP={res["ap_all"]:.4f} camNeg={res["ap_camneg"]:.4f} '
        f'crowd={res["ap_crowd"]:.4f} seated={res["ap_seated"]:.4f} '
        f'mov={res["ap_moving_robot"]:.4f} park={res["ap_parked_robot"]:.4f} '
        f'empFP={emp_fp:.4f} | {bstr}'
    )
    return res, line


def export_pointnet_npz(model, fmean, fstd, out_path):
    arrays = {'feat_mean': fmean.astype(np.float32), 'feat_std': fstd.astype(np.float32)}
    for k, v in model.state_dict().items():
        arrays[k.replace('.', '__')] = v.cpu().numpy()
    np.savez(out_path, **arrays)


def export_gru_npz(model, mu, sd, out_path):
    arrays = {'seq_mean': mu.astype(np.float32), 'seq_std': sd.astype(np.float32)}
    for k, v in model.state_dict().items():
        arrays[k.replace('.', '__')] = v.cpu().numpy()
    np.savez(out_path, **arrays)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--epochs-pn', type=int, default=18)
    ap.add_argument('--epochs-gru', type=int, default=22)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[run1] device={dev} loading {args.data}...', flush=True)

    d = np.load(args.data)
    X = d['X'].astype(np.float32)
    pts = d['pts']
    y_raw = d['y'].copy()
    y_raw[y_raw == 2] = 1  # seated counts as person
    source = d['source']
    track = d['track']
    t = d['t']
    xy = d['xy']
    robot_xy = d['robot_xy']
    robot_speed = d['robot_speed']
    is_seeded = d['is_seeded']
    runs = d['run']

    # Main evaluation pool: non-seeded usable rows
    usable = (~is_seeded) & ((y_raw == 0) | (y_raw == 1))
    idx_u = np.flatnonzero(usable)
    # Also usable seeded positives (seated desks) for optional extra training check
    idx_seed_pos = np.flatnonzero(is_seeded & (y_raw == 1))
    print(f'[run1] total={len(y_raw)} usable_base={len(idx_u)} (pos={(y_raw[idx_u]==1).sum()}, neg={(y_raw[idx_u]==0).sum()}) seeded_pos={len(idx_seed_pos)}', flush=True)

    folds, fold_map = make_run_folds(runs[idx_u], y_raw[idx_u], np.isin(runs[idx_u], list(EMPTY_RUNS)), n_folds=5)
    p_hgb = np.zeros(len(idx_u), dtype=np.float32)
    p_pn_only = np.zeros(len(idx_u), dtype=np.float32)
    p_fusion = np.zeros(len(idx_u), dtype=np.float32)
    p_gru = np.zeros(len(idx_u), dtype=np.float32)

    # Also evaluate seeded positives out-of-fold using their run's fold
    seed_folds = np.array([fold_map.get(r, 0) for r in runs[idx_seed_pos]], dtype=np.int32)
    p_seed_hgb = np.zeros(len(idx_seed_pos), dtype=np.float32)
    p_seed_fusion = np.zeros(len(idx_seed_pos), dtype=np.float32)

    for f in range(5):
        tf0 = time.time()
        tr_m = folds != f
        va_m = folds == f
        tr_i = idx_u[tr_m]
        va_i = idx_u[va_m]
        print(f'[run1] fold {f+1}/5: train={len(tr_i)} val={len(va_i)}...', flush=True)

        # 1. HGB-24
        hgb = HistGradientBoostingClassifier(
            max_iter=350, learning_rate=0.07, max_leaf_nodes=31,
            l2_regularization=1.0, class_weight='balanced', random_state=f,
        )
        hgb.fit(X[tr_i], y_raw[tr_i])
        p_hgb[va_m] = hgb.predict_proba(X[va_i])[:, 1]
        sm_f = seed_folds == f
        if sm_f.any():
            p_seed_hgb[sm_f] = hgb.predict_proba(X[idx_seed_pos[sm_f]])[:, 1]

        # 2. PointNet-96 (points only)
        m_pn, fm0, fs0 = train_pointnet_fold(
            pts[tr_i], X[tr_i], y_raw[tr_i], pts[va_i], X[va_i], y_raw[va_i],
            use_feat=False, dev=dev, epochs=args.epochs_pn,
        )
        p_pn_only[va_m], _ = predict_pointnet(m_pn, pts[va_i], X[va_i], fm0, fs0, dev)

        # 3. PointNet-96 + 24-Feature Fusion
        m_fus, fm1, fs1 = train_pointnet_fold(
            pts[tr_i], X[tr_i], y_raw[tr_i], pts[va_i], X[va_i], y_raw[va_i],
            use_feat=True, dev=dev, epochs=args.epochs_pn,
        )
        p_fus_tr, _ = predict_pointnet(m_fus, pts[tr_i], X[tr_i], fm1, fs1, dev)
        p_fus_va, _ = predict_pointnet(m_fus, pts[va_i], X[va_i], fm1, fs1, dev)
        p_fusion[va_m] = p_fus_va
        if sm_f.any():
            si = idx_seed_pos[sm_f]
            p_seed_fusion[sm_f], _ = predict_pointnet(m_fus, pts[si], X[si], fm1, fs1, dev)

        # 4. TrackletGRU on causal tracklet sequences (using out-of-sample or train FusionNet probs)
        # To avoid train-time leakage of p_fus_tr into GRU, blend/noise or use 2-split?
        # Using X + temporal motion + FusionNet prob with slight dropout is clean; let's check both
        p_for_seq = np.zeros(len(y_raw), dtype=np.float32)
        p_for_seq[tr_i] = np.clip(p_fus_tr + np.random.default_rng(f).normal(0, 0.04, len(tr_i)), 0.01, 0.99)
        p_for_seq[va_i] = p_fus_va
        sx_tr, sl_tr, oi_tr = build_tracklet_windows(tr_i, track, t, xy, robot_xy, robot_speed, X, p_for_seq)
        sx_va, sl_va, oi_va = build_tracklet_windows(va_i, track, t, xy, robot_xy, robot_speed, X, p_for_seq)
        m_gru, gmu, gsd = train_gru_fold(sx_tr, sl_tr, y_raw[oi_tr], sx_va, sl_va, y_raw[oi_va], dev=dev, epochs=args.epochs_gru)
        p_va_gru = predict_gru(m_gru, sx_va, sl_va, gmu, gsd, dev)
        # Map oi_va back into va_m positions
        va_positions = np.flatnonzero(va_m)
        idx_to_pos = {int(gidx): int(va_positions[pos]) for pos, gidx in enumerate(va_i)}
        for k, gidx in enumerate(oi_va):
            p_gru[idx_to_pos[int(gidx)]] = p_va_gru[k]

        print(f'[run1] fold {f+1}/5 done in {time.time()-tf0:.1f}s', flush=True)

    # Report
    yu = y_raw[idx_u]
    rng_u = X[idx_u, 0]
    runs_u = runs[idx_u]
    src_u = source[idx_u]
    rspd_u = robot_speed[idx_u]

    reports = []
    lines = ['=== Run 1: 5-Fold Run-Grouped CV on 55 Real Runs (peaks=True) ===']
    for mname, probs in [('HGB-24', p_hgb), ('PointNet-96', p_pn_only), ('FusionNet', p_fusion), ('TrackletGRU', p_gru)]:
        r, ln = eval_subset(mname, yu, probs, rng_u, runs_u, src_u, rspd_u)
        reports.append(r)
        lines.append(ln)
    if len(idx_seed_pos):
        lines.append(
            f'Seeded-pos recall@0.5 (n={len(idx_seed_pos)}): '
            f'HGB-24={(p_seed_hgb>=0.5).mean():.3f}  FusionNet={(p_seed_fusion>=0.5).mean():.3f}'
        )

    # Train final deployable models on 100% of usable base rows (+ seeded positives for deployable FusionNet)
    print('[run1] Training final deployable models on all runs...', flush=True)
    hgb_full = HistGradientBoostingClassifier(
        max_iter=350, learning_rate=0.07, max_leaf_nodes=31,
        l2_regularization=1.0, class_weight='balanced', random_state=0,
    ).fit(X[idx_u], yu)
    joblib.dump({'model': hgb_full, 'features': [str(n) for n in d['feature_names']]}, out_dir / 'hgb_55runs_peaks.joblib')

    idx_full_train = np.concatenate([idx_u, idx_seed_pos]) if len(idx_seed_pos) else idx_u
    m_fus_full, fm_full, fs_full = train_pointnet_fold(
        pts[idx_full_train], X[idx_full_train], y_raw[idx_full_train],
        pts[idx_u[:2000]], X[idx_u[:2000]], yu[:2000],
        use_feat=True, dev=dev, epochs=args.epochs_pn,
    )
    torch.save({'state_dict': m_fus_full.state_dict(), 'feat_mean': fm_full, 'feat_std': fs_full}, out_dir / 'pointnet_fusion_deploy.pt')
    export_pointnet_npz(m_fus_full, fm_full, fs_full, out_dir / 'pointnet_fusion_deploy.npz')

    # Also train & export full-dataset TrackletGRU deployable weights
    p_for_seq_full = np.zeros(len(y_raw), dtype=np.float32)
    p_fus_all, _ = predict_pointnet(m_fus_full, pts[idx_u], X[idx_u], fm_full, fs_full, dev)
    p_for_seq_full[idx_u] = p_fus_all
    sx_all, sl_all, oi_all = build_tracklet_windows(idx_u, track, t, xy, robot_xy, robot_speed, X, p_for_seq_full)
    m_gru_full, gmu_full, gsd_full = train_gru_fold(
        sx_all, sl_all, y_raw[oi_all], sx_all[:2000], sl_all[:2000], y_raw[oi_all[:2000]],
        dev=dev, epochs=args.epochs_gru,
    )
    torch.save({'state_dict': m_gru_full.state_dict(), 'seq_mean': gmu_full, 'seq_std': gsd_full}, out_dir / 'temporal_gru_deploy.pt')
    export_gru_npz(m_gru_full, gmu_full, gsd_full, out_dir / 'temporal_gru_deploy.npz')

    # Latency benchmark on GPU and CPU
    dummy_p = torch.randn(16, 96, 4, device=dev)
    dummy_f = torch.randn(16, 24, device=dev)
    with torch.no_grad():
        for _ in range(20):
            _ = m_fus_full(dummy_p, dummy_f)
        if dev.type == 'cuda':
            torch.cuda.synchronize()
        tb = time.perf_counter()
        for _ in range(200):
            _ = m_fus_full(dummy_p, dummy_f)
        if dev.type == 'cuda':
            torch.cuda.synchronize()
        gpu_ms = (time.perf_counter() - tb) / 200.0 * 1000.0

    m_cpu = m_fus_full.cpu().eval()
    dp_cpu, df_cpu = dummy_p.cpu(), dummy_f.cpu()
    with torch.no_grad():
        tb = time.perf_counter()
        for _ in range(200):
            _ = m_cpu(dp_cpu, df_cpu)
        cpu_ms = (time.perf_counter() - tb) / 200.0 * 1000.0

    lines.append(f'FusionNet latency (batch=16 cands/frame): GPU={gpu_ms:.2f} ms, CPU={cpu_ms:.2f} ms')
    lines.append(f'Total Run 1 wall time: {time.time()-t0:.1f}s')

    txt = '\n'.join(lines) + '\n'
    print(txt, flush=True)
    (out_dir / 'results_run1.txt').write_text(txt)
    (out_dir / 'results_run1.json').write_text(json.dumps({'models': reports, 'gpu_ms_b16': gpu_ms, 'cpu_ms_b16': cpu_ms}, indent=2))
    print('[run1] DONE', flush=True)


if __name__ == '__main__':
    main()
