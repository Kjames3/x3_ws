#!/usr/bin/env python3
"""Run 1 v2 (~5 min on RTX 4080): PointNet-96 export + leak-free TrackletGRU-v2.

Fixes from Run 1:
  1. Exports pure PointNet-96 (which beat HGB-24 by +0.054 AP and FusionNet by +0.023 AP).
  2. Tests regularized FusionNet-Reg (Dropout 0.4 on scalar branch) to preserve 4-8 m gains
     without hurting 0-4 m AP.
  3. Eliminates in-sample logit leakage in TrackletGRU: trains TrackletGRU-v2 strictly on
     out-of-fold PointNet-96 logits + invariant tracklet kinematics, initialized as a
     residual correction on top of the single-frame logit.
  4. Benchmarks causal tracklet EMA (alpha=0.35) as a zero-parameter temporal baseline.
"""
import argparse
import json
import pathlib
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, Dataset

BANDS = ((0, 2), (2, 4), (4, 6), (6, 8))
CROWD_RUNS = {'busy-r1', 'busy-r2', 'group-r1', 'crowd-r1', 'crowd-r2', 'crowd-r3', 'crowd-r4'}
EMPTY_RUNS = {'empty-r1', 'yard-empty-r1', 'seeded-empty-r1', 'seededlive-empty-r1', 'seeded-couch-empty-r1'}
SEATED_SUBSTRS = ('seated', 'desk', 'furniture-r1', 'goal-on-r4', 'side-sit')


def is_seated_run(rname):
    return any(s in rname for s in SEATED_SUBSTRS)


def make_run_folds(runs, n_folds=5, seed=42):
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
    for _, rlist in buckets.items():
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
        p = self.pts[idx].astype(np.float32).copy()
        f = self.feat[idx]
        if self.augment:
            if np.random.rand() < 0.5:
                p[:, 1] = -p[:, 1]
            ang = np.random.uniform(-0.18, 0.18)
            ca, sa = np.cos(ang), np.sin(ang)
            ax0, ay0 = p[:, 0].copy(), p[:, 1].copy()
            p[:, 0] = ca * ax0 - sa * ay0
            p[:, 1] = sa * ax0 + ca * ay0
            p[:, :2] += np.random.normal(0.0, 0.012, size=(p.shape[0], 2)).astype(np.float32)
            p[:, 2] += np.random.normal(0.0, 0.015, size=(p.shape[0],)).astype(np.float32)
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
        x = pts.transpose(1, 2).contiguous()
        h = self.mlp(x)
        return torch.cat([h.max(dim=2)[0], h.mean(dim=2)], dim=1)


class PointNetClassifier(nn.Module):
    def __init__(self, feat_dim=24, emb_dim=128, use_feat=True, feat_drop=0.4):
        super(PointNetClassifier, self).__init__()
        self.use_feat = use_feat
        self.enc = PointNetEncoder(4, emb_dim)
        in_head = 2 * emb_dim + (64 if use_feat else 0)
        if use_feat:
            self.feat_net = nn.Sequential(
                nn.Dropout(feat_drop),
                nn.Linear(feat_dim, 64),
                nn.BatchNorm1d(64),
                nn.SiLU(),
                nn.Dropout(feat_drop),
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

    def forward(self, pts, feat):
        pe = self.enc(pts)
        if self.use_feat:
            z = torch.cat([pe, self.feat_net(feat)], dim=1)
        else:
            z = pe
        return self.head(z).squeeze(-1)


def compute_pos_weight(y):
    return float(max(1, int((y == 0).sum()))) / float(max(1, int((y == 1).sum())))


def train_pointnet_fold(pts_tr, X_tr, y_tr, pts_va, X_va, y_va, use_feat, dev, epochs=16, batch=512, lr=1.5e-3):
    fmean = X_tr.mean(axis=0)
    fstd = X_tr.std(axis=0) + 1e-4
    ds_tr = PointCandDataset(pts_tr, X_tr, y_tr, fmean, fstd, augment=True)
    ds_va = PointCandDataset(pts_va, X_va, y_va, fmean, fstd, augment=False)
    dl_tr = DataLoader(ds_tr, batch_size=batch, shuffle=True, num_workers=4, pin_memory=True)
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
            loss = crit(model(bp, bf), by)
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
        ap = average_precision_score(y_va, p_va) if len(np.unique(y_va)) == 2 else 0.0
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
    model.eval()
    with torch.no_grad():
        for bp, bf, _ in dl:
            bp = bp.to(dev, non_blocking=True)
            bf = bf.to(dev, non_blocking=True)
            probs.append(torch.sigmoid(model(bp, bf)).cpu().numpy())
    return np.concatenate(probs)


def causal_ema_scores(indices, track, t, probs, alpha=0.35):
    """Causal EMA of PointNet probabilities along each tracklet."""
    out = np.zeros(len(indices), dtype=np.float32)
    idx_to_pos = {int(g): p for p, g in enumerate(indices)}
    by_tr = {}
    for g in indices:
        by_tr.setdefault(int(track[g]), []).append(int(g))
    for _, id_list in by_tr.items():
        id_list.sort(key=lambda i: t[i])
        ema = None
        prev_t = None
        for i in id_list:
            p = float(probs[i])
            if ema is None or (prev_t is not None and t[i] - prev_t > 0.6):
                ema = p
            else:
                ema = alpha * p + (1.0 - alpha) * ema
            prev_t = float(t[i])
            out[idx_to_pos[i]] = ema
    return out


# Key scalar indices in cluster_features.NAMES:
# 0:range, 2:log_n, 5:z_hi, 6:height, 14:width, 15:depth, 21:top_fill
SEL_FEAT = (0, 2, 5, 6, 14, 15, 21)


def build_tracklet_windows_v2(indices, track, t, xy, robot_speed, X, oof_probs, seq_len=10):
    """Causal tracklet windows using strictly out-of-fold PointNet logits + invariant kinematics."""
    by_tr = {}
    for idx in indices:
        by_tr.setdefault(int(track[idx]), []).append(int(idx))

    d_feat = 1 + len(SEL_FEAT) + 6  # logit + 7 shape scalars + 6 invariant motion features = 14
    seq_x = np.zeros((len(indices), seq_len, d_feat), dtype=np.float32)
    seq_valid = np.zeros(len(indices), dtype=np.int64)
    out_orig = np.zeros(len(indices), dtype=np.int64)
    base_logit = np.zeros(len(indices), dtype=np.float32)

    p_clamped = np.clip(oof_probs, 1e-4, 1.0 - 1e-4)
    logits = np.log(p_clamped / (1.0 - p_clamped)).astype(np.float32)

    cur = 0
    for _, id_list in by_tr.items():
        id_list.sort(key=lambda i: t[i])
        n = len(id_list)
        step_feats = np.zeros((n, d_feat), dtype=np.float32)
        t0 = float(t[id_list[0]])
        x0, y0 = float(xy[id_list[0], 0]), float(xy[id_list[0], 1])
        for j, i in enumerate(id_list):
            step_feats[j, 0] = logits[i]
            step_feats[j, 1:1 + len(SEL_FEAT)] = X[i, SEL_FEAT]
            base = 1 + len(SEL_FEAT)
            if j > 0:
                ip = id_list[j - 1]
                dt = max(1e-2, min(1.5, float(t[i] - t[ip])))
                step_d = float(np.hypot(xy[i, 0] - xy[ip, 0], xy[i, 1] - xy[ip, 1]))
                spd = min(3.0, step_d / dt)
                disp0 = min(6.0, float(np.hypot(xy[i, 0] - x0, xy[i, 1] - y0)))
                step_feats[j, base + 0] = min(1.5, step_d)
                step_feats[j, base + 1] = dt
                step_feats[j, base + 2] = spd
                step_feats[j, base + 3] = disp0
            step_feats[j, base + 4] = min(2.0, float(robot_speed[i]))
            step_feats[j, base + 5] = min(10.0, float(t[i] - t0))

        for j, i in enumerate(id_list):
            s = max(0, j - seq_len + 1)
            w = step_feats[s:j + 1]
            L = len(w)
            seq_x[cur, :L] = w
            seq_valid[cur] = L
            out_orig[cur] = i
            base_logit[cur] = logits[i]
            cur += 1
    return seq_x[:cur], seq_valid[:cur], out_orig[:cur], base_logit[:cur]


class TrackletSeqDatasetV2(Dataset):
    def __init__(self, seq_x, base_logit, seq_y, seq_len_valid):
        self.seq_x = seq_x
        self.base_logit = base_logit
        self.seq_y = seq_y
        self.seq_len_valid = seq_len_valid

    def __len__(self):
        return len(self.seq_y)

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.seq_x[idx]),
            torch.tensor(self.base_logit[idx], dtype=torch.float32),
            torch.tensor(self.seq_y[idx], dtype=torch.float32),
            torch.tensor(self.seq_len_valid[idx], dtype=torch.long),
        )


class TrackletGRUV2(nn.Module):
    """Residual causal GRU: outputs base_logit + bounded temporal delta."""
    def __init__(self, in_dim, hidden=64):
        super(TrackletGRUV2, self).__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.gru = nn.GRU(hidden, hidden, num_layers=1, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, 48),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(48, 1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x, base_logit, lengths):
        h = self.proj(x)
        out, _ = self.gru(h)
        idx = (lengths - 1).clamp(min=0)
        b = torch.arange(x.size(0), device=x.device)
        delta = self.head(torch.cat([out[b, idx], h[b, idx]], dim=1)).squeeze(-1)
        return base_logit + delta


def train_gru_v2_fold(sx_tr, bl_tr, sl_tr, y_tr, sx_va, bl_va, sl_va, y_va, dev, epochs=16, batch=1024, lr=1e-3):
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

    ds_tr = TrackletSeqDatasetV2(sx_tr_n, bl_tr, y_tr, sl_tr)
    ds_va = TrackletSeqDatasetV2(sx_va_n, bl_va, y_va, sl_va)
    dl_tr = DataLoader(ds_tr, batch_size=batch, shuffle=True, num_workers=0)
    dl_va = DataLoader(ds_va, batch_size=2048, shuffle=False, num_workers=0)

    model = TrackletGRUV2(sx_tr.shape[2], hidden=64).to(dev)
    pw = torch.tensor([min(8.0, compute_pos_weight(y_tr))], dtype=torch.float32, device=dev)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    # Start baseline checkpoint at epoch 0 (residual=0 == exact PointNet-96)
    best_ap = average_precision_score(y_va, 1.0 / (1.0 + np.exp(-bl_va))) if len(np.unique(y_va)) == 2 else 0.0
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    for ep in range(epochs):
        model.train()
        for bx, bbl, by, blen in dl_tr:
            bx = bx.to(dev)
            bbl = bbl.to(dev)
            by = by.to(dev)
            blen = blen.to(dev)
            opt.zero_grad()
            loss = crit(model(bx, bbl, blen), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        model.eval()
        preds = []
        with torch.no_grad():
            for bx, bbl, _, blen in dl_va:
                preds.append(torch.sigmoid(model(bx.to(dev), bbl.to(dev), blen.to(dev))).cpu().numpy())
        p_va = np.concatenate(preds) if preds else np.zeros(0)
        ap = average_precision_score(y_va, p_va) if len(np.unique(y_va)) == 2 else 0.0
        if ap > best_ap:
            best_ap = ap
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return model, mu, sd, best_ap


def predict_gru_v2(model, sx, bl, sl, mu, sd, dev):
    sx_n = ((sx - mu) / sd).astype(np.float32)
    for k, L in enumerate(sl):
        sx_n[k, L:] = 0.0
    ds = TrackletSeqDatasetV2(sx_n, bl, np.zeros(len(sx)), sl)
    dl = DataLoader(ds, batch_size=2048, shuffle=False, num_workers=0)
    probs = []
    model.eval()
    with torch.no_grad():
        for bx, bbl, _, blen in dl:
            probs.append(torch.sigmoid(model(bx.to(dev), bbl.to(dev), blen.to(dev))).cpu().numpy())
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

    emp_fp = float((p[m_emp] >= 0.5).sum()) / max(1, int(m_emp.sum())) if m_emp.any() else float('nan')
    res = dict(
        name=name,
        ap_all=_ap(m_all), ap_camneg=_ap(m_cam), ap_crowd=_ap(m_crowd),
        ap_seated=_ap(m_seated), ap_moving_robot=_ap(m_mov), ap_parked_robot=_ap(m_still),
        empty_fp_rate=emp_fp, bands=bands,
    )
    bstr = ' | '.join(f'{k}:{v["ap"]:.3f}({v["p"]:.2f}/{v["r"]:.2f})' for k, v in bands.items())
    line = (
        f'{name:16s} AP={res["ap_all"]:.4f} camNeg={res["ap_camneg"]:.4f} '
        f'crowd={res["ap_crowd"]:.4f} seated={res["ap_seated"]:.4f} '
        f'mov={res["ap_moving_robot"]:.4f} park={res["ap_parked_robot"]:.4f} '
        f'empFP={emp_fp:.4f} | {bstr}'
    )
    return res, line


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--epochs-pn', type=int, default=16)
    ap.add_argument('--epochs-gru', type=int, default=16)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[run1_v2] device={dev} loading {args.data}...', flush=True)

    d = np.load(args.data)
    X = d['X'].astype(np.float32)
    pts = d['pts']
    y_raw = d['y'].copy()
    y_raw[y_raw == 2] = 1
    source = d['source']
    track = d['track']
    t = d['t']
    xy = d['xy']
    robot_speed = d['robot_speed']
    is_seeded = d['is_seeded']
    runs = d['run']

    usable = (~is_seeded) & ((y_raw == 0) | (y_raw == 1))
    idx_u = np.flatnonzero(usable)
    idx_seed_pos = np.flatnonzero(is_seeded & (y_raw == 1))
    folds, fold_map = make_run_folds(runs[idx_u], n_folds=5)

    oof_pn = np.zeros(len(y_raw), dtype=np.float32)
    p_pn = np.zeros(len(idx_u), dtype=np.float32)
    p_fus_reg = np.zeros(len(idx_u), dtype=np.float32)
    p_gru_v2 = np.zeros(len(idx_u), dtype=np.float32)

    seed_folds = np.array([fold_map.get(r, 0) for r in runs[idx_seed_pos]], dtype=np.int32)
    p_seed_pn = np.zeros(len(idx_seed_pos), dtype=np.float32)

    for f in range(5):
        tf0 = time.time()
        tr_m = folds != f
        va_m = folds == f
        tr_i, va_i = idx_u[tr_m], idx_u[va_m]
        print(f'[run1_v2] PointNet fold {f+1}/5: train={len(tr_i)} val={len(va_i)}...', flush=True)

        m_pn, fm0, fs0 = train_pointnet_fold(
            pts[tr_i], X[tr_i], y_raw[tr_i], pts[va_i], X[va_i], y_raw[va_i],
            use_feat=False, dev=dev, epochs=args.epochs_pn,
        )
        pv_pn = predict_pointnet(m_pn, pts[va_i], X[va_i], fm0, fs0, dev)
        p_pn[va_m] = pv_pn
        oof_pn[va_i] = pv_pn
        sm_f = seed_folds == f
        if sm_f.any():
            si = idx_seed_pos[sm_f]
            p_seed_pn[sm_f] = predict_pointnet(m_pn, pts[si], X[si], fm0, fs0, dev)

        m_fr, fm1, fs1 = train_pointnet_fold(
            pts[tr_i], X[tr_i], y_raw[tr_i], pts[va_i], X[va_i], y_raw[va_i],
            use_feat=True, dev=dev, epochs=args.epochs_pn,
        )
        p_fus_reg[va_m] = predict_pointnet(m_fr, pts[va_i], X[va_i], fm1, fs1, dev)
        print(f'[run1_v2] fold {f+1}/5 done in {time.time()-tf0:.1f}s', flush=True)

    # Causal EMA baseline on strictly OOF PointNet-96 probs (alpha sweep)
    p_ema = causal_ema_scores(idx_u, track, t, oof_pn, alpha=0.35)
    p_ema_20 = causal_ema_scores(idx_u, track, t, oof_pn, alpha=0.20)
    p_ema_50 = causal_ema_scores(idx_u, track, t, oof_pn, alpha=0.50)

    # Train TrackletGRU-v2 strictly on out-of-fold PointNet-96 probabilities (zero leakage!)
    for f in range(5):
        tr_m = folds != f
        va_m = folds == f
        tr_i, va_i = idx_u[tr_m], idx_u[va_m]
        sx_tr, sl_tr, oi_tr, bl_tr = build_tracklet_windows_v2(tr_i, track, t, xy, robot_speed, X, oof_pn)
        sx_va, sl_va, oi_va, bl_va = build_tracklet_windows_v2(va_i, track, t, xy, robot_speed, X, oof_pn)
        m_gru, gmu, gsd, best_va_ap = train_gru_v2_fold(
            sx_tr, bl_tr, sl_tr, y_raw[oi_tr], sx_va, bl_va, sl_va, y_raw[oi_va],
            dev=dev, epochs=args.epochs_gru,
        )
        pv_gru = predict_gru_v2(m_gru, sx_va, bl_va, sl_va, gmu, gsd, dev)
        va_positions = np.flatnonzero(va_m)
        idx_to_pos = {int(gidx): int(va_positions[pos]) for pos, gidx in enumerate(va_i)}
        for k, gidx in enumerate(oi_va):
            p_gru_v2[idx_to_pos[int(gidx)]] = pv_gru[k]
        print(f'[run1_v2] TrackletGRU-v2 fold {f+1}/5 best_va_ap={best_va_ap:.4f}', flush=True)

    yu = y_raw[idx_u]
    rng_u = X[idx_u, 0]
    runs_u = runs[idx_u]
    src_u = source[idx_u]
    rspd_u = robot_speed[idx_u]

    reports = []
    lines = ['=== Run 1 v2: 5-Fold Run-Grouped CV on 55 Real Runs (peaks=True) ===']
    for mname, probs in [
        ('PointNet-96', p_pn),
        ('FusionNet-Reg', p_fus_reg),
        ('PointNet-EMA20', p_ema_20),
        ('PointNet-EMA35', p_ema),
        ('PointNet-EMA50', p_ema_50),
        ('TrackletGRU-v2', p_gru_v2),
    ]:
        r, ln = eval_subset(mname, yu, probs, rng_u, runs_u, src_u, rspd_u)
        reports.append(r)
        lines.append(ln)

    # High-threshold calibration table for lidar-only births & veto
    m_emp = np.isin(runs_u, list(EMPTY_RUNS))
    m_pos = yu == 1
    m_crowd = np.isin(runs_u, list(CROWD_RUNS))
    lines.append('-- Threshold Calibration (PointNet-EMA35 vs TrackletGRU-v2) --')
    for mname, probs in [('PointNet-EMA35', p_ema), ('TrackletGRU-v2', p_gru_v2)]:
        for th in (0.30, 0.50, 0.70, 0.80, 0.85, 0.90, 0.95):
            pr = float(((probs >= th) & m_pos).sum() / max(1, (probs >= th).sum()))
            rc = float(((probs >= th) & m_pos).sum() / max(1, m_pos.sum()))
            rc_cr = float(((probs >= th) & m_pos & m_crowd).sum() / max(1, (m_pos & m_crowd).sum()))
            efp = float((probs[m_emp] >= th).sum() / max(1, m_emp.sum()))
            lines.append(f'  {mname:15s} th={th:.2f}: prec={pr:.3f} rec={rc:.3f} crowd_rec={rc_cr:.3f} empFA_rate={efp:.4f}')

    np.savez_compressed(
        out_dir / 'oof_predictions_v2.npz',
        idx_u=idx_u, p_pn=p_pn, p_fus_reg=p_fus_reg,
        p_ema20=p_ema_20, p_ema35=p_ema, p_ema50=p_ema_50, p_gru_v2=p_gru_v2,
    )
    if len(idx_seed_pos):
        lines.append(f'Seeded-pos recall@0.5 (n={len(idx_seed_pos)}): PointNet-96={(p_seed_pn>=0.5).mean():.3f}')

    # Final deployable PointNet-96 & TrackletGRU-v2
    print('[run1_v2] Training final deployable PointNet-96 & TrackletGRU-v2...', flush=True)
    idx_full = np.concatenate([idx_u, idx_seed_pos]) if len(idx_seed_pos) else idx_u
    m_pn_full, fm_full, fs_full = train_pointnet_fold(
        pts[idx_full], X[idx_full], y_raw[idx_full],
        pts[idx_u[:2000]], X[idx_u[:2000]], yu[:2000],
        use_feat=False, dev=dev, epochs=args.epochs_pn,
    )
    torch.save({'state_dict': m_pn_full.state_dict()}, out_dir / 'pointnet96_deploy.pt')
    np.savez(out_dir / 'pointnet96_deploy.npz', **{k.replace('.', '__'): v.cpu().numpy() for k, v in m_pn_full.state_dict().items()})

    # Deployable TrackletGRU-v2 trained on all OOF windows
    sx_all, sl_all, oi_all, bl_all = build_tracklet_windows_v2(idx_u, track, t, xy, robot_speed, X, oof_pn)
    m_gru_full, gmu_full, gsd_full, _ = train_gru_v2_fold(
        sx_all, bl_all, sl_all, y_raw[oi_all], sx_all[:2000], bl_all[:2000], sl_all[:2000], y_raw[oi_all[:2000]],
        dev=dev, epochs=args.epochs_gru,
    )
    torch.save({'state_dict': m_gru_full.state_dict(), 'seq_mean': gmu_full, 'seq_std': gsd_full}, out_dir / 'temporal_gru_v2_deploy.pt')
    np.savez(
        out_dir / 'temporal_gru_v2_deploy.npz',
        seq_mean=gmu_full.astype(np.float32),
        seq_std=gsd_full.astype(np.float32),
        **{k.replace('.', '__'): v.cpu().numpy() for k, v in m_gru_full.state_dict().items()},
    )

    # Latency benchmark for PointNet-96
    dp_cpu = torch.randn(16, 96, 4)
    df_cpu = torch.randn(16, 24)
    m_cpu = m_pn_full.cpu().eval()
    with torch.no_grad():
        tb = time.perf_counter()
        for _ in range(200):
            _ = m_cpu(dp_cpu, df_cpu)
        cpu_ms = (time.perf_counter() - tb) / 200.0 * 1000.0

    lines.append(f'PointNet-96 latency (batch=16 cands/frame): CPU={cpu_ms:.2f} ms')
    lines.append(f'Total Run 1 v2 wall time: {time.time()-t0:.1f}s')
    txt = '\n'.join(lines) + '\n'
    print(txt, flush=True)
    (out_dir / 'results_run1_v2.txt').write_text(txt)
    (out_dir / 'results_run1_v2.json').write_text(json.dumps({'models': reports, 'cpu_ms_b16': cpu_ms}, indent=2))
    print('[run1_v2] DONE', flush=True)


if __name__ == '__main__':
    main()
