#!/usr/bin/env python3
"""Run 4 (REAL-1 GPU): PartEdgeNet-96 + Embedding-Based Calibrated TrackletGRU-v3.

Upgrades over PointNet-96 / TrackletGRU-v2:
  1. PartEdgeNet-96: augments each point with k=6 local geometric neighborhood stats
     (local dxy, dz, z-std) + vertical part pooling (legs <0.8m, torso 0.8-1.3m,
     head >=1.3m, global) so head/shoulder/chair-back geometry is preserved.
  2. Weighted Seeded + Empty Hard-Negative Sweep (w_seed in {0.0, 0.35}): balances
     seated-desk recall with crowd AP and low empty-frame false alarms.
  3. TrackletGRU-v3: trains strictly on out-of-fold PartEdgeNet 32-dim penultimate
     embeddings + invariant kinematics, sweeping pos_weight / empty_neg_weight to keep
     crowd >= 0.70 while cutting empty-run FPs.
  4. Trains 3-seed final deployable ensemble and exports pure-NumPy .npz weights.
"""
import argparse
import json
import pathlib
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, Dataset

import real1_run1_v2 as r1

SEL_FEAT = r1.SEL_FEAT


def add_knn_features(pts_t, k=6):
    """pts_t: (B, N, 4) [along, across, z, r_cand]. Returns (B, N, 8) adding local k-NN geometry."""
    xyz = pts_t[:, :, :3]
    # Pairwise squared distance on GPU: (B, N, N)
    d2 = torch.cdist(xyz, xyz, p=2.0)
    # Exclude self (dist=0) by taking k+1 smallest and slicing 1:
    vals, idx = torch.topk(d2, k=k + 1, dim=2, largest=False)
    nbr_idx = idx[:, :, 1:]  # (B, N, k)
    nbr_d = vals[:, :, 1:]   # (B, N, k)
    b_idx = torch.arange(pts_t.size(0), device=pts_t.device)[:, None, None]
    nbr_xyz = xyz[b_idx, nbr_idx]  # (B, N, k, 3)
    dz = nbr_xyz[:, :, :, 2] - xyz[:, :, 2:3]
    mean_d = nbr_d.mean(dim=2, keepdim=True)
    mean_abs_dz = dz.abs().mean(dim=2, keepdim=True)
    std_z = nbr_xyz[:, :, :, 2].std(dim=2, keepdim=True)
    mean_dxy = torch.hypot(
        nbr_xyz[:, :, :, 0] - xyz[:, :, 0:1],
        nbr_xyz[:, :, :, 1] - xyz[:, :, 1:2],
    ).mean(dim=2, keepdim=True)
    return torch.cat([pts_t, mean_d, mean_abs_dz, std_z, mean_dxy], dim=2)


class PartEdgeNet(nn.Module):
    def __init__(self, in_ch=8, emb_dim=96, feat_dim=24, feat_drop=0.45):
        super(PartEdgeNet, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_ch, 48, 1),
            nn.BatchNorm1d(48),
            nn.SiLU(),
            nn.Conv1d(48, 80, 1),
            nn.BatchNorm1d(80),
            nn.SiLU(),
            nn.Conv1d(80, emb_dim, 1),
            nn.BatchNorm1d(emb_dim),
            nn.SiLU(),
        )
        # 4 regions (global + legs + torso + head) * (max + mean) = 8 * emb_dim, plus 32 scalar proj
        self.feat_net = nn.Sequential(
            nn.Dropout(feat_drop),
            nn.Linear(feat_dim, 32),
            nn.BatchNorm1d(32),
            nn.SiLU(),
            nn.Dropout(feat_drop),
        )
        in_fc = 8 * emb_dim + 32
        self.fc1 = nn.Sequential(
            nn.Linear(in_fc, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(0.25),
        )
        self.fc_emb = nn.Sequential(
            nn.Linear(128, 32),
            nn.BatchNorm1d(32),
            nn.SiLU(),
        )
        self.out = nn.Linear(32, 1)

    @staticmethod
    def _masked_pool(h, mask):
        # h: (B, C, N), mask: (B, 1, N) float
        cnt = mask.sum(dim=2).clamp(min=1.0)
        mean_p = (h * mask).sum(dim=2) / cnt
        h_masked = h.masked_fill(mask < 0.5, -1e4)
        max_p = h_masked.max(dim=2)[0]
        empty = (mask.sum(dim=2) < 0.5).expand_as(max_p)
        max_p = torch.where(empty, torch.zeros_like(max_p), max_p)
        return torch.cat([max_p, mean_p], dim=1)

    def forward_emb(self, pts, feat):
        p8 = add_knn_features(pts, k=6)
        z = pts[:, :, 2].unsqueeze(1)  # (B, 1, N)
        h = self.conv(p8.transpose(1, 2).contiguous())
        g_pool = torch.cat([h.max(dim=2)[0], h.mean(dim=2)], dim=1)
        leg_pool = self._masked_pool(h, (z < 0.80).float())
        tor_pool = self._masked_pool(h, ((z >= 0.80) & (z < 1.30)).float())
        head_pool = self._masked_pool(h, (z >= 1.30).float())
        fe = self.feat_net(feat)
        z_all = torch.cat([g_pool, leg_pool, tor_pool, head_pool, fe], dim=1)
        return self.fc_emb(self.fc1(z_all))

    def forward(self, pts, feat):
        e = self.forward_emb(pts, feat)
        return self.out(e).squeeze(-1), e


class WeightedCandDataset(Dataset):
    def __init__(self, pts, feat, y, w, feat_mean, feat_std, augment=False):
        self.pts = pts
        self.feat = ((feat - feat_mean) / feat_std).astype(np.float32)
        self.y = y.astype(np.float32)
        self.w = w.astype(np.float32)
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
        return (
            torch.from_numpy(p),
            torch.from_numpy(f),
            torch.tensor(self.y[idx], dtype=torch.float32),
            torch.tensor(self.w[idx], dtype=torch.float32),
        )


def train_partnet_fold(pts_tr, X_tr, y_tr, w_tr, pts_va, X_va, y_va, dev, epochs=18, batch=512, lr=1.5e-3, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    fmean = X_tr.mean(axis=0)
    fstd = X_tr.std(axis=0) + 1e-4
    ds_tr = WeightedCandDataset(pts_tr, X_tr, y_tr, w_tr, fmean, fstd, augment=True)
    ds_va = WeightedCandDataset(pts_va, X_va, y_va, np.ones(len(y_va)), fmean, fstd, augment=False)
    dl_tr = DataLoader(ds_tr, batch_size=batch, shuffle=True, num_workers=4, pin_memory=True)
    dl_va = DataLoader(ds_va, batch_size=1024, shuffle=False, num_workers=2, pin_memory=True)

    model = PartEdgeNet().to(dev)
    pw = torch.tensor([min(6.0, r1.compute_pos_weight(y_tr))], dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_ap = -1.0
    best_state = None
    for ep in range(epochs):
        model.train()
        for bp, bf, by, bw in dl_tr:
            bp = bp.to(dev, non_blocking=True)
            bf = bf.to(dev, non_blocking=True)
            by = by.to(dev, non_blocking=True)
            bw = bw.to(dev, non_blocking=True)
            opt.zero_grad()
            lg, _ = model(bp, bf)
            loss_raw = F.binary_cross_entropy_with_logits(lg, by, pos_weight=pw, reduction='none')
            loss = (loss_raw * bw).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        model.eval()
        preds = []
        with torch.no_grad():
            for bp, bf, _, _ in dl_va:
                lg, _ = model(bp.to(dev, non_blocking=True), bf.to(dev, non_blocking=True))
                preds.append(torch.sigmoid(lg).cpu().numpy())
        p_va = np.concatenate(preds) if preds else np.zeros(0)
        ap = average_precision_score(y_va, p_va) if len(np.unique(y_va)) == 2 else 0.0
        if ap > best_ap:
            best_ap = ap
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return model, fmean, fstd


def predict_partnet(model, pts, X, fmean, fstd, dev):
    ds = WeightedCandDataset(pts, X, np.zeros(len(X)), np.ones(len(X)), fmean, fstd, augment=False)
    dl = DataLoader(ds, batch_size=1024, shuffle=False, num_workers=2, pin_memory=True)
    probs, embs = [], []
    model.eval()
    with torch.no_grad():
        for bp, bf, _, _ in dl:
            lg, emb = model(bp.to(dev, non_blocking=True), bf.to(dev, non_blocking=True))
            probs.append(torch.sigmoid(lg).cpu().numpy())
            embs.append(emb.cpu().numpy())
    return np.concatenate(probs), np.vstack(embs)


def build_emb_windows(indices, track, t, xy, robot_speed, X, oof_probs, oof_embs, seq_len=10):
    """Build causal tracklet windows using OOF logits + 32-dim embeddings + kinematics."""
    by_tr = {}
    for idx in indices:
        by_tr.setdefault(int(track[idx]), []).append(int(idx))

    emb_dim = oof_embs.shape[1]
    d_feat = 1 + emb_dim + len(SEL_FEAT) + 6
    seq_x = np.zeros((len(indices), seq_len, d_feat), dtype=np.float32)
    seq_valid = np.zeros(len(indices), dtype=np.int64)
    out_orig = np.zeros(len(indices), dtype=np.int64)
    base_logit = np.zeros(len(indices), dtype=np.float32)

    p_c = np.clip(oof_probs, 1e-4, 1.0 - 1e-4)
    logits = np.log(p_c / (1.0 - p_c)).astype(np.float32)

    cur = 0
    for _, id_list in by_tr.items():
        id_list.sort(key=lambda i: t[i])
        n = len(id_list)
        step_feats = np.zeros((n, d_feat), dtype=np.float32)
        t0 = float(t[id_list[0]])
        x0, y0 = float(xy[id_list[0], 0]), float(xy[id_list[0], 1])
        for j, i in enumerate(id_list):
            step_feats[j, 0] = logits[i]
            step_feats[j, 1:1 + emb_dim] = oof_embs[i]
            b0 = 1 + emb_dim
            step_feats[j, b0:b0 + len(SEL_FEAT)] = X[i, SEL_FEAT]
            base = b0 + len(SEL_FEAT)
            if j > 0:
                ip = id_list[j - 1]
                dt = max(1e-2, min(1.5, float(t[i] - t[ip])))
                step_d = float(np.hypot(xy[i, 0] - xy[ip, 0], xy[i, 1] - xy[ip, 1]))
                step_feats[j, base + 0] = min(1.5, step_d)
                step_feats[j, base + 1] = dt
                step_feats[j, base + 2] = min(3.0, step_d / dt)
                step_feats[j, base + 3] = min(6.0, float(np.hypot(xy[i, 0] - x0, xy[i, 1] - y0)))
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


class CalibSeqDataset(Dataset):
    def __init__(self, seq_x, base_logit, y, w, sl):
        self.seq_x = seq_x
        self.base_logit = base_logit
        self.y = y
        self.w = w
        self.sl = sl

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.seq_x[idx]),
            torch.tensor(self.base_logit[idx], dtype=torch.float32),
            torch.tensor(self.y[idx], dtype=torch.float32),
            torch.tensor(self.w[idx], dtype=torch.float32),
            torch.tensor(self.sl[idx], dtype=torch.long),
        )


def train_gru_v3_fold(sx_tr, bl_tr, sl_tr, y_tr, w_tr, sx_va, bl_va, sl_va, y_va, dev, pos_w=2.5, epochs=18):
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

    dl_tr = DataLoader(CalibSeqDataset(sx_tr_n, bl_tr, y_tr, w_tr, sl_tr), batch_size=1024, shuffle=True, num_workers=0)
    dl_va = DataLoader(CalibSeqDataset(sx_va_n, bl_va, y_va, np.ones(len(y_va)), sl_va), batch_size=2048, shuffle=False, num_workers=0)

    model = r1.TrackletGRUV2(sx_tr.shape[2], hidden=96).to(dev)
    pw = torch.tensor([pos_w], dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=8e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_ap = average_precision_score(y_va, 1.0 / (1.0 + np.exp(-bl_va))) if len(np.unique(y_va)) == 2 else 0.0
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    for _ in range(epochs):
        model.train()
        for bx, bbl, by, bw, blen in dl_tr:
            bx, bbl, by, bw, blen = bx.to(dev), bbl.to(dev), by.to(dev), bw.to(dev), blen.to(dev)
            opt.zero_grad()
            lg = model(bx, bbl, blen)
            loss = (F.binary_cross_entropy_with_logits(lg, by, pos_weight=pw, reduction='none') * bw).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        model.eval()
        preds = []
        with torch.no_grad():
            for bx, bbl, _, _, blen in dl_va:
                preds.append(torch.sigmoid(model(bx.to(dev), bbl.to(dev), blen.to(dev))).cpu().numpy())
        p_va = np.concatenate(preds) if preds else np.zeros(0)
        ap = average_precision_score(y_va, p_va) if len(np.unique(y_va)) == 2 else 0.0
        if ap > best_ap:
            best_ap = ap
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return model, mu, sd


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--epochs', type=int, default=18)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[run4] device={dev} loading {args.data}...', flush=True)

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
    folds, fold_map = r1.make_run_folds(runs[idx_u], n_folds=5, seed=42)
    seed_folds = np.array([fold_map.get(r, 0) for r in runs[idx_seed_pos]], dtype=np.int32)

    lines = ['=== Run 4: PartEdgeNet-96 + Calibrated TrackletGRU-v3 (5-Fold CV) ===']
    reports = []

    best_arm = None
    best_arm_oof = None
    best_arm_embs = None
    best_arm_ap = -1.0

    for arm_name, w_seed, w_empty in [('partnet_base', 0.0, 1.5), ('partnet_wseed35', 0.35, 1.5)]:
        oof_p = np.zeros(len(y_raw), dtype=np.float32)
        oof_e = np.zeros((len(y_raw), 32), dtype=np.float32)
        p_u = np.zeros(len(idx_u), dtype=np.float32)
        p_seed = np.zeros(len(idx_seed_pos), dtype=np.float32)

        for f in range(5):
            tf0 = time.time()
            tr_m = folds != f
            va_m = folds == f
            tr_i, va_i = idx_u[tr_m], idx_u[va_m]
            w_tr_base = np.where(np.isin(runs[tr_i], list(r1.EMPTY_RUNS)), w_empty, 1.0).astype(np.float32)
            if w_seed > 0.0:
                s_tr = idx_seed_pos[seed_folds != f]
                tr_aug = np.concatenate([tr_i, s_tr])
                w_aug = np.concatenate([w_tr_base, np.full(len(s_tr), w_seed, dtype=np.float32)])
            else:
                tr_aug, w_aug = tr_i, w_tr_base

            m_pn, fm, fs = train_partnet_fold(
                pts[tr_aug], X[tr_aug], y_raw[tr_aug], w_aug,
                pts[va_i], X[va_i], y_raw[va_i], dev=dev, epochs=args.epochs, seed=f,
            )
            pv, ev = predict_partnet(m_pn, pts[va_i], X[va_i], fm, fs, dev)
            p_u[va_m] = pv
            oof_p[va_i] = pv
            oof_e[va_i] = ev
            sm_f = seed_folds == f
            if sm_f.any():
                si = idx_seed_pos[sm_f]
                p_seed[sm_f], _ = predict_partnet(m_pn, pts[si], X[si], fm, fs, dev)
            print(f'[run4:{arm_name}] fold {f+1}/5 done in {time.time()-tf0:.1f}s', flush=True)

        p_ema = r1.causal_ema_scores(idx_u, track, t, oof_p, alpha=0.35)
        for mname, probs in [(arm_name, p_u), (arm_name + '_EMA', p_ema)]:
            rep, ln = r1.eval_subset(mname, y_raw[idx_u], probs, X[idx_u, 0], runs[idx_u], source[idx_u], robot_speed[idx_u])
            reports.append(rep)
            lines.append(ln)
            if mname.endswith('_EMA') and rep['ap_all'] > best_arm_ap:
                best_arm_ap = rep['ap_all']
                best_arm = arm_name
                best_arm_oof = oof_p
                best_arm_embs = oof_e
        lines.append(f'  [{arm_name}] seeded_recall@0.5={(p_seed>=0.5).mean():.3f}')

    # Calibrated TrackletGRU-v3 on best PartEdgeNet OOF embeddings
    for pw_val, emp_w in [(1.5, 2.5), (3.0, 2.5)]:
        p_gru3 = np.zeros(len(idx_u), dtype=np.float32)
        for f in range(5):
            tr_m = folds != f
            va_m = folds == f
            tr_i, va_i = idx_u[tr_m], idx_u[va_m]
            sx_tr, sl_tr, oi_tr, bl_tr = build_emb_windows(tr_i, track, t, xy, robot_speed, X, best_arm_oof, best_arm_embs)
            sx_va, sl_va, oi_va, bl_va = build_emb_windows(va_i, track, t, xy, robot_speed, X, best_arm_oof, best_arm_embs)
            w_seq = np.where(np.isin(runs[oi_tr], list(r1.EMPTY_RUNS)), emp_w, 1.0).astype(np.float32)
            m_g, gmu, gsd = train_gru_v3_fold(
                sx_tr, bl_tr, sl_tr, y_raw[oi_tr], w_seq,
                sx_va, bl_va, sl_va, y_raw[oi_va], dev=dev, pos_w=pw_val, epochs=18,
            )
            pv_g = r1.predict_gru_v2(m_g, sx_va, bl_va, sl_va, gmu, gsd, dev)
            va_positions = np.flatnonzero(va_m)
            idx_to_pos = {int(gidx): int(va_positions[pos]) for pos, gidx in enumerate(va_i)}
            for k, gidx in enumerate(oi_va):
                p_gru3[idx_to_pos[int(gidx)]] = pv_g[k]
        rep, ln = r1.eval_subset(f'GRU3_pw{pw_val}', y_raw[idx_u], p_gru3, X[idx_u, 0], runs[idx_u], source[idx_u], robot_speed[idx_u])
        reports.append(rep)
        lines.append(ln)

    # Train 3-seed final deployable PartEdgeNet ensemble
    w_s = 0.35 if best_arm == 'partnet_wseed35' else 0.0
    tr_full = np.concatenate([idx_u, idx_seed_pos]) if w_s > 0.0 else idx_u
    w_full = np.where(np.isin(runs[idx_u], list(r1.EMPTY_RUNS)), 1.5, 1.0).astype(np.float32)
    if w_s > 0.0:
        w_full = np.concatenate([w_full, np.full(len(idx_seed_pos), w_s, dtype=np.float32)])

    for s in range(3):
        m_full, fm, fs = train_partnet_fold(
            pts[tr_full], X[tr_full], y_raw[tr_full], w_full,
            pts[idx_u[:2000]], X[idx_u[:2000]], y_raw[idx_u[:2000]],
            dev=dev, epochs=args.epochs, seed=300 + s,
        )
        np.savez(
            out_dir / f'partedgenet_deploy_s{s}.npz',
            feat_mean=fm.astype(np.float32), feat_std=fs.astype(np.float32),
            **{k.replace('.', '__'): v.cpu().numpy() for k, v in m_full.state_dict().items()},
        )

    lines.append(f'Total Run 4 wall time: {time.time()-t0:.1f}s')
    txt = '\n'.join(lines) + '\n'
    print(txt, flush=True)
    (out_dir / 'results_run4.txt').write_text(txt)
    (out_dir / 'results_run4.json').write_text(json.dumps({'best_arm': best_arm, 'models': reports}, indent=2))
    print('[run4] DONE', flush=True)


if __name__ == '__main__':
    main()
