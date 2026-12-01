#!/usr/bin/env python3
"""Run 6 (REAL-1 GPU): Crowd-Occlusion Augmented Hybrid/Pure PartEdgeNet + OOF Fusion.

Targets the remaining crowd-drop bottleneck observed in the 55-run tracker replay:
  - Crowd occlusion augmentation on unseeded positives: lateral slice dropout (simulating
    side-by-side bystander occlusion), lower-body dropout (retaining upper torso/head),
    and nearby clutter point splice from random background candidates.
  - Compares two architectures on the exact 5-fold run-grouped CV:
      1) CrowdPartNet (PartEdgeNet + high-dropout scalar branch, w_seed=0.18, w_crowd=1.8, w_empty=2.2)
      2) PurePointPartNet (PartEdgeNet without scalar box features, immune to merged-box width/n_pts)
  - Trains TrackletGRU-v4 on CrowdPartNet OOF embeddings and tests soft logit fusion.
  - Exports 3-seed deployable .npz ensembles + OOF predictions for end-to-end tracker replay.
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
import real1_run4_partnet_gru as r4


class PurePointPartNet(nn.Module):
    """PartEdgeNet without scalar bounding-box features."""

    def __init__(self, in_ch=8, emb_dim=96):
        super(PurePointPartNet, self).__init__()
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
        in_fc = 8 * emb_dim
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

    def forward_emb(self, pts, _feat=None):
        p8 = r4.add_knn_features(pts, k=6)
        z = pts[:, :, 2].unsqueeze(1)
        h = self.conv(p8.transpose(1, 2).contiguous())
        g_pool = torch.cat([h.max(dim=2)[0], h.mean(dim=2)], dim=1)
        leg_pool = r4.PartEdgeNet._masked_pool(h, (z < 0.80).float())
        tor_pool = r4.PartEdgeNet._masked_pool(h, ((z >= 0.80) & (z < 1.30)).float())
        head_pool = r4.PartEdgeNet._masked_pool(h, (z >= 1.30).float())
        z_all = torch.cat([g_pool, leg_pool, tor_pool, head_pool], dim=1)
        return self.fc_emb(self.fc1(z_all))

    def forward(self, pts, feat=None):
        e = self.forward_emb(pts, feat)
        return self.out(e).squeeze(-1), e


class CrowdAugDataset(Dataset):
    """Dataset applying spatial partial-occlusion and neighbor-clutter splice on positives."""

    def __init__(self, pts, feat, y, w, is_seeded, neg_pts_pool, feat_mean, feat_std, augment=False):
        self.pts = pts
        self.feat = ((feat - feat_mean) / feat_std).astype(np.float32)
        self.y = y.astype(np.float32)
        self.w = w.astype(np.float32)
        self.is_seeded = is_seeded.astype(bool)
        self.neg_pts_pool = neg_pts_pool
        self.augment = augment

    def __len__(self):
        return len(self.y)

    @staticmethod
    def _keep_mask(p, keep):
        if keep.sum() < max(24, int(0.35 * len(p))):
            return p
        keep_idx = np.flatnonzero(keep)
        drop_idx = np.flatnonzero(~keep)
        if len(drop_idx) > 0:
            repl = np.random.choice(keep_idx, size=len(drop_idx), replace=True)
            p[drop_idx] = p[repl]
        return p

    def __getitem__(self, idx):
        p = self.pts[idx].astype(np.float32).copy()
        f = self.feat[idx]
        if self.augment:
            if np.random.rand() < 0.5:
                p[:, 1] = -p[:, 1]
            ang = np.random.uniform(-0.22, 0.22)
            ca, sa = np.cos(ang), np.sin(ang)
            ax0, ay0 = p[:, 0].copy(), p[:, 1].copy()
            p[:, 0] = ca * ax0 - sa * ay0
            p[:, 1] = sa * ax0 + ca * ay0
            p[:, :2] += np.random.normal(0.0, 0.012, size=(p.shape[0], 2)).astype(np.float32)
            p[:, 2] += np.random.normal(0.0, 0.015, size=(p.shape[0],)).astype(np.float32)

            # Crowd partial occlusion + neighbor splice on unseeded positives
            if self.y[idx] > 0.5 and (not self.is_seeded[idx]):
                mode = np.random.rand()
                if mode < 0.22:
                    # Lateral partial occlusion: keep one across side
                    q = np.random.uniform(-0.08, 0.08)
                    keep = (p[:, 1] >= q) if np.random.rand() < 0.5 else (p[:, 1] <= q)
                    p = self._keep_mask(p, keep)
                elif mode < 0.36:
                    # Lower-body occlusion: keep torso/head above cut_z
                    cut_z = np.random.uniform(0.55, 0.90)
                    p = self._keep_mask(p, p[:, 2] >= cut_z)
                elif mode < 0.48 and len(self.neg_pts_pool) > 0:
                    # Edge splice from a random distractor shifted laterally to boundary
                    ni = np.random.randint(0, len(self.neg_pts_pool))
                    np_pts = self.neg_pts_pool[ni].astype(np.float32)
                    n_mix = np.random.randint(8, 22)
                    src_sel = np.random.choice(len(np_pts), size=n_mix, replace=False)
                    dst_sel = np.random.choice(len(p), size=n_mix, replace=False)
                    patch = np_pts[src_sel].copy()
                    side = 1.0 if np.random.rand() < 0.5 else -1.0
                    patch[:, 1] = np.clip(patch[:, 1], -0.25, 0.25) + side * np.random.uniform(0.32, 0.65)
                    patch[:, 0] = np.clip(patch[:, 0], -0.25, 0.25) + np.random.uniform(-0.20, 0.20)
                    p[dst_sel] = patch

            if np.random.rand() < 0.45:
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


def train_arm_fold(
    model_cls,
    pts_tr, X_tr, y_tr, w_tr, seeded_tr,
    pts_va, X_va, y_va,
    dev, epochs=20, batch=512, lr=1.5e-3, seed=0, **cls_kw,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    fmean = X_tr.mean(axis=0)
    fstd = X_tr.std(axis=0) + 1e-4
    neg_pool = pts_tr[y_tr < 0.5]
    if len(neg_pool) > 8000:
        neg_pool = neg_pool[:8000]
    ds_tr = CrowdAugDataset(pts_tr, X_tr, y_tr, w_tr, seeded_tr, neg_pool, fmean, fstd, augment=True)
    ds_va = CrowdAugDataset(pts_va, X_va, y_va, np.ones(len(y_va)), np.zeros(len(y_va)), neg_pool[:1], fmean, fstd, augment=False)
    dl_tr = DataLoader(ds_tr, batch_size=batch, shuffle=True, num_workers=4, pin_memory=True)
    dl_va = DataLoader(ds_va, batch_size=1024, shuffle=False, num_workers=2, pin_memory=True)

    model = model_cls(**cls_kw).to(dev)
    pw = torch.tensor([min(6.0, r1.compute_pos_weight(y_tr))], dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_ap = -1.0
    best_state = None
    for _ in range(epochs):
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


def run_cv_arm(arm_name, model_cls, cls_kw, d, idx_u, idx_seed_pos, folds, seed_folds, dev, epochs, w_seed=0.18, w_crowd=1.8, w_empty=2.2):
    X = d['X'].astype(np.float32)
    pts = d['pts']
    y_raw = d['y'].copy()
    y_raw[y_raw == 2] = 1
    track = d['track']
    t = d['t']
    runs = d['run']
    source = d['source']
    robot_speed = d['robot_speed']
    is_seeded = d['is_seeded']

    p_u = np.zeros(len(idx_u), dtype=np.float32)
    oof_p = np.zeros(len(y_raw), dtype=np.float32)
    oof_e = np.zeros((len(y_raw), 32), dtype=np.float32)
    p_seed = np.zeros(len(idx_seed_pos), dtype=np.float32)

    for f in range(5):
        tf0 = time.time()
        tr_m = folds != f
        va_m = folds == f
        tr_i, va_i = idx_u[tr_m], idx_u[va_m]
        sm_tr = seed_folds != f
        seed_tr_i = idx_seed_pos[sm_tr]
        tr_aug = np.concatenate([tr_i, seed_tr_i])

        w_base = np.ones(len(tr_i), dtype=np.float32)
        w_base[np.isin(runs[tr_i], list(r1.EMPTY_RUNS))] = w_empty
        w_base[np.isin(runs[tr_i], list(r1.CROWD_RUNS))] = w_crowd
        w_aug = np.concatenate([w_base, np.full(len(seed_tr_i), w_seed, dtype=np.float32)])

        m_arm, fm, fs = train_arm_fold(
            model_cls,
            pts[tr_aug], X[tr_aug], y_raw[tr_aug], w_aug, is_seeded[tr_aug],
            pts[va_i], X[va_i], y_raw[va_i],
            dev=dev, epochs=epochs, seed=100 + f, **cls_kw,
        )
        pv, ev = r4.predict_partnet(m_arm, pts[va_i], X[va_i], fm, fs, dev)
        p_u[va_m] = pv
        oof_p[va_i] = pv
        oof_e[va_i] = ev
        sm_f = seed_folds == f
        if sm_f.any():
            si = idx_seed_pos[sm_f]
            p_seed[sm_f], _ = r4.predict_partnet(m_arm, pts[si], X[si], fm, fs, dev)
        print(f'[run6:{arm_name}] fold {f+1}/5 done in {time.time()-tf0:.1f}s', flush=True)

    p_ema = r1.causal_ema_scores(idx_u, track, t, oof_p, alpha=0.35)
    reports, lines = [], []
    for mname, probs in [(arm_name, p_u), (arm_name + '_EMA', p_ema)]:
        rep, ln = r1.eval_subset(mname, y_raw[idx_u], probs, X[idx_u, 0], runs[idx_u], source[idx_u], robot_speed[idx_u])
        reports.append(rep)
        lines.append(ln)
    lines.append(f'  [{arm_name}] seeded_recall@0.5={(p_seed>=0.5).mean():.3f}')
    return reports, lines, p_u, p_ema, oof_p, oof_e


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--epochs', type=int, default=20)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    d = np.load(args.data)
    X = d['X'].astype(np.float32)
    pts = d['pts']
    y_raw = d['y'].copy()
    y_raw[y_raw == 2] = 1
    track = d['track']
    t = d['t']
    xy = d['xy']
    runs = d['run']
    source = d['source']
    robot_speed = d['robot_speed']
    is_seeded = d['is_seeded']

    usable = (~is_seeded) & ((y_raw == 0) | (y_raw == 1))
    idx_u = np.flatnonzero(usable)
    idx_seed_pos = np.flatnonzero(is_seeded & (y_raw == 1))
    folds, fold_map = r1.make_run_folds(runs[idx_u], n_folds=5, seed=42)
    seed_folds = np.array([fold_map.get(r, 0) for r in runs[idx_seed_pos]], dtype=np.int32)

    all_reports = []
    all_lines = ['=== Run 6: Crowd-Occlusion Augmented Hybrid/Pure PartEdgeNet + Fusion (5-Fold CV) ===']

    rep_a, ln_a, pa, pa_ema, oof_pa, oof_ea = run_cv_arm(
        'CrowdPartNet', r4.PartEdgeNet, {'feat_drop': 0.55},
        d, idx_u, idx_seed_pos, folds, seed_folds, dev, args.epochs,
    )
    all_reports.extend(rep_a)
    all_lines.extend(ln_a)

    rep_b, ln_b, pb, pb_ema, oof_pb, oof_eb = run_cv_arm(
        'PurePartNet', PurePointPartNet, {},
        d, idx_u, idx_seed_pos, folds, seed_folds, dev, args.epochs,
    )
    all_reports.extend(rep_b)
    all_lines.extend(ln_b)

    # Zero-cost logit blend between CrowdPartNet_EMA and PurePartNet_EMA
    la = np.log(np.clip(pa_ema, 1e-5, 1.0 - 1e-5) / np.clip(1.0 - pa_ema, 1e-5, 1.0 - 1e-5))
    lb = np.log(np.clip(pb_ema, 1e-5, 1.0 - 1e-5) / np.clip(1.0 - pb_ema, 1e-5, 1.0 - 1e-5))
    p_blend = 1.0 / (1.0 + np.exp(-(0.55 * la + 0.45 * lb)))
    rep_bl, ln_bl = r1.eval_subset('Crowd+Pure_EMA', y_raw[idx_u], p_blend, X[idx_u, 0], runs[idx_u], source[idx_u], robot_speed[idx_u])
    all_reports.append(rep_bl)
    all_lines.append(ln_bl)

    # TrackletGRU-v4 on CrowdPartNet OOF embeddings
    p_gru4 = np.zeros(len(idx_u), dtype=np.float32)
    for f in range(5):
        tr_m = folds != f
        va_m = folds == f
        tr_i, va_i = idx_u[tr_m], idx_u[va_m]
        sx_tr, sl_tr, oi_tr, bl_tr = r4.build_emb_windows(tr_i, track, t, xy, robot_speed, X, oof_pa, oof_ea)
        sx_va, sl_va, oi_va, bl_va = r4.build_emb_windows(va_i, track, t, xy, robot_speed, X, oof_pa, oof_ea)
        w_seq = np.ones(len(oi_tr), dtype=np.float32)
        w_seq[np.isin(runs[oi_tr], list(r1.EMPTY_RUNS))] = 2.5
        w_seq[np.isin(runs[oi_tr], list(r1.CROWD_RUNS))] = 1.6
        m_g, gmu, gsd = r4.train_gru_v3_fold(
            sx_tr, bl_tr, sl_tr, y_raw[oi_tr], w_seq,
            sx_va, bl_va, sl_va, y_raw[oi_va], dev=dev, pos_w=1.5, epochs=18,
        )
        pv_g = r1.predict_gru_v2(m_g, sx_va, bl_va, sl_va, gmu, gsd, dev)
        va_positions = np.flatnonzero(va_m)
        idx_to_pos = {int(gidx): int(va_positions[pos]) for pos, gidx in enumerate(va_i)}
        for k, gidx in enumerate(oi_va):
            p_gru4[idx_to_pos[int(gidx)]] = pv_g[k]
    rep_g, ln_g = r1.eval_subset('GRU4_pw1.5', y_raw[idx_u], p_gru4, X[idx_u, 0], runs[idx_u], source[idx_u], robot_speed[idx_u])
    all_reports.append(rep_g)
    all_lines.append(ln_g)

    lg = np.log(np.clip(p_gru4, 1e-5, 1.0 - 1e-5) / np.clip(1.0 - p_gru4, 1e-5, 1.0 - 1e-5))
    p_ens = 1.0 / (1.0 + np.exp(-(0.40 * la + 0.35 * lb + 0.25 * lg)))
    rep_e, ln_e = r1.eval_subset('Crowd+Pure+GRU4', y_raw[idx_u], p_ens, X[idx_u, 0], runs[idx_u], source[idx_u], robot_speed[idx_u])
    all_reports.append(rep_e)
    all_lines.append(ln_e)

    # Save OOF scores for local threshold/tracker analysis
    np.savez_compressed(
        out_dir / 'oof_run6.npz',
        idx_u=idx_u,
        y_u=y_raw[idx_u],
        runs_u=runs[idx_u],
        p_crowd_part=pa,
        p_crowd_part_ema=pa_ema,
        p_pure_part=pb,
        p_pure_part_ema=pb_ema,
        p_gru4=p_gru4,
    )

    # Export 3-seed deployable CrowdPartNet and PurePartNet ensembles
    tr_full = np.concatenate([idx_u, idx_seed_pos])
    w_full_base = np.ones(len(idx_u), dtype=np.float32)
    w_full_base[np.isin(runs[idx_u], list(r1.EMPTY_RUNS))] = 2.2
    w_full_base[np.isin(runs[idx_u], list(r1.CROWD_RUNS))] = 1.8
    w_full = np.concatenate([w_full_base, np.full(len(idx_seed_pos), 0.18, dtype=np.float32)])

    for tag, mcls, ckw in [('crowd_partnet', r4.PartEdgeNet, {'feat_drop': 0.55}), ('pure_partnet', PurePointPartNet, {})]:
        for s in range(3):
            m_full, fm, fs = train_arm_fold(
                mcls,
                pts[tr_full], X[tr_full], y_raw[tr_full], w_full, is_seeded[tr_full],
                pts[idx_u[:2000]], X[idx_u[:2000]], y_raw[idx_u[:2000]],
                dev=dev, epochs=args.epochs, seed=400 + s, **ckw,
            )
            np.savez(
                out_dir / f'{tag}_deploy_s{s}.npz',
                feat_mean=fm.astype(np.float32), feat_std=fs.astype(np.float32),
                **{k.replace('.', '__'): v.cpu().numpy() for k, v in m_full.state_dict().items()},
            )

    all_lines.append(f'Total Run 6 wall time: {time.time()-t0:.1f}s')
    txt = '\n'.join(all_lines) + '\n'
    print(txt, flush=True)
    (out_dir / 'results_run6.txt').write_text(txt)
    (out_dir / 'results_run6.json').write_text(json.dumps({'models': all_reports}, indent=2))
    print('[run6] DONE', flush=True)


if __name__ == '__main__':
    main()
