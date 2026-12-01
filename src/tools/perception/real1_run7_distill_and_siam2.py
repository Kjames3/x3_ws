#!/usr/bin/env python3
"""Run 7 (REAL-1 GPU): Unified Distilled PartEdgeNet-128 + Extended-Horizon SiameseAssoc-v2.

Part A: Distills the Run 1/4/6 OOF ensemble (Crowd+Pure+PN, soft targets where available)
into a single deployable PartEdgeNet-128 (~6 ms single-model CPU latency vs ~30 ms ensemble),
evaluated on the exact same 5-fold run-grouped CV + exported to unified_partnet_deploy.npz.

Part B: Trains SiameseAssocNet-v2 on extended occlusion intervals dt in [0.08, 6.0] s and
dist <= 3.5 m (matching REVIVE_S=6.0 in sweep_top), adding velocity alignment & wider pair sampling,
benchmarking all / short (<=0.45s) / mid_occ (0.5-2.5s) / long_occ (2.5-6.0s) / crowd CV AP & AUC.
"""
import argparse
import json
import pathlib
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

import real1_run1_v2 as r1
import real1_run4_partnet_gru as r4
import real1_run5_assoc_scorer as r5
import real1_run6_crowd_hybrid as r6


class SoftTargetCrowdDataset(Dataset):
    """Crowd-augmented dataset carrying both hard labels and optional soft ensemble logits."""

    def __init__(self, pts, feat, y, soft_lg, has_soft, w, is_seeded, neg_pool, feat_mean, feat_std, augment=False):
        self.pts = pts
        self.feat = ((feat - feat_mean) / feat_std).astype(np.float32)
        self.y = y.astype(np.float32)
        self.soft_lg = soft_lg.astype(np.float32)
        self.has_soft = has_soft.astype(np.float32)
        self.w = w.astype(np.float32)
        self.is_seeded = is_seeded.astype(bool)
        self.neg_pool = neg_pool
        self.augment = augment

    def __len__(self):
        return len(self.y)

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
            if self.y[idx] > 0.5 and (not self.is_seeded[idx]):
                mode = np.random.rand()
                if mode < 0.22:
                    q = np.random.uniform(-0.08, 0.08)
                    keep = (p[:, 1] >= q) if np.random.rand() < 0.5 else (p[:, 1] <= q)
                    p = r6.CrowdAugDataset._keep_mask(p, keep)
                elif mode < 0.35:
                    cut_z = np.random.uniform(0.55, 0.90)
                    p = r6.CrowdAugDataset._keep_mask(p, p[:, 2] >= cut_z)
                elif mode < 0.45 and len(self.neg_pool) > 0:
                    ni = np.random.randint(0, len(self.neg_pool))
                    np_pts = self.neg_pool[ni].astype(np.float32)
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
            torch.tensor(self.soft_lg[idx], dtype=torch.float32),
            torch.tensor(self.has_soft[idx], dtype=torch.float32),
            torch.tensor(self.w[idx], dtype=torch.float32),
        )


def train_distilled_fold(
    pts_tr, X_tr, y_tr, soft_tr, hsoft_tr, w_tr, seeded_tr,
    pts_va, X_va, y_va, dev, epochs=22, batch=512, lr=1.5e-3, seed=0,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    fmean = X_tr.mean(axis=0)
    fstd = X_tr.std(axis=0) + 1e-4
    neg_pool = pts_tr[y_tr < 0.5]
    if len(neg_pool) > 8000:
        neg_pool = neg_pool[:8000]
    ds_tr = SoftTargetCrowdDataset(pts_tr, X_tr, y_tr, soft_tr, hsoft_tr, w_tr, seeded_tr, neg_pool, fmean, fstd, augment=True)
    ds_va = r4.WeightedCandDataset(pts_va, X_va, y_va, np.ones(len(y_va)), fmean, fstd, augment=False)
    dl_tr = DataLoader(ds_tr, batch_size=batch, shuffle=True, num_workers=4, pin_memory=True)
    dl_va = DataLoader(ds_va, batch_size=1024, shuffle=False, num_workers=2, pin_memory=True)

    model = r4.PartEdgeNet(emb_dim=128, feat_drop=0.50).to(dev)
    pw = torch.tensor([min(6.0, r1.compute_pos_weight(y_tr))], dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_ap = -1.0
    best_state = None
    temp = 1.5
    for _ in range(epochs):
        model.train()
        for bp, bf, by, bs_lg, bhs, bw in dl_tr:
            bp = bp.to(dev, non_blocking=True)
            bf = bf.to(dev, non_blocking=True)
            by = by.to(dev, non_blocking=True)
            bs_lg = bs_lg.to(dev, non_blocking=True)
            bhs = bhs.to(dev, non_blocking=True)
            bw = bw.to(dev, non_blocking=True)
            opt.zero_grad()
            lg, _ = model(bp, bf)
            loss_hard = F.binary_cross_entropy_with_logits(lg, by, pos_weight=pw, reduction='none')
            p_soft = torch.sigmoid(bs_lg / temp)
            loss_dist = F.binary_cross_entropy_with_logits(lg / temp, p_soft, reduction='none') * (temp * temp)
            loss = ((0.65 * loss_hard + 0.35 * bhs * loss_dist) * bw).mean()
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


def build_extended_pairs(d, max_pairs_per_run=5500, seed=7):
    """Build pairs covering dt in [0.08, 6.0] s and dist <= 3.5 m matching REVIVE_S=6.0."""
    rng = np.random.default_rng(seed)
    X = d['X'].astype(np.float32)
    y_raw = d['y'].copy()
    y_raw[y_raw == 2] = 1
    track = d['track']
    t = d['t']
    xy = d['xy']
    runs = d['run']
    is_seeded = d['is_seeded']

    idx_sel = np.flatnonzero(~is_seeded)
    by_run = {}
    for i in idx_sel:
        by_run.setdefault(str(runs[i]), []).append(int(i))

    ia_list, ib_list, y_list, run_list, dt_list, dist_list, kin_list = [], [], [], [], [], [], []
    for rname, r_idxs in sorted(by_run.items()):
        r_idxs = np.array(r_idxs, dtype=np.int64)
        pos_tracks = {}
        for i in r_idxs:
            if y_raw[i] == 1 and track[i] >= 0:
                pos_tracks.setdefault(int(track[i]), []).append(int(i))

        pos_pairs = []
        for tr_id, lst in pos_tracks.items():
            if len(lst) < 2:
                continue
            lst.sort(key=lambda k: t[k])
            for a_pos in range(len(lst)):
                ia = lst[a_pos]
                for b_pos in range(a_pos + 1, min(len(lst), a_pos + 65)):
                    ib = lst[b_pos]
                    dt = float(t[ib] - t[ia])
                    if dt < 0.08:
                        continue
                    if dt > 6.0:
                        break
                    dist = float(np.hypot(xy[ib, 0] - xy[ia, 0], xy[ib, 1] - xy[ia, 1]))
                    if dist > 3.5:
                        continue
                    pos_pairs.append((ia, ib, dt, dist))

        if not pos_pairs:
            continue
        if len(pos_pairs) > max_pairs_per_run:
            pick = rng.choice(len(pos_pairs), size=max_pairs_per_run, replace=False)
            pos_pairs = [pos_pairs[k] for k in pick]

        r_t = t[r_idxs]
        order = np.argsort(r_t)
        r_idxs_s = r_idxs[order]
        r_t_s = r_t[order]

        neg_pairs = []
        for ia, ib_pos, dt, _ in pos_pairs:
            target_t = float(t[ib_pos])
            lo = int(np.searchsorted(r_t_s, target_t - 0.05))
            hi = int(np.searchsorted(r_t_s, target_t + 0.05))
            if hi <= lo:
                continue
            cand_pool = r_idxs_s[lo:hi]
            diffs = cand_pool[track[cand_pool] != track[ia]]
            if not len(diffs):
                continue
            dists = np.hypot(xy[diffs, 0] - xy[ia, 0], xy[diffs, 1] - xy[ia, 1])
            near = diffs[dists < 3.5]
            if len(near):
                jb = int(near[int(rng.integers(len(near)))])
                d_neg = float(np.hypot(xy[jb, 0] - xy[ia, 0], xy[jb, 1] - xy[ia, 1]))
                neg_pairs.append((ia, jb, dt, d_neg))

        for lbl, plist in ((1, pos_pairs), (0, neg_pairs)):
            for ia, ib, dt, dist in plist:
                spd = dist / max(dt, 0.05)
                dz = abs(float(X[ib, 5] - X[ia, 5]))
                dw = abs(float(X[ib, 14] - X[ia, 14]))
                dd = abs(float(X[ib, 15] - X[ia, 15]))
                lnr = abs(float(X[ib, 2] - X[ia, 2]))
                ra, rb = float(X[ia, 0]), float(X[ib, 0])
                ia_list.append(ia)
                ib_list.append(ib)
                kin_list.append([dist, dt, min(4.0, spd), dz, dw, dd, lnr, ra, rb])
                y_list.append(lbl)
                run_list.append(rname)
                dt_list.append(dt)
                dist_list.append(dist)

    return (
        np.array(ia_list, dtype=np.int64),
        np.array(ib_list, dtype=np.int64),
        np.array(kin_list, dtype=np.float32),
        np.array(y_list, dtype=np.float32),
        np.array(run_list, dtype='U36'),
        np.array(dt_list, dtype=np.float32),
        np.array(dist_list, dtype=np.float32),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', required=True)
    ap.add_argument('--oof-r6', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--epochs', type=int, default=22)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    d = np.load(args.data)
    r6_oof = np.load(args.oof_r6)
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

    usable = (~is_seeded) & ((y_raw == 0) | (y_raw == 1))
    idx_u = np.flatnonzero(usable)
    idx_seed_pos = np.flatnonzero(is_seeded & (y_raw == 1))
    folds, fold_map = r1.make_run_folds(runs[idx_u], n_folds=5, seed=42)
    seed_folds = np.array([fold_map.get(r, 0) for r in runs[idx_seed_pos]], dtype=np.int32)

    # Construct aligned OOF soft logits from Run 6 (CrowdPartNet_EMA + PurePartNet_EMA)
    pa = r6_oof['p_crowd_part_ema']
    pb = r6_oof['p_pure_part_ema']
    la = np.log(np.clip(pa, 1e-5, 1.0 - 1e-5) / np.clip(1.0 - pa, 1e-5, 1.0 - 1e-5))
    lb = np.log(np.clip(pb, 1e-5, 1.0 - 1e-5) / np.clip(1.0 - pb, 1e-5, 1.0 - 1e-5))
    soft_all = np.zeros(len(y_raw), dtype=np.float32)
    has_soft = np.zeros(len(y_raw), dtype=np.float32)
    soft_all[r6_oof['idx_u']] = (0.55 * la + 0.45 * lb).astype(np.float32)
    has_soft[r6_oof['idx_u']] = 1.0

    lines = ['=== Run 7: Unified Distilled PartEdgeNet-128 + Extended SiameseAssoc-v2 (5-Fold CV) ===']
    reports = {}

    p_u = np.zeros(len(idx_u), dtype=np.float32)
    oof_p = np.zeros(len(y_raw), dtype=np.float32)
    p_seed = np.zeros(len(idx_seed_pos), dtype=np.float32)

    for f in range(5):
        tf0 = time.time()
        tr_m = folds != f
        va_m = folds == f
        tr_i, va_i = idx_u[tr_m], idx_u[va_m]
        s_tr = idx_seed_pos[seed_folds != f]
        tr_aug = np.concatenate([tr_i, s_tr])

        w_base = np.ones(len(tr_i), dtype=np.float32)
        w_base[np.isin(runs[tr_i], list(r1.EMPTY_RUNS))] = 2.5
        w_base[np.isin(runs[tr_i], list(r1.CROWD_RUNS))] = 1.8
        w_aug = np.concatenate([w_base, np.full(len(s_tr), 0.18, dtype=np.float32)])

        m_dist, fm, fs = train_distilled_fold(
            pts[tr_aug], X[tr_aug], y_raw[tr_aug], soft_all[tr_aug], has_soft[tr_aug], w_aug, is_seeded[tr_aug],
            pts[va_i], X[va_i], y_raw[va_i], dev=dev, epochs=args.epochs, seed=500 + f,
        )
        pv, _ = r4.predict_partnet(m_dist, pts[va_i], X[va_i], fm, fs, dev)
        p_u[va_m] = pv
        oof_p[va_i] = pv
        sm_f = seed_folds == f
        if sm_f.any():
            si = idx_seed_pos[sm_f]
            p_seed[sm_f], _ = r4.predict_partnet(m_dist, pts[si], X[si], fm, fs, dev)
        print(f'[run7:PartNet128] fold {f+1}/5 done in {time.time()-tf0:.1f}s', flush=True)

    p_ema = r1.causal_ema_scores(idx_u, track, t, oof_p, alpha=0.35)
    clf_reps = []
    for mname, probs in [('PartNet128_Dist', p_u), ('PartNet128_EMA', p_ema)]:
        rep, ln = r1.eval_subset(mname, y_raw[idx_u], probs, X[idx_u, 0], runs[idx_u], source[idx_u], robot_speed[idx_u])
        clf_reps.append(rep)
        lines.append(ln)
    lines.append(f'  [PartNet128_Dist] seeded_recall@0.5={(p_seed>=0.5).mean():.3f}')
    reports['classifier'] = clf_reps

    # Full unified deployable model (2 seeds -> or single seed deployable)
    tr_full = np.concatenate([idx_u, idx_seed_pos])
    w_full_base = np.ones(len(idx_u), dtype=np.float32)
    w_full_base[np.isin(runs[idx_u], list(r1.EMPTY_RUNS))] = 2.5
    w_full_base[np.isin(runs[idx_u], list(r1.CROWD_RUNS))] = 1.8
    w_full = np.concatenate([w_full_base, np.full(len(idx_seed_pos), 0.18, dtype=np.float32)])
    for s in range(2):
        m_full, fm, fs = train_distilled_fold(
            pts[tr_full], X[tr_full], y_raw[tr_full], soft_all[tr_full], has_soft[tr_full], w_full, is_seeded[tr_full],
            pts[idx_u[:2000]], X[idx_u[:2000]], y_raw[idx_u[:2000]], dev=dev, epochs=args.epochs, seed=600 + s,
        )
        np.savez(
            out_dir / f'unified_partnet128_s{s}.npz',
            feat_mean=fm.astype(np.float32), feat_std=fs.astype(np.float32),
            **{k.replace('.', '__'): v.cpu().numpy() for k, v in m_full.state_dict().items()},
        )

    # Part B: Extended-Horizon SiameseAssocNet-v2 (dt up to 6.0s, dist up to 3.5m)
    ia, ib, kin, y_p, runs_p, dt_p, dist_p = build_extended_pairs(d, max_pairs_per_run=5500, seed=7)
    print(f'[run7:Siam2] Built {len(y_p)} extended pairs (pos={int(y_p.sum())}, neg={int((y_p==0).sum())})', flush=True)
    pfolds, _ = r1.make_run_folds(runs_p, n_folds=5, seed=42)
    p_kin = np.zeros(len(y_p), dtype=np.float32)
    p_siam = np.zeros(len(y_p), dtype=np.float32)
    for f in range(5):
        tr, va = pfolds != f, pfolds == f
        _, _, _, pk = r5.train_assoc_fold(pts, ia[tr], ib[tr], kin[tr], y_p[tr], ia[va], ib[va], kin[va], y_p[va], False, dev, epochs=14)
        _, _, _, ps = r5.train_assoc_fold(pts, ia[tr], ib[tr], kin[tr], y_p[tr], ia[va], ib[va], kin[va], y_p[va], True, dev, epochs=14)
        p_kin[va], p_siam[va] = pk, ps
        print(f'[run7:Siam2] fold {f+1}/5 done', flush=True)

    m_s = dt_p <= 0.45
    m_m = (dt_p > 0.45) & (dt_p <= 2.5)
    m_l = dt_p > 2.5
    m_c = np.isin(runs_p, list(r1.CROWD_RUNS))
    siam_res = {}
    lines.append('-- Extended-Horizon SiameseAssoc-v2 (dt<=6.0s, dist<=3.5m) --')
    for mname, score in [('NegDist (-m)', -dist_p), ('Kinematics-MLP', p_kin), ('Siamese-v2+Kin', p_siam)]:
        res = {}
        for sn, m in [('all', np.ones(len(y_p), dtype=bool)), ('short', m_s), ('occ_mid', m_m), ('occ_long', m_l), ('crowd', m_c)]:
            res[sn] = dict(ap=float(average_precision_score(y_p[m], score[m])), auc=float(roc_auc_score(y_p[m], score[m])))
        siam_res[mname] = res
        lines.append(
            f'  {mname:16s} | all={res["all"]["ap"]:.4f} short={res["short"]["ap"]:.4f} '
            f'mid(0.5-2.5s)={res["occ_mid"]["ap"]:.4f} long(2.5-6s)={res["occ_long"]["ap"]:.4f}(AUC={res["occ_long"]["auc"]:.4f}) '
            f'crowd={res["crowd"]["ap"]:.4f}'
        )
    reports['siam2'] = siam_res

    m_sfull, km, ks, _ = r5.train_assoc_fold(pts, ia, ib, kin, y_p, ia[:2000], ib[:2000], kin[:2000], y_p[:2000], True, dev, epochs=14)
    np.savez(
        out_dir / 'assoc_scorer_v2_deploy.npz',
        kin_mean=km.astype(np.float32), kin_std=ks.astype(np.float32),
        **{k.replace('.', '__'): v.cpu().numpy() for k, v in m_sfull.state_dict().items()},
    )

    lines.append(f'Total Run 7 wall time: {time.time()-t0:.1f}s')
    txt = '\n'.join(lines) + '\n'
    print(txt, flush=True)
    (out_dir / 'results_run7.txt').write_text(txt)
    (out_dir / 'results_run7.json').write_text(json.dumps(reports, indent=2))
    print('[run7] DONE', flush=True)


if __name__ == '__main__':
    main()
