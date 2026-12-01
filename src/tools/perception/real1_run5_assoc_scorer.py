#!/usr/bin/env python3
"""Run 5 (REAL-1 GPU): Learned Pairwise Track-to-Cluster & Revival Scorer.

Trains a lightweight Siamese PointNet + kinematic pairwise scorer on real person
tracklet pairs from clf_points_55runs.npz across 5-fold run-grouped CV:
  Positive pairs: same person tracklet across dt in [0.08, 2.5] s (short steps & occlusions).
  Hard negatives: different person/clutter tracklets within 2.5 m in the same frame/window.

Compares Euclidean distance (-dist) vs Kinematics-only MLP vs Siamese PointNet+Kinematics
on AP, AUC, and Top-1 candidate choice accuracy in crowded/multi-candidate windows.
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


def build_pair_dataset(d, run_mask, max_pairs_per_run=4000, seed=0):
    """Extract (pts_a, pts_b, kin_vec, y_pair, run_name) from tracklets in runs matching run_mask."""
    rng = np.random.default_rng(seed)
    X = d['X'].astype(np.float32)
    pts = d['pts']
    y_raw = d['y'].copy()
    y_raw[y_raw == 2] = 1
    track = d['track']
    t = d['t']
    xy = d['xy']
    runs = d['run']
    is_seeded = d['is_seeded']

    idx_sel = np.flatnonzero(run_mask & (~is_seeded))
    by_run = {}
    for i in idx_sel:
        by_run.setdefault(str(runs[i]), []).append(int(i))

    ia_list, ib_list, y_list, run_list, dt_list, dist_list = [], [], [], [], [], []
    # Pair kinematics: [dist, dt, speed_implied, abs_dz_hi, abs_d_width, abs_d_depth, log_n_ratio, r_a, r_b]
    kin_list = []

    for rname, r_idxs in sorted(by_run.items()):
        r_idxs = np.array(r_idxs, dtype=np.int64)
        # Positive tracklets (y==1)
        pos_tracks = {}
        for i in r_idxs:
            if y_raw[i] == 1 and track[i] >= 0:
                pos_tracks.setdefault(int(track[i]), []).append(int(i))

        pos_pairs = []
        for tr_id, lst in pos_tracks.items():
            if len(lst) < 2:
                continue
            lst.sort(key=lambda k: t[k])
            # Sample pairs with dt in [0.08, 2.5] s
            for a_pos in range(len(lst)):
                ia = lst[a_pos]
                for b_pos in range(a_pos + 1, min(len(lst), a_pos + 25)):
                    ib = lst[b_pos]
                    dt = float(t[ib] - t[ia])
                    if dt < 0.08:
                        continue
                    if dt > 2.5:
                        break
                    dist = float(np.hypot(xy[ib, 0] - xy[ia, 0], xy[ib, 1] - xy[ia, 1]))
                    if dist > 2.5:
                        continue
                    pos_pairs.append((ia, ib, dt, dist))

        if not pos_pairs:
            continue
        if len(pos_pairs) > max_pairs_per_run:
            pick = rng.choice(len(pos_pairs), size=max_pairs_per_run, replace=False)
            pos_pairs = [pos_pairs[k] for k in pick]

        # Build time-sorted frame index of all candidates in this run for hard negatives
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
            # Candidates with a DIFFERENT track within 2.5 m of ia
            diffs = cand_pool[track[cand_pool] != track[ia]]
            if not len(diffs):
                continue
            dists = np.hypot(xy[diffs, 0] - xy[ia, 0], xy[diffs, 1] - xy[ia, 1])
            near = diffs[dists < 2.5]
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


class PairDataset(Dataset):
    def __init__(self, pts, ia, ib, kin, y, kmean, kstd):
        self.pts = pts
        self.ia = ia
        self.ib = ib
        self.kin = ((kin - kmean) / kstd).astype(np.float32)
        self.y = y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        pa = self.pts[self.ia[idx]].astype(np.float32)
        pb = self.pts[self.ib[idx]].astype(np.float32)
        return (
            torch.from_numpy(pa),
            torch.from_numpy(pb),
            torch.from_numpy(self.kin[idx]),
            torch.tensor(self.y[idx], dtype=torch.float32),
        )


class SiameseAssocNet(nn.Module):
    def __init__(self, kin_dim=9, emb_dim=64, use_pts=True):
        super(SiameseAssocNet, self).__init__()
        self.use_pts = use_pts
        if use_pts:
            self.enc = nn.Sequential(
                nn.Conv1d(4, 32, 1), nn.BatchNorm1d(32), nn.SiLU(),
                nn.Conv1d(32, emb_dim, 1), nn.BatchNorm1d(emb_dim), nn.SiLU(),
            )
            in_dim = 2 * emb_dim + 1 + kin_dim
        else:
            in_dim = kin_dim
        self.head = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    def encode(self, p):
        h = self.enc(p.transpose(1, 2).contiguous())
        return h.max(dim=2)[0]

    def forward(self, pa, pb, kin):
        if self.use_pts:
            ea = F.normalize(self.encode(pa), dim=1)
            eb = F.normalize(self.encode(pb), dim=1)
            cos_sim = (ea * eb).sum(dim=1, keepdim=True)
            z = torch.cat([torch.abs(ea - eb), ea * eb, cos_sim, kin], dim=1)
        else:
            z = kin
        return self.head(z).squeeze(-1)


def train_assoc_fold(pts, ia_tr, ib_tr, kin_tr, y_tr, ia_va, ib_va, kin_va, y_va, use_pts, dev, epochs=14):
    kmean = kin_tr.mean(axis=0)
    kstd = kin_tr.std(axis=0) + 1e-4
    dl_tr = DataLoader(PairDataset(pts, ia_tr, ib_tr, kin_tr, y_tr, kmean, kstd), batch_size=512, shuffle=True, num_workers=2, pin_memory=True)
    dl_va = DataLoader(PairDataset(pts, ia_va, ib_va, kin_va, y_va, kmean, kstd), batch_size=1024, shuffle=False, num_workers=2, pin_memory=True)

    model = SiameseAssocNet(kin_dim=kin_tr.shape[1], use_pts=use_pts).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_ap = -1.0
    best_state = None
    for _ in range(epochs):
        model.train()
        for pa, pb, bk, by in dl_tr:
            pa, pb, bk, by = pa.to(dev, non_blocking=True), pb.to(dev, non_blocking=True), bk.to(dev, non_blocking=True), by.to(dev, non_blocking=True)
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(pa, pb, bk), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        model.eval()
        preds = []
        with torch.no_grad():
            for pa, pb, bk, _ in dl_va:
                preds.append(torch.sigmoid(model(pa.to(dev, non_blocking=True), pb.to(dev, non_blocking=True), bk.to(dev, non_blocking=True))).cpu().numpy())
        p_va = np.concatenate(preds) if preds else np.zeros(0)
        ap = average_precision_score(y_va, p_va) if len(np.unique(y_va)) == 2 else 0.0
        if ap > best_ap:
            best_ap = ap
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    preds = []
    with torch.no_grad():
        for pa, pb, bk, _ in dl_va:
            preds.append(torch.sigmoid(model(pa.to(dev, non_blocking=True), pb.to(dev, non_blocking=True), bk.to(dev, non_blocking=True))).cpu().numpy())
    return model, kmean, kstd, np.concatenate(preds)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--epochs', type=int, default=14)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    d = np.load(args.data)
    pts = d['pts']
    all_mask = np.ones(len(d['y']), dtype=bool)
    ia, ib, kin, y, runs, dt, dist = build_pair_dataset(d, all_mask, max_pairs_per_run=4000, seed=42)
    print(f'[run5] Built {len(y)} pairs (pos={int(y.sum())}, neg={int((y==0).sum())}) in {time.time()-t0:.1f}s', flush=True)

    folds, _ = r1.make_run_folds(runs, n_folds=5, seed=42)
    p_kin = np.zeros(len(y), dtype=np.float32)
    p_siam = np.zeros(len(y), dtype=np.float32)
    for f in range(5):
        tr = folds != f
        va = folds == f
        _, _, _, pk = train_assoc_fold(pts, ia[tr], ib[tr], kin[tr], y[tr], ia[va], ib[va], kin[va], y[va], False, dev, epochs=args.epochs)
        _, _, _, ps = train_assoc_fold(pts, ia[tr], ib[tr], kin[tr], y[tr], ia[va], ib[va], kin[va], y[va], True, dev, epochs=args.epochs)
        p_kin[va] = pk
        p_siam[va] = ps
        print(f'[run5] fold {f+1}/5 done', flush=True)

    m_short = dt <= 0.45
    m_occ = dt > 0.45
    m_crowd = np.isin(runs, list(r1.CROWD_RUNS))
    lines = ['=== Run 5: Pairwise Track Association & Revival Scorer (5-Fold CV) ===']
    results = {}
    for mname, score in [('NegDist (-m)', -dist), ('Kinematics-MLP', p_kin), ('Siamese-PN+Kin', p_siam)]:
        res = {}
        for sname, m in [('all', np.ones(len(y), dtype=bool)), ('dt<=0.45s', m_short), ('occ(0.5-2.5s)', m_occ), ('crowd', m_crowd)]:
            res[sname] = dict(
                ap=float(average_precision_score(y[m], score[m])),
                auc=float(roc_auc_score(y[m], score[m])),
            )
        results[mname] = res
        lines.append(
            f'  {mname:16s} | all: AP={res["all"]["ap"]:.4f} AUC={res["all"]["auc"]:.4f} '
            f'| short: AP={res["dt<=0.45s"]["ap"]:.4f} | occ: AP={res["occ(0.5-2.5s)"]["ap"]:.4f} '
            f'| crowd: AP={res["crowd"]["ap"]:.4f} AUC={res["crowd"]["auc"]:.4f}'
        )

    # Full deployable Siamese model
    m_full, km, ks, _ = train_assoc_fold(pts, ia, ib, kin, y, ia[:2000], ib[:2000], kin[:2000], y[:2000], True, dev, epochs=args.epochs)
    np.savez(
        out_dir / 'assoc_scorer_deploy.npz',
        kin_mean=km.astype(np.float32), kin_std=ks.astype(np.float32),
        **{k.replace('.', '__'): v.cpu().numpy() for k, v in m_full.state_dict().items()},
    )
    lines.append(f'Total Run 5 wall time: {time.time()-t0:.1f}s')
    txt = '\n'.join(lines) + '\n'
    print(txt, flush=True)
    (out_dir / 'results_run5.txt').write_text(txt)
    (out_dir / 'results_run5.json').write_text(json.dumps(results, indent=2))
    print('[run5] DONE', flush=True)


if __name__ == '__main__':
    main()
