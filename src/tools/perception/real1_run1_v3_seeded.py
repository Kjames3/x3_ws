#!/usr/bin/env python3
"""Run 1 v3 (~8 min on RTX 4080): Seeded-augmented 3-seed PointNet-96 ensemble + TrackletGRU.

Adds the 3,776 camera-seeded seated-at-desk positives into training folds (keeping
validation strictly on held-out runs) and trains a 3-seed PointNet-96 ensemble to
reduce prediction variance and boost seated-at-desk / close-range recall.
"""
import argparse
import json
import pathlib
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score

import real1_run1_v2 as r1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--epochs-pn', type=int, default=18)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[run1_v3] device={dev} loading {args.data}...', flush=True)

    d = np.load(args.data)
    X = d['X'].astype(np.float32)
    pts = d['pts']
    y_raw = d['y'].copy()
    y_raw[y_raw == 2] = 1
    source = d['source']
    track = d['track']
    t = d['t']
    robot_speed = d['robot_speed']
    is_seeded = d['is_seeded']
    runs = d['run']

    usable = (~is_seeded) & ((y_raw == 0) | (y_raw == 1))
    idx_u = np.flatnonzero(usable)
    idx_seed_pos = np.flatnonzero(is_seeded & (y_raw == 1))
    folds, fold_map = r1.make_run_folds(runs[idx_u], n_folds=5, seed=42)
    seed_folds = np.array([fold_map.get(r, 0) for r in runs[idx_seed_pos]], dtype=np.int32)

    p_ens = np.zeros(len(idx_u), dtype=np.float32)
    p_seed_ens = np.zeros(len(idx_seed_pos), dtype=np.float32)

    n_seeds = 3
    for s in range(n_seeds):
        torch.manual_seed(100 + s)
        np.random.seed(100 + s)
        p_fold = np.zeros(len(idx_u), dtype=np.float32)
        p_s_fold = np.zeros(len(idx_seed_pos), dtype=np.float32)
        for f in range(5):
            tr_m = folds != f
            va_m = folds == f
            tr_i = idx_u[tr_m]
            va_i = idx_u[va_m]
            # Include seeded positives from training runs only!
            s_tr = idx_seed_pos[seed_folds != f]
            if len(s_tr):
                tr_aug = np.concatenate([tr_i, s_tr])
            else:
                tr_aug = tr_i
            m_pn, fm0, fs0 = r1.train_pointnet_fold(
                pts[tr_aug], X[tr_aug], y_raw[tr_aug], pts[va_i], X[va_i], y_raw[va_i],
                use_feat=False, dev=dev, epochs=args.epochs_pn,
            )
            p_fold[va_m] = r1.predict_pointnet(m_pn, pts[va_i], X[va_i], fm0, fs0, dev)
            sm_f = seed_folds == f
            if sm_f.any():
                si = idx_seed_pos[sm_f]
                p_s_fold[sm_f] = r1.predict_pointnet(m_pn, pts[si], X[si], fm0, fs0, dev)
        p_ens += p_fold / float(n_seeds)
        p_seed_ens += p_s_fold / float(n_seeds)
        print(f'[run1_v3] seed {s+1}/{n_seeds} OOF AP={average_precision_score(y_raw[idx_u], p_fold):.4f} seeded@0.5={(p_s_fold>=0.5).mean():.3f}', flush=True)

    oof_ens = np.zeros(len(y_raw), dtype=np.float32)
    oof_ens[idx_u] = p_ens
    p_ens_ema = r1.causal_ema_scores(idx_u, track, t, oof_ens, alpha=0.35)

    yu = y_raw[idx_u]
    rng_u = X[idx_u, 0]
    runs_u = runs[idx_u]
    src_u = source[idx_u]
    rspd_u = robot_speed[idx_u]

    lines = ['=== Run 1 v3: Seeded-Augmented 3-Seed PointNet-96 Ensemble (5-Fold CV) ===']
    reports = []
    for mname, probs in [('PN96-SeededEns', p_ens), ('PN96-SeededEMA', p_ens_ema)]:
        r, ln = r1.eval_subset(mname, yu, probs, rng_u, runs_u, src_u, rspd_u)
        reports.append(r)
        lines.append(ln)
    lines.append(f'Seeded-pos recall@0.5 (n={len(idx_seed_pos)}): {(p_seed_ens>=0.5).mean():.3f}')

    # Train final full-data 3-seed models
    idx_full = np.concatenate([idx_u, idx_seed_pos])
    for s in range(n_seeds):
        torch.manual_seed(200 + s)
        m_full, _, _ = r1.train_pointnet_fold(
            pts[idx_full], X[idx_full], y_raw[idx_full],
            pts[idx_u[:2000]], X[idx_u[:2000]], yu[:2000],
            use_feat=False, dev=dev, epochs=args.epochs_pn,
        )
        np.savez(
            out_dir / f'pointnet96_seeded_s{s}.npz',
            **{k.replace('.', '__'): v.cpu().numpy() for k, v in m_full.state_dict().items()},
        )

    lines.append(f'Total Run 1 v3 wall time: {time.time()-t0:.1f}s')
    txt = '\n'.join(lines) + '\n'
    print(txt, flush=True)
    (out_dir / 'results_run1_v3.txt').write_text(txt)
    (out_dir / 'results_run1_v3.json').write_text(json.dumps({'models': reports, 'seeded_recall_05': float((p_seed_ens >= 0.5).mean())}, indent=2))
    print('[run1_v3] DONE', flush=True)


if __name__ == '__main__':
    main()
