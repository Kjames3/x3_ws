#!/usr/bin/env python3
"""Run 7b (REAL-1 GPU): Strictly Leak-Free Single-Model PartEdgeNet-128.

Eliminates Run 7 Part A's cross-fold soft-target leakage by training directly from ground truth
on the exact 5-fold run-grouped split (zero soft-target overlap), combining:
  - PartEdgeNet(emb_dim=128) with k=6 local geometry + [legs, torso, head, global] part pooling
  - Crowd partial-occlusion + bystander splice augmentation (Run 6)
  - Empty-heavy calibration (w_empty=2.8, w_crowd=1.8, w_seed=0.18) for single-model deployment.
"""
import argparse
import json
import pathlib
import time

import numpy as np
import torch

import real1_run1_v2 as r1
import real1_run4_partnet_gru as r4
import real1_run6_crowd_hybrid as r6


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--epochs', type=int, default=22)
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
    runs = d['run']
    source = d['source']
    robot_speed = d['robot_speed']
    is_seeded = d['is_seeded']

    usable = (~is_seeded) & ((y_raw == 0) | (y_raw == 1))
    idx_u = np.flatnonzero(usable)
    idx_seed_pos = np.flatnonzero(is_seeded & (y_raw == 1))
    folds, fold_map = r1.make_run_folds(runs[idx_u], n_folds=5, seed=42)
    seed_folds = np.array([fold_map.get(r, 0) for r in runs[idx_seed_pos]], dtype=np.int32)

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
        w_base[np.isin(runs[tr_i], list(r1.EMPTY_RUNS))] = 2.8
        w_base[np.isin(runs[tr_i], list(r1.CROWD_RUNS))] = 1.8
        w_aug = np.concatenate([w_base, np.full(len(s_tr), 0.18, dtype=np.float32)])

        m_arm, fm, fs = r6.train_arm_fold(
            r4.PartEdgeNet,
            pts[tr_aug], X[tr_aug], y_raw[tr_aug], w_aug, is_seeded[tr_aug],
            pts[va_i], X[va_i], y_raw[va_i],
            dev=dev, epochs=args.epochs, seed=700 + f, emb_dim=128, feat_drop=0.50,
        )
        pv, _ = r4.predict_partnet(m_arm, pts[va_i], X[va_i], fm, fs, dev)
        p_u[va_m] = pv
        oof_p[va_i] = pv
        sm_f = seed_folds == f
        if sm_f.any():
            si = idx_seed_pos[sm_f]
            p_seed[sm_f], _ = r4.predict_partnet(m_arm, pts[si], X[si], fm, fs, dev)
        print(f'[run7b:Clean128] fold {f+1}/5 done in {time.time()-tf0:.1f}s', flush=True)

    p_ema = r1.causal_ema_scores(idx_u, track, t, oof_p, alpha=0.35)
    reports, lines = [], ['=== Run 7b: Strictly Leak-Free Single PartEdgeNet-128 (5-Fold CV) ===']
    for mname, probs in [('Clean128', p_u), ('Clean128_EMA', p_ema)]:
        rep, ln = r1.eval_subset(mname, y_raw[idx_u], probs, X[idx_u, 0], runs[idx_u], source[idx_u], robot_speed[idx_u])
        reports.append(rep)
        lines.append(ln)
    lines.append(f'  [Clean128] seeded_recall@0.5={(p_seed>=0.5).mean():.3f}')

    tr_full = np.concatenate([idx_u, idx_seed_pos])
    w_full_base = np.ones(len(idx_u), dtype=np.float32)
    w_full_base[np.isin(runs[idx_u], list(r1.EMPTY_RUNS))] = 2.8
    w_full_base[np.isin(runs[idx_u], list(r1.CROWD_RUNS))] = 1.8
    w_full = np.concatenate([w_full_base, np.full(len(idx_seed_pos), 0.18, dtype=np.float32)])
    for s in range(2):
        m_full, fm, fs = r6.train_arm_fold(
            r4.PartEdgeNet,
            pts[tr_full], X[tr_full], y_raw[tr_full], w_full, is_seeded[tr_full],
            pts[idx_u[:2000]], X[idx_u[:2000]], y_raw[idx_u[:2000]],
            dev=dev, epochs=args.epochs, seed=800 + s, emb_dim=128, feat_drop=0.50,
        )
        np.savez(
            out_dir / f'clean_partnet128_s{s}.npz',
            feat_mean=fm.astype(np.float32), feat_std=fs.astype(np.float32),
            **{k.replace('.', '__'): v.cpu().numpy() for k, v in m_full.state_dict().items()},
        )

    lines.append(f'Total Run 7b wall time: {time.time()-t0:.1f}s')
    txt = '\n'.join(lines) + '\n'
    print(txt, flush=True)
    (out_dir / 'results_run7b.txt').write_text(txt)
    (out_dir / 'results_run7b.json').write_text(json.dumps({'models': reports}, indent=2))
    print('[run7b] DONE', flush=True)


if __name__ == '__main__':
    main()
