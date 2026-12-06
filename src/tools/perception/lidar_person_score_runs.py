#!/usr/bin/env python3
"""Score saved lidar person classifiers per run on a lidar_person_dataset.py file.

    python3 src/tools/perception/lidar_person_score_runs.py runs.npz model.joblib [model2.joblib ...]

Models come from lidar_person_classifier.py --save.  Typical use: build an npz from runs
the models never saw (e.g. the apartment seated / close / occluded runs of 2026-11-07,
with seat positions in label_overrides.json) and check each model on them.

Per run, at threshold 0.5:
  seated recall   candidates labelled 'sitting' (label 2, hand overrides) scored person
  person recall   label-1 candidates scored person, also for those closer than CLOSE_M
  neg FP          label-0 candidates (camera-checked + persistent) scored person
  AP              person+sitting vs not-person, threshold-free

These score the classifier on candidates that EXIST.  A person the extractor never
produced a candidate for does not appear here; compare the candidate counts printed by
lidar_person_dataset.py against the run's frame count for that.
"""
import argparse
import pathlib
import sys

import joblib
import numpy as np
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'common'))

CLOSE_M = 0.8
THRESH = 0.5


def score(d, model_path, rep=None, clip_seconds=0.0, clip_start=0.0, runs_dir=None):
    """Prints per-run lines; with a run_report.RunReport also tables and per-run clips."""
    table = []
    names = list(d['feature_names'])
    m = joblib.load(model_path)
    p = m['model'].predict_proba(d['X'][:, [names.index(f) for f in m['features']]])[:, 1]
    print(f'## {model_path}')
    for run in sorted(set(d['run'])):
        k = d['run'] == run
        y, s, rng = d['y'][k], p[k], d['X'][k, 0]
        pos, neg = (y == 1) | (y == 2), y == 0
        line = f'{run:22s}'
        row = dict(model=pathlib.Path(model_path).name, run=run, n=int(k.sum()))
        if (y == 2).any():
            line += f' seated recall {np.mean(s[y == 2] > THRESH):.2f} (n {np.sum(y == 2)})'
            row.update(seated_recall=float(np.mean(s[y == 2] > THRESH)), seated_n=int(np.sum(y == 2)))
        if (y == 1).any():
            close = (y == 1) & (rng < CLOSE_M)
            c = f'{np.mean(s[close] > THRESH):.2f}' if close.any() else '--'
            line += f' person recall {np.mean(s[y == 1] > THRESH):.2f} (n {np.sum(y == 1)}; <{CLOSE_M} m {c})'
            row.update(person_recall=float(np.mean(s[y == 1] > THRESH)), person_n=int(np.sum(y == 1)),
                       close_recall=float(np.mean(s[close] > THRESH)) if close.any() else None)
        if neg.any():
            line += f' | neg FP {np.mean(s[neg] > THRESH):.3f} (n {neg.sum()})'
            row.update(neg_fp=float(np.mean(s[neg] > THRESH)), neg_n=int(neg.sum()))
        if pos.any() and neg.any():
            line += f' | AP {average_precision_score(pos[pos | neg], s[pos | neg]):.3f}'
            row['ap'] = float(average_precision_score(pos[pos | neg], s[pos | neg]))
        print(line)
        table.append(row)
        if rep is not None and clip_seconds > 0 and 't' in d and 'xy' in d:
            import birdseye
            fr = birdseye.frames_from_scored(
                d['t'][k], d['xy'][k], s, y,
                hud=[f'classifier {pathlib.Path(model_path).name}, p>={THRESH} = person',
                     '[P]=labelled person [sit]=seated [neg]=not person [?]=unknown'])
            clip = birdseye.write_clip(rep.dir / f'{pathlib.Path(model_path).stem}_{run}.mp4', fr,
                                       name=run, start_s=clip_start, seconds=clip_seconds,
                                       threshold=THRESH,
                                       points_from=runs_dir / run if runs_dir and (runs_dir / run).is_dir() else None)
            rep.meta.setdefault('clips', []).append(str(clip))
    return table


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('npz')
    ap.add_argument('models', nargs='+')
    ap.add_argument('--no-report', action='store_true', help='skip tables/clips')
    ap.add_argument('--clip-seconds', type=float, default=15.0, help='per-run clip length (0 = none)')
    ap.add_argument('--runs-dir', type=pathlib.Path,
                    help='folder holding the run directories (bag + lidar_persons.ndjson) the npz was built from; '
                         'draws the raw Livox points behind the candidates')
    ap.add_argument('--clip-start', type=float, default=0.0, help='clip start, s into each run')
    a = ap.parse_args()
    d = np.load(a.npz, allow_pickle=True)
    rep = None
    if not a.no_report:
        import run_report as rr
        rep = rr.RunReport('lidar_person_score_runs', dataset=a.npz, model=','.join(a.models))
    rows = []
    for mp in a.models:
        rows += score(d, mp, rep, a.clip_seconds, a.clip_start, a.runs_dir)
    if rep:
        rep.write_table('per_run', rows)
        print(f'report: {rep.finish()}')


if __name__ == '__main__':
    main()
