"""Timestamped report of one walk-analysis run (run after run_all.sh's stages).

    WALK_DATA=<day folder> [WALK_OUT=...] python3 .../report.py [--near] [--clip-seconds 20] [--no-clips]

Makes artifacts/runs/<time>_walk_analysis/ with
  * every stage's .txt/.png from WALK_OUT copied in, so a rerun does not overwrite them
  * path_coverage.csv   per run: how much of the run the independent lidar walker path covers,
                        its range, and how often the live tracker agreed (same numbers as walker.txt)
  * events.csv          per run: start/stop/turn events found on that path (events.py's detector)
  * one birdseye clip per run: the independent walker path (magenta) over the live tracker's
    tracks, camera people and lidar clusters, with the walker event active in the corner label
The stage scripts are unchanged; this only reads their functions and outputs.
"""
import argparse, math, pathlib, shutil, sys

import common as C   # needs WALK_DATA; puts src/, tools/perception and tools/lidar on sys.path
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'common'))
import birdseye
import events as E
import run_report as rr
import walker as W


def odom_xy(rel, o, th):
    """Walker path from base axes back to odom, for drawing."""
    return rel @ C.rot(th).T + o


def coverage_row(run, w):
    ok = ~np.isnan(w['xy'][:, 0])
    row = dict(run=run, frames=len(ok), path_pct=100 * ok.mean(), pieces=w['n'])
    if ok.any():
        r = np.hypot(*w['xy'].T)
        R = C.rot(w['th'])
        tracked = []
        for k, rec in enumerate(w['L']):
            if not ok[k]:
                continue
            res = [x for x in rec['results'] if x.get('confirmed', True)]
            d = [math.hypot(*((np.array([x['odom_x'], x['odom_y']]) - w['o']) @ R - w['xy'][k])) for x in res]
            tracked.append(bool(d) and min(d) < .5)
        row.update(range_median_m=float(np.nanmedian(r)), range_p90_m=float(np.nanpercentile(r, 90)),
                   beyond_7m_pct=100 * float(np.mean(r[ok] > 7)),
                   live_track_within_0p5m_pct=100 * float(np.mean(tracked)))
    return row


def run_frames(run, w, evs, g):
    """Birdseye frames: recorded tracker output + the independent walker path as a mark."""
    frames = []
    t0 = w['T'][0]
    for k, rec in enumerate(w['L']):
        hud = []
        active = [e for e in evs if abs(e[1] - (w['T'][k] - t0)) <= 0.5]
        if active:
            hud.append('walker event: ' + ', '.join(e[0] for e in active))
        fr = birdseye.frame_from_record(rec, origin=tuple(w['o']), heading=w['th'], hud=hud)
        if not np.isnan(w['xy'][k, 0]):
            x, y = odom_xy(w['xy'][k:k + 1], w['o'], w['th'])[0]
            fr['marks'] = [('walker path', float(x), float(y))]
        frames.append(fr)
    return frames


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--near', action='store_true', help='live candidates only (skip the far re-extraction)')
    ap.add_argument('--no-clips', action='store_true')
    ap.add_argument('--no-points', action='store_true', help='clips without the raw Livox point background')
    ap.add_argument('--clip-seconds', type=float, default=20.0)
    ap.add_argument('--clip-start', type=float, default=0.0)
    a = ap.parse_args()
    rep = rr.RunReport('walk_analysis', dataset=C.DATA)
    out = pathlib.Path(C.OUT)
    for f in sorted(out.rglob('*')):
        if f.suffix in ('.txt', '.png') and rep.dir not in f.parents:
            dst = rep.dir / 'stages' / f.relative_to(out)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst)
    cov, evrows = [], []
    for run in C.RUNS:
        try:
            w = W.walker(run, far=not a.near)
        except Exception as e:                      # one bad run should not lose the rest
            print(f'{run}: skipped ({e})', file=sys.stderr)
            continue
        cov.append(coverage_row(run, w))
        g, p = E.path10(w)
        evs = E.events(g, p)[0] if not np.isnan(p).all() else []
        evrows += [dict(run=run, kind=k, t_s=float(t), index=int(i)) for k, t, i in evs]
        if not a.no_clips and len(w['T']):
            clip = birdseye.write_clip(rep.dir / f'{run}.mp4', run_frames(run, w, evs, g), name=run,
                                       start_s=a.clip_start, seconds=a.clip_seconds,
                                       points_from=None if a.no_points else C.D + run)
            rep.meta.setdefault('clips', []).append(str(clip))
    rep.write_table('path_coverage', cov)
    rep.write_table('events', evrows, columns=['run', 'kind', 't_s', 'index'])
    print(f'report: {rep.finish(runs=[c["run"] for c in cov])}')


if __name__ == '__main__':
    main()
