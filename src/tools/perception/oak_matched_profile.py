#!/usr/bin/env python3
"""Replay the exact geometry inputs saved by the live display diagnostic."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import cv2
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'src'))
from oak_color_geometry import refine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.capture / 'manifest.json').read_text())
    samples = []
    for row in manifest['frames']:
        with np.load(args.capture / row['file'], allow_pickle=False) as f:
            samples.append(({k:f[k] for k in f.files}, row))
    cv2.setNumThreads(manifest['opencv_threads'])
    replay = []
    for repeat in range(6):
        for arrays, row in samples:
            timings = {}
            result = refine(*(arrays[k] for k in ('rgb','depth','support','k','correction')), budget=int(arrays.get('budget',6000)), timings=timings)
            for actual, name in zip(result, ('xyz','colors','confidence','pixels')):
                np.testing.assert_array_equal(actual, arrays[name])
            if repeat:
                replay.append({'file':row['file'], 'timings':timings})
    def summarize(rows):
        return {stage: {metric: {'median':float(np.median([r['timings'][stage][metric] for r in rows])),
                               'p95':float(np.percentile([r['timings'][stage][metric] for r in rows],95))}
                       for metric in ('wall_ms','thread_cpu_ms')}
                for stage in ('mask','sampling','projection_color','total')}
    report = {'live_frames':len(samples),'replay_runs':len(replay),'exact_outputs':True,
              'opencv_threads':cv2.getNumThreads(),'live':summarize(manifest['frames']),
              'replay':summarize(replay),'replay_samples':replay,
              'limits':'Ten consecutive published live frames; replay later, preloaded. Capturing perturbs scheduling. Thread CPU excludes native helper threads; wall-minus-thread CPU is not specifically GIL wait.'}
    (args.capture / 'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='replay_samples'},indent=2))


if __name__ == '__main__':
    main()
