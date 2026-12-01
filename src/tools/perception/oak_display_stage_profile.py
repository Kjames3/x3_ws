#!/usr/bin/env python3
"""Profile recorded OAK display geometry without camera access or service changes."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
import cv2
import numpy as np
import oak_color_geometry as geometry
from c1_dataset import load_pair, rgb_on_depth_grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    samples = []
    for index in range(0, 60, 6):
        arrays, record = load_pair(args.dataset, index)
        rgb, support = rgb_on_depth_grid(arrays, record)
        calibration = record['metadata']['calibration']
        samples.append((rgb, arrays['depth'], support,
                        np.asarray(calibration['depth_k']).reshape(3, 3),
                        calibration['depth_inv_offset_per_m']))
    reference = [geometry.refine(*sample) for sample in samples]
    original_mask, original_sample = geometry.prepare_geometry, geometry.balanced_pixels
    measurements = {}
    current = {}

    def timed(name, fn):
        def wrapper(*a, **kw):
            start = (time.perf_counter(), time.process_time(), time.thread_time())
            result = fn(*a, **kw)
            end = (time.perf_counter(), time.process_time(), time.thread_time())
            current[name] = [(b-a)*1000 for a,b in zip(start,end)]
            return result
        return wrapper

    geometry.prepare_geometry = timed('mask', original_mask)
    geometry.balanced_pixels = timed('sampling', original_sample)
    default_threads = cv2.getNumThreads()
    try:
        # Alternate settings to reduce order/load bias. Changes affect this process only.
        for repeat in range(6):
            for setting in ([default_threads, 1] if repeat % 2 == 0 else [1, default_threads]):
                cv2.setNumThreads(setting)
                for sample, expected in zip(samples, reference):
                    current.clear()
                    actual = timed('total', geometry.refine)(*sample)
                    for a,b in zip(actual, expected):
                        np.testing.assert_array_equal(a,b)
                    current['projection_color'] = [current['total'][i]-current['mask'][i]-current['sampling'][i] for i in range(3)]
                    if repeat:
                        measurements.setdefault(str(setting), []).append(dict(current))
    finally:
        geometry.prepare_geometry, geometry.balanced_pixels = original_mask, original_sample
        cv2.setNumThreads(default_threads)
    summary = {setting: {stage: {metric: {'median':float(np.median([r[stage][i] for r in rows])),
                'p95':float(np.percentile([r[stage][i] for r in rows],95))}
                for i,metric in enumerate(('wall_ms','process_cpu_ms','thread_cpu_ms'))}
                for stage in ('mask','sampling','projection_color','total')}
                for setting,rows in measurements.items()}
    report = {'default_cv_threads':default_threads,'frames':len(samples),'runs_per_setting':{k:len(v) for k,v in measurements.items()},
              'exact_output_equivalence':True,'summary':summary,'samples':measurements,
              'limitations':'Separate process under current robot load; excludes RGB rectification, capture, TF, serialization and in-server GIL contention.'}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
