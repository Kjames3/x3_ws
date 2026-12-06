import csv
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest


def _ab_csv(path, n=60, speed=1.2):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['max_obs_speed', 'min_obstacle_dist', 'n_obstacles'])
        w.writeheader()
        for i in range(n):
            w.writerow(dict(max_obs_speed=speed if 10 < i < 50 else 0.0, min_obstacle_dist=1.0, n_obstacles=1))


def test_score_ab_logs_stats_and_report(tmp_path, monkeypatch):
    import score_ab_logs as sab
    import run_report as rr
    log = tmp_path / 'ab_v3.csv'
    _ab_csv(log)
    row = sab.stats(log, 1.35, False, 1.8)
    assert row['log'] == 'ab_v3.csv' and row['p95_error'] == pytest.approx(1.2 - 1.35)
    assert sab.stats(log, None, True, 1.8)['frames_over_0p30'] == 39
    monkeypatch.setattr(rr, 'RUNS_DIR', tmp_path / 'runs')
    sab.write_report(SimpleNamespace(csv=[str(log)], true_speed=1.35, static=False, gate=1.8))
    out = list((tmp_path / 'runs').glob('*_score_ab_logs'))
    assert out and (out[0] / 'logs.csv').exists() and (out[0] / 'meta.json').exists()


def test_score_velocity_models_report(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, 'torch', types.ModuleType('torch'))
    import score_velocity_models as svm
    import run_report as rr
    monkeypatch.setattr(rr, 'RUNS_DIR', tmp_path / 'runs')
    table = [dict(model='v3', raw_p95=1.0, conf_p95=0.9, frame_p95=0.8, frame_max=1.1,
                  frames_over_0p30=5, err_pct=-3.0)]
    svm.write_report(SimpleNamespace(capture='cap.json', true_speed=1.0, static=False), {}, table,
                     {'v3': np.linspace(0, 1, 20)}, 10)
    d = next((tmp_path / 'runs').glob('*_score_velocity_models'))
    assert (d / 'models.csv').exists()


def test_summarize_person_velocity_report(tmp_path, monkeypatch):
    import summarize_person_velocity as spv
    import run_report as rr
    monkeypatch.setattr(rr, 'RUNS_DIR', tmp_path / 'runs')
    spv.write_report(tmp_path,
                     {'approach': {'pose/kalman': dict(recall=0.9, n=10)}},
                     {'pose/kalman': {'0.0': dict(n=5, cover95=0.93)}},
                     {'pose': dict(offline_candidate_pass=False, reasons=['x', 'y'])})
    d = next((tmp_path / 'runs').glob('*_summarize_person_velocity'))
    assert 'x; y' in (d / 'decisions.csv').read_text()
