import csv, json
from datetime import datetime, timezone
import pytest
import run_report as rr


def test_run_dir_named_by_time_and_meta(tmp_path):
    now = datetime(2026, 12, 6, 14, 3, 9, tzinfo=timezone.utc)
    r = rr.RunReport('c3_replay', base=tmp_path, dataset='d', model='m.pt', now=now)
    assert r.dir.name == '2026-12-06_140309_c3_replay'
    r2 = rr.RunReport('c3_replay', base=tmp_path, now=now)
    assert r2.dir != r.dir
    r.finish(note='x')
    meta = json.loads((r.dir / 'meta.json').read_text())
    assert meta['dataset'] == 'd' and meta['model'] == 'm.pt' and 'finished' in meta


def test_write_table_csv_and_md(tmp_path):
    r = rr.RunReport('t', base=tmp_path)
    rows = [dict(a=1, b=0.123456), dict(a=2, c='x')]
    p = r.write_table('tbl', rows)
    assert list(csv.DictReader(p.open()))[1]['c'] == 'x'
    md = (r.dir / 'tbl.md').read_text().splitlines()
    assert md[0] == '| a | b | c |' and '0.1235' in md[2]


def test_box_geometry():
    assert rr.clamp_box([-5, 2.4, 700, 500], 640, 480) == (0, 2, 639, 479)
    assert rr.label_anchor(10, 50) == (10, 46)
    assert rr.label_anchor(10, 3) == (12, 17)
    assert rr.box_label(dict(conf=0.5, cls='person'), 3) == 'person 0.50 #3'
    assert rr.conf_colour(0.2) != rr.conf_colour(0.95)


def test_clip_writes(tmp_path):
    cv2 = pytest.importorskip('cv2')
    import numpy as np
    c = rr.ClipWriter(tmp_path / 'c.mp4', max_frames=2)
    f = np.zeros((48, 64, 3), np.uint8)
    assert c.write(f, [dict(xyxy=[5, 5, 30, 30], conf=0.9)], ['hud'])
    c.write(f, [], [])
    assert not c.write(f, [], [])
    assert c.close().exists()


def test_c3_score_tables(tmp_path, monkeypatch):
    import sys, types
    for name in ('scipy', 'scipy.optimize'):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules['scipy.optimize'].linear_sum_assignment = lambda *a, **k: None
    cs = pytest.importorskip('c3_score')
    one = {'person_0.5-1.8m': dict(n=10, recall=0.9),
           'nonperson': dict(outputs=4, false_motion=1, false_motion_per_min=2.0, frac_gt_0_15=0.25),
           'nonperson_predicted': dict(outputs=0, false_motion=0, false_motion_per_min=0.0, frac_gt_0_15=0.0)}
    report = {'walk-r1': {a: one for a in 'ABC'}, '_config': {}}
    rows = cs.flatten_score(report)
    assert len(rows) == 9 and rows[0]['run'] == 'walk-r1'
    r = rr.RunReport('t', base=tmp_path)
    cs.write_score_tables(r, report, 'pose_')
    assert (r.dir / 'pose_score_per_run.csv').exists() and (r.dir / 'pose_score_aggregate.md').exists()
