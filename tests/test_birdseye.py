import pytest
import birdseye
import lidar_person_replay as lpr


def synth(n=60):
    lines = []
    for k in range(n):
        t = 100.0 + k * 0.1
        x, y = 2.0 + 0.05 * k, 0.5
        lines.append(dict(
            stamp=t, packet_age=0.05,
            candidates=[[x, y, x - .2, x + .2, y - .2, y + .2, 0.1, 1.7, 40]],
            fields=['x', 'y', 'x_lo', 'x_hi', 'y_lo', 'y_hi', 'z_lo', 'z_hi', 'n'],
            camera=[dict(id=1, state_stamp_s=t, obs_age_s=0.0, odom_x=x, odom_y=y,
                         odom_vx=0.5, odom_vy=0.0, measured=True)] if k < 40 else []))
    return lines


def test_replay_frames_and_summary():
    frames = []
    r = lpr.replay(synth(), frames_out=frames)
    assert len(frames) == r['frames'] == 60
    assert frames[0]['cands'][0][:2] == (2.0, 0.5) and frames[0]['camera'][0][0] == '1'
    rows = birdseye.summarize_tracks(frames)
    assert rows and rows[0]['frames'] > 30 and rows[0]['path_m'] > 1.0
    t, cam, lid = birdseye.coverage_series(frames)
    assert cam[0] and not cam[-1] and any(lid)


def test_world_view_maps_forward_up_left_left():
    frames = [dict(stamp=0.0, origin=(0, 0), cands=[], camera=[],
                   tracks=[dict(odom_x=x, odom_y=0, id=1) for x in (0, 10)])]
    v = birdseye.WorldView(frames, size=400)
    c0, r0 = v.to_px(0, 0)
    c1, r1 = v.to_px(5, 0)
    assert r1 < r0 and c1 == c0            # forward is up
    assert v.to_px(0, 2)[0] < c0           # left is left


def test_clip(tmp_path):
    pytest.importorskip('cv2')
    frames = []
    lpr.replay(synth(), frames_out=frames)
    assert birdseye.write_clip(tmp_path / 'b.mp4', frames, 'test', seconds=3).exists()


def test_frame_from_record_and_scored(tmp_path):
    rec = synth(3)[1]
    rec['results'] = [dict(id=3, odom_x=2.0, odom_y=0.5, odom_vx=0.4, odom_vy=0.0, confidence=0.8,
                           mode='lidar held', confirmed=True, pos_sigma_m=0.2)]
    fr = birdseye.frame_from_record(rec, origin=(0.0, 0.0), heading=0.3, hud=['x'])
    assert fr['tracks'][0]['id'] == 3 and fr['camera'][0][0] == '1' and fr['heading'] == 0.3
    import numpy as np
    frames = birdseye.frames_from_scored([1., 1., 2.], np.array([[1, 1], [2, 2], [3, 3.]]),
                                         [0.9, 0.2, 0.6], [1, 0, 2])
    assert [len(f['cands']) for f in frames] == [2, 1] and frames[0]['cands'][0][7:] == (0.9, 1)
    cv2 = pytest.importorskip('cv2')
    out = birdseye.write_clip(tmp_path / 'a.mp4', frames + [dict(fr, stamp=3.0)], seconds=2)
    assert out is not None and out.exists()


class _Model:
    def predict_proba(self, X):
        import numpy as np
        return np.c_[1 - X[:, 0], X[:, 0]]


def test_score_runs_report(tmp_path):
    pytest.importorskip('sklearn'); joblib = pytest.importorskip('joblib')
    import numpy as np
    import lidar_person_score_runs as sr
    import run_report as rr

    mp = tmp_path / 'm.joblib'
    joblib.dump({'model': _Model(), 'features': ['f0']}, mp)
    n = 40
    rng = np.random.default_rng(0)
    d = dict(feature_names=np.array(['f0']), X=rng.random((n, 1)), y=np.r_[np.ones(20), np.zeros(20)].astype(int),
             run=np.array(['r1'] * n), t=np.repeat(np.arange(10.), 4), xy=rng.random((n, 2)) * 5)
    rep = rr.RunReport('t', base=tmp_path)
    rows = sr.score(d, str(mp), rep, clip_seconds=0)
    assert rows[0]['run'] == 'r1' and 'ap' in rows[0] and 'neg_fp' in rows[0]


def test_ab_score_frames_and_tables(tmp_path, monkeypatch):
    import json, sqlite3, struct
    import lidar_person_ab as ab
    import run_report as rr
    run = tmp_path / 'idle-on-r1'
    (run / 'bag').mkdir(parents=True)
    (run / 'cbf_feed.txt').write_text('on\n')
    db = sqlite3.connect(str(run / 'bag' / 'bag_0.db3'))
    db.execute('create table topics(id integer, name text)')
    db.execute('create table messages(topic_id integer, timestamp integer, data blob)')
    db.executemany('insert into topics values (?,?)', [(1, '/odom'), (2, '/cmd_vel_safe')])
    for k in range(60):
        ts = int((100.0 + k * 0.1) * 1e9)
        db.execute('insert into messages values (1,?,?)', (ts, struct.pack('<3d', 0.0, 0.0, 0.0)))
        db.execute('insert into messages values (2,?,?)', (ts, b'\0' * 4 + struct.pack('<6d', -0.1, 0, 0, 0, 0, 0)))
    db.commit(); db.close()
    with (run / 'lidar_persons.ndjson').open('w') as f:
        for rec in synth(60):
            rec['results'] = [dict(id=1, odom_x=1.0, odom_y=0.0, odom_vx=-0.5, odom_vy=0.0,
                                   confidence=0.9, mode='camera + lidar', confirmed=True, lidar_age_s=0.0,
                                   pos_sigma_m=0.2)]
            f.write(json.dumps(rec) + '\n')
    monkeypatch.setattr(ab, '_odom', lambda d: struct.unpack('<3d', d))
    fr = []
    s = ab.score(run, frames_out=fr)
    assert len(fr) == 60 and fr[0]['heading'] == 0.0 and 'CBF person feed: on' in fr[0]['hud'][0]
    assert s['arm'] == 'on' and s['blind'][0] + s['seen'][0] > 0
    rep = rr.RunReport('t', base=tmp_path)
    ab.write_tables(rep, [s], 10.0)
    assert (rep.dir / 'pooled_by_arm.csv').exists() and (rep.dir / 'runs.md').exists()


def test_walk_analysis_report_pieces(tmp_path, monkeypatch):
    import numpy as np
    monkeypatch.setenv('WALK_DATA', str(tmp_path))
    monkeypatch.syspath_prepend(str(__import__('pathlib').Path(__file__).resolve().parents[1]
                                    / 'src/tools/perception/walk_analysis'))
    import report as wr
    L = synth(60)
    for k, rec in enumerate(L):
        rec['results'] = [dict(id=1, odom_x=2.0 + 0.05 * k, odom_y=0.5, odom_vx=0.5, odom_vy=0.0,
                               confidence=0.9, mode='camera + lidar', confirmed=True, pos_sigma_m=0.2)]
    T = np.array([r['stamp'] for r in L])
    xy = np.column_stack([2.0 + 0.05 * np.arange(60), np.full(60, 0.5)])
    xy[50:] = np.nan
    w = dict(L=L, T=T, xy=xy, o=np.array([0.0, 0.0]), th=0.0, n=1)
    row = wr.coverage_row('r1', w)
    assert abs(row['path_pct'] - 100 * 50 / 60) < 1e-6 and row['live_track_within_0p5m_pct'] == 100.0
    frames = wr.run_frames('r1', w, [('stop', 2.0, 20)], None)
    assert frames[0]['marks'][0][1:] == (2.0, 0.5) and 'marks' not in frames[55]
    assert any('walker event: stop' in h for h in frames[20]['hud'])
    pytest.importorskip('cv2')
    assert birdseye.write_clip(tmp_path / 'w.mp4', frames, seconds=3).exists()


def test_raw_points_background(tmp_path, monkeypatch):
    import sys, types
    import numpy as np
    cv2 = pytest.importorskip('cv2')
    frames = []
    lpr.replay(synth(), frames_out=frames)
    run = tmp_path / 'run'
    # no bag: no points and no stray database created
    assert birdseye.attach_points(frames, run) == 0 and not run.exists()
    (run / 'bag').mkdir(parents=True)
    (run / 'bag' / 'bag_0.db3').write_bytes(b'')
    (run / 'lidar_persons.ndjson').write_text('')
    rng = np.random.default_rng(0)

    def fake_iter(run_dir):
        for f in frames:
            n = 6000
            yield dict(end=f['stamp'] + 0.01, wx=rng.uniform(0, 6, n), wy=rng.uniform(-3, 3, n),
                       z=rng.uniform(0.1, 2.3, n))
    fake = types.ModuleType('lidar_person_dataset')
    fake.iter_frames = fake_iter
    monkeypatch.setitem(sys.modules, 'lidar_person_dataset', fake)
    n = birdseye.attach_points(frames, run, 0.0, 3.0)
    assert 25 <= n <= 35 and frames[10]['points'].shape == (4000, 3)
    assert 'points' not in frames[50]                       # outside the clip window
    view = birdseye.WorldView(frames)
    with_pts = birdseye.draw_frame(cv2, view, frames, 10)
    without = birdseye.draw_frame(cv2, view, [{k: v for k, v in g.items() if k != 'points'}
                                              for g in frames], 10)
    assert (with_pts != without).any(axis=2).sum() > 500   # point pixels were painted
    out = birdseye.write_clip(tmp_path / 'p.mp4', frames, seconds=2, points_from=run)
    assert out is not None and out.exists()
