import sqlite3
import time

import numpy as np

import camera_recorder
import check_pose_traj


def _record(tmp_path, freeze=None, secs=3.0):
    rng, state = np.random.default_rng(0), {}

    def src(role, hz):
        def get():
            now = time.monotonic()
            k = int(now * hz)
            if state.get(role, (None,))[0] != k:
                img = rng.integers(0, 255, (40, 64), np.uint8)
                if role == freeze:
                    img = np.full((40, 64), 99, np.uint8)
                state[role] = (k, img, k / hz)
            return state[role][1], state[role][2]
        return get
    flag = tmp_path / 'flag'
    run = tmp_path / 'run'
    run.mkdir()
    rec = camera_recorder.CameraRecorder(
        {'front': src('front', 30), 'left': src('left', 30), 'right': src('right', 20), 'rear': src('rear', 10)},
        lambda t: t + 1000, flag=str(flag)).start()
    time.sleep(1.2)
    assert rec.dir is None
    flag.write_text(str(run / 'cams'))
    time.sleep(1.2 + secs)
    flag.unlink()
    time.sleep(1.5)
    assert rec.dir is None
    rec.stop()
    return run


def _bag(run, span, hz=10):
    (run / 'bag').mkdir()
    c = sqlite3.connect(run / 'bag' / 'x.db3')
    c.execute('create table topics(id integer, name text)')
    c.execute('create table messages(topic_id integer, timestamp integer)')
    for i, n in enumerate(['/livox/lidar', '/odom', '/livox/person_candidates', '/tf_static']):
        c.execute('insert into topics values(?,?)', (i, n))
        c.executemany('insert into messages values(?,?)', [(i, int(t * 1e9)) for t in np.arange(span[0] - .5, span[1] + .5, 1 / (hz + 5))])
    c.commit()
    c.close()


def test_records_and_checks(tmp_path):
    run = _record(tmp_path)
    for f in ('lidar_persons.ndjson', 'cues.ndjson', 'meta.json'):
        (run / f).write_text('{}\n')
    span = check_pose_traj.check_cams(run / 'cams', [])
    _bag(run, span)
    assert check_pose_traj.main(run) == 0
    with open(run / 'cams/left.mjpg', 'r+b') as f:
        f.truncate(500)
    assert check_pose_traj.main(run) == 1


def test_frozen_camera_is_reported(tmp_path):
    run = _record(tmp_path, freeze='left', secs=2.0)
    problems = []
    check_pose_traj.check_cams(run / 'cams', problems)
    assert any(p.startswith('left') and 'repeated' in p for p in problems)


def test_never_reuses_a_directory(tmp_path):
    d = tmp_path / 'cams'
    d.mkdir()
    r = camera_recorder.CameraRecorder({}, lambda t: t)
    r._session(str(d))
    assert r.failed == str(d) and not list(d.iterdir())
