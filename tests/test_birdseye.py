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
