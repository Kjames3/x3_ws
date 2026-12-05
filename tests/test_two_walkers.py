import math
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src/tools/perception/walk_analysis'))


@pytest.fixture()
def tool(monkeypatch, tmp_path):
    monkeypatch.setenv('WALK_DATA', str(tmp_path))
    monkeypatch.setenv('WALK_OUT', str(tmp_path / 'out'))
    monkeypatch.chdir(pathlib.Path(__file__).resolve().parents[1])
    import two_walkers
    return two_walkers


def walkers():
    """Both walk past each other twice; A stops from 6 to 10 s and from 22 to 26 s, B from 14 to 18 s."""
    T = np.arange(0, 32, 0.1)

    def along(start, step, stops):
        x, out = start, []
        for t in T:
            if not any(lo <= t < hi for lo, hi in stops):
                x += step
            out.append(x)
        return np.array(out)

    a = np.column_stack([along(-6.0, 0.08, [(6, 10), (22, 26)]), np.full(len(T), 2.0)])
    b = np.column_stack([along(7.0, -0.08, [(14, 18)]), np.full(len(T), 2.4)])
    return T, a, b


def cue(t, word):
    return {'stamp': t, 'cue': word}


def test_pieces_are_cut_at_a_meeting_and_followed_by_cues(tool):
    T, a, b = walkers()
    P = [np.array([[*a[k], 1.0], [*b[k], 1.0]]) for k in range(len(T))]
    cues = {'left': [cue(0, 'walk'), cue(5, 'stop'), cue(9, 'walk'), cue(21, 'stop'), cue(25, 'walk')],
            'right': [cue(0, 'walk'), cue(13, 'stop'), cue(17, 'walk')]}
    xy, ps, labels, _ = tool.paths(T, P, np.zeros(2), np.zeros((0, 2)), cues)
    assert len(ps) > 2                                     # the meeting cut the tracklets
    for e, truth in enumerate((a, b)):
        known = ~np.isnan(xy[e, :, 0])
        assert known.mean() > 0.7
        assert np.hypot(*(xy[e, known] - truth[known]).T).max() < 0.05
    assert np.hypot(*(xy[0] - xy[1]).T)[~np.isnan(xy[:, :, 0]).any(0) & ~np.isnan(xy[:, :, 0]).all(0)].min() >= tool.NEAR


def test_turn_direction_has_a_sign(tool):
    T = np.arange(0, 8, 0.1)
    left = [(t, min(t, 4.0), max(t - 4.0, 0.0), 1.0, k) for k, t in enumerate(T)]      # +x, then turns to +y
    assert tool.cue_score(left, [cue(3.2, 'turn left')]) > 0 > tool.cue_score(left, [cue(3.2, 'turn right')])


def test_two_cue_streams_never_share_a_frame(tool):
    T, a, _ = walkers()
    P = [np.array([[*a[k], 1.0]]) for k in range(len(T))]
    cues = {e: [cue(0, 'walk')] for e in tool.EARS}
    xy, *_ = tool.paths(T, P, np.zeros(2), np.zeros((0, 2)), cues)
    assert not (~np.isnan(xy[:, :, 0])).all(0).any()
