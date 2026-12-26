"""The reacting-pedestrian harness: its validity gates and the traps it must avoid."""
import math

import numpy as np
import pytest

scenario_sim = pytest.importorskip('scenario_sim')   # needs the t3/cbf-give-way worktree
S = scenario_sim

GOAL = S.Controller('goal', 'goal')


needs_give_way = pytest.mark.skipif(S.gws is None, reason='no give_way_sim.py (cone-row worktree)')


def test_orca_uses_this_robots_disc():
    assert S.occ.ORCA_ROBOT_RADIUS == pytest.approx(math.hypot(0.32, 0.293) + 0.05)
    assert np.allclose(S.occ._FC, 0.0)


@pytest.mark.parametrize('c', [pytest.param(c, id=c.name, marks=[needs_give_way] if c.kind == 'cone' else [])
                              for c in S.CONTROLLERS])
def test_no_person_reaches_the_goal_in_a_straight_line(c):
    ep = S.make_episode('head_on', 'open', 'full', False, 3)
    r = S.simulate(ep, c, present_person=False)
    assert r['reached'] and r['max_off'] < 0.02 and not r['touch']


def _parked_head_on(c, speed, offset, k=0.0):
    ep = S.Episode(np.array([5.0, offset]), np.array([-1.0, 0.0]), speed, 0.0, 5.0 / speed, k, 1, None, True)
    return S.simulate(ep, c, tracker=S.CLEAN)


@needs_give_way
@pytest.mark.parametrize('cone', [False, True])
def test_gate1_matches_give_way_sim_with_a_walker_who_does_not_react(cone, monkeypatch):
    monkeypatch.setattr(S, 'LEG_POINT_R', 0.0)              # give_way_sim's leg point
    offsets = np.round(np.arange(-0.3, 0.31, 0.1), 2)
    c = S.Controller('x', 'cone' if cone else 'cbf', 'all' if cone else 'front', inflate_deg=0.0)
    kw = dict(cone=True, mover_range=3.5) if cone else {}
    ours, theirs = [], []
    for v in (0.8, 1.2, 1.6):
        ours += [_parked_head_on(c, v, e)['close'] for e in offsets]
        theirs += [S.gws.run('still', speed=v, offset=e, **kw)['contact'] for e in offsets]
    assert abs(np.mean(ours) - np.mean(theirs)) <= 0.10


def test_gate2_a_reacting_walker_avoids_a_parked_robot():
    hits = [S.simulate(S.make_episode('head_on', 'open', 'full', True, s), GOAL)['touch']
            for s in range(100)]
    assert np.mean(hits) <= 0.05


def test_episodes_are_paired_across_controllers_and_reactions():
    a = S.make_episode('cross90', 'open', 'blind', False, 7)
    b = S.make_episode('cross90', 'open', 'full', False, 7)
    assert np.allclose(a.p0, b.p0) and a.speed == b.speed and (a.k, b.k) == (0.0, 1.0)


def test_front_camera_does_not_see_behind():
    see = S.Perception('front', S.CLEAN, 0)
    assert see.inside(np.array([1.5, 0.2])) and not see.inside(np.array([-1.0, 0.0]))
    assert not see.inside(np.array([0.3, 1.0])) and not see.inside(np.array([2.5, 0.0]))


def test_cbf_stops_short_of_someone_standing_in_the_way():
    ep = S.Episode(np.array([2.0, 0.0]), np.array([1.0, 0.0]), 0.0, 0.0, 8.0, 0.0, 1, None, False)
    c = next(c for c in S.CONTROLLERS if c.name == 'today')
    r = S.simulate(ep, c, tracker=S.CLEAN)
    assert not r['touch'] and not r['reached'] and r['min_clear'] < 0.12
