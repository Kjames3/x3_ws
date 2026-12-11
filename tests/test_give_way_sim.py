"""Why the CBF backs away from a head-on walker instead of stepping aside (2026-12-11).

Pins the cause on the real HolonomicCBFFilter and people cap, and checks the offline
collision-cone prototype in src/tools/nav/give_way_sim.py. The prototype is not wired into
the server; nothing here changes the live filter."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'src' / 'tools' / 'nav'))

import give_way_sim as g  # noqa: E402
from people_buffer import cap_velocity  # noqa: E402

WALKER = dict(vel=[(-1.2, 0.0)], radii=[0.25], gammas=[1.0], soft=[True])


def rows(f, x, y=0.0):
    return f.constraint_rows((0.0, 0.0), [(x, y)], WALKER['vel'], 0.0, WALKER['radii'], WALKER['gammas'])


def test_person_row_ahead_is_purely_longitudinal():
    n, _ = rows(g.make_filter(), 1.5)
    assert np.allclose(n, [[-1.0, 0.0]])


def test_person_row_leaves_strafe_alone_while_wheel_budget_remains():
    f = g.make_filter()
    vx, vy, _ = f.filter_twist(0.0, 0.30, 0.0, (0, 0), [(1.6, 0.0)], WALKER['vel'],
                               WALKER['radii'], WALKER['gammas'], WALKER['soft'])
    assert vx < -0.1 and abs(vy - 0.30) < 0.2 + 1e-9        # retreat added, strafe only trimmed by the diamond


def test_retreat_demand_uses_up_the_wheel_budget_and_the_strafe_with_it():
    f = g.make_filter()
    kept = []
    for x in (2.0, 1.6, 1.4, 1.3, 1.0):
        vx, vy, _ = f.filter_twist(0.0, 0.45, 0.0, (0, 0), [(x, 0.0)], WALKER['vel'],
                                   WALKER['radii'], WALKER['gammas'], WALKER['soft'])
        kept.append(vy / 0.45)
    assert kept[0] > 0.99 and kept[-1] < 0.05
    assert all(a >= b - 1e-9 for a, b in zip(kept, kept[1:]))


def test_people_cap_exempts_retreat_but_caps_a_sidestep():
    person = [(0.8, 0.0)]
    assert cap_velocity(-0.40, 0.0, person) == (-0.40, 0.0)
    vx, vy = cap_velocity(0.0, 0.45, person)
    assert abs(vy) < 0.2


def test_today_a_parked_robot_only_retreats():
    r = g.run('still', speed=1.2)
    assert r['retreat'] > 0.5 and abs(r['lat_signed']) < 0.05


def test_cone_filter_without_a_person_is_the_live_filter():
    base, cone = g.make_filter(), g.make_filter(cone=True)
    pts = [(0.4, 0.5), (0.5, -0.2)]
    a = base.filter_twist(0.3, 0.1, 0.0, (0, 0), pts)
    b = cone.filter_twist(0.3, 0.1, 0.0, (0, 0), pts)
    assert np.allclose(a, b)


def test_cone_prototype_steps_aside_in_the_open():
    for v in (0.8, 1.2, 1.6):
        r = g.run('still', speed=v, cone=True, mover_range=3.5)
        assert not r['contact'] and r['min_clear'] > 0.0
        assert abs(r['lat_signed']) > 0.3 and r['retreat'] < 0.2


def test_cone_prototype_needs_the_longer_range():
    assert g.run('still', speed=1.6, cone=True, mover_range=1.8)['contact']


def test_cone_prototype_picks_the_open_side_and_holds_it():
    for e in (-0.2, 0.0, 0.2):
        r = g.run('still', speed=1.2, offset=e, cone=True, mover_range=3.5, wall=0.8)
        assert r['lat_signed'] < -0.2 or not r['contact'], e
    r = g.run('still', speed=1.2, offset=0.0, cone=True, mover_range=3.5, wall=0.9)
    assert not r['contact'] and r['lat_signed'] < 0


def test_cone_prototype_ignores_walkers_who_would_pass_anyway():
    for off in (0.9, -0.9, 1.2):
        r = g.run('still', speed=1.2, offset=off, cone=True, mover_range=3.5)
        assert abs(r['lat_signed']) < 0.05 and r['retreat'] < 0.05
