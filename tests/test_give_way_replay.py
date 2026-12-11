"""give_way_replay: the per-episode simulation on a synthetic straight walker (no recorded data needed)."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src' / 'tools' / 'nav'))

import give_way_replay as gr  # noqa: E402

TODAY, CONE = gr.VARIANTS[0][1], gr.VARIANTS[1][1]


def walker(speed=1.2, offset=0.0, start=6.0, n_after=10):
    """Samples (t, x, y, vx, vy) at 10 Hz: walks along -x through (0, offset) from x = start."""
    t = np.arange(0, (start + 1.0) / speed, 0.1)
    return np.column_stack([t, start - speed * t, np.full_like(t, offset),
                            np.full_like(t, -speed), np.zeros_like(t)])


def run(variant, **kw):
    s = walker(**kw)
    return gr.simulate(s, np.array([0.0, 0.0]), np.array([1.0, 0.0]), variant)


def test_today_retreats_and_is_hit():
    r = run(TODAY)
    assert r['closest'] < gr.CLEAR and r['side'] < 0.1 and r['back'] > 0.4


def test_cone_steps_aside():
    r = run(CONE)
    assert r['closest'] >= gr.CLEAR and r['clear'] > 0.0 and r['side'] > 0.3 and r['back'] < 0.3


def test_walker_who_passes_wide_leaves_the_robot_alone():
    r = run(CONE, offset=1.2)
    assert r['side'] < 0.05 and r['back'] < 0.05 and r['clear'] > 0.0


def test_summary_counts_contacts():
    rows = [dict(closest=0.3, clear=-0.2, side=0.0, back=0.5),
            dict(closest=0.9, clear=0.1, side=0.5, back=0.0)]
    s = gr.summarise(rows)
    assert s['n'] == 2 and s['contact'] == 50 and s['overlap'] == 50 and s['moved'] == 100
