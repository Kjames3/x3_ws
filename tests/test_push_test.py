import math

import push_test as p


def test_rated_push_by_direction():
    f = p.rated_push('forward')
    assert 60 < f < 65
    assert abs(p.rated_push('left') - f) < 1e-3
    assert abs(p.rated_push('diag-right') - f / math.sqrt(2)) < 0.1      # two wheels only


def test_analyse_stall_and_slip():
    t = p.wheel_targets(*p.command('diag-right', 0.12))
    enc = [(k * .04, [0, 0, 0, 0], [100, 0, 0, 100]) for k in range(40)]
    r = p.analyse(enc, t)
    assert r['pushing'] == ['FL', 'RR'] and 1.5 < r['all_together_s'] < 1.6 and not r['turning_at_end']
    enc = [(k * .04, t, [60, 0, 0, 60]) for k in range(40)]
    assert p.analyse(enc, t)['turning_at_end'] == ['FL', 'RR']
    assert p.analyse([], t)['peak_pwm'] == 0


def test_summary():
    rows = [dict(direction='forward', newtons=x, volts_rest=13.0, volts_min=12.1) for x in (50, 60, 55)] + [dict(direction='left', newtons=None)]
    s = p.summary(rows, 14.5)
    assert len(s) == 3 and ' 55 ' in s[1] and '0.9 V' in s[2]
