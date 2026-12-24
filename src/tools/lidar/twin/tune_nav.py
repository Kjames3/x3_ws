#!/usr/bin/env python3
"""Tune Nav2's controller for narrow doorways in the digital twin, overnight, without the robot.

  ~/venvs/x3-tune/bin/python tune_nav.py TWIN_DIR MAP_YAML OUT_DIR [--hours 5.5]
  python3 tune_view.py OUT_DIR                  progress page (separate, start or stop it any time)

1. tune     Optuna proposes settings; each is scored on 6 doorways (0.75-1.00 m) and a plain corner:
            through or not, contact, time, room to spare, and extra motion (diagonal driving, swinging).
2. confirm  the best five and the two existing settings files, on doorway layouts not used so far.
3. held-out the winner and both existing files in two hallways never used for tuning.
4. tour     the winner and omni_face_path on the 302 m tour of the floor.

Two simulations run at a time (more slow the simulated lidar down). Safe to stop and start again:
finished runs are kept. Only OUT_DIR is written; the robot's settings files are not touched.
The footprint, speeds and stopping rules are not tuned.
"""
import argparse
import copy
import json
import os
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

import numpy as np
import optuna
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gaps import passage  # noqa: E402

PARAMS = HERE.parents[3] / 'src/yahboomcar_nav/params'
TRY_S = 45.
TOUR = '-14.4,7.9,105;-12.4,47.3,5;38.3,43.6,-4;39.7,26.6,-95;88.5,5.7,-115;0,0,174'
MPPI, LOCAL, GLOBAL = ('controller_server', 'FollowPath'), ('local_costmap', 'local_costmap', 'inflation_layer'), ('global_costmap', 'global_costmap', 'inflation_layer')
# name: (where in the yaml, lowest, highest, log scale)
SPACE = {
    'wall cost falloff, local': (LOCAL + ('cost_scaling_factor',), 3., 20., True),
    'wall cost falloff, planner': (GLOBAL + ('cost_scaling_factor',), 3., 20., True),
    'planner wall avoidance': (('planner_server', 'GridBased', 'cost_travel_multiplier'), .5, 4., False),
    'wall cost weight': (MPPI + ('CostCritic', 'cost_weight'), .5, 8., True),
    'stay on path weight': (MPPI + ('PathAlignCritic', 'cost_weight'), 3., 25., True),
    'blocked share that turns path off': (MPPI + ('PathAlignCritic', 'max_path_occupancy_ratio'), .05, .6, False),
    'move along path weight': (MPPI + ('PathFollowCritic', 'cost_weight'), 2., 20., True),
    'path look-ahead (cells)': (MPPI + ('PathFollowCritic', 'offset_from_furthest'), 3, 14, False),
    'nose along path weight': (MPPI + ('PathAngleCritic', 'cost_weight'), 0., 10., False),
    'prefer forward weight': (MPPI + ('PreferForwardCritic', 'cost_weight'), 0., 10., False),
    'sideways spread': (MPPI + ('vy_std',), .08, .3, False),
    'turn spread': (MPPI + ('wz_std',), .2, .7, False),
    'choosiness (temperature)': (MPPI + ('temperature',), .1, .6, True),
}


def node(y, path):
    y = y[path[0]]
    if path[0] in ('local_costmap', 'global_costmap'):
        y, path = y[path[0]], path[1:]
    y = y['ros__parameters']
    for k in path[1:-1]:
        y = y[k]
    return y, path[-1]


def values(name):
    y = yaml.safe_load((PARAMS / f'nav2_params_x3_{name}.yaml').read_text())
    out = {}
    for k, (path, *_) in SPACE.items():
        d, last = node(y, path)
        out[k] = d.get(last, 0.) if not (k.startswith('nose') and not d.get('enabled')) else 0.
    return out


def write_params(p, path):
    y = copy.deepcopy(yaml.safe_load((PARAMS / 'nav2_params_x3_omni_face_path.yaml').read_text()))
    for k, v in p.items():
        d, last = node(y, SPACE[k][0])
        d[last] = v
    path.write_text(f'# made by {Path(__file__).name}: omni_face_path with tuned values\n' + yaml.safe_dump(y, sort_keys=False))


def extra_motion(M):
    """The needless movement seen on the lab patrols: share of driving more than 30 deg off the nose,
    and turning beyond the net change of heading, in degrees per metre driven."""
    v = M[:, 4:6]                       # robot frame
    moving = np.hypot(*v.T) > .05
    if moving.sum() < 5:
        return 0., 0.
    h = np.unwrap(M[:, 3])[::5]         # twice a second, so sensor-rate jitter does not count
    metres = max(np.hypot(*np.diff(M[:, 1:3], axis=0).T).sum(), .5)
    return float((abs(np.degrees(np.arctan2(v[:, 1], v[:, 0])))[moving] > 30).mean()), float(np.degrees(abs(np.diff(h)).sum() - abs(h[-1] - h[0])) / metres)


def judge(json_path):
    """Per try: through or not, contact, seconds, closest pass, extra motion; and one score, 100 = instant and clean."""
    R, L = json.loads(json_path.read_text()), np.load(json_path.with_suffix('.npz'))['log']
    out = []
    for g in R['legs']:
        M = L[(L[:, 0] >= g['t'][0]) & (L[:, 0] <= g['t'][1])]
        touched = g['touching_s'] > 0 or g['fell']
        off, turning = extra_motion(M)
        crossed, _, clear = passage(M, g) if 'width' in g else (g['ok'], 0., float('nan'))
        s = 0.
        if crossed:
            s = (1. if g['ok'] else .5) - .3 * min(g['seconds'], TRY_S) / TRY_S - .2 * off - .1 * min(turning / 30, 1.)
            if 'width' in g:
                s -= .3 * max(0., .04 - clear) / .04
        out.append(dict(way=g.get('way', 'tour'), width=g.get('width'), through=bool(crossed), touched=bool(touched), s=round(-1. if touched else s, 3), seconds=g['seconds'],
                        clear_cm=round(float(clear) * 100, 1) if np.isfinite(clear) else None, off_nose=round(off, 3), turning=round(turning, 1), lidar_ms=R['lidar_ms_p50_p95'][0]))
    return dict(score=round(100 * float(np.mean([t['s'] for t in out])), 1), tries=out)


class Tuner:
    def __init__(self, a):
        self.a, self.o, self.lock = a, a.out.resolve(), threading.Lock()
        (self.o / 'runs').mkdir(parents=True, exist_ok=True)
        self.domains = Queue()
        for d in (77, 79):
            self.domains.put(d)
        f = self.o / 'state.json'
        self.s = json.loads(f.read_text()) if f.exists() else dict(trials=[], confirm=[], heldout=[], tour=[], tune_from=time.time(), tune_until=time.time() + 3600 * a.hours)
        self.s.update(running={}, map=str(a.map), names=list(SPACE), current=values('omni_direct'), face_path=values('omni_face_path'))
        for k in ('confirm', 'heldout', 'tour'):
            self.s[k] = [r for r in self.s[k] if not r.get('failed')]      # try those again
        self.phase('tune')

    def save(self):
        t = self.o / 'state.tmp'
        t.write_text(json.dumps(self.s))
        t.replace(self.o / 'state.json')

    def phase(self, p):
        with self.lock:
            self.s['phase'] = p
            self.save()

    def layout(self, name, *args):
        d = self.o / 'layouts' / name
        if not (d / 'doors.json').exists():
            subprocess.run([sys.executable, str(HERE / 'gaps.py'), 'make', str(self.a.map), str(d), *args], check=True, stdout=subprocess.DEVNULL)
        return d

    def drive(self, name, p, layout=None, goals='', seed=0, limit=700.):
        """One simulation; returns the result file or None. Waits for a free slot."""
        out = self.o / 'runs' / f'{name}.json'
        if out.exists() and json.loads(out.read_text()).get('done'):
            return out
        dom = self.domains.get()
        try:
            write_params(p, out.with_suffix('.yaml'))
            for _ in range(2):
                live = self.o / f'live_{dom}.json'
                live.unlink(missing_ok=True)
                with self.lock:
                    self.s['running'][str(dom)] = dict(name=name, since=time.time(), layout=layout.name if layout else None)
                    self.save()
                subprocess.run(['docker', 'rm', '-f', f'x3twin-{dom}'], capture_output=True)
                cmd = [str(HERE / 'twin_nav.sh'), str(self.a.twin), str(layout / 'map.yaml' if layout else self.a.map), str(out), str(self.a.twin / 'mid360_pattern.npz'), goals,
                       '--seed', str(seed), '--live', str(live)] + (['--doors', str(layout / 'doors.json'), '--timeout', str(TRY_S)] if layout else [])
                with open(out.with_suffix('.log'), 'w') as log:
                    q = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=dict(os.environ, TWIN_DOMAIN=str(dom), PARAMS=str(out.with_suffix('.yaml'))))
                    try:
                        q.wait(limit)
                    except subprocess.TimeoutExpired:
                        os.killpg(q.pid, signal.SIGTERM)
                        time.sleep(6)
                want = len(json.loads((layout / 'doors.json').read_text())['tries']) if layout else goals.count(';') + 1
                if out.exists():
                    r = json.loads(out.read_text())
                    if len(r['legs']) == want:
                        r['done'] = True
                        out.write_text(json.dumps(r))
                        return out
                    out.unlink()
            return None
        finally:
            with self.lock:
                self.s['running'].pop(str(dom), None)
                self.save()
            self.domains.put(dom)

    def tune(self):
        st = optuna.create_study(study_name='nav', storage=f'sqlite:///{self.o}/optuna.db', direction='maximize', load_if_exists=True,
                                 sampler=optuna.samplers.TPESampler(multivariate=True, constant_liar=True, n_startup_trials=20, seed=1))
        for t in st.get_trials(states=[optuna.trial.TrialState.RUNNING]):
            st.tell(t.number, state=optuna.trial.TrialState.FAIL)
        if not st.trials:
            for _ in range(2):
                st.enqueue_trial(self.s['current'])
                st.enqueue_trial(self.s['face_path'])
        lays = [self.layout(f'tune{i}', '--seed', str(100 + i), '--once', '--widths', '.75,.75,.8,.8,.85,1.0') for i in range(8)]

        def worker():
            while time.time() < self.s['tune_until'] and not (self.a.trials and len(self.s['trials']) >= self.a.trials):
                with self.lock:
                    t = st.ask()
                    p = {k: t.suggest_int(k, lo, hi) if isinstance(lo, int) else t.suggest_float(k, lo, hi, log=log) for k, (_, lo, hi, log) in SPACE.items()}
                n = t.number
                f = self.drive(f't{n:03d}', p, lays[n // 2 % 8], seed=n)
                with self.lock:
                    if f is None:
                        st.tell(t, state=optuna.trial.TrialState.FAIL)
                        continue
                    r = judge(f)
                    st.tell(t, r['score'])
                    kind = ('omni_direct', 'omni_face_path')[n % 2] if n < 4 else 'tuned'
                    self.s['trials'].append(dict(n=n, kind=kind, params=p, at=time.time(), **r))
                    self.save()
        with ThreadPoolExecutor(2) as ex:
            for f in [ex.submit(worker) for _ in range(2)]:
                f.result()

    def several(self, key, jobs):
        """jobs: (setting name, params, run name, drive arguments)"""
        done = {r['run'] for r in self.s[key]}

        def one(j):
            who, p, run, kw = j
            if run in done:
                return
            f = self.drive(run, p, **kw)
            with self.lock:
                self.s[key].append(dict(who=who, run=run, failed=True) if f is None else dict(who=who, run=run, params=p, **(judge(f) if kw.get('layout') else dict(legs=json.loads(f.read_text())['legs'], motion=judge(f)['tries']))))
                self.save()
        with ThreadPoolExecutor(2) as ex:
            list(ex.map(one, jobs))
        bad = [r['run'] for r in self.s[key] if r.get('failed')]
        if len(bad) > len(jobs) // 4:
            raise SystemExit(f'{key}: {len(bad)} of {len(jobs)} runs failed, see runs/*.log')

    def rank(self, key):
        """Settings by mean score; any contact puts a setting last."""
        by = {}
        for r in self.s[key]:
            if 'score' in r:
                by.setdefault(r['who'], []).append(r)
        return sorted(by, key=lambda w: (not any(t['touched'] for r in by[w] for t in r['tries']), np.mean([r['score'] for r in by[w]])), reverse=True)

    def run(self):
        self.tune()
        self.phase('confirm')
        base = {'omni_direct': self.s['current'], 'omni_face_path': self.s['face_path']}
        top = sorted((t for t in self.s['trials'] if t['kind'] == 'tuned'), key=lambda t: -t['score'])[:self.a.top]
        cand = {f"trial {t['n']}": t['params'] for t in top} | base
        lays = [self.layout(f'confirm{i}', '--seed', str(200 + i), '--once', '--widths', '.75,.75,.8,.8,.85,1.0') for i in range(self.a.repeats)]
        self.several('confirm', [(w, p, f"c{i}_{w.replace(' ', '')}", dict(layout=y, seed=200 + i)) for i, y in enumerate(lays) for w, p in cand.items()])
        best = next(w for w in self.rank('confirm') if w not in base)
        self.s['winner'] = dict(name=best, params=cand[best])
        write_params(cand[best], self.o / 'winner.yaml')
        self.phase('heldout')
        three = {best: cand[best]} | base
        lays = [self.layout(f'{h}{i}', '--seed', str(300 + i), '--hall', h, '--widths', w) for i in range(self.a.repeats - 1) for h, w in (('east', '.75,.8,.85,.9'), ('north', '.75,.8,.85'))]
        self.several('heldout', [(w, p, f"h_{y.name}_{w.replace(' ', '')}", dict(layout=y, seed=300 + i, limit=1000.)) for i, y in enumerate(lays) for w, p in three.items()])
        self.phase('tour')
        self.several('tour', [(w, p, f"tour{i}_{w.replace(' ', '')}", dict(goals=TOUR, seed=i, limit=2700.)) for i in range(self.a.tours) for w, p in {best: cand[best], 'omni_face_path': base['omni_face_path']}.items()])
        self.phase('finished')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('twin', type=lambda s: Path(s).resolve())
    ap.add_argument('map', type=lambda s: Path(s).resolve())
    ap.add_argument('out', type=Path)
    ap.add_argument('--hours', type=float, default=5.5, help='length of the tuning part; the checks after it take about 2.5 h')
    ap.add_argument('--trials', type=int, default=0, help='stop tuning after this many instead')
    ap.add_argument('--top', type=int, default=5)
    ap.add_argument('--repeats', type=int, default=4)
    ap.add_argument('--tours', type=int, default=2)
    Tuner(ap.parse_args()).run()


if __name__ == '__main__':
    main()
