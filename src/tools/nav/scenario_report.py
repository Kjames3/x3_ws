"""Tables, pass rule, plot and clips for scenario_sim.py.

The rule is the one written in notes/plans/reacting_pedestrians_2026-12-13.md.
"""
import csv
import gzip
import math
import subprocess

import numpy as np

import run_report as rr
import scenario_sim as S

APPROACH = ('head_on', 'cross90', 'cross45', 'overtake', 'standing')
CANDIDATES = ('radial360', 'cone360', 'orca360')
NAMES = [c.name for c in S.CONTROLLERS]


def pick(rows, **kw):
    out = rows
    for k, v in kw.items():
        v = v if isinstance(v, (tuple, list, set)) else (v,)
        out = [r for r in out if r[k] in v]
    return out


def mean(rows, key):
    vals = [float(r[key]) for r in rows if r[key] is not None]
    return float(np.mean(vals)) if vals else float('nan')


def summary(rows, robot='goal', scenarios=APPROACH):
    out = []
    for reaction in S.REACTIONS:
        for name in NAMES:
            g = pick(rows, robot=robot, scenario=scenarios, reaction=reaction, controller=name)
            if not g:
                continue
            touched = [r for r in g if r['touch']]
            out.append(dict(
                walkers=reaction, controller=name, episodes=len(g),
                touch_pct=100 * mean(g, 'touch'), centre_055_pct=100 * mean(g, 'close'),
                touch_while_robot_moving_toward_pct=100 * mean(touched, 'touch_moving') if touched else 0.0,
                goal_pct=100 * mean(g, 'reached'), goal_s=mean([r for r in g if r['reached']], 't_goal'),
                wall_touch_pct=100 * mean(g, 'wall_touch'), freeze_s=mean(g, 'freeze_s'),
                ped_extra_m=mean(g, 'ped_extra_m'), ped_lost_s=mean(g, 'ped_lost_s'),
                ped_sideways_m=mean(g, 'ped_dev')))
    return out


def per_cell(rows, robot='goal'):
    out = []
    for scenario in S.SCENARIOS:
        for env in S.FLOORS[scenario]:
            for reaction in S.REACTIONS:
                g = pick(rows, robot=robot, scenario=scenario, env=env, reaction=reaction)
                if not g:
                    continue
                row = dict(scenario=scenario, floor=env, walkers=reaction)
                for name in NAMES:
                    c = pick(g, controller=name)
                    if c:
                        row[f'{name}_touch_pct'] = 100 * mean(c, 'touch')
                out.append(row)
    return out


def paired_diff(rows, a, b, key, n_boot=2000):
    """Mean of a minus b over the same episodes, with a 95% bootstrap interval."""
    def index(name):
        return {(r['scenario'], r['env'], r['reaction'], r['robot'], r['seed']): float(r[key])
                for r in rows if r['controller'] == name}
    x, y = index(a), index(b)
    d = np.array([x[k] - y[k] for k in x if k in y])
    rng = np.random.default_rng(0)
    means = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def verdicts(rows):
    out = []
    goal = pick(rows, robot='goal')
    for name in CANDIDATES:
        app = pick(goal, scenario=APPROACH)
        d = {}
        for reaction in ('blind', 'full'):
            g = pick(app, reaction=reaction)
            d[reaction] = 100 * (mean(pick(g, controller=name), 'touch') - mean(pick(g, controller='today'), 'touch'))
        passers = pick(goal, scenario='passers')
        needless = 100 * (mean(pick(passers, controller=name), 'moved') - mean(pick(passers, controller='today'), 'moved'))
        full = pick(app, reaction='full')
        burden = mean(pick(full, controller=name), 'ped_extra_m') - mean(pick(full, controller='today'), 'ped_extra_m')
        reached = 100 * (mean(pick(app, controller=name), 'reached') - mean(pick(app, controller='today'), 'reached'))
        walls = 100 * (mean(pick(app, controller=name), 'wall_touch') - mean(pick(app, controller='today'), 'wall_touch'))
        worst, where = -1e9, ''
        for scenario in APPROACH:
            for env in S.FLOORS[scenario]:
                for reaction in S.REACTIONS:
                    g = pick(goal, scenario=scenario, env=env, reaction=reaction)
                    w = 100 * (mean(pick(g, controller=name), 'touch') - mean(pick(g, controller='today'), 'touch'))
                    if w > worst:
                        worst, where = w, f'{scenario}/{env}/{reaction}'
        ok = (d['blind'] <= -10, d['full'] <= -10, needless <= 15, burden <= 0.10,
              reached >= -5 and walls <= 2, worst <= 10)
        out.append(dict(
            controller=name,
            r1_touch_blind_vs_today=f"{d['blind']:+.1f} {'ok' if ok[0] else 'FAIL'}",
            r1_touch_full_vs_today=f"{d['full']:+.1f} {'ok' if ok[1] else 'FAIL'}",
            r2_needless_moves=f"{needless:+.1f} {'ok' if ok[2] else 'FAIL'}",
            r3_ped_extra_m=f"{burden:+.2f} {'ok' if ok[3] else 'FAIL'}",
            r4_goal_walls=f"{reached:+.1f}/{walls:+.1f} {'ok' if ok[4] else 'FAIL'}",
            r5_worst_cell=f"{worst:+.1f} {where} {'ok' if ok[5] else 'FAIL'}",
            worth_a_trial='yes' if all(ok) else 'NO'))
    return out


def ranking(rows):
    out = []
    for reaction in S.REACTIONS:
        g = pick(rows, robot='goal', scenario=APPROACH, reaction=reaction)
        order = sorted((n for n in NAMES if n != 'goal'), key=lambda n: mean(pick(g, controller=n), 'touch'))
        row = dict(walkers=reaction, fewest_touches_first=' < '.join(order))
        for name in CANDIDATES:
            m, lo, hi = paired_diff(g, name, 'today', 'touch')
            row[f'{name}_minus_today_pts'] = f'{100 * m:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]'
        out.append(row)
    return out


def passers_table(rows):
    out = []
    for reaction in S.REACTIONS:
        row = dict(walkers=reaction)
        for name in NAMES:
            g = pick(rows, robot='goal', scenario='passers', reaction=reaction, controller=name)
            row[f'{name}_robot_moved_pct'] = 100 * mean(g, 'moved')
            row[f'{name}_touch_pct'] = 100 * mean(g, 'touch')
        out.append(row)
    return out


# ── clips ──
COLOURS = dict(today=(80, 200, 80), radial360=(200, 200, 80), cone360=(0, 180, 255), orca360=(220, 90, 220))


def panel(traj, k, name, wall, title, size=360):
    import cv2
    img = np.full((size, size, 3), 30, np.uint8)
    scale = size / 6.5

    def px(x, y):                       # +x up, +y left
        return int(size / 2 - y * scale), int(size - 40 - (x + 0.8) * scale)
    if wall is not None:
        for w in (wall, -wall):
            cv2.line(img, px(-2, w), px(8, w), (150, 150, 150), 2)
    cv2.drawMarker(img, px(S.GOAL_X, 0), (100, 100, 100), cv2.MARKER_CROSS, 14, 2)
    j = min(k, len(traj) - 1)
    t, rx, ry, pxw, pyw = traj[j, :5]
    for col, idx in ((COLOURS[name], (1, 2)), ((255, 160, 0), (3, 4))):
        pts = [px(traj[i, idx[0]], traj[i, idx[1]]) for i in range(0, j + 1, 4) if np.isfinite(traj[i, idx[0]])]
        for a, b in zip(pts, pts[1:]):
            cv2.line(img, a, b, col, 1, cv2.LINE_AA)
    hx, hy = S.HALF
    cv2.rectangle(img, px(rx + hx, ry + hy), px(rx - hx, ry - hy), COLOURS[name], 2)
    touched = False
    if np.isfinite(pxw):
        cv2.circle(img, px(pxw, pyw), int(S.PERSON_R * scale), (255, 160, 0), -1, cv2.LINE_AA)
    for i in range(j + 1):
        if np.isfinite(traj[i, 3]) and S.rect_gap(traj[i, 3:5] - traj[i, 1:3])[0] <= S.PERSON_R:
            touched = True
            break
    cv2.putText(img, name, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOURS[name], 2, cv2.LINE_AA)
    if touched:
        cv2.putText(img, 'TOUCH', (size - 90, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 60, 255), 2, cv2.LINE_AA)
    cv2.putText(img, title, (8, size - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (210, 210, 210), 1, cv2.LINE_AA)
    return img


def clip(path, rows, cases, names=('today', 'radial360', 'cone360', 'orca360')):
    import cv2
    """Each case: (scenario, floor, walkers, controller) -> the first held-out episode of that
    cell where that controller touches (else the first).  Picked to show failures."""
    size = 360
    ff = subprocess.Popen(
        ['ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
         '-s', f'{size * 2}x{size * 2 + 24}', '-r', '10', '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
         '-movflags', '+faststart', str(path)], stdin=subprocess.PIPE)
    chosen = []
    for scenario, env, reaction, whose in cases:
        g = sorted(pick(rows, scenario=scenario, env=env, reaction=reaction, robot='goal',
                        controller=whose), key=lambda r: int(r['seed']))
        seed = int(next((r['seed'] for r in g if r['touch'] in (True, 'True')), g[0]['seed']))
        ep = S.make_episode(scenario, env, reaction, False, seed)
        trajs = {n: S.simulate(ep, next(c for c in S.CONTROLLERS if c.name == n), record=True,
                               noise_seed=S.seed_of('noise', scenario, env, False, seed))['traj']
                 for n in names}
        title = f'{scenario} / {env} / {reaction} walker / seed {seed}'
        for k in range(0, max(len(t) for t in trajs.values()), 2):
            p = [panel(trajs[n], k, n, ep.wall, f'{title}  t={k * S.DT:4.1f}s') for n in names]
            key = np.zeros((24, size * 2, 3), np.uint8)
            cv2.putText(key, 'blue disc = walker   square = robot   + = goal   grey = walls   '
                        'TOUCH = has touched so far', (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (210, 210, 210), 1, cv2.LINE_AA)
            ff.stdin.write(np.vstack([np.hstack(p[:2]), np.hstack(p[2:]), key]).tobytes())
        chosen.append(dict(scenario=scenario, floor=env, walkers=reaction, seed=seed, picked_for=whose))
    ff.stdin.close()
    ff.wait()
    return chosen


CLIP_CASES = (('head_on', 'open', 'blind', 'today'), ('head_on', 'open', 'partial', 'today'),
              ('cross90', 'open', 'partial', 'today'), ('head_on', 'corridor16', 'full', 'today'),
              ('overtake', 'corridor22', 'full', 'cone360'), ('passers', 'corridor22', 'full', 'cone360'))


def report(rows, design=False, sensitivity=()):
    tables = dict(rules=verdicts(rows), ranking=ranking(rows), summary=summary(rows),
                  parked=summary(rows, robot='parked', scenarios=S.PARKED), passers=passers_table(rows),
                  per_cell=per_cell(rows), per_cell_parked=per_cell(rows, 'parked'))
    if design:
        for name in ('rules', 'ranking', 'summary', 'parked', 'passers', 'per_cell'):
            print(f'\n== {name}')
            keys = list(dict.fromkeys(k for r in tables[name] for k in r))
            print(' | '.join(keys))
            for r in tables[name]:
                print(' | '.join(f'{v:.2f}' if isinstance(v, float) else str(v) for v in (r.get(k, '') for k in keys)))
        return None
    rep = rr.RunReport('scenario_sim', dataset='scripted encounters, seeds 1000-1199',
                       model='social-force pedestrian')
    for name, t in tables.items():
        rep.write_table(name, t)
    if sensitivity:
        rep.write_table('sensitivity', sensitivity)
    with gzip.open(rep.dir / 'episodes.csv.gz', 'wt', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)

    def draw(ax):
        width = 0.2
        for i, name in enumerate(n for n in NAMES if n != 'goal'):
            vals = [100 * mean(pick(rows, robot='goal', scenario=APPROACH, reaction=r, controller=name), 'touch')
                    for r in S.REACTIONS]
            ax.bar([x + i * width for x in range(len(S.REACTIONS))], vals, width, label=name)
        ax.set_xticks([x + 1.5 * width for x in range(len(S.REACTIONS))], S.REACTIONS)
        ax.set_ylabel('encounters with a touch (%)')
        ax.set_xlabel('how strongly the walker reacts')
        ax.legend()
    rep.save_plot('touch_by_reaction', draw)
    chosen = clip(rep.dir / 'encounters.mp4', rows, CLIP_CASES)
    rep.write_table('clip_cases', chosen)
    rep.finish(rule='notes/plans/reacting_pedestrians_2026-12-13.md', episodes=len(rows))
    print(rep.dir)
    for name in ('rules', 'ranking'):
        print((rep.dir / f'{name}.md').read_text())
    return rep.dir
