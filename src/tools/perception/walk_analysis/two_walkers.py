"""Two walkers, one parked robot: split the Livox candidates into two paths and say which ear each one is.

    WALK_DATA=<day folder> WALK_OUT=<day folder>/analysis-pairs python3 .../two_walkers.py [run ...]

1. Moving tracklets (walker.tracklets) are cut wherever two of them come within NEAR m: who is who after
   a meeting is decided again, not carried through it.
2. Each piece is scored against each ear's cue stream (pair_cues log): standing or walking when told to,
   and the signed heading change after a turn cue.
3. A beam search gives every piece an ear or nobody, with no overlap within an ear and reachable,
   preferably continuous, successive pieces.
Runs need artifacts/pair_cues/*-<run>.ndjson.  The settings below were set before the overlay test
(two_walkers_check.py) and the real runs, and have not been changed since.
"""
import glob, json, math, sys
import common as C
import numpy as np
import walker as W, events as E

NEAR = 1.0            # m: closer than this, the pieces are cut and the frames dropped
MIN_PIECE = 1.0       # s
REACT = 1.2           # s from a cue to its effect on standing / walking
TURN_BEFORE, TURN_AFTER = (-1.0, 0.2), (2.0, 3.2)
EARS = ('left', 'right')
ASSIGNED_PER_S = 0.05  # walkers are there all the time
BEAM = 3000


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def moving_tracklets(T, P, spots):
    out = []
    for tr in W.tracklets(T, P, spots):
        a = np.array([r[1:4] for r in tr])
        if len(tr) >= 5 and np.hypot(*np.ptp(a[:, :2], 0)) > .8 and np.median(a[:, 2]) >= .3:
            out.append(tr)
    return out


def pieces(trs):
    """Cut tracklets where another moving tracklet is within NEAR."""
    at = {}
    for i, tr in enumerate(trs):
        for r in tr:
            at.setdefault(r[4], []).append((i, r[1], r[2]))
    out = []
    for i, tr in enumerate(trs):
        cur = []
        for r in tr:
            if any(j != i and math.hypot(x - r[1], y - r[2]) < NEAR for j, x, y in at[r[4]]):
                if cur:
                    out.append(cur)
                cur = []
            else:
                cur.append(r)
        if cur:
            out.append(cur)
    return sorted((p for p in out if p[-1][0] - p[0][0] >= MIN_PIECE), key=lambda p: p[0][0])


def grid(piece):
    """10 Hz times, positions and speed of one piece (odom)."""
    t = np.array([r[0] for r in piece])
    g = np.arange(t[0], t[-1], 0.1)
    p = np.column_stack([np.interp(g, t, [r[i] for r in piece]) for i in (1, 2)])
    return g, p, E.speed(p)


def cue_score(piece, cues):
    """Log likelihood ratio: this piece follows this cue stream, against moving independently of it."""
    g, p, v = grid(piece)
    cues = sorted(cues, key=lambda c: c['stamp'])
    score = 0.0
    for n, c in enumerate(cues):
        end = cues[n + 1]['stamp'] if n + 1 < len(cues) else c['stamp'] + 4.0
        word, t = c['cue'], c['stamp']
        if word in ('get ready', 'finished', 'move naturally'):
            continue
        stand = word == 'stop'
        m = (g >= t + REACT) & (g < end + 0.3) & ~np.isnan(v)
        if m.any():
            still, going = np.sum(v[m] < 0.25), np.sum(v[m] > 0.5)
            hit, miss = (still, going) if stand else (going, still)
            right, base = 0.85, (0.2 if stand else 0.8)       # share of time standing is about 0.2
            score += 0.2 * (hit * math.log(right / base) + miss * math.log((1 - right) / (1 - base)))
        if word.startswith('turn') or word.startswith('keep'):
            seg = []
            for lo, hi in (TURN_BEFORE, TURN_AFTER):
                if g[0] > t + lo or g[-1] < t + hi:
                    break
                d = p[np.searchsorted(g, t + hi) - 1] - p[np.searchsorted(g, t + lo)]
                if np.hypot(*d) < 0.4:
                    break
                seg.append(math.atan2(d[1], d[0]))
            if len(seg) < 2:
                continue
            turn = wrap(seg[1] - seg[0])                      # + is to the walker's left
            if word == 'turn left':
                ok, base = abs(wrap(turn - math.pi / 2)) < math.radians(45), 0.2
            elif word == 'turn right':
                ok, base = abs(wrap(turn + math.pi / 2)) < math.radians(45), 0.2
            elif word == 'turn around':
                ok, base = abs(turn) > math.radians(135), 0.2
            else:
                ok, base = abs(turn) < math.radians(30), 0.5
            score += math.log(0.8 / base) if ok else math.log(0.2 / (1 - base))
    return score


def link(a, b):
    """Score for piece b following piece a on the same walker; None if it cannot be reached."""
    gap = b[0][0] - a[-1][0]
    if gap < 0:
        return None
    d = math.hypot(b[0][1] - a[-1][1], b[0][2] - a[-1][2])
    if d > 1.0 + 2.2 * gap:
        return None
    if gap > 4.0:
        return 0.0
    ref = a[-6] if len(a) > 5 else a[0]
    dt = max(a[-1][0] - ref[0], 0.1)
    px = a[-1][1] + (a[-1][1] - ref[1]) / dt * min(gap, 1.0)
    py = a[-1][2] + (a[-1][2] - ref[2]) / dt * min(gap, 1.0)
    z = math.hypot(b[0][1] - px, b[0][2] - py) / (0.4 + 0.6 * gap)
    return 2.0 - 0.5 * z * z


def assign(ps, cues):
    """-> label per piece (0 left, 1 right, None) and the cue scores (n, 2)."""
    S = np.array([[cue_score(p, cues[e]) for e in EARS] for p in ps]).reshape(len(ps), 2)
    beam = [(0.0, (None, None), ())]                       # score, last piece per ear, labels
    for i, p in enumerate(ps):
        nxt = []
        for score, last, labels in beam:
            nxt.append((score, last, labels + (None,)))
            for e in (0, 1):
                bonus = 0.0 if last[e] is None else link(ps[last[e]], p)
                if bonus is None:
                    continue
                add = S[i, e] + bonus + ASSIGNED_PER_S * (p[-1][0] - p[0][0])
                new = (i, last[1]) if e == 0 else (last[0], i)
                nxt.append((score + add, new, labels + (e,)))
        nxt.sort(key=lambda s: -s[0])
        beam = nxt[:BEAM]
    return list(beam[0][2]), S


def paths(T, P, o, spots, cues):
    """-> odom positions (2, frames, 2) per ear, NaN where unknown; pieces, labels, scores."""
    ps = pieces(moving_tracklets(T, P, spots))
    labels, S = assign(ps, cues)
    xy = np.full((2, len(T), 2), np.nan)
    for p, e in zip(ps, labels):
        if e is not None:
            for r in p:
                xy[e, r[4]] = r[1:3]
    return xy, ps, labels, S


def pair_cues(run):
    f = sorted(glob.glob(f'artifacts/pair_cues/*-{run}.ndjson'))
    if not f:
        raise FileNotFoundError(f'no per-ear cue log for {run}')
    rows = [json.loads(x) for x in open(f[-1])]
    return {e: [r for r in rows if r['ear'] == e] for e in EARS}


def two(run, only=None):
    """only: cue words to score with (None: all)."""
    L, T, P, o, th = W.load_far(run)
    spots = W.static_spots(P)
    cues = pair_cues(run)
    if only:
        cues = {e: [c for c in cues[e] if c['cue'] in only] for e in EARS}
    xy, ps, labels, S = paths(T, P, o, spots, cues)
    R = C.rot(th)
    return dict(L=L, T=T, o=o, th=th, xy=(xy - o) @ R, spots=(spots - o) @ R if len(spots) else spots,
                pieces=ps, labels=labels, scores=S)


def turn_check(run, w, cues, kinds):
    """Share of the named cues each path obeyed; rows are paths, columns the ear whose cues are tested."""
    table = {}
    for a, name in enumerate(EARS):
        for b, ear in enumerate(EARS):
            hit = n = 0
            for c in cues[ear]:
                if c['cue'] not in kinds:
                    continue
                m = (w['T'] >= c['stamp'] - 1.2) & (w['T'] <= c['stamp'] + 3.4) & ~np.isnan(w['xy'][a, :, 0])
                if m.sum() < 40:
                    continue
                t, p = w['T'][m] - c['stamp'], w['xy'][a, m]
                seg = []
                for lo, hi in (TURN_BEFORE, TURN_AFTER):
                    s = (t >= lo) & (t <= hi)
                    if s.sum() < 5:
                        break
                    d = p[s][-1] - p[s][0]
                    if np.hypot(*d) < 0.4:
                        break
                    seg.append(math.atan2(d[1], d[0]))
                if len(seg) < 2:
                    continue
                turn = wrap(seg[1] - seg[0])
                want = math.pi / 2 if c['cue'] == 'turn left' else -math.pi / 2
                n += 1
                hit += abs(wrap(turn - want)) < math.radians(45)
            table[name, ear] = (hit, n)
    return table


def main():
    runs = sys.argv[1:] or [r for r in C.ALL_RUNS if glob.glob(f'artifacts/pair_cues/*-{r}.ndjson')]
    for run in runs:
        w, cues = two(run), pair_cues(run)
        both = ~np.isnan(w['xy'][:, :, 0])
        gap = np.hypot(*(w['xy'][0] - w['xy'][1]).T)
        dur = [p[-1][0] - p[0][0] for p in w['pieces']]
        margin = [abs(s[0] - s[1]) for s, lab in zip(w['scores'], w['labels']) if lab is not None]
        secs = [d for d, lab in zip(dur, w['labels']) if lab is not None]
        print(f"\n== {run}: {len(w['pieces'])} pieces ({sum(lab is None for lab in w['labels'])} given to nobody)")
        print(f"  path known: left {100 * both[0].mean():.0f}%  right {100 * both[1].mean():.0f}%  both {100 * both.all(0).mean():.0f}% of frames")
        print(f"  closest while both known {np.nanmin(gap):.2f} m; under 2 m in {100 * np.mean(gap[both.all(0)] < 2):.0f}% of those frames")
        weak = sum(d for d, m in zip(secs, margin) if m < 3)
        print(f"  assigned time whose own cues barely separate the ears (score difference < 3): {100 * weak / sum(secs):.0f}%")
        for p, s, lab in zip(w['pieces'], w['scores'], w['labels']):
            t0 = w['T'][0]
            print(f"    {p[0][0] - t0:6.1f}-{p[-1][0] - t0:6.1f} s  cue score left {s[0]:+7.1f} right {s[1]:+7.1f}  -> {'nobody' if lab is None else EARS[lab]}")
        tab = turn_check(run, w, cues, ('turn left', 'turn right'))
        print('  left/right turn cues obeyed, path (row) against ear (column):')
        for name in EARS:
            print(f"    path {name:5}  " + '  '.join(f"{e} cues {tab[name, e][0]}/{tab[name, e][1]}" for e in EARS))
        held = two(run, only=('walk', 'stop'))               # the turn cues are then unseen evidence
        tab = turn_check(run, held, cues, ('turn left', 'turn right'))
        known = ~np.isnan(w['xy'][:, :, 0]) & ~np.isnan(held['xy'][:, :, 0])
        same = np.all(np.abs(np.nan_to_num(w['xy']) - np.nan_to_num(held['xy'])) < 0.01, axis=2)
        print(f'  assigned from walk/stop cues only (agrees with the full assignment on {100 * same[known].mean():.0f}% of frames known to both):')
        for name in EARS:
            print(f"    path {name:5}  " + '  '.join(f"{e} turn cues {tab[name, e][0]}/{tab[name, e][1]}" for e in EARS))
        np.savez(C.OUT + f'two_{run}.npz', T=w['T'], xy=w['xy'])


if __name__ == '__main__':
    main()
