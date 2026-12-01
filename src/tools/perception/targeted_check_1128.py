#!/usr/bin/env python3
"""Targeted 2-min verification of:
  1. veto_k in (5, 10, 15, 20, 30) at veto_th=0.15 and 0.25 on 55 real runs + 57 linger episodes.
  2. Best Exp D tracker params (gap=0.60, own=1.80, rev=6.0) vs baseline on both 55 real runs & linger episodes.
"""
import pathlib
import sys
import time
import math
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
_SRC = _HERE.parents[1]
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_SRC))
sys.path.insert(0, str(_SRC / 'yahboomcar_bringup'))

import overnight_tracker_bench as otb  # noqa: E402
import crowd_synth_check as csc  # noqa: E402
import lidar_person_tracker as lpt  # noqa: E402
import pointnet_numpy as pnn  # noqa: E402
from yahboomcar_bringup import cluster_features as cf  # noqa: E402
from yahboomcar_bringup import person_candidates as pc  # noqa: E402


def _build_linger_episodes():
    empty_runs = [
        'artifacts/person-lidar-2026-11-22/seeded-empty-r1',
        'artifacts/person-lidar-2026-11-22/seededlive-empty-r1',
        'artifacts/person-lidar-2026-11-20/empty-r1',
    ]
    seqs = []
    ep_len = int((csc.STAND_S + 4.0 / csc.WALK_SPEED + lpt.LONG_HOLD_S + 5.0) / 0.1)
    for er in empty_runs:
        p = pathlib.Path(er)
        if not p.exists():
            continue
        fr = csc.sp.load_frames(str(p), 1)
        for s in range(0, max(1, len(fr) - ep_len), max(1, (len(fr) - ep_len) // 10)):
            if s + ep_len <= len(fr):
                seqs.append(fr[s:s + ep_len])
    rng = np.random.default_rng(7)
    episodes = []
    for k in range(60):
        frames_ep = seqs[int(rng.integers(len(seqs)))]
        xyz0 = frames_ep[0][0]
        occupied, open_bearing = csc.sp.frame_context(xyz0, rng)
        furn = ()
        if k % 2 == 0:
            spots = csc.real_desk_spots(xyz0, rng)
            if not spots:
                continue
            sx, sy = spots[int(rng.integers(len(spots)))]
        else:
            got = None
            for _ in range(10):
                got = csc.sp.sample_furniture_scene(rng, 'stand_furn', occupied, np.zeros((0, 2)), open_bearing, abut=True)
                if got and got[2].get('furn') == 'desk' and not got[2].get('occluding'):
                    break
                got = None
            if not got:
                continue
            sx, sy, furn = got[0][0]['x'], got[0][0]['y'], got[1]
        best = None
        for _ in range(12):
            hd = rng.uniform(-math.pi, math.pi)
            ok = sum(not csc._blocked(xyz0, (sx + d * math.cos(hd), sy + d * math.sin(hd))) for d in np.arange(0.5, 4.0, 0.5))
            if best is None or ok > best[0]:
                best = (ok, hd)
        hd = best[1]
        person = csc.sp.sample_person(rng, sx, sy, hd, 0.0)
        bias = rng.uniform(0.2, 0.6)
        episodes.append((frames_ep, sx, sy, hd, person, furn, bias, k))
    return episodes


_EPISODES = None
_PN_PATH = None


def _eval_linger_one(ep_idx_and_cfgs):
    ep_idx, cfgs = ep_idx_and_cfgs
    frames_ep, sx, sy, hd, person, furn, bias, ep_seed = _EPISODES[ep_idx]
    pn = pnn.PointNet96Numpy(_PN_PATH)

    # Pre-simulate sensor point clouds & candidates once per episode (identical across tracker configs!)
    prng = np.random.default_rng(ep_seed + 7)
    walk_end = csc.STAND_S + 4.0 / csc.WALK_SPEED
    pre = []
    for i, (xyz, tsec, _) in enumerate(frames_ep):
        now = 1000.0 + i * 0.1
        t = i * 0.1
        if t < csc.STAND_S:
            p = dict(person, x=sx, y=sy, speed=0.0, vx=0.0, vy=0.0)
        elif t < walk_end:
            d = (t - csc.STAND_S) * csc.WALK_SPEED
            p = dict(person, x=sx + d * math.cos(hd), y=sy + d * math.sin(hd),
                     speed=csc.WALK_SPEED, vx=csc.WALK_SPEED * math.cos(hd),
                     vy=csc.WALK_SPEED * math.sin(hd), yaw=hd)
        else:
            p = None
        ppl = [p] if p else []
        pts, _ = csc.sp.insert(xyz, tsec, ppl, prng, furniture=furn)
        wx, wy, z = pts.T
        cands = pc.extract(wx, wy, z, origin=(0.0, 0.0), peaks=True)
        cam_sees = p is not None and t < csc.STAND_S
        camera = []
        if cam_sees:
            rr = math.hypot(p['x'], p['y']) + bias + prng.normal(0, 0.1)
            b = math.atan2(p['y'], p['x']) + prng.normal(0, 0.01)
            camera = [dict(id='c1', state_stamp_s=now, obs_age_s=0.0,
                           odom_x=rr * math.cos(b), odom_y=rr * math.sin(b),
                           odom_vx=0.0, odom_vy=0.0, measured=True)]
        cd = [dict(zip(otb.FIELDS, map(float, r))) for r in cands]
        if len(cd):
            pts_b = np.zeros((len(cd), 96, 4), dtype=np.float32)
            for j, c_row in enumerate(cd):
                c9 = [c_row['x'], c_row['y'], c_row['x_lo'], c_row['x_hi'], c_row['y_lo'], c_row['y_hi'], c_row['z_lo'], c_row['z_hi'], c_row['n']]
                m = cf.crop(wx, wy, z, c9)
                pts_b[j] = pnn.sample_cand_pts(wx, wy, z, m, c_row['x'], c_row['y'], 0.0, 0.0)
            ps = pn.predict_proba(pts_b)
            for j, c_row in enumerate(cd):
                c_row['_pn'] = float(ps[j])
        pre.append((now, t, p, wx, wy, z, cands, cd, camera))

    res_by_cfg = {}
    for cname, cfg in cfgs:
        orig = (lpt.LIDAR_GAP_S, lpt.OWNED_BIRTH_M, lpt.REVIVE_S)
        lpt.LIDAR_GAP_S = cfg['gap']
        lpt.OWNED_BIRTH_M = cfg['own']
        lpt.REVIVE_S = cfg['rev']
        try:
            trk = lpt.LidarPersonTracker()
            ema_by_tid = {}
            seeds_prev = None
            log = []
            for now, t, p, wx, wy, z, cands, cd_base, camera in pre:
                cd = [dict(x) for x in cd_base]
                if seeds_prev is not None and len(seeds_prev):
                    seeded = pc.seeded_candidates(wx, wy, z, seeds_prev, (0.0, 0.0), existing=cands)
                    if len(seeded):
                        pts_s = np.zeros((len(seeded), 96, 4), dtype=np.float32)
                        for j, r in enumerate(seeded):
                            m = cf.crop(wx, wy, z, r)
                            pts_s[j] = pnn.sample_cand_pts(wx, wy, z, m, float(r[0]), float(r[1]), 0.0, 0.0)
                        ps_s = pn.predict_proba(pts_s)
                        cd = lpt.merge_seeded(cd, seeded, pc.FIELDS, now, now)
                        for c_row in cd[len(cd_base):]:
                            # match nearest seeded
                            d_s = [math.hypot(c_row['x'] - float(r[0]), c_row['y'] - float(r[1])) for r in seeded]
                            c_row['_pn'] = float(ps_s[int(np.argmin(d_s))])
                res = trk.update(now, cd, camera, 0.0, origin=(0.0, 0.0))
                vth = cfg['veto_th']
                vk = cfg['veto_k']
                if vth is not None:
                    kept = []
                    for tk in trk.tracks:
                        bp, bd = None, 0.35
                        for c_row in cd:
                            d = math.hypot(c_row['x'] - tk.x, c_row['y'] - tk.y)
                            if d < bd:
                                bd, bp = d, c_row.get('_pn', 0.5)
                        ema, strk = ema_by_tid.get(tk.id, (0.7, 0))
                        if bp is not None:
                            ema = 0.35 * bp + 0.65 * ema
                            strk = (strk + 1) if (now - tk.last_camera > lpt.HOLD_S and ema < vth) else 0
                        ema_by_tid[tk.id] = (ema, strk)
                        if now - tk.last_camera > lpt.HOLD_S and strk >= vk:
                            continue
                        kept.append(tk)
                    if len(kept) != len(trk.tracks):
                        trk.tracks = kept
                        res = [trk._result(tk, now) for tk in trk.tracks]
                anchors = lpt.LidarPersonTracker._anchors(camera, now, 0.0)
                seeds = [(a_['x'], a_['y']) for a_ in anchors]
                for tk in trk.tracks:
                    if tk.hits >= lpt.CONFIRM_HITS and all(math.hypot(tk.x - u, tk.y - v) >= csc.TRACK_SEED_DEDUP_M for u, v in seeds):
                        seeds.append((tk.x, tk.y))
                seeds_prev = np.array(seeds).reshape(-1, 2)
                gone = p is None or math.hypot(p['x'] - sx, p['y'] - sy) > 1.0
                at_spot = [r_ for r_ in res if r_['confirmed'] and math.hypot(r_['odom_x'] - sx, r_['odom_y'] - sy) < csc.LINGER_M]
                log.append((t, gone, len(at_spot), len([r_ for r_ in res if r_['confirmed']])))
            t_gone = next((t for t, g, _, _ in log if g), None)
            last_at = max((t for t, g, k, _ in log if g and k), default=None)
            had = any(k for t, g, k, _ in log if not g)
            last_conf = max((t for t, _, _, c in log if c), default=0.0)
            linger_s = 0.0 if (last_at is None or t_gone is None) else (last_at - t_gone)
            outlived_s = last_conf - csc.STAND_S
            res_by_cfg[cname] = (had, linger_s > 3.0, outlived_s > (4.0 / csc.WALK_SPEED + 2.0))
        finally:
            lpt.LIDAR_GAP_S, lpt.OWNED_BIRTH_M, lpt.REVIVE_S = orig
    return res_by_cfg


_ALL_RUNS = None


def _eval_real_worker(item):
    cname, cfg = item
    r = otb.eval_config(
        _ALL_RUNS,
        veto_th=cfg['veto_th'],
        veto_k=cfg['veto_k'],
        lidar_gap_s=cfg['gap'],
        owned_birth_m=cfg['own'],
        revive_s=cfg['rev'],
    )
    return cname, r


def main():
    t0 = time.time()
    pn_npz = 'artifacts/overnight-livox-2026-11-27/out_run1_v2/pointnet96_deploy.npz'
    hgb_1121 = 'artifacts/lidar-person-classifier-2026-11-01/model_base_1121.joblib'
    hgb_55 = 'artifacts/overnight-livox-2026-11-28/hgb_55runs_local.joblib'

    cfgs = [
        ('base_default', dict(gap=0.40, own=1.50, rev=4.0, veto_th=None, veto_k=5)),
        ('sweep_top',    dict(gap=0.60, own=1.80, rev=6.0, veto_th=None, veto_k=5)),
        ('base_vk5_015', dict(gap=0.40, own=1.50, rev=4.0, veto_th=0.15, veto_k=5)),
        ('base_vk10_015',dict(gap=0.40, own=1.50, rev=4.0, veto_th=0.15, veto_k=10)),
        ('base_vk15_015',dict(gap=0.40, own=1.50, rev=4.0, veto_th=0.15, veto_k=15)),
        ('base_vk20_015',dict(gap=0.40, own=1.50, rev=4.0, veto_th=0.15, veto_k=20)),
        ('base_vk30_015',dict(gap=0.40, own=1.50, rev=4.0, veto_th=0.15, veto_k=30)),
        ('base_vk15_025',dict(gap=0.40, own=1.50, rev=4.0, veto_th=0.25, veto_k=15)),
        ('base_vk20_025',dict(gap=0.40, own=1.50, rev=4.0, veto_th=0.25, veto_k=20)),
        ('top_vk15_015', dict(gap=0.60, own=1.80, rev=6.0, veto_th=0.15, veto_k=15)),
        ('top_vk20_015', dict(gap=0.60, own=1.80, rev=6.0, veto_th=0.15, veto_k=20)),
    ]

    # 1. Cache 55 real runs in parallel
    runs = sorted(pathlib.Path('artifacts').glob('person-lidar-*/*'))
    valid = [
        str(r) for r in runs
        if (r / 'bag' / 'bag_0.db3').exists()
        and (r / 'lidar_persons.ndjson').exists()
        and r.name not in otb.EXCLUDE_RUNS
    ]
    print(f'[target] Caching {len(valid)} runs (20 workers)...', flush=True)
    work = partial(otb.cache_one_run, pn_npz_path=pn_npz, hgb_1121_path=hgb_1121, hgb_55_path=hgb_55)
    all_runs = {}
    with ProcessPoolExecutor(max_workers=20) as ex:
        for res in ex.map(work, valid):
            if res is not None:
                all_runs[res[0]] = res[1]
    print(f'[target] Cached {len(all_runs)} runs in {time.time()-t0:.1f}s', flush=True)

    global _ALL_RUNS
    _ALL_RUNS = all_runs
    with ProcessPoolExecutor(max_workers=11) as ex:
        real_res = dict(ex.map(_eval_real_worker, cfgs))
    print(f'[target] Real 55-run evals done in {time.time()-t0:.1f}s', flush=True)

    # 2. Linger episodes in parallel
    global _EPISODES, _PN_PATH
    _EPISODES = _build_linger_episodes()
    _PN_PATH = pn_npz
    print(f'[target] Running {len(_EPISODES)} linger episodes x {len(cfgs)} configs (20 workers)...', flush=True)
    with ProcessPoolExecutor(max_workers=20) as ex:
        ep_outs = list(ex.map(_eval_linger_one, [(i, cfgs) for i in range(len(_EPISODES))]))

    linger_agg = {}
    for cname, _ in cfgs:
        tr = sum(1 for o in ep_outs if o[cname][0])
        lg3 = sum(1 for o in ep_outs if o[cname][0] and o[cname][1])
        out2 = sum(1 for o in ep_outs if o[cname][0] and o[cname][2])
        linger_agg[cname] = (len(ep_outs), tr, lg3, out2)

    lines = ['=== Targeted Check: veto_k sweep & sweep_top on 55 Real Runs + Linger Episodes ===']
    for cname, _ in cfgs:
        r = real_res[cname]
        n_ep, tr_n, lg3, out2 = linger_agg[cname]
        lines.append(
            f'  {cname:14s} | comb={r["comb_pct"]:.2f}% crowd={r["crowd_pct"]:.2f}%(ids={r["crowd_ids"]:2d},lost={r["crowd_lost"]:3d}) '
            f'yard={r["yard_pct"]:.2f}% seat={r["seat_pct"]:.2f}% totIDs={r["tot_ids"]:3d} drops={r["veto_drops"]:2d} emp={r["emp_ids"]} '
            f'| linger(tr={tr_n}/{n_ep} >3s={lg3} outlived>2s={out2})'
        )
    lines.append(f'Elapsed: {time.time()-t0:.1f}s')
    txt = '\n'.join(lines) + '\n'
    print(txt, flush=True)
    out_p = pathlib.Path('artifacts/overnight-livox-2026-11-28/targeted_check_1128.txt')
    out_p.write_text(txt)


if __name__ == '__main__':
    main()
