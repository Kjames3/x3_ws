#!/usr/bin/env python3
"""Overnight 55-run LidarPersonTracker + PointNet-96/EMA benchmark & hyperparameter sweep.

Evaluates:
  A. Live-candidate empty-run false positives: model_base_1121 vs hgb_55runs vs PointNet-96 vs EMA.
  B. Classifier-gated 30s hold / linger veto across 55 real runs + 115 synthetic desk-vacate episodes.
  C. Lidar-only track births (>4 m / blind zones) across threshold & persistence gates.
  D. LidarPersonTracker association/timing parameter sweep (GATE_M, RIVAL_MARGIN_M, LIDAR_GAP_S, etc.).
"""
import argparse
import bisect
import itertools
import json
import math
import pathlib
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import joblib
import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
_SRC = _HERE.parents[1]
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_SRC))
sys.path.insert(0, str(_SRC / 'yahboomcar_bringup'))

import lidar_person_dataset as lpd  # noqa: E402
import lidar_person_replay as lpr  # noqa: E402
import lidar_person_tracker as lpt  # noqa: E402
import pointnet_numpy as pnn  # noqa: E402
import crowd_synth_check as csc  # noqa: E402
from yahboomcar_bringup import cluster_features as cf  # noqa: E402
from yahboomcar_bringup import person_candidates as pc  # noqa: E402

EXCLUDE_RUNS = {'trial', 'trial-lab', 'trial-lab2', 'apt-desk2-trial', 'apt-smoke-r1', 'bias-check-r1'}
EMPTY_RUNS = {'empty-r1', 'yard-empty-r1', 'seeded-empty-r1', 'seededlive-empty-r1', 'seeded-couch-empty-r1'}
CROWD_RUNS = {'busy-r1', 'busy-r2', 'group-r1', 'crowd-r1', 'crowd-r2', 'crowd-r3', 'crowd-r4'}
YARD_RUNS = {'yard-circle-r1', 'yard-stand-r1', 'yard-startstop-r1', 'yard-walkby-r1'}
SEATED_SUBSTRS = ('seated', 'desk', 'furniture-r1', 'goal-on-r4', 'side-sit')
FIELDS = ['x', 'y', 'x_lo', 'x_hi', 'y_lo', 'y_hi', 'z_lo', 'z_hi', 'n']


def is_seated(rname):
    return any(s in rname for s in SEATED_SUBSTRS)


def cache_one_run(run_dir_str, pn_npz_path, hgb_1121_path, hgb_55_path):
    """Align lidar_persons.ndjson frames with bag Livox frames and score every candidate."""
    run_dir = pathlib.Path(run_dir_str)
    rname = run_dir.name
    pn = pnn.PointNet96Numpy(pn_npz_path)
    m_1121 = joblib.load(hgb_1121_path)['model']
    m_55 = joblib.load(hgb_55_path)['model']
    _, _, lz = lpd.livox_xyz_for(run_dir)
    sensor_cfg = {'sensor_z': lz, 'fov_top_tan': 1.28, 'fov_bottom_tan': 0.1317}

    recs = [json.loads(l) for l in open(run_dir / 'lidar_persons.ndjson') if l.strip()]
    if not recs:
        return None
    # Load bag poses and lidar frame index
    frames = []
    frame_stamps = []
    for f in lpd.iter_frames(run_dir):
        frames.append(f)
        frame_stamps.append(f['end'])

    origin_at = lpr.bag_origin(run_dir / 'lidar_persons.ndjson')
    cached_frames = []
    all_pts = []
    all_feats = []
    counts = []
    for rec in recs:
        stamp = float(rec['stamp'])
        names = rec.get('fields') or FIELDS
        cands_raw = rec.get('candidates') or []
        origin = origin_at(stamp) if origin_at is not None else None

        bi = bisect.bisect_left(frame_stamps, stamp)
        near = [k for k in (bi - 1, bi) if 0 <= k < len(frame_stamps) and abs(frame_stamps[k] - stamp) < 0.06]
        bf = frames[min(near, key=lambda k: abs(frame_stamps[k] - stamp))] if near else None

        n_c = 0
        if len(cands_raw) and bf is not None:
            wx, wy, z = bf['wx'], bf['wy'], bf['z']
            ox, oy = bf['ox'], bf['oy']
            pts_batch = np.zeros((len(cands_raw), 96, 4), dtype=np.float32)
            feat_batch = np.zeros((len(cands_raw), len(cf.NAMES)), dtype=np.float32)
            for j, row in enumerate(cands_raw):
                d = dict(zip(names, row))
                cand9 = [d['x'], d['y'], d['x_lo'], d['x_hi'], d['y_lo'], d['y_hi'], d['z_lo'], d['z_hi'], d['n']]
                m = cf.crop(wx, wy, z, cand9)
                pts_batch[j] = pnn.sample_cand_pts(wx, wy, z, m, d['x'], d['y'], ox, oy, n_pts=96, rng=None)
                feat_batch[j] = cf.features(wx[m], wy[m], z[m], origin=(ox, oy), sensor=sensor_cfg)
            all_pts.append(pts_batch)
            all_feats.append(feat_batch)
            n_c = len(cands_raw)
        counts.append(n_c)
        cached_frames.append(dict(
            stamp=stamp,
            names=names,
            candidates=cands_raw,
            camera=rec.get('camera') or [],
            packet_age=rec.get('packet_age'),
            seeded=rec.get('seeded'),
            side=rec.get('side'),
            side_fields=rec.get('side_fields'),
            side_stamp=rec.get('side_stamp'),
            origin=origin,
            p_pn=np.zeros(len(cands_raw), dtype=np.float32),
            p_1121=np.zeros(len(cands_raw), dtype=np.float32),
            p_55=np.zeros(len(cands_raw), dtype=np.float32),
        ))

    if all_pts:
        pts_cat = np.vstack(all_pts)
        feat_cat = np.vstack(all_feats)
        p_pn_all = pn.predict_proba(pts_cat)
        p_1121_all = m_1121.predict_proba(feat_cat)[:, 1].astype(np.float32)
        p_55_all = m_55.predict_proba(feat_cat)[:, 1].astype(np.float32)
        off = 0
        for cf_rec, n_c in zip(cached_frames, counts):
            if n_c > 0:
                cf_rec['p_pn'] = p_pn_all[off:off + n_c]
                cf_rec['p_1121'] = p_1121_all[off:off + n_c]
                cf_rec['p_55'] = p_55_all[off:off + n_c]
                off += n_c
    return rname, cached_frames


def replay_with_options(
    frames,
    hold_s=lpt.HOLD_S,
    long_hold_s=lpt.LONG_HOLD_S,
    veto_th=None,
    veto_k=5,
    ema_alpha=0.35,
    birth_th=None,
    birth_k=4,
    birth_min_z=1.10,
    birth_min_disp=0.12,
    gate_m=lpt.GATE_M,
    rival_margin_m=lpt.RIVAL_MARGIN_M,
    lidar_gap_s=lpt.LIDAR_GAP_S,
    owned_birth_m=lpt.OWNED_BIRTH_M,
    revive_s=lpt.REVIVE_S,
    revive_m=lpt.REVIVE_M,
):
    """Run LidarPersonTracker with optional classifier veto, lidar-only births, and tuned gates."""
    # Temporarily patch module constants for sweep
    orig = (lpt.GATE_M, lpt.RIVAL_MARGIN_M, lpt.LIDAR_GAP_S, lpt.OWNED_BIRTH_M, lpt.REVIVE_S, lpt.REVIVE_M)
    lpt.GATE_M = gate_m
    lpt.RIVAL_MARGIN_M = rival_margin_m
    lpt.LIDAR_GAP_S = lidar_gap_s
    lpt.OWNED_BIRTH_M = owned_birth_m
    lpt.REVIVE_S = revive_s
    lpt.REVIVE_M = revive_m
    try:
        tr = lpt.LidarPersonTracker(hold_s=hold_s, long_hold_s=long_hold_s)
        seeded_cache = None
        ema_by_tid = {}       # tid -> (ema_p, low_streak)
        cand_streaks = []     # list of dict(x, y, x0, y0, ema, hits, last_t) for lidar-only births
        n_frames = cam_frames = comb_frames = lidar_only_frames = 0
        cam_ids, lidar_ids = set(), set()
        veto_drops = 0
        lidar_births = 0

        for rec in frames:
            now = rec['stamp']
            names = rec['names']
            cands = [dict(zip(names, row)) for row in rec['candidates']]
            p_pn = rec['p_pn']
            for j, c in enumerate(cands):
                c['_pn'] = float(p_pn[j]) if j < len(p_pn) else 0.5

            if rec['seeded']:
                seeded_cache = (rec['seeded'], now)
            if seeded_cache:
                cands = lpt.merge_seeded(cands, seeded_cache[0], names, seeded_cache[1], now)
            side = None
            sf, ss = rec['side_fields'], rec['side_stamp']
            if rec['side'] and sf and ss is not None and abs(ss - now) < lpr.SIDE_ROWS_MAX_AGE_S:
                cands = lpt.merge_seeded(cands, rec['side'], sf, ss, now)
                f = {k: i for i, k in enumerate(sf)}
                side = [{
                    'id': f"{lpr.CAMERA_ROLES[int(r[f['cam']])]}:{int(r[f['tid']])}",
                    'x': float(r[f['ax']]), 'y': float(r[f['ay']]),
                    'last_seen': ss - float(r[f['age']]),
                } for r in rec['side']]

            age = rec['packet_age']
            res = tr.update(
                now, cands, rec['camera'],
                math.inf if age is None else age,
                origin=rec['origin'], side=side,
            )

            # Update per-track PointNet EMA from nearest matching candidate
            alive_ids = {t.id for t in tr.tracks}
            for k_id in list(ema_by_tid):
                if k_id not in alive_ids:
                    del ema_by_tid[k_id]

            kept_tracks = []
            for t in tr.tracks:
                best_p = None
                best_d = 0.35
                for c in cands:
                    if '_pn' not in c:
                        continue
                    d = math.hypot(c['x'] - t.x, c['y'] - t.y)
                    if d < best_d:
                        best_d = d
                        best_p = c['_pn']
                ema, streak = ema_by_tid.get(t.id, (0.7, 0))
                if best_p is not None:
                    ema = ema_alpha * best_p + (1.0 - ema_alpha) * ema
                    if now - t.last_camera > lpt.HOLD_S and veto_th is not None and ema < veto_th:
                        streak += 1
                    else:
                        streak = 0
                ema_by_tid[t.id] = (ema, streak)
                if veto_th is not None and now - t.last_camera > lpt.HOLD_S and streak >= veto_k:
                    veto_drops += 1
                    continue
                kept_tracks.append(t)
            if len(kept_tracks) != len(tr.tracks):
                tr.tracks = kept_tracks
                tr.results = [tr._result(t, now) for t in tr.tracks]
                res = tr.results

            # Optional lidar-only person births on strong persistent PointNet-EMA candidates
            if birth_th is not None:
                # Prune stale candidate streaks
                cand_streaks = [s for s in cand_streaks if now - s['last_t'] <= 0.35]
                matched_s = set()
                for c in cands:
                    if '_pn' not in c:
                        continue
                    if any(math.hypot(c['x'] - t.x, c['y'] - t.y) < 0.65 for t in tr.tracks):
                        continue
                    best_si = -1
                    best_d = 0.50
                    for si, st in enumerate(cand_streaks):
                        if si in matched_s:
                            continue
                        d = math.hypot(c['x'] - st['x'], c['y'] - st['y'])
                        if d < best_d:
                            best_d, best_si = d, si
                    if best_si >= 0:
                        matched_s.add(best_si)
                        st = cand_streaks[best_si]
                        st['x'], st['y'] = c['x'], c['y']
                        st['ema'] = ema_alpha * c['_pn'] + (1.0 - ema_alpha) * st['ema']
                        st['hits'] += 1
                        st['last_t'] = now
                        st['z_hi'] = max(st['z_hi'], c.get('z_hi', 0.0))
                    else:
                        cand_streaks.append(dict(
                            x=c['x'], y=c['y'], x0=c['x'], y0=c['y'],
                            ema=c['_pn'], hits=1, last_t=now, z_hi=c.get('z_hi', 0.0),
                        ))
                # Promote qualifying candidate streaks to lidar-only tracks
                surviving = []
                for st in cand_streaks:
                    disp = math.hypot(st['x'] - st['x0'], st['y'] - st['y0'])
                    if st['hits'] >= birth_k and st['ema'] >= birth_th and st['z_hi'] >= birth_min_z and disp >= birth_min_disp:
                        cand_fake = {'x': st['x'], 'y': st['y'], 'n': 20, 'z_hi': st['z_hi']}
                        anch_fake = {'id': f'pn:{tr.next_id}', 'last_seen': now, 'vx': 0.0, 'vy': 0.0}
                        nt = lpt._Track(f'L{tr.next_id}', cand_fake, anch_fake, now)
                        tr.next_id += 1
                        nt.hits = st['hits']
                        tr.tracks.append(nt)
                        tr.stats['births'] += 1
                        lidar_births += 1
                    else:
                        surviving.append(st)
                cand_streaks = surviving
                tr.results = [tr._result(t, now) for t in tr.tracks]
                res = tr.results

            n_frames += 1
            fresh = list(lpr._fresh_camera(rec['camera'], now))
            cam_ids.update(str(c.get('id')) for c in fresh)
            conf = [r for r in res if r['confirmed']]
            lidar_ids.update(r['id'] for r in conf)
            cam_frames += bool(fresh)
            comb_frames += bool(fresh or conf)
            if not fresh and conf:
                lidar_only_frames += 1

        return dict(
            frames=n_frames, cam_frames=cam_frames, comb_frames=comb_frames,
            lidar_only_frames=lidar_only_frames, cam_ids=len(cam_ids),
            lidar_ids=len(lidar_ids), births=tr.stats['births'],
            lost_lidar=tr.stats['lost_lidar'], hold_expired=tr.stats['hold_expired'],
            veto_drops=veto_drops, lidar_births=lidar_births,
        )
    finally:
        lpt.GATE_M, lpt.RIVAL_MARGIN_M, lpt.LIDAR_GAP_S, lpt.OWNED_BIRTH_M, lpt.REVIVE_S, lpt.REVIVE_M = orig


def eval_config(all_runs_dict, **kwargs):
    tot_fr = tot_cam = tot_comb = tot_ids = tot_births = tot_lost = 0
    emp_ids = emp_fr = 0
    crowd_comb = crowd_fr = crowd_ids = crowd_lost = 0
    yard_comb = yard_fr = yard_ids = 0
    seat_comb = seat_fr = seat_ids = 0
    tot_veto = tot_lb = 0
    for rname, frames in all_runs_dict.items():
        r = replay_with_options(frames, **kwargs)
        tot_fr += r['frames']
        tot_cam += r['cam_frames']
        tot_comb += r['comb_frames']
        tot_ids += r['lidar_ids']
        tot_births += r['births']
        tot_lost += r['lost_lidar']
        tot_veto += r['veto_drops']
        tot_lb += r['lidar_births']
        if rname in EMPTY_RUNS:
            emp_ids += r['lidar_ids']
            emp_fr += r['frames']
        if rname in CROWD_RUNS:
            crowd_comb += r['comb_frames']
            crowd_fr += r['frames']
            crowd_ids += r['lidar_ids']
            crowd_lost += r['lost_lidar']
        if rname in YARD_RUNS:
            yard_comb += r['comb_frames']
            yard_fr += r['frames']
            yard_ids += r['lidar_ids']
        if is_seated(rname):
            seat_comb += r['comb_frames']
            seat_fr += r['frames']
            seat_ids += r['lidar_ids']
    return dict(
        comb_pct=100.0 * tot_comb / max(1, tot_fr),
        cam_pct=100.0 * tot_cam / max(1, tot_fr),
        crowd_pct=100.0 * crowd_comb / max(1, crowd_fr),
        crowd_ids=crowd_ids, crowd_lost=crowd_lost,
        yard_pct=100.0 * yard_comb / max(1, yard_fr),
        yard_ids=yard_ids,
        seat_pct=100.0 * seat_comb / max(1, seat_fr),
        seat_ids=seat_ids,
        tot_ids=tot_ids, births=tot_births, lost=tot_lost,
        emp_ids=emp_ids, veto_drops=tot_veto, lidar_births=tot_lb,
    )


def run_linger_veto_check(pn_npz_path):
    """Test PointNet-EMA veto on crowd_synth_check linger episodes (vacated desks/furniture)."""
    pn = pnn.PointNet96Numpy(pn_npz_path)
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
    if not seqs:
        return {}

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

    out = {}
    for veto_th in (None, 0.15, 0.25, 0.35):
        linger_gt_3s = 0
        outlived_gt_2s = 0
        tracked_n = 0
        for frames_ep, sx, sy, hd, person, furn, bias, ep_seed in episodes:
            trk = lpt.LidarPersonTracker()
            prng = np.random.default_rng(ep_seed + 7)
            ema_by_tid = {}
            seeds_prev = None
            log = []
            walk_end = csc.STAND_S + 4.0 / csc.WALK_SPEED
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
                cd = [dict(zip(FIELDS, map(float, r))) for r in cands]
                if seeds_prev is not None and len(seeds_prev):
                    seeded = pc.seeded_candidates(wx, wy, z, seeds_prev, (0.0, 0.0), existing=cands)
                    cd = lpt.merge_seeded(cd, seeded, pc.FIELDS, now, now)
                if len(cd):
                    pts_b = np.zeros((len(cd), 96, 4), dtype=np.float32)
                    for j, c_row in enumerate(cd):
                        c9 = [c_row['x'], c_row['y'], c_row['x_lo'], c_row['x_hi'], c_row['y_lo'], c_row['y_hi'], c_row['z_lo'], c_row['z_hi'], c_row['n']]
                        m = cf.crop(wx, wy, z, c9)
                        pts_b[j] = pnn.sample_cand_pts(wx, wy, z, m, c_row['x'], c_row['y'], 0.0, 0.0)
                    ps = pn.predict_proba(pts_b)
                    for j, c_row in enumerate(cd):
                        c_row['_pn'] = float(ps[j])
                res = trk.update(now, cd, camera, 0.0, origin=(0.0, 0.0))
                if veto_th is not None:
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
                            strk = (strk + 1) if (now - tk.last_camera > lpt.HOLD_S and ema < veto_th) else 0
                        ema_by_tid[tk.id] = (ema, strk)
                        if now - tk.last_camera > lpt.HOLD_S and strk >= 5:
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
            if had:
                tracked_n += 1
                linger_s = 0.0 if last_at is None else last_at - t_gone
                if linger_s > 3.0:
                    linger_gt_3s += 1
                if last_conf - csc.STAND_S > 4.0 / csc.WALK_SPEED + 2.0:
                    outlived_gt_2s += 1
        out[str(veto_th)] = dict(episodes=len(episodes), tracked=tracked_n, linger_gt_3s=linger_gt_3s, outlived_gt_2s=outlived_gt_2s)
    return out


_SWEEP_RUNS = None


def _sweep_worker(cfg_tuple):
    gm, rm, lg, ob, rs = cfg_tuple
    sr = eval_config(_SWEEP_RUNS, gate_m=gm, rival_margin_m=rm, lidar_gap_s=lg, owned_birth_m=ob, revive_s=rs)
    sr['cfg'] = dict(gate_m=gm, rival_margin_m=rm, lidar_gap_s=lg, owned_birth_m=ob, revive_s=rs)
    return sr


def ensure_local_hgb55(out_dir, clf_npz='artifacts/overnight-livox-2026-11-27/clf_points_55runs.npz'):
    """Fit a local sklearn-compatible HGB-55 model so worker unpickling matches local sklearn."""
    p = pathlib.Path(out_dir) / 'hgb_55runs_local.joblib'
    if p.exists():
        return str(p)
    from sklearn.ensemble import HistGradientBoostingClassifier
    d = np.load(clf_npz)
    X = d['X'].astype(np.float32)
    y = d['y'].copy()
    y[y == 2] = 1
    u = (~d['is_seeded']) & ((y == 0) | (y == 1))
    clf = HistGradientBoostingClassifier(
        max_iter=350, learning_rate=0.07, max_leaf_nodes=31,
        l2_regularization=1.0, class_weight='balanced', random_state=0,
    ).fit(X[u], y[u])
    joblib.dump({'model': clf, 'features': [str(n) for n in d['feature_names']]}, p)
    return str(p)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-root', default='artifacts')
    ap.add_argument('--pn-npz', default='artifacts/overnight-livox-2026-11-27/out_run1_v2/pointnet96_deploy.npz')
    ap.add_argument('--hgb-1121', default='artifacts/lidar-person-classifier-2026-11-01/model_base_1121.joblib')
    ap.add_argument('--hgb-55', default=None)
    ap.add_argument('--out-dir', default='artifacts/overnight-livox-2026-11-28')
    ap.add_argument('--jobs', type=int, default=20)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hgb_55_path = args.hgb_55 or ensure_local_hgb55(out_dir)

    runs = sorted(pathlib.Path(args.data_root).glob('person-lidar-*/*'))
    valid = [
        str(r) for r in runs
        if (r / 'bag' / 'bag_0.db3').exists()
        and (r / 'lidar_persons.ndjson').exists()
        and r.name not in EXCLUDE_RUNS
    ]
    print(f'[bench] Caching & scoring {len(valid)} runs with {args.jobs} workers...', flush=True)
    work = partial(cache_one_run, pn_npz_path=args.pn_npz, hgb_1121_path=args.hgb_1121, hgb_55_path=hgb_55_path)
    all_runs = {}
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        for res in ex.map(work, valid):
            if res is not None:
                all_runs[res[0]] = res[1]
    print(f'[bench] Cached {len(all_runs)} runs in {time.time()-t0:.1f}s', flush=True)

    lines = ['=== Overnight 55-Run LidarPersonTracker & PointNet-96 Benchmark ===']

    # Exp A: Empty-run candidate FA rates (raw & EMA)
    lines.append('\n-- Exp A: Empty-Run Candidate False Alarms (5 empty runs) --')
    emp_frames = sum(len(all_runs[r]) for r in EMPTY_RUNS if r in all_runs)
    for cname, key in [('HGB-1121', 'p_1121'), ('HGB-55runs', 'p_55'), ('PointNet-96', 'p_pn')]:
        for th in (0.50, 0.70, 0.85, 0.90):
            fa = sum(int((f[key] >= th).sum()) for r in EMPTY_RUNS if r in all_runs for f in all_runs[r])
            lines.append(f'  {cname:12s} th={th:.2f}: {fa:5d} FAs / {emp_frames} frames ({fa/max(1,emp_frames):.4f}/fr)')

    # Exp B: Baseline + Veto
    lines.append('\n-- Exp B: Classifier-Gated Long-Hold Linger Veto (55 real runs) --')
    base_res = eval_config(all_runs)
    lines.append(f'  baseline       : comb={base_res["comb_pct"]:.2f}% crowd={base_res["crowd_pct"]:.2f}%(ids={base_res["crowd_ids"]},lost={base_res["crowd_lost"]}) yard={base_res["yard_pct"]:.2f}%(ids={base_res["yard_ids"]}) seat={base_res["seat_pct"]:.2f}% ids={base_res["tot_ids"]} empIDs={base_res["emp_ids"]}')
    veto_results = {'baseline': base_res}
    for vth in (0.15, 0.25, 0.35):
        vr = eval_config(all_runs, veto_th=vth, veto_k=5)
        veto_results[f'veto_{vth}'] = vr
        lines.append(f'  veto th={vth:.2f}  : comb={vr["comb_pct"]:.2f}% crowd={vr["crowd_pct"]:.2f}%(ids={vr["crowd_ids"]},lost={vr["crowd_lost"]}) yard={vr["yard_pct"]:.2f}%(ids={vr["yard_ids"]}) seat={vr["seat_pct"]:.2f}% ids={vr["tot_ids"]} drops={vr["veto_drops"]} empIDs={vr["emp_ids"]}')

    # Exp B2: Linger check on synthetic vacated desks
    lines.append('\n-- Exp B2: Synthetic Vacated-Desk Linger Check (real_desk / synth_desk) --')
    linger_res = run_linger_veto_check(args.pn_npz)
    for k, v in linger_res.items():
        lines.append(f'  veto_th={k:6s}: episodes={v["episodes"]} tracked={v["tracked"]} linger>3s={v["linger_gt_3s"]} outlived>2s={v["outlived_gt_2s"]}')

    # Exp C: Lidar-only births
    lines.append('\n-- Exp C: Lidar-Only Births (PointNet-EMA + motion/height gate) --')
    birth_results = {}
    for bth, bk, disp in [(0.80, 5, 0.15), (0.85, 5, 0.15), (0.90, 5, 0.15), (0.90, 8, 0.20), (0.93, 6, 0.15)]:
        br = eval_config(all_runs, birth_th=bth, birth_k=bk, birth_min_disp=disp)
        tag = f'th{bth}_k{bk}_d{disp}'
        birth_results[tag] = br
        lines.append(f'  {tag:16s}: comb={br["comb_pct"]:.2f}% (cam={br["cam_pct"]:.2f}%) yard={br["yard_pct"]:.2f}% crowd={br["crowd_pct"]:.2f}% totIDs={br["tot_ids"]} lBirths={br["lidar_births"]} empIDs={br["emp_ids"]}')

    # Exp D: Tracker association & timing parameter sweep
    lines.append('\n-- Exp D: LidarPersonTracker Association & Timing Sweep --')
    sweep_rows = []
    grid = list(itertools.product(
        (0.45, 0.55, 0.65),   # gate_m
        (0.10, 0.15, 0.22),   # rival_margin_m
        (0.30, 0.40, 0.60),   # lidar_gap_s
        (1.20, 1.50, 1.80),   # owned_birth_m
        (2.50, 4.00, 6.00),   # revive_s
    ))
    print(f'[bench] Sweeping {len(grid)} tracker configs across {len(all_runs)} runs ({args.jobs} workers)...', flush=True)
    global _SWEEP_RUNS
    _SWEEP_RUNS = all_runs
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        sweep_rows = list(ex.map(_sweep_worker, grid))
    # Sort by high combined + crowd coverage and low total ID churn
    sweep_rows.sort(key=lambda r: (round(r['comb_pct'], 2) + 0.5 * round(r['crowd_pct'], 2) - 0.05 * r['tot_ids']), reverse=True)
    for r in sweep_rows[:12]:
        c = r['cfg']
        lines.append(
            f'  gate={c["gate_m"]:.2f} riv={c["rival_margin_m"]:.2f} gap={c["lidar_gap_s"]:.2f} '
            f'own={c["owned_birth_m"]:.2f} rev={c["revive_s"]:.1f} -> '
            f'comb={r["comb_pct"]:.2f}% crowd={r["crowd_pct"]:.2f}%(ids={r["crowd_ids"]},lost={r["crowd_lost"]}) '
            f'totIDs={r["tot_ids"]} empIDs={r["emp_ids"]}'
        )

    lines.append(f'\nTotal benchmark wall time: {time.time()-t0:.1f}s')
    txt = '\n'.join(lines) + '\n'
    print(txt, flush=True)
    (out_dir / 'tracker_bench_report.txt').write_text(txt)
    (out_dir / 'tracker_bench_report.json').write_text(json.dumps({
        'baseline': base_res, 'veto': veto_results, 'linger': linger_res,
        'births': birth_results, 'top_sweep': sweep_rows[:20],
    }, indent=2))
    print('[bench] DONE', flush=True)


if __name__ == '__main__':
    main()
