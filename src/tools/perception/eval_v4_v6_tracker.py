#!/usr/bin/env python3
"""End-to-end 55-run LidarPersonTracker + 57-linger evaluation for Runs 1-6 deploy models.

Evaluates:
  1. Empty-run candidate false alarms (3729 frames) across PointNet-96, PartEdgeNet (Run 4),
     CrowdPartNet, PurePartNet, Crowd+Pure, and PN+Crowd+Pure.
  2. Linger veto (veto_k=15..20, veto_th=0.10/0.15/0.20) on 55 real runs + 57 linger episodes.
  3. Lidar-only births (Exp C) with low-empFP Run 4/6 models.
  4. Run 5 SiameseAssocNumpy track revival scoring across the 55 real runs.
"""
import bisect
import json
import math
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
_SRC = _HERE.parents[1]
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_SRC))
sys.path.insert(0, str(_SRC / 'yahboomcar_bringup'))

import crowd_synth_check as csc  # noqa: E402
import lidar_person_dataset as lpd  # noqa: E402
import lidar_person_replay as lpr  # noqa: E402
import lidar_person_tracker as lpt  # noqa: E402
import overnight_tracker_bench as otb  # noqa: E402
import pointnet_numpy as pnn  # noqa: E402
import targeted_check_1128 as tc  # noqa: E402
from yahboomcar_bringup import cluster_features as cf  # noqa: E402
from yahboomcar_bringup import person_candidates as pc  # noqa: E402


MODEL_PATHS = {
    'pn': ['artifacts/overnight-livox-2026-11-27/out_run1_v2/pointnet96_deploy.npz'],
    'partnet': [f'artifacts/overnight-livox-2026-11-28/out_run4/partedgenet_deploy_s{s}.npz' for s in range(3)],
    'crowd_part': [f'artifacts/overnight-livox-2026-11-28/out_run6/crowd_partnet_deploy_s{s}.npz' for s in range(3)],
    'pure_part': [f'artifacts/overnight-livox-2026-11-28/out_run6/pure_partnet_deploy_s{s}.npz' for s in range(3)],
    'siam': 'artifacts/overnight-livox-2026-11-28/out_run5/assoc_scorer_deploy.npz',
}


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _load_models():
    pn = pnn.PointNet96Numpy(MODEL_PATHS['pn'][0])
    part = [pnn.PartEdgeNetNumpy(p) for p in MODEL_PATHS['partnet']]
    cpart = [pnn.PartEdgeNetNumpy(p) for p in MODEL_PATHS['crowd_part']]
    ppart = [pnn.PartEdgeNetNumpy(p) for p in MODEL_PATHS['pure_part']]
    siam = pnn.SiameseAssocNumpy(MODEL_PATHS['siam'])
    return pn, part, cpart, ppart, siam


def _score_all(pn, part, cpart, ppart, pts, feat):
    lg_pn = pn.predict_logits(pts)
    p8 = pnn._batch_knn_features(pts, k=6)
    lg_part = sum(m.predict_logits(pts, feat, p8=p8) for m in part) / len(part)
    lg_cpart = sum(m.predict_logits(pts, feat, p8=p8) for m in cpart) / len(cpart)
    lg_ppart = sum(m.predict_logits(pts, feat, p8=p8) for m in ppart) / len(ppart)
    lg_cp = 0.55 * lg_cpart + 0.45 * lg_ppart
    lg_all = 0.40 * lg_pn + 0.35 * lg_cpart + 0.25 * lg_ppart
    return {
        'pn': _sigmoid(lg_pn).astype(np.float32),
        'partnet': _sigmoid(lg_part).astype(np.float32),
        'crowd_part': _sigmoid(lg_cpart).astype(np.float32),
        'pure_part': _sigmoid(lg_ppart).astype(np.float32),
        'crowd_pure': _sigmoid(lg_cp).astype(np.float32),
        'pn_crowd_pure': _sigmoid(lg_all).astype(np.float32),
    }


def cache_run_all(run_dir_str):
    run_dir = pathlib.Path(run_dir_str)
    rname = run_dir.name
    pn, part, cpart, ppart, siam = _load_models()
    _, _, lz = lpd.livox_xyz_for(run_dir)
    sensor_cfg = {'sensor_z': lz, 'fov_top_tan': 1.28, 'fov_bottom_tan': 0.1317}

    recs = [json.loads(l) for l in open(run_dir / 'lidar_persons.ndjson') if l.strip()]
    if not recs:
        return None
    frames, frame_stamps = [], []
    for f in lpd.iter_frames(run_dir):
        frames.append(f)
        frame_stamps.append(f['end'])

    origin_at = lpr.bag_origin(run_dir / 'lidar_persons.ndjson')
    cached_frames = []
    all_pts, all_feats, counts = [], [], []
    for rec in recs:
        stamp = float(rec['stamp'])
        names = rec.get('fields') or otb.FIELDS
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
            scores={k: np.zeros(len(cands_raw), dtype=np.float32) for k in ('pn', 'partnet', 'crowd_part', 'pure_part', 'crowd_pure', 'pn_crowd_pure')},
            siam_emb=np.zeros((len(cands_raw), 64), dtype=np.float32),
            feats=np.zeros((len(cands_raw), len(cf.NAMES)), dtype=np.float32),
        ))

    if all_pts:
        pts_cat = np.vstack(all_pts)
        feat_cat = np.vstack(all_feats)
        sc = _score_all(pn, part, cpart, ppart, pts_cat, feat_cat)
        siam_embs = siam.encode(pts_cat)
        off = 0
        for cf_rec, n_c in zip(cached_frames, counts):
            if n_c > 0:
                for k in sc:
                    cf_rec['scores'][k] = sc[k][off:off + n_c]
                cf_rec['siam_emb'] = siam_embs[off:off + n_c]
                cf_rec['feats'] = feat_cat[off:off + n_c]
                off += n_c
    return rname, cached_frames


def _replay_siam_revive(frames, siam_scorer, score_key='crowd_pure', gap=0.60, own=1.80, rev=6.0, revive_m_siam=2.6, siam_th=0.55, veto_th=None, veto_k=15):
    orig = (lpt.GATE_M, lpt.RIVAL_MARGIN_M, lpt.LIDAR_GAP_S, lpt.OWNED_BIRTH_M, lpt.REVIVE_S, lpt.REVIVE_M)
    lpt.LIDAR_GAP_S, lpt.OWNED_BIRTH_M, lpt.REVIVE_S = gap, own, rev
    try:
        tr = lpt.LidarPersonTracker()
        # Keep per-track latest embedding + feature snapshot for Siamese revival
        track_snap = {}
        ended_snap = {}

        if siam_scorer is not None:
            orig_revive = tr._revivable

            def _revivable_siam(anchor, cand, now):
                # Prefer same camera id or standard close revival first
                base = orig_revive(anchor, cand, now)
                if base is not None:
                    return base
                if '_siam' not in cand or not ended_snap:
                    return None
                c_emb = cand['_siam']
                c_feat = cand['_feat']
                cand_list, kins, eas, ebs = [], [], [], []
                for te, tk in tr.ended:
                    snap = ended_snap.get(tk.id)
                    if snap is None:
                        continue
                    dt = max(0.05, now - tk.at)
                    if dt > lpt.REVIVE_S:
                        continue
                    dist = math.hypot(cand['x'] - tk.x, cand['y'] - tk.y)
                    if dist > revive_m_siam:
                        continue
                    tf = snap['feat']
                    kins.append([
                        dist, dt, min(4.0, dist / dt),
                        abs(float(c_feat[5] - tf[5])),
                        abs(float(c_feat[14] - tf[14])),
                        abs(float(c_feat[15] - tf[15])),
                        abs(float(c_feat[2] - tf[2])),
                        float(tf[0]), float(c_feat[0]),
                    ])
                    eas.append(snap['emb'])
                    ebs.append(c_emb)
                    cand_list.append(tk)
                if not cand_list:
                    return None
                ps = siam_scorer.score_embeddings(np.vstack(eas), np.vstack(ebs), np.array(kins, dtype=np.float32))
                best_i = int(np.argmax(ps))
                if ps[best_i] >= siam_th:
                    return cand_list[best_i]
                return None

            tr._revivable = _revivable_siam

        seeded_cache = None
        ema_by_tid = {}
        n_frames = cam_frames = comb_frames = veto_drops = 0
        cam_ids, lidar_ids = set(), set()

        for rec in frames:
            now = rec['stamp']
            names = rec['names']
            cands = [dict(zip(names, row)) for row in rec['candidates']]
            p_arr = rec['scores'][score_key]
            se = rec['siam_emb']
            ft = rec['feats']
            for j, c in enumerate(cands):
                c['_pn'] = float(p_arr[j]) if j < len(p_arr) else 0.5
                if j < len(se):
                    c['_siam'] = se[j]
                    c['_feat'] = ft[j]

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
            res = tr.update(now, cands, rec['camera'], math.inf if age is None else age, origin=rec['origin'], side=side)

            alive_ids = {t.id for t in tr.tracks}
            for k_id in list(track_snap):
                if k_id not in alive_ids:
                    ended_snap[k_id] = track_snap.pop(k_id)
            ended_ids = {tk.id for _, tk in tr.ended}
            for k_id in list(ended_snap):
                if k_id not in ended_ids:
                    del ended_snap[k_id]
            for k_id in list(ema_by_tid):
                if k_id not in alive_ids:
                    del ema_by_tid[k_id]

            kept = []
            for t in tr.tracks:
                best_c, best_d = None, 0.35
                for c in cands:
                    if '_pn' not in c:
                        continue
                    d = math.hypot(c['x'] - t.x, c['y'] - t.y)
                    if d < best_d:
                        best_d, best_c = d, c
                if best_c is not None and '_siam' in best_c:
                    track_snap[t.id] = {'emb': best_c['_siam'], 'feat': best_c['_feat']}
                ema, streak = ema_by_tid.get(t.id, (0.7, 0))
                if best_c is not None:
                    ema = 0.35 * best_c['_pn'] + 0.65 * ema
                    streak = (streak + 1) if (now - t.last_camera > lpt.HOLD_S and veto_th is not None and ema < veto_th) else 0
                ema_by_tid[t.id] = (ema, streak)
                if veto_th is not None and now - t.last_camera > lpt.HOLD_S and streak >= veto_k:
                    veto_drops += 1
                    continue
                kept.append(t)
            if len(kept) != len(tr.tracks):
                tr.tracks = kept
                tr.results = [tr._result(t, now) for t in tr.tracks]
                res = tr.results

            n_frames += 1
            fresh = list(lpr._fresh_camera(rec['camera'], now))
            cam_ids.update(str(c.get('id')) for c in fresh)
            conf = [r for r in res if r['confirmed']]
            lidar_ids.update(r['id'] for r in conf)
            cam_frames += bool(fresh)
            comb_frames += bool(fresh or conf)

        return dict(
            frames=n_frames, cam_frames=cam_frames, comb_frames=comb_frames,
            cam_ids=len(cam_ids), lidar_ids=len(lidar_ids),
            births=tr.stats['births'], lost_lidar=tr.stats['lost_lidar'],
            veto_drops=veto_drops,
        )
    finally:
        lpt.GATE_M, lpt.RIVAL_MARGIN_M, lpt.LIDAR_GAP_S, lpt.OWNED_BIRTH_M, lpt.REVIVE_S, lpt.REVIVE_M = orig


_ALL_RUNS = None
_EPISODES = None


def _swap_score_view(frames, key):
    out = []
    for rec in frames:
        r2 = dict(rec)
        r2['p_pn'] = rec['scores'][key]
        out.append(r2)
    return out


def _eval_tracker_worker(item):
    cname, cfg = item
    mode = cfg.get('mode', 'otb')
    if mode == 'siam':
        siam = pnn.SiameseAssocNumpy(MODEL_PATHS['siam']) if cfg.get('use_siam', True) else None
        tot_fr = tot_comb = tot_ids = tot_lost = emp_ids = veto_drops = 0
        crowd_comb = crowd_fr = crowd_ids = crowd_lost = 0
        yard_comb = yard_fr = seat_comb = seat_fr = 0
        for rname, frames in _ALL_RUNS.items():
            r = _replay_siam_revive(
                frames, siam,
                score_key=cfg['key'], gap=cfg['gap'], own=cfg['own'], rev=cfg['rev'],
                revive_m_siam=cfg.get('revive_m_siam', 2.6), siam_th=cfg.get('siam_th', 0.55),
                veto_th=cfg.get('veto_th'), veto_k=cfg.get('veto_k', 15),
            )
            tot_fr += r['frames']
            tot_comb += r['comb_frames']
            tot_ids += r['lidar_ids']
            tot_lost += r['lost_lidar']
            veto_drops += r['veto_drops']
            if rname in otb.EMPTY_RUNS:
                emp_ids += r['lidar_ids']
            if rname in otb.CROWD_RUNS:
                crowd_comb += r['comb_frames']
                crowd_fr += r['frames']
                crowd_ids += r['lidar_ids']
                crowd_lost += r['lost_lidar']
            if rname in otb.YARD_RUNS:
                yard_comb += r['comb_frames']
                yard_fr += r['frames']
            if otb.is_seated(rname):
                seat_comb += r['comb_frames']
                seat_fr += r['frames']
        return cname, dict(
            comb_pct=100.0 * tot_comb / max(1, tot_fr),
            crowd_pct=100.0 * crowd_comb / max(1, crowd_fr),
            crowd_ids=crowd_ids, crowd_lost=crowd_lost,
            yard_pct=100.0 * yard_comb / max(1, yard_fr),
            seat_pct=100.0 * seat_comb / max(1, seat_fr),
            tot_ids=tot_ids, veto_drops=veto_drops, emp_ids=emp_ids, lidar_births=0,
        )

    runs_view = {rn: _swap_score_view(fr, cfg['key']) for rn, fr in _ALL_RUNS.items()}
    r = otb.eval_config(
        runs_view,
        veto_th=cfg.get('veto_th'),
        veto_k=cfg.get('veto_k', 15),
        birth_th=cfg.get('birth_th'),
        birth_k=cfg.get('birth_k', 8),
        birth_min_disp=cfg.get('birth_min_disp', 0.20),
        lidar_gap_s=cfg.get('gap', 0.60),
        owned_birth_m=cfg.get('own', 1.80),
        revive_s=cfg.get('rev', 6.0),
    )
    return cname, r


def _eval_linger_worker(args):
    ep_idx, veto_cfgs = args
    frames_ep, sx, sy, hd, person, furn, bias, ep_seed = _EPISODES[ep_idx]
    pn, part, cpart, ppart, _ = _load_models()
    lpt.GATE_M = 0.55

    # Pre-simulate sensor clouds & score candidates once per episode
    prng = np.random.default_rng(ep_seed + 7)
    walk_end = csc.STAND_S + 4.0 / csc.WALK_SPEED
    pre = []
    for i, (xyz, tsec, _) in enumerate(frames_ep):
        t = i * 0.1
        now = 1000.0 + t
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
        pts_w, _ = csc.sp.insert(xyz, tsec, ppl, prng, furniture=furn)
        wx, wy, z = pts_w.T
        cands = pc.extract(wx, wy, z, origin=(0.0, 0.0), peaks=True)
        cd_base = [dict(zip(otb.FIELDS, map(float, r))) for r in cands]
        if len(cd_base):
            pts_b = np.zeros((len(cd_base), 96, 4), dtype=np.float32)
            feat_b = np.zeros((len(cd_base), len(cf.NAMES)), dtype=np.float32)
            for j, c_row in enumerate(cd_base):
                c9 = [c_row['x'], c_row['y'], c_row['x_lo'], c_row['x_hi'], c_row['y_lo'], c_row['y_hi'], c_row['z_lo'], c_row['z_hi'], c_row['n']]
                m = cf.crop(wx, wy, z, c9)
                pts_b[j] = pnn.sample_cand_pts(wx, wy, z, m, c_row['x'], c_row['y'], 0.0, 0.0)
                feat_b[j] = cf.features(wx[m], wy[m], z[m], origin=(0.0, 0.0), sensor={'sensor_z': 0.72, 'fov_top_tan': 1.28, 'fov_bottom_tan': 0.1317})
            sc = _score_all(pn, part, cpart, ppart, pts_b, feat_b)
        else:
            sc = {mk: np.zeros(0, dtype=np.float32) for mk in ('pn', 'partnet', 'crowd_part', 'pure_part', 'crowd_pure', 'pn_crowd_pure')}
        cam = []
        if p is not None and t < csc.STAND_S:
            rr = math.hypot(p['x'], p['y']) + bias + prng.normal(0, 0.1)
            b = math.atan2(p['y'], p['x']) + prng.normal(0, 0.01)
            cam = [dict(id='c1', state_stamp_s=now, obs_age_s=0.0,
                        odom_x=rr * math.cos(b), odom_y=rr * math.sin(b),
                        odom_vx=0.0, odom_vy=0.0, measured=True)]
        pre.append((now, t, p, wx, wy, z, cands, cd_base, sc, cam))

    res_by_cfg = {}
    for cname, cfg in veto_cfgs:
        orig = (lpt.LIDAR_GAP_S, lpt.OWNED_BIRTH_M, lpt.REVIVE_S)
        lpt.LIDAR_GAP_S, lpt.OWNED_BIRTH_M, lpt.REVIVE_S = cfg['gap'], cfg['own'], cfg['rev']
        key = cfg['key']
        try:
            trk = lpt.LidarPersonTracker()
            seeds_prev = None
            ema_by_tid = {}
            log = []
            for now, t, p, wx, wy, z, cands, cd_base, sc, cam in pre:
                cd = [dict(x) for x in cd_base]
                p_arr = sc[key]
                for j, c_row in enumerate(cd):
                    c_row['_pn'] = float(p_arr[j]) if j < len(p_arr) else 0.5
                if seeds_prev is not None and len(seeds_prev):
                    seeded = pc.seeded_candidates(wx, wy, z, seeds_prev, (0.0, 0.0), existing=cands)
                    if len(seeded):
                        pts_s = np.zeros((len(seeded), 96, 4), dtype=np.float32)
                        feat_s = np.zeros((len(seeded), len(cf.NAMES)), dtype=np.float32)
                        for j, r in enumerate(seeded):
                            m = cf.crop(wx, wy, z, r)
                            pts_s[j] = pnn.sample_cand_pts(wx, wy, z, m, float(r[0]), float(r[1]), 0.0, 0.0)
                            feat_s[j] = cf.features(wx[m], wy[m], z[m], origin=(0.0, 0.0), sensor={'sensor_z': 0.72, 'fov_top_tan': 1.28, 'fov_bottom_tan': 0.1317})
                        sc_s = _score_all(pn, part, cpart, ppart, pts_s, feat_s)[key]
                        cd = lpt.merge_seeded(cd, seeded, pc.FIELDS, now, now)
                        for c_row in cd[len(cd_base):]:
                            d_s = [math.hypot(c_row['x'] - float(r[0]), c_row['y'] - float(r[1])) for r in seeded]
                            c_row['_pn'] = float(sc_s[int(np.argmin(d_s))])
                res = trk.update(now, cd, cam, 0.0, origin=(0.0, 0.0))
                vth, vk = cfg.get('veto_th'), cfg.get('veto_k', 15)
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
                anchors = lpt.LidarPersonTracker._anchors(cam, now, 0.0)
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


def main():
    import pickle
    t0 = time.time()
    cache_p = pathlib.Path('/tmp/eval_v4_v6_cache.pkl')
    if cache_p.exists():
        print(f'[eval] Loading cached 55 runs from {cache_p}...', flush=True)
        with open(cache_p, 'rb') as fh:
            all_runs = pickle.load(fh)
    else:
        runs = sorted(pathlib.Path('artifacts').glob('person-lidar-*/*'))
        valid = [
            str(r) for r in runs
            if (r / 'bag' / 'bag_0.db3').exists()
            and (r / 'lidar_persons.ndjson').exists()
            and r.name not in otb.EXCLUDE_RUNS
        ]
        print(f'[eval] Caching {len(valid)} runs across Runs 1/4/5/6 models (20 workers)...', flush=True)
        all_runs = {}
        with ProcessPoolExecutor(max_workers=20) as ex:
            for res in ex.map(cache_run_all, valid):
                if res is not None:
                    all_runs[res[0]] = res[1]
        with open(cache_p, 'wb') as fh:
            pickle.dump(all_runs, fh, protocol=pickle.HIGHEST_PROTOCOL)
    print(f'[eval] Cached {len(all_runs)} runs in {time.time()-t0:.1f}s', flush=True)

    lines = ['=== End-to-End 55-Run & Linger Evaluation (Runs 1, 4, 5, 6 Deploy Models) ===', '']
    lines.append('-- 1. Empty-Run Live Candidate False Alarms (5 empty runs) --')
    emp_fr = sum(len(all_runs[rn]) for rn in otb.EMPTY_RUNS if rn in all_runs)
    for mkey, label in [
        ('pn', 'PointNet-96'),
        ('partnet', 'PartEdgeNet(R4)'),
        ('crowd_part', 'CrowdPartNet(R6)'),
        ('pure_part', 'PurePartNet(R6)'),
        ('crowd_pure', 'Crowd+Pure(R6)'),
        ('pn_crowd_pure', 'PN+Crowd+Pure'),
    ]:
        scores = np.concatenate([
            rec['scores'][mkey] for rn in otb.EMPTY_RUNS if rn in all_runs for rec in all_runs[rn] if len(rec['scores'][mkey])
        ])
        s = ' '.join(f'th={th:.2f}:{int((scores>=th).sum())}({(scores>=th).sum()/emp_fr:.4f}/fr)' for th in (0.50, 0.70, 0.85, 0.90))
        lines.append(f'  {label:16s} | {s}')

    cfgs = [
        ('base_default',     dict(mode='otb', key='pn',            gap=0.40, own=1.50, rev=4.0, veto_th=None)),
        ('sweep_top',        dict(mode='otb', key='pn',            gap=0.60, own=1.80, rev=6.0, veto_th=None)),
        ('siam_rev_th55',    dict(mode='siam', key='crowd_pure',   gap=0.60, own=1.80, rev=6.0, revive_m_siam=2.6, siam_th=0.55)),
        ('siam_rev_th70',    dict(mode='siam', key='crowd_pure',   gap=0.60, own=1.80, rev=6.0, revive_m_siam=2.6, siam_th=0.70)),
        ('veto_pn_vk15',     dict(mode='otb', key='pn',            gap=0.60, own=1.80, rev=6.0, veto_th=0.15, veto_k=15)),
        ('veto_part_vk15',   dict(mode='otb', key='partnet',       gap=0.60, own=1.80, rev=6.0, veto_th=0.15, veto_k=15)),
        ('veto_cpart_vk15',  dict(mode='otb', key='crowd_part',    gap=0.60, own=1.80, rev=6.0, veto_th=0.15, veto_k=15)),
        ('veto_ppart_vk15',  dict(mode='otb', key='pure_part',     gap=0.60, own=1.80, rev=6.0, veto_th=0.15, veto_k=15)),
        ('veto_cp_vk15_15',  dict(mode='otb', key='crowd_pure',    gap=0.60, own=1.80, rev=6.0, veto_th=0.15, veto_k=15)),
        ('veto_cp_vk15_10',  dict(mode='otb', key='crowd_pure',    gap=0.60, own=1.80, rev=6.0, veto_th=0.10, veto_k=15)),
        ('veto_all_vk15_15', dict(mode='otb', key='pn_crowd_pure', gap=0.60, own=1.80, rev=6.0, veto_th=0.15, veto_k=15)),
        ('veto_all_vk15_10', dict(mode='otb', key='pn_crowd_pure', gap=0.60, own=1.80, rev=6.0, veto_th=0.10, veto_k=15)),
        ('lb_pn_90_k8',      dict(mode='otb', key='pn',            gap=0.60, own=1.80, rev=6.0, birth_th=0.90, birth_k=8, birth_min_disp=0.20)),
        ('lb_part_90_k8',    dict(mode='otb', key='partnet',       gap=0.60, own=1.80, rev=6.0, birth_th=0.90, birth_k=8, birth_min_disp=0.20)),
        ('lb_cpart_90_k8',   dict(mode='otb', key='crowd_part',    gap=0.60, own=1.80, rev=6.0, birth_th=0.90, birth_k=8, birth_min_disp=0.20)),
        ('lb_cp_90_k8',      dict(mode='otb', key='crowd_pure',    gap=0.60, own=1.80, rev=6.0, birth_th=0.90, birth_k=8, birth_min_disp=0.20)),
        ('lb_cp_93_k6',      dict(mode='otb', key='crowd_pure',    gap=0.60, own=1.80, rev=6.0, birth_th=0.93, birth_k=6, birth_min_disp=0.15)),
        ('lb_all_90_k8',     dict(mode='otb', key='pn_crowd_pure', gap=0.60, own=1.80, rev=6.0, birth_th=0.90, birth_k=8, birth_min_disp=0.20)),
        ('lb_all_93_k6',     dict(mode='otb', key='pn_crowd_pure', gap=0.60, own=1.80, rev=6.0, birth_th=0.93, birth_k=6, birth_min_disp=0.15)),
    ]

    global _ALL_RUNS, _EPISODES
    _ALL_RUNS = all_runs
    with ProcessPoolExecutor(max_workers=19) as ex:
        real_res = dict(ex.map(_eval_tracker_worker, cfgs))
    print(f'[eval] 55-run tracker configs done in {time.time()-t0:.1f}s', flush=True)

    # Linger check on veto configs + sweep_top
    veto_cfgs = [(c, k) for c, k in cfgs if k.get('veto_th') is not None or c in ('base_default', 'sweep_top')]
    _EPISODES = tc._build_linger_episodes()
    print(f'[eval] Running {len(_EPISODES)} linger episodes x {len(veto_cfgs)} configs (20 workers)...', flush=True)
    with ProcessPoolExecutor(max_workers=20) as ex:
        ep_outs = list(ex.map(_eval_linger_worker, [(i, veto_cfgs) for i in range(len(_EPISODES))]))

    linger_agg = {}
    for cname, _ in veto_cfgs:
        tr = sum(1 for o in ep_outs if o[cname][0])
        lg3 = sum(1 for o in ep_outs if o[cname][0] and o[cname][1])
        out2 = sum(1 for o in ep_outs if o[cname][0] and o[cname][2])
        linger_agg[cname] = (len(ep_outs), tr, lg3, out2)

    lines.append('')
    lines.append('-- 2. End-to-End 55-Run Tracker + Linger Results --')
    for cname, _ in cfgs:
        r = real_res[cname]
        lstr = ''
        if cname in linger_agg:
            n_ep, tr_n, lg3, out2 = linger_agg[cname]
            lstr = f' | linger(tr={tr_n}/{n_ep} >3s={lg3} outlived>2s={out2})'
        lines.append(
            f'  {cname:16s} | comb={r["comb_pct"]:.2f}% crowd={r["crowd_pct"]:.2f}%(ids={r["crowd_ids"]:2d},lost={r["crowd_lost"]:3d}) '
            f'yard={r["yard_pct"]:.2f}% seat={r["seat_pct"]:.2f}% totIDs={r["tot_ids"]:3d} lb={r["lidar_births"]:3d} drops={r["veto_drops"]:2d} emp={r["emp_ids"]}{lstr}'
        )
    lines.append(f'Total elapsed: {time.time()-t0:.1f}s')
    txt = '\n'.join(lines) + '\n'
    print(txt, flush=True)
    pathlib.Path('artifacts/overnight-livox-2026-11-28/eval_v4_v6_tracker.txt').write_text(txt)


if __name__ == '__main__':
    main()
