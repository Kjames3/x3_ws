#!/usr/bin/env python3
"""Fast end-to-end 55-run & empty-run evaluation of Run 7 (unified_partnet128 + assoc_scorer_v2)."""
import bisect
import json
import math
import pathlib
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
_SRC = _HERE.parents[1]
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_SRC))
sys.path.insert(0, str(_SRC / 'yahboomcar_bringup'))

import eval_v4_v6_tracker as ev  # noqa: E402
import lidar_person_dataset as lpd  # noqa: E402
import lidar_person_replay as lpr  # noqa: E402
import lidar_person_tracker as lpt  # noqa: E402
import overnight_tracker_bench as otb  # noqa: E402
import pointnet_numpy as pnn  # noqa: E402
from yahboomcar_bringup import cluster_features as cf  # noqa: E402


U128_PATHS = [f'artifacts/overnight-livox-2026-11-28/out_run7/unified_partnet128_s{s}.npz' for s in range(2)]
SIAM2_PATH = 'artifacts/overnight-livox-2026-11-28/out_run7/assoc_scorer_v2_deploy.npz'


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _cache_r7_one(run_dir_str):
    run_dir = pathlib.Path(run_dir_str)
    rname = run_dir.name
    u_mods = [pnn.PartEdgeNetNumpy(p) for p in U128_PATHS]
    siam2 = pnn.SiameseAssocNumpy(SIAM2_PATH)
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
    out_frames = []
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
            pts_b = np.zeros((len(cands_raw), 96, 4), dtype=np.float32)
            feat_b = np.zeros((len(cands_raw), len(cf.NAMES)), dtype=np.float32)
            for j, row in enumerate(cands_raw):
                d = dict(zip(names, row))
                cand9 = [d['x'], d['y'], d['x_lo'], d['x_hi'], d['y_lo'], d['y_hi'], d['z_lo'], d['z_hi'], d['n']]
                m = cf.crop(wx, wy, z, cand9)
                pts_b[j] = pnn.sample_cand_pts(wx, wy, z, m, d['x'], d['y'], ox, oy, n_pts=96, rng=None)
                feat_b[j] = cf.features(wx[m], wy[m], z[m], origin=(ox, oy), sensor=sensor_cfg)
            all_pts.append(pts_b)
            all_feats.append(feat_b)
            n_c = len(cands_raw)
        counts.append(n_c)
        out_frames.append(dict(
            stamp=stamp, names=names, candidates=cands_raw,
            camera=rec.get('camera') or [], packet_age=rec.get('packet_age'),
            seeded=rec.get('seeded'), side=rec.get('side'),
            side_fields=rec.get('side_fields'), side_stamp=rec.get('side_stamp'),
            origin=origin,
            scores={'u128_s0': np.zeros(len(cands_raw), dtype=np.float32), 'u128_ens': np.zeros(len(cands_raw), dtype=np.float32)},
            siam_emb=np.zeros((len(cands_raw), 64), dtype=np.float32),
            feats=np.zeros((len(cands_raw), len(cf.NAMES)), dtype=np.float32),
        ))

    if all_pts:
        pts_cat = np.vstack(all_pts)
        feat_cat = np.vstack(all_feats)
        p8 = pnn._batch_knn_features(pts_cat, k=6)
        lg0 = u_mods[0].predict_logits(pts_cat, feat_cat, p8=p8)
        lg1 = u_mods[1].predict_logits(pts_cat, feat_cat, p8=p8)
        p_s0 = _sigmoid(lg0).astype(np.float32)
        p_ens = _sigmoid(0.5 * (lg0 + lg1)).astype(np.float32)
        se = siam2.encode(pts_cat)
        off = 0
        for cf_rec, n_c in zip(out_frames, counts):
            if n_c > 0:
                cf_rec['scores']['u128_s0'] = p_s0[off:off + n_c]
                cf_rec['scores']['u128_ens'] = p_ens[off:off + n_c]
                cf_rec['siam_emb'] = se[off:off + n_c]
                cf_rec['feats'] = feat_cat[off:off + n_c]
                off += n_c
    return rname, out_frames


def main():
    t0 = time.time()
    # Check pure-NumPy vs PyTorch parity on Run 7 deploy models first
    import torch
    import real1_run4_partnet_gru as r4
    import real1_run5_assoc_scorer as r5

    rng = np.random.default_rng(1)
    pts = rng.normal(size=(24, 96, 4)).astype(np.float32)
    feat = rng.normal(size=(24, 24)).astype(np.float32)
    np_u = pnn.PartEdgeNetNumpy(U128_PATHS[0])
    du = dict(np.load(U128_PATHS[0]))
    pt_u = r4.PartEdgeNet(emb_dim=128, feat_drop=0.50)
    pt_u.load_state_dict({k.replace('__', '.'): torch.from_numpy(v) for k, v in du.items() if '__' in k})
    pt_u.eval()
    fn = (feat - du['feat_mean']) / du['feat_std']
    with torch.no_grad():
        p_pt = torch.sigmoid(pt_u(torch.from_numpy(pts), torch.from_numpy(fn))[0]).numpy()
    diff_u = float(np.max(np.abs(p_pt - np_u.predict_proba(pts, feat))))
    print(f'[r7] Unified PartEdgeNet-128 parity max_abs_diff = {diff_u:.2e}', flush=True)
    assert diff_u < 1e-4

    np_s = pnn.SiameseAssocNumpy(SIAM2_PATH)
    ds = dict(np.load(SIAM2_PATH))
    pt_s = r5.SiameseAssocNet(kin_dim=9, use_pts=True)
    pt_s.load_state_dict({k.replace('__', '.'): torch.from_numpy(v) for k, v in ds.items() if '__' in k})
    pt_s.eval()
    kin = rng.normal(size=(24, 9)).astype(np.float32)
    pb = rng.normal(size=(24, 96, 4)).astype(np.float32)
    kn = (kin - ds['kin_mean']) / ds['kin_std']
    with torch.no_grad():
        ps_pt = torch.sigmoid(pt_s(torch.from_numpy(pts), torch.from_numpy(pb), torch.from_numpy(kn))).numpy()
    diff_s = float(np.max(np.abs(ps_pt - np_s.score_embeddings(np_s.encode(pts), np_s.encode(pb), kin))))
    print(f'[r7] SiameseAssoc-v2 parity max_abs_diff = {diff_s:.2e}', flush=True)
    assert diff_s < 1e-5

    cache_r7 = pathlib.Path('/tmp/eval_r7_cache.pkl')
    if cache_r7.exists():
        all_runs = pickle.load(open(cache_r7, 'rb'))
    else:
        runs = sorted(pathlib.Path('artifacts').glob('person-lidar-*/*'))
        valid = [str(r) for r in runs if (r / 'bag' / 'bag_0.db3').exists() and (r / 'lidar_persons.ndjson').exists() and r.name not in otb.EXCLUDE_RUNS]
        all_runs = {}
        with ProcessPoolExecutor(max_workers=20) as ex:
            for res in ex.map(_cache_r7_one, valid):
                if res is not None:
                    all_runs[res[0]] = res[1]
        with open(cache_r7, 'wb') as fh:
            pickle.dump(all_runs, fh, protocol=pickle.HIGHEST_PROTOCOL)
    print(f'[r7] Cached {len(all_runs)} runs in {time.time()-t0:.1f}s', flush=True)

    emp_fr = sum(len(all_runs[rn]) for rn in otb.EMPTY_RUNS if rn in all_runs)
    for mk, lbl in [('u128_s0', 'Unified-128(1)'), ('u128_ens', 'Unified-128(2)')]:
        sc = np.concatenate([rec['scores'][mk] for rn in otb.EMPTY_RUNS if rn in all_runs for rec in all_runs[rn] if len(rec['scores'][mk])])
        s = ' '.join(f'th={th:.2f}:{int((sc>=th).sum())}({(sc>=th).sum()/emp_fr:.4f}/fr)' for th in (0.50, 0.70, 0.85, 0.90))
        print(f'  {lbl:16s} | {s}')

    # Evaluate Siamese-v2 revival across distance windows + U128 veto / lidar-births
    siam2 = pnn.SiameseAssocNumpy(SIAM2_PATH)
    for cname, cfg in [
        ('siam2_rev55_r26', dict(siam=True, key='u128_ens', r_max=2.6, s_th=0.55)),
        ('siam2_rev55_r35', dict(siam=True, key='u128_ens', r_max=3.5, s_th=0.55)),
        ('siam2_rev70_r35', dict(siam=True, key='u128_ens', r_max=3.5, s_th=0.70)),
        ('u128_s0_veto15',  dict(siam=True, key='u128_s0',  r_max=3.5, s_th=0.60, veto_th=0.15, veto_k=15)),
        ('u128_ens_veto15', dict(siam=True, key='u128_ens', r_max=3.5, s_th=0.60, veto_th=0.15, veto_k=15)),
        ('u128_lb90_k8',    dict(siam=True, key='u128_ens', r_max=3.5, s_th=0.60, birth_th=0.90, birth_k=8)),
        ('u128_s0_lb90_k8', dict(siam=True, key='u128_s0',  r_max=3.5, s_th=0.60, birth_th=0.90, birth_k=8)),
    ]:
        orig = (lpt.GATE_M, lpt.RIVAL_MARGIN_M, lpt.LIDAR_GAP_S, lpt.OWNED_BIRTH_M, lpt.REVIVE_S, lpt.REVIVE_M)
        lpt.LIDAR_GAP_S, lpt.OWNED_BIRTH_M, lpt.REVIVE_S = 0.60, 1.80, 6.0
        tot_fr = tot_comb = tot_ids = emp_ids = true_emp = cc = cf_ = ci = cl = sc_ = sf = drops = lb_n = 0
        try:
            for rn, frames in all_runs.items():
                tr = lpt.LidarPersonTracker()
                track_snap, ended_snap, ema_by_tid, cand_streaks = {}, {}, {}, []
                orig_rev = tr._revivable
                r_max, s_th = cfg['r_max'], cfg['s_th']

                def _rev(anchor, cand, now, _orig=orig_rev, _rm=r_max, _st=s_th):
                    b = _orig(anchor, cand, now)
                    if b is not None or '_siam' not in cand or not ended_snap:
                        return b
                    ce, cft = cand['_siam'], cand['_feat']
                    clst, kins, eas, ebs = [], [], [], []
                    for _, tk in tr.ended:
                        snap = ended_snap.get(tk.id)
                        if snap is None:
                            continue
                        dt = max(0.05, now - tk.at)
                        dist = math.hypot(cand['x'] - tk.x, cand['y'] - tk.y)
                        if dt > lpt.REVIVE_S or dist > _rm:
                            continue
                        tf = snap['feat']
                        kins.append([dist, dt, min(4.0, dist / dt), abs(float(cft[5] - tf[5])), abs(float(cft[14] - tf[14])), abs(float(cft[15] - tf[15])), abs(float(cft[2] - tf[2])), float(tf[0]), float(cft[0])])
                        eas.append(snap['emb']); ebs.append(ce); clst.append(tk)
                    if not clst:
                        return None
                    ps = siam2.score_embeddings(np.vstack(eas), np.vstack(ebs), np.array(kins, dtype=np.float32))
                    bi = int(np.argmax(ps))
                    return clst[bi] if ps[bi] >= _st else None

                tr._revivable = _rev
                seeded_cache = None
                nf = cf_r = 0; lids = set()
                for rec in frames:
                    now = rec['stamp']; names = rec['names']
                    cands = [dict(zip(names, r)) for r in rec['candidates']]
                    pa, se, ft = rec['scores'][cfg['key']], rec['siam_emb'], rec['feats']
                    for j, c in enumerate(cands):
                        c['_pn'] = float(pa[j]) if j < len(pa) else 0.5
                        if j < len(se):
                            c['_siam'] = se[j]; c['_feat'] = ft[j]
                    if rec['seeded']:
                        seeded_cache = (rec['seeded'], now)
                    if seeded_cache:
                        cands = lpt.merge_seeded(cands, seeded_cache[0], names, seeded_cache[1], now)
                    sf_, ss_ = rec['side_fields'], rec['side_stamp']
                    side = None
                    if rec['side'] and sf_ and ss_ is not None and abs(ss_ - now) < lpr.SIDE_ROWS_MAX_AGE_S:
                        cands = lpt.merge_seeded(cands, rec['side'], sf_, ss_, now)
                        f = {k: i for i, k in enumerate(sf_)}
                        side = [{'id': f"{lpr.CAMERA_ROLES[int(r[f['cam']])]}:{int(r[f['tid']])}", 'x': float(r[f['ax']]), 'y': float(r[f['ay']]), 'last_seen': ss_ - float(r[f['age']])} for r in rec['side']]
                    age = rec['packet_age']
                    res = tr.update(now, cands, rec['camera'], math.inf if age is None else age, origin=rec['origin'], side=side)
                    alive = {t.id for t in tr.tracks}
                    for kid in list(track_snap):
                        if kid not in alive:
                            ended_snap[kid] = track_snap.pop(kid)
                    for kid in list(ended_snap):
                        if kid not in {tk.id for _, tk in tr.ended}:
                            del ended_snap[kid]
                    for kid in list(ema_by_tid):
                        if kid not in alive:
                            del ema_by_tid[kid]
                    kept = []
                    vth = cfg.get('veto_th'); vk = cfg.get('veto_k', 15)
                    for t in tr.tracks:
                        bc, bp, bd = None, None, 0.35
                        for c in cands:
                            if '_pn' not in c:
                                continue
                            d = math.hypot(c['x'] - t.x, c['y'] - t.y)
                            if d < bd:
                                bd, bp, bc = d, c['_pn'], c
                        if bc is not None and '_siam' in bc:
                            track_snap[t.id] = {'emb': bc['_siam'], 'feat': bc['_feat']}
                        ema, strk = ema_by_tid.get(t.id, (0.7, 0))
                        if bp is not None:
                            ema = 0.35 * bp + 0.65 * ema
                            strk = (strk + 1) if (now - t.last_camera > lpt.HOLD_S and vth is not None and ema < vth) else 0
                        ema_by_tid[t.id] = (ema, strk)
                        if vth is not None and now - t.last_camera > lpt.HOLD_S and strk >= vk:
                            drops += 1; continue
                        kept.append(t)
                    if len(kept) != len(tr.tracks):
                        tr.tracks = kept; res = [tr._result(t, now) for t in tr.tracks]
                    bth = cfg.get('birth_th'); bk = cfg.get('birth_k', 8)
                    if bth is not None:
                        cand_streaks = [s for s in cand_streaks if now - s['last_t'] <= 0.35]
                        ms = set()
                        for c in cands:
                            if '_pn' not in c or '_siam' not in c:
                                continue
                            if any(math.hypot(c['x'] - t.x, c['y'] - t.y) < 0.65 for t in tr.tracks):
                                continue
                            bsi, bd = -1, 0.50
                            for si, st in enumerate(cand_streaks):
                                if si in ms:
                                    continue
                                d = math.hypot(c['x'] - st['x'], c['y'] - st['y'])
                                if d < bd:
                                    bd, bsi = d, si
                            if bsi >= 0:
                                ms.add(bsi); st = cand_streaks[bsi]; st['x'], st['y'] = c['x'], c['y']
                                st['ema'] = 0.35 * c['_pn'] + 0.65 * st['ema']; st['hits'] += 1; st['last_t'] = now
                                st['z_hi'] = max(st['z_hi'], c.get('z_hi', 0.0)); st['siam'] = c['_siam']; st['feat'] = c['_feat']
                            else:
                                cand_streaks.append(dict(x=c['x'], y=c['y'], x0=c['x'], y0=c['y'], ema=c['_pn'], hits=1, last_t=now, z_hi=c.get('z_hi', 0.0), siam=c['_siam'], feat=c['_feat']))
                        surv = []
                        for st in cand_streaks:
                            disp = math.hypot(st['x'] - st['x0'], st['y'] - st['y0'])
                            if st['hits'] >= bk and st['ema'] >= bth and 1.10 <= st['z_hi'] <= 2.05 and disp >= 0.20:
                                cf_fake = {'x': st['x'], 'y': st['y'], 'n': 20, 'z_hi': st['z_hi'], '_siam': st['siam'], '_feat': st['feat']}
                                af_fake = {'id': f'pn:{tr.next_id}', 'last_seen': now, 'vx': 0.0, 'vy': 0.0}
                                nt = lpt._Track(f'L{tr.next_id}', cf_fake, af_fake, now); tr.next_id += 1; nt.hits = st['hits']
                                rev = tr._revivable(af_fake, cf_fake, now)
                                if rev is not None:
                                    nt.id = rev.id; tr.ended = [(te, e) for te, e in tr.ended if e is not rev]
                                tr.tracks.append(nt); tr.stats['births'] += 1; lb_n += 1
                            else:
                                surv.append(st)
                        cand_streaks = surv; res = [tr._result(t, now) for t in tr.tracks]
                    nf += 1
                    fresh = list(lpr._fresh_camera(rec['camera'], now))
                    conf = [r for r in res if r['confirmed']]
                    lids.update(r['id'] for r in conf)
                    if fresh or conf:
                        cf_r += 1
                tot_fr += nf; tot_comb += cf_r; tot_ids += len(lids)
                if rn in otb.EMPTY_RUNS:
                    emp_ids += len(lids)
                if rn in ('empty-r1', 'yard-empty-r1', 'seeded-couch-empty-r1'):
                    true_emp += len(lids)
                if rn in otb.CROWD_RUNS:
                    cc += cf_r; cf_ += nf; ci += len(lids); cl += tr.stats['lost_lidar']
                if otb.is_seated(rn):
                    sc_ += cf_r; sf += nf
            print(f'  {cname:16s} | comb={100*tot_comb/tot_fr:.2f}% crowd={100*cc/cf_:.2f}%(ids={ci},lost={cl}) seat={100*sc_/sf:.2f}% totIDs={tot_ids} lb={lb_n} drops={drops} emp={emp_ids}(true={true_emp})', flush=True)
        finally:
            lpt.GATE_M, lpt.RIVAL_MARGIN_M, lpt.LIDAR_GAP_S, lpt.OWNED_BIRTH_M, lpt.REVIVE_S, lpt.REVIVE_M = orig


if __name__ == '__main__':
    main()
