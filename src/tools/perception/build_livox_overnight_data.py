#!/usr/bin/env python3
"""Extract compact 3D point-crop and sparse-BEV datasets from all valid person-lidar runs.

Produces two pickle-free .npz files in OUT_DIR:
  1. clf_points_55runs.npz  -- candidate 24-dim features, 96-pt ray-aligned 3D crops,
     tracklet labels, robot speed/pose, for Run 1 (PointNet + Temporal Tracklet GRU).
  2. bev_frames_55runs.npz  -- 5 Hz sensor-frame 200x200 sparse BEV cells + supervised/ignore
     person targets + real-person point crop bank, for Run 2 (Learned BEV Detector).

Usage:
  python3 src/tools/perception/build_livox_overnight_data.py --jobs 24 \
      --out-dir artifacts/overnight-livox-2026-11-27
"""
import argparse
import bisect
import json
import math
import pathlib
import sqlite3
import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
_SRC = _HERE.parents[1]
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_SRC / 'yahboomcar_bringup'))

import lidar_person_dataset as lpd  # noqa: E402
from yahboomcar_bringup import cluster_features as cf  # noqa: E402
from yahboomcar_bringup import person_candidates as pc  # noqa: E402

EXCLUDE_RUNS = {'trial', 'trial-lab', 'trial-lab2', 'apt-desk2-trial', 'apt-smoke-r1', 'bias-check-r1'}
EMPTY_RUNS = {
    'empty-r1', 'yard-empty-r1', 'seeded-empty-r1',
    'seededlive-empty-r1', 'seeded-couch-empty-r1',
}
N_PTS = 96
BEV_HALF_M = 8.0
BEV_RES_M = 0.08
BEV_SIZE = 200  # 2 * 8.0 / 0.08 = 200 (fits uint8 0..199)


def _sample_candidate_pts(wx, wy, z, mask, cx, cy, ox, oy, n_pts, rng):
    """Return (n_pts, 4) float16 (along_m, across_m, z_m, r_cand_m) and raw count."""
    px = wx[mask]
    py = wy[mask]
    pz = z[mask]
    n_raw = len(px)
    out = np.zeros((n_pts, 4), dtype=np.float16)
    if n_raw == 0:
        return out, 0
    dx_s, dy_s = cx - ox, cy - oy
    r = max(math.hypot(dx_s, dy_s), 1e-3)
    ux, uy = dx_s / r, dy_s / r
    dx, dy = px - cx, py - cy
    along = dx * ux + dy * uy
    across = -dx * uy + dy * ux
    rc = np.hypot(px - ox, py - oy) - r
    if n_raw >= n_pts:
        idx = rng.choice(n_raw, size=n_pts, replace=False)
    else:
        idx = rng.choice(n_raw, size=n_pts, replace=True)
    pts = np.stack([along[idx], across[idx], pz[idx], rc[idx]], axis=1)
    out[:] = pts.astype(np.float16)
    return out, n_raw


def _pack_bev_cells(lx, ly, lz):
    """Pack points inside [-8, 8) m and [0.15, 2.2) m into sparse 200x200 uint8 cells."""
    keep = (
        (lz >= 0.15) & (lz < 2.20)
        & (lx >= -BEV_HALF_M) & (lx < BEV_HALF_M)
        & (ly >= -BEV_HALF_M) & (ly < BEV_HALF_M)
    )
    if not np.any(keep):
        return np.zeros((0, 2), dtype=np.uint8), np.zeros((0, 8), dtype=np.uint8)
    x, y, z = lx[keep], ly[keep], lz[keep]
    ix = np.clip(np.floor((x + BEV_HALF_M) / BEV_RES_M).astype(np.int32), 0, BEV_SIZE - 1)
    iy = np.clip(np.floor((y + BEV_HALF_M) / BEV_RES_M).astype(np.int32), 0, BEV_SIZE - 1)
    lin = ix * BEV_SIZE + iy
    order = np.argsort(lin, kind='mergesort')
    lin = lin[order]
    z = z[order]
    starts = np.flatnonzero(np.r_[True, lin[1:] != lin[:-1]])
    ends = np.r_[starts[1:], len(lin)]
    counts = ends - starts
    u_lin = lin[starts]
    cell_xy = np.column_stack((
        (u_lin // BEV_SIZE).astype(np.uint8),
        (u_lin % BEV_SIZE).astype(np.uint8),
    ))

    z_min = np.minimum.reduceat(z, starts)
    z_max = np.maximum.reduceat(z, starts)
    z_mean = np.add.reduceat(z, starts) / counts
    b0 = np.add.reduceat((z < 0.60).astype(np.int32), starts)
    b1 = np.add.reduceat(((z >= 0.60) & (z < 1.00)).astype(np.int32), starts)
    b2 = np.add.reduceat(((z >= 1.00) & (z < 1.45)).astype(np.int32), starts)
    b3 = np.add.reduceat((z >= 1.45).astype(np.int32), starts)

    def _q_z(val):
        return np.clip(np.rint((val - 0.15) / 2.05 * 255.0), 0, 255).astype(np.uint8)

    cell_f = np.column_stack((
        np.minimum(255, counts).astype(np.uint8),
        _q_z(z_min),
        _q_z(z_max),
        _q_z(z_mean),
        np.minimum(255, b0).astype(np.uint8),
        np.minimum(255, b1).astype(np.uint8),
        np.minimum(255, b2).astype(np.uint8),
        np.minimum(255, b3).astype(np.uint8),
    ))
    return cell_xy, cell_f


def _to_robot_xy(pts_odom, fx, fy, fa):
    if not len(pts_odom):
        return np.zeros((0, 2), dtype=np.float32)
    pts = np.asarray(pts_odom, dtype=np.float64).reshape(-1, 2)
    dx = pts[:, 0] - fx
    dy = pts[:, 1] - fy
    c, s = math.cos(fa), math.sin(fa)
    fwd = c * dx + s * dy
    left = -s * dx + c * dy
    return np.column_stack([fwd, left]).astype(np.float32)


def _fast_persistence(frame_idx, xy, n_frames):
    """Exact-to-2cm fast persistence via spatial cell deduplication + cKDTree."""
    if not len(xy):
        return np.zeros(0)
    from scipy.spatial import cKDTree
    # Group points into 2 cm cells so repeated static clusters share one tree query
    cells = np.rint(xy / 0.02).astype(np.int64)
    uniq_cells, inv = np.unique(cells, axis=0, return_inverse=True)
    cell_xy = uniq_cells.astype(np.float64) * 0.02
    cell_frames = [set() for _ in range(len(cell_xy))]
    for ci, fi in zip(inv, frame_idx):
        cell_frames[ci].add(int(fi))
    nb = cKDTree(cell_xy).query_ball_point(cell_xy, lpd.PERSIST_M)
    denom = float(max(n_frames, 1))
    cell_pers = np.zeros(len(cell_xy), dtype=np.float64)
    for ci, js in enumerate(nb):
        if len(js) == 1:
            cell_pers[ci] = len(cell_frames[js[0]]) / denom
        else:
            u = set()
            for j in js:
                u |= cell_frames[j]
            cell_pers[ci] = len(u) / denom
    return cell_pers[inv]


def _dedup_xy(pts, dist_m=0.40):
    out = []
    for p in pts:
        if math.hypot(p[0], p[1]) > BEV_HALF_M - 0.1:
            continue
        if all(math.hypot(p[0] - q[0], p[1] - q[1]) >= dist_m for q in out):
            out.append((float(p[0]), float(p[1])))
    return np.array(out, dtype=np.float32).reshape(-1, 2)


def process_one_run(run_dir_str, overrides):
    run_dir = pathlib.Path(run_dir_str)
    run_name = run_dir.name
    parent_name = run_dir.parent.name
    run_date = parent_name.replace('person-lidar-', '')
    lx_off, ly_off, lz_off = lpd.livox_xyz_for(run_dir)
    sensor_cfg = {'sensor_z': lz_off, 'fov_top_tan': 1.28, 'fov_bottom_tan': 0.1317}
    rng = np.random.default_rng(abs(hash(run_name)) % (2 ** 32))

    # Pre-check overrides for this run
    run_ovs = [o for o in overrides if o['run'] == run_name]
    has_sit_ov = any(o['label'] == 'sitting' for o in run_ovs)
    is_empty = run_name in EMPTY_RUNS

    frames_link = []
    cand_rows = []
    frame_meta = []  # for BEV 5Hz pass
    prev_pose = None

    for fi, f in enumerate(lpd.iter_frames(run_dir)):
        wx, wy, z = f['wx'], f['wy'], f['z']
        fx, fy, fa = f['fx'], f['fy'], f['fa']
        ox, oy = f['ox'], f['oy']
        end, rec, cam = f['end'], f['rec'], f['cam']

        # Compute robot speed
        if prev_pose is None or end <= prev_pose[0]:
            rspeed = 0.0
        else:
            dt_p = end - prev_pose[0]
            rspeed = math.hypot(fx - prev_pose[1], fy - prev_pose[2]) / max(dt_p, 1e-3)
        prev_pose = (end, fx, fy)

        cands = pc.extract(wx, wy, z, origin=(ox, oy), range_max=lpd.RANGE_MAX_M, peaks=True)
        xy = cands[:, :2].astype(np.float64)
        hits = {j for _, j in lpd.mutual_nearest(cam, xy, lpd.CAM_MATCH_M)}
        cf_, cs_ = math.cos(fa), math.sin(fa)

        frame_cand_start = len(cand_rows)
        for j, cand in enumerate(cands):
            m = cf.crop(wx, wy, z, cand)
            feat = cf.features(wx[m], wy[m], z[m], origin=(ox, oy), sensor=sensor_cfg)
            pts_crop, n_raw = _sample_candidate_pts(wx, wy, z, m, float(cand[0]), float(cand[1]), ox, oy, N_PTS, rng)
            dx, dy = float(cand[0]) - fx, float(cand[1]) - fy
            fwd, left = cf_ * dx + cs_ * dy, -cs_ * dx + cf_ * dy
            bearing = math.degrees(math.atan2(left, fwd))
            view = (
                rec is not None and abs(bearing) < lpd.VIEW_HALF_DEG
                and lpd.VIEW_RANGE_M[0] < math.hypot(fwd, left) < lpd.VIEW_RANGE_M[1]
            )
            cam_d = float(np.hypot(cam[:, 0] - cand[0], cam[:, 1] - cand[1]).min()) if len(cam) else np.inf
            near_cam = cam_d < lpd.CAM_CLEAR_M
            cand_rows.append(dict(
                frame=fi, feat=feat, pts=pts_crop, n_raw=n_raw,
                t=end, x=float(cand[0]), y=float(cand[1]),
                rx=fx, ry=fy, ryaw=fa, rspeed=rspeed, bearing=bearing,
                cam_hit=(j in hits), in_view=view, cam_near=near_cam, cam_d=cam_d,
                is_seeded=False,
            ))

        # Seeded candidates where C3 sees a person (helpful for seated/desk evaluation)
        seeded_matched_xy = []
        if len(cam):
            scands, sc_idx, _ = pc.seeded_candidates(
                wx, wy, z, cam, origin=(ox, oy), existing=cands, return_points=True
            )
            for s_row, s_pi in zip(scands, sc_idx):
                seeded_matched_xy.append((float(s_row[0]), float(s_row[1])))
                # Add to Run 1 candidates if run has seated overrides or confirmed C3
                m = np.zeros(len(wx), dtype=bool)
                m[s_pi] = True
                feat = cf.features(wx[m], wy[m], z[m], origin=(ox, oy), sensor=sensor_cfg)
                pts_crop, n_raw = _sample_candidate_pts(wx, wy, z, m, float(s_row[0]), float(s_row[1]), ox, oy, N_PTS, rng)
                dx, dy = float(s_row[0]) - fx, float(s_row[1]) - fy
                fwd, left = cf_ * dx + cs_ * dy, -cs_ * dx + cf_ * dy
                bearing = math.degrees(math.atan2(left, fwd))
                cam_d = float(np.hypot(cam[:, 0] - s_row[0], cam[:, 1] - s_row[1]).min())
                cand_rows.append(dict(
                    frame=fi, feat=feat, pts=pts_crop, n_raw=n_raw,
                    t=end, x=float(s_row[0]), y=float(s_row[1]),
                    rx=fx, ry=fy, ryaw=fa, rspeed=rspeed, bearing=bearing,
                    cam_hit=True, in_view=True, cam_near=True, cam_d=cam_d,
                    is_seeded=True,
                ))

        frames_link.append((end, xy))

        # Keep every 2nd frame (5 Hz) for BEV dataset
        if fi % 2 == 0:
            dx_p, dy_p = wx - ox, wy - oy
            lx_p = cf_ * dx_p + cs_ * dy_p
            ly_p = -cs_ * dx_p + cf_ * dy_p
            cxy, cfeat = _pack_bev_cells(lx_p, ly_p, z)
            # Confirmed non-coasting tracker results from ndjson
            res_xy = []
            if rec is not None:
                for r in rec.get('results', []):
                    if r.get('confirmed') and r.get('mode') != 'coasting' and r.get('lidar_age_s', 1.0) < 0.15:
                        res_xy.append((float(r['odom_x']), float(r['odom_y'])))
            frame_meta.append(dict(
                fi=fi, t=end, fx=fx, fy=fy, fa=fa, ox=ox, oy=oy,
                c0=frame_cand_start, c1=frame_cand_start + len(cands),
                seeded_xy=seeded_matched_xy, res_xy=res_xy,
                cxy=cxy, cfeat=cfeat,
                has_side=bool(rec and rec.get('side')),
                n_base=len(cands),
            ))

    if not cand_rows and not frame_meta:
        return None

    # Link only non-seeded base/peaks candidates for clean tracklet propagation
    ids = lpd.link(frames_link)
    base_track = np.concatenate(ids) if ids else np.zeros(0, dtype=np.int64)
    n_base_total = len(base_track)

    # Separate base vs seeded for tracklet labelling, then merge
    base_idx = [k for k, r in enumerate(cand_rows) if not r['is_seeded']]
    seed_idx = [k for k, r in enumerate(cand_rows) if r['is_seeded']]
    assert len(base_idx) == n_base_total

    all_xy = np.array([[r['x'], r['y']] for r in cand_rows], dtype=np.float64)
    all_t = np.array([r['t'] for r in cand_rows], dtype=np.float64)
    all_cam_d = np.array([r['cam_d'] for r in cand_rows], dtype=np.float64)

    # Base labelling
    base_xy = all_xy[base_idx] if base_idx else np.zeros((0, 2))
    base_frames = np.array([cand_rows[k]['frame'] for k in base_idx], dtype=np.int64)
    n_tot_frames = len(frames_link)
    persist = _fast_persistence(base_frames, base_xy, n_tot_frames) if len(base_idx) else np.zeros(0)
    b_lbl, b_src = lpd.label_tracklets(
        base_track,
        np.array([cand_rows[k]['cam_hit'] for k in base_idx], dtype=bool),
        np.array([cand_rows[k]['in_view'] for k in base_idx], dtype=bool),
        np.array([cand_rows[k]['cam_near'] for k in base_idx], dtype=bool),
        base_xy, persist,
    )

    label = np.full(len(cand_rows), -1, dtype=np.int8)
    source = np.array(['unknown'] * len(cand_rows), dtype=object)
    track_all = np.full(len(cand_rows), -1, dtype=np.int64)
    if base_idx:
        label[base_idx] = b_lbl
        source[base_idx] = b_src
        track_all[base_idx] = base_track
    # Seeded rows start unknown unless confirmed by an override (below) or seated run
    if seed_idx:
        source[seed_idx] = 'seeded_unk'

    label, source = lpd.apply_overrides(run_name, all_xy, label, source, overrides, all_t, all_cam_d)
    # In empty runs, mark any remaining unknown candidates inside camera view or persistent as 0 if empty
    if is_empty:
        label[:] = 0
        source[:] = 'empty_run'

    # Map frame_idx -> base indices for BEV ground truth assembly
    by_frame_base = {}
    for k in base_idx:
        by_frame_base.setdefault(cand_rows[k]['frame'], []).append(k)
    by_frame_seed = {}
    for k in seed_idx:
        by_frame_seed.setdefault(cand_rows[k]['frame'], []).append(k)

    bev_out = []
    bank_pts = []
    bank_meta = []  # (range_m, is_seated)
    for fm in frame_meta:
        fi = fm['fi']
        fx, fy, fa = fm['fx'], fm['fy'], fm['fa']
        ox, oy = fm['ox'], fm['oy']
        b_ks = by_frame_base.get(fi, [])
        s_ks = by_frame_seed.get(fi, [])
        pos_odom = []
        neg_odom = []
        ign_odom = []
        for k in b_ks:
            yk = int(label[k])
            if yk in (1, 2):
                pos_odom.append((cand_rows[k]['x'], cand_rows[k]['y']))
            elif yk == 0:
                neg_odom.append((cand_rows[k]['x'], cand_rows[k]['y']))
            else:
                ign_odom.append((cand_rows[k]['x'], cand_rows[k]['y']))
        for k in s_ks:
            yk = int(label[k])
            if yk in (1, 2):
                pos_odom.append((cand_rows[k]['x'], cand_rows[k]['y']))
        # Add confirmed non-coasting tracker results unless overridden to not_person
        for rx_p, ry_p in fm['res_xy']:
            if is_empty:
                continue
            ov_neg = False
            for ov in run_ovs:
                if ov['label'] == 'not_person' and not ov.get('near_camera'):
                    if math.hypot(rx_p - ov['x'], ry_p - ov['y']) < ov.get('r_m', 0.5):
                        ov_neg = True
                        break
            if not ov_neg:
                pos_odom.append((rx_p, ry_p))

        pos_rob = _dedup_xy(_to_robot_xy(pos_odom, ox, oy, fa), 0.40) if not is_empty else np.zeros((0, 2), dtype=np.float32)
        neg_rob = _dedup_xy(_to_robot_xy(neg_odom, ox, oy, fa), 0.30)
        ign_rob = _dedup_xy(_to_robot_xy(ign_odom, ox, oy, fa), 0.30)

        # Check which pos_rob are matched by base extractor (peaks=True)
        base_rob = _to_robot_xy([(cand_rows[k]['x'], cand_rows[k]['y']) for k in b_ks], ox, oy, fa)
        matched = np.zeros(len(pos_rob), dtype=bool)
        if len(pos_rob) and len(base_rob):
            dmat = np.hypot(pos_rob[:, None, 0] - base_rob[None, :, 0],
                            pos_rob[:, None, 1] - base_rob[None, :, 1])
            matched = dmat.min(axis=1) < 0.55

        bev_out.append(dict(
            run=run_name, run_date=run_date, is_empty=is_empty,
            has_side=(run_date >= '2026-11-22'),
            cxy=fm['cxy'], cfeat=fm['cfeat'],
            pos_xy=pos_rob, pos_matched=matched,
            neg_xy=neg_rob, ign_xy=ign_rob,
            n_base=fm['n_base'],
        ))

    # Collect clean real-person crops in robot-aligned (dx, dy, z) for copy-paste augmentation
    for k in base_idx:
        if int(label[k]) in (1, 2) and cand_rows[k]['n_raw'] >= 25:
            # Convert ray-aligned pts back? Better: rotate (along, across) by sensor-to-cand angle?
            # Actually ray-aligned (along, across, z) is awesome because we can rotate it to any target ray bearing!
            if len(bank_pts) < 400:  # cap per run to keep dataset balanced & small
                bank_pts.append(cand_rows[k]['pts'][:, :3])  # (96, 3) float16 (along, across, z)
                bank_meta.append((float(cand_rows[k]['feat'][0]), int(label[k] == 2)))

    clf_dict = dict(
        X=np.stack([r['feat'] for r in cand_rows]).astype(np.float32),
        pts=np.stack([r['pts'] for r in cand_rows]),  # float16
        n_raw=np.array([r['n_raw'] for r in cand_rows], dtype=np.int32),
        y=label,
        source=source.astype('U24'),
        track=track_all,
        frame_local=np.array([r['frame'] for r in cand_rows], dtype=np.int32),
        t=all_t,
        xy=all_xy.astype(np.float32),
        robot_xy=np.array([[r['rx'], r['ry']] for r in cand_rows], dtype=np.float32),
        robot_yaw=np.array([r['ryaw'] for r in cand_rows], dtype=np.float32),
        robot_speed=np.array([r['rspeed'] for r in cand_rows], dtype=np.float32),
        in_view=np.array([r['in_view'] for r in cand_rows], dtype=bool),
        is_seeded=np.array([r['is_seeded'] for r in cand_rows], dtype=bool),
        run=np.array([run_name] * len(cand_rows), dtype='U36'),
        run_date=np.array([run_date] * len(cand_rows), dtype='U12'),
    )
    return run_name, clf_dict, bev_out, bank_pts, bank_meta


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-root', default='artifacts')
    ap.add_argument('--overrides', default='artifacts/lidar-person-classifier-2026-11-01/label_overrides.json')
    ap.add_argument('--out-dir', default='artifacts/overnight-livox-2026-11-27')
    ap.add_argument('--jobs', type=int, default=20)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    overrides = json.load(open(args.overrides)) if args.overrides else []

    runs = sorted(pathlib.Path(args.data_root).glob('person-lidar-*/*'))
    valid = [
        str(r) for r in runs
        if (r / 'bag' / 'bag_0.db3').exists()
        and (r / 'lidar_persons.ndjson').exists()
        and r.name not in EXCLUDE_RUNS
    ]
    print(f'Extracting {len(valid)} runs using {args.jobs} workers...', flush=True)

    work = partial(process_one_run, overrides=overrides)
    results = []
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        for res in ex.map(work, valid):
            if res is not None:
                rname, cd, bev, bpts, bmeta = res
                pos = int((cd['y'] == 1).sum())
                sit = int((cd['y'] == 2).sum())
                neg = int((cd['y'] == 0).sum())
                print(f'  {rname:26s} cands={len(cd["y"]):5d} (pos={pos:4d}, sit={sit:4d}, neg={neg:4d}) bev_frames={len(bev):4d}', flush=True)
                results.append(res)

    # 1. Assemble clf_points_55runs.npz
    clf_keys = [
        'X', 'pts', 'n_raw', 'y', 'source', 'track', 'frame_local', 't',
        'xy', 'robot_xy', 'robot_yaw', 'robot_speed', 'in_view', 'is_seeded', 'run', 'run_date',
    ]
    clf_out = {k: np.concatenate([r[1][k] for r in results]) for k in clf_keys}
    # Make track ids globally unique (>= 0; seeded rows stay -1)
    tr_off = 0
    tr_global = []
    fr_off = 0
    fr_global = []
    for _, cd, _, _, _ in results:
        t_arr = cd['track'].copy()
        valid_t = t_arr >= 0
        if np.any(valid_t):
            t_arr[valid_t] += tr_off
            tr_off = int(t_arr[valid_t].max()) + 1
        tr_global.append(t_arr)
        f_arr = cd['frame_local'] + fr_off
        fr_off = int(f_arr.max()) + 1 if len(f_arr) else fr_off
        fr_global.append(f_arr)
    clf_out['track'] = np.concatenate(tr_global)
    clf_out['frame_idx'] = np.concatenate(fr_global)
    del clf_out['frame_local']
    clf_out['feature_names'] = np.array(cf.NAMES, dtype='U20')

    clf_path = out_dir / 'clf_points_55runs.npz'
    np.savez_compressed(clf_path, **clf_out)
    print(f'Saved {clf_path} ({clf_path.stat().st_size / 1e6:.1f} MB): {len(clf_out["y"])} candidates in {time.time() - t0:.1f}s', flush=True)

    # 2. Assemble bev_frames_55runs.npz
    all_bev = [b for _, _, bev, _, _ in results for b in bev]
    cell_xy_list = [b['cxy'] for b in all_bev]
    cell_feat_list = [b['cfeat'] for b in all_bev]
    cell_ptr = np.zeros(len(all_bev) + 1, dtype=np.int64)
    pos_ptr = np.zeros(len(all_bev) + 1, dtype=np.int64)
    neg_ptr = np.zeros(len(all_bev) + 1, dtype=np.int64)
    ign_ptr = np.zeros(len(all_bev) + 1, dtype=np.int64)
    pos_list, pos_m_list, neg_list, ign_list = [], [], [], []
    for i, b in enumerate(all_bev):
        cell_ptr[i + 1] = cell_ptr[i] + len(b['cxy'])
        pos_ptr[i + 1] = pos_ptr[i] + len(b['pos_xy'])
        neg_ptr[i + 1] = neg_ptr[i] + len(b['neg_xy'])
        ign_ptr[i + 1] = ign_ptr[i] + len(b['ign_xy'])
        pos_list.append(b['pos_xy'])
        pos_m_list.append(b['pos_matched'])
        neg_list.append(b['neg_xy'])
        ign_list.append(b['ign_xy'])

    all_bank_pts = [p for _, _, _, bpts, _ in results for p in bpts]
    all_bank_meta = [m for _, _, _, _, bmeta in results for m in bmeta]

    bev_dict = dict(
        cell_xy=np.vstack(cell_xy_list) if cell_xy_list else np.zeros((0, 2), dtype=np.uint8),
        cell_feat=np.vstack(cell_feat_list) if cell_feat_list else np.zeros((0, 8), dtype=np.uint8),
        cell_ptr=cell_ptr,
        pos_xy=np.vstack(pos_list) if pos_list else np.zeros((0, 2), dtype=np.float32),
        pos_matched=np.concatenate(pos_m_list) if pos_m_list else np.zeros(0, dtype=bool),
        pos_ptr=pos_ptr,
        neg_xy=np.vstack(neg_list) if neg_list else np.zeros((0, 2), dtype=np.float32),
        neg_ptr=neg_ptr,
        ign_xy=np.vstack(ign_list) if ign_list else np.zeros((0, 2), dtype=np.float32),
        ign_ptr=ign_ptr,
        frame_run=np.array([b['run'] for b in all_bev], dtype='U36'),
        frame_date=np.array([b['run_date'] for b in all_bev], dtype='U12'),
        frame_empty=np.array([b['is_empty'] for b in all_bev], dtype=bool),
        frame_has_side=np.array([b['has_side'] for b in all_bev], dtype=bool),
        frame_n_base=np.array([b['n_base'] for b in all_bev], dtype=np.int32),
        bank_pts=np.stack(all_bank_pts) if all_bank_pts else np.zeros((0, N_PTS, 3), dtype=np.float16),
        bank_range=np.array([m[0] for m in all_bank_meta], dtype=np.float32),
        bank_seated=np.array([m[1] for m in all_bank_meta], dtype=bool),
        grid_meta=np.array([BEV_HALF_M, BEV_RES_M, BEV_SIZE], dtype=np.float32),
    )
    bev_path = out_dir / 'bev_frames_55runs.npz'
    np.savez_compressed(bev_path, **bev_dict)
    print(
        f'Saved {bev_path} ({bev_path.stat().st_size / 1e6:.1f} MB): '
        f'{len(all_bev)} frames, {len(bev_dict["pos_xy"])} pos, '
        f'{len(bev_dict["bank_pts"])} crop bank in {time.time() - t0:.1f}s',
        flush=True,
    )


if __name__ == '__main__':
    main()
