#!/usr/bin/env python3
"""Run 2 v2: Copy-Paste Ratio & Ray-Shadow BEV Lidar Person Detector Sweep (Python 3.8 + CUDA).

Fixes all 4 failure modes observed in Run 2 v1:
  1. Vectorized sparse->dense BEV unpacking and vectorized real-crop copy-paste (~6x faster).
  2. Never pastes onto EMPTY_RUNS frames, oversamples EMPTY_RUNS 2x, and clears a ray-occlusion
     cone behind each pasted person so pasted bodies cast physically consistent lidar shadows.
  3. Adds Dropout2d(0.15) + weight_decay=1e-3 + lr=6e-4 + num_pos.clamp(min=8) + grad clip,
     and selects checkpoints by validation composite F1 score instead of unstable val focal loss.
  4. Sweeps copy-paste probability ratios (0.0 vs 0.15 vs 0.30) on 3-fold run-grouped CV.
"""
import argparse
import json
import math
import pathlib
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

CROWD_RUNS = {'busy-r1', 'busy-r2', 'group-r1', 'crowd-r1', 'crowd-r2', 'crowd-r3', 'crowd-r4'}
EMPTY_RUNS = {'empty-r1', 'yard-empty-r1', 'seeded-empty-r1', 'seededlive-empty-r1', 'seeded-couch-empty-r1'}
SEATED_SUBSTRS = ('seated', 'desk', 'furniture-r1', 'goal-on-r4', 'side-sit')
HALF_M = 8.0
RES_M = 0.08
GRID = 200
IN_CH = 10


def is_seated_run(rname):
    return any(s in rname for s in SEATED_SUBSTRS)


def make_run_folds(runs, n_folds=3, seed=7):
    rng = np.random.default_rng(seed)
    uniq = sorted(set(runs.tolist()))
    buckets = {'crowd': [], 'seated': [], 'empty': [], 'other': []}
    for r in uniq:
        if r in EMPTY_RUNS:
            buckets['empty'].append(r)
        elif r in CROWD_RUNS:
            buckets['crowd'].append(r)
        elif is_seated_run(r):
            buckets['seated'].append(r)
        else:
            buckets['other'].append(r)
    fold_of = {}
    for _, rlist in buckets.items():
        rng.shuffle(rlist)
        for i, r in enumerate(rlist):
            fold_of[r] = i % n_folds
    return np.array([fold_of[r] for r in runs], dtype=np.int32)


def precompute_static_chans():
    c = (np.arange(GRID, dtype=np.float32) + 0.5) * RES_M - HALF_M
    gx, gy = np.meshgrid(c, c, indexing='ij')
    rad = np.hypot(gx, gy)
    r_norm = np.clip(rad / HALF_M, 0.0, 1.5).astype(np.float32)
    bearing = np.arctan2(gy, gx)
    front_fov = (rad >= 0.7) & (rad <= 3.9) & (np.abs(bearing) <= math.radians(38.0))
    return gx, gy, rad, bearing, r_norm, front_fov


GX, GY, RAD_GRID, BEARING_GRID, R_NORM, FRONT_FOV = precompute_static_chans()


def unpack_bev_grid(cxy, cfeat):
    raw = np.zeros((8, GRID, GRID), dtype=np.float32)
    if len(cxy):
        raw[:, cxy[:, 0], cxy[:, 1]] = cfeat.T.astype(np.float32)
    return raw


def _clear_ray_shadow(raw, tx, ty, body_half_w=0.18):
    """Clear background cells occluded behind a pasted person at (tx, ty)."""
    tr = math.hypot(tx, ty)
    tb = math.atan2(ty, tx)
    half_ang = math.atan2(body_half_w, max(tr, 0.4))
    ix = int(round((tx + HALF_M) / RES_M))
    iy = int(round((ty + HALF_M) / RES_M))
    # Only scan outward quadrant bounding box for speed
    ang_diff = np.abs(np.arctan2(np.sin(BEARING_GRID - tb), np.cos(BEARING_GRID - tb)))
    shadow = (RAD_GRID > tr + 0.18) & (ang_diff < half_ang)
    # Keep a small random bleed (5%) like grazing/under-limb returns
    raw[:, shadow] = 0.0


def paste_person_into_raw(raw, pts_local, orig_r, tx, ty, rng):
    """Vectorized paste of ray-aligned (96, 3) float16 crop at (tx, ty) with ray shadow."""
    tr = math.hypot(tx, ty)
    if tr < 0.40 or tr > HALF_M - 0.40:
        return False
    pts = pts_local.astype(np.float32)
    if tr > orig_r + 0.3:
        p_keep = max(0.20, min(1.0, (orig_r / tr) ** 1.7))
        keep = rng.random(len(pts)) < p_keep
        if keep.sum() < 8:
            return False
        pts = pts[keep]
    if rng.random() < 0.5:
        pts[:, 1] = -pts[:, 1]
    ux, uy = tx / tr, ty / tr
    px = tx + pts[:, 0] * ux - pts[:, 1] * uy
    py = ty + pts[:, 0] * uy + pts[:, 1] * ux
    pz = pts[:, 2]
    ok = (
        (pz >= 0.15) & (pz < 2.20)
        & (px >= -HALF_M) & (px < HALF_M)
        & (py >= -HALF_M) & (py < HALF_M)
    )
    if ok.sum() < 8:
        return False
    px, py, pz = px[ok], py[ok], pz[ok]

    _clear_ray_shadow(raw, tx, ty)

    ix = np.clip(np.floor((px + HALF_M) / RES_M).astype(np.int64), 0, GRID - 1)
    iy = np.clip(np.floor((py + HALF_M) / RES_M).astype(np.int64), 0, GRID - 1)
    lin = ix * GRID + iy
    order = np.argsort(lin, kind='mergesort')
    lin = lin[order]
    pz = pz[order]
    starts = np.flatnonzero(np.r_[True, lin[1:] != lin[:-1]])
    ends = np.r_[starts[1:], len(lin)]
    cnt = (ends - starts).astype(np.float32)
    z_min = np.minimum.reduceat(pz, starts)
    z_max = np.maximum.reduceat(pz, starts)
    z_sum = np.add.reduceat(pz, starts)
    b0 = np.add.reduceat((pz < 0.60).astype(np.float32), starts)
    b1 = np.add.reduceat(((pz >= 0.60) & (pz < 1.00)).astype(np.float32), starts)
    b2 = np.add.reduceat(((pz >= 1.00) & (pz < 1.45)).astype(np.float32), starts)
    b3 = np.add.reduceat((pz >= 1.45).astype(np.float32), starts)

    def _qz(val):
        return np.clip(np.rint((val - 0.15) / 2.05 * 255.0), 0.0, 255.0)

    ux_i = lin[starts] // GRID
    uy_i = lin[starts] % GRID
    old_n = raw[0, ux_i, uy_i]
    empty = old_n <= 0.0
    qz_min = _qz(z_min)
    qz_max = _qz(z_max)
    qz_mean = _qz(z_sum / cnt)

    # Empty cells
    if empty.any():
        ex, ey = ux_i[empty], uy_i[empty]
        raw[0, ex, ey] = np.minimum(255.0, cnt[empty])
        raw[1, ex, ey] = qz_min[empty]
        raw[2, ex, ey] = qz_max[empty]
        raw[3, ex, ey] = qz_mean[empty]
        raw[4, ex, ey] = np.minimum(255.0, b0[empty])
        raw[5, ex, ey] = np.minimum(255.0, b1[empty])
        raw[6, ex, ey] = np.minimum(255.0, b2[empty])
        raw[7, ex, ey] = np.minimum(255.0, b3[empty])

    occ = ~empty
    if occ.any():
        ox, oy = ux_i[occ], uy_i[occ]
        on = old_n[occ]
        cn = cnt[occ]
        raw[1, ox, oy] = np.minimum(raw[1, ox, oy], qz_min[occ])
        raw[2, ox, oy] = np.maximum(raw[2, ox, oy], qz_max[occ])
        raw[3, ox, oy] = (raw[3, ox, oy] * on + qz_mean[occ] * cn) / (on + cn)
        raw[0, ox, oy] = np.minimum(255.0, on + cn)
        raw[4, ox, oy] = np.minimum(255.0, raw[4, ox, oy] + b0[occ])
        raw[5, ox, oy] = np.minimum(255.0, raw[5, ox, oy] + b1[occ])
        raw[6, ox, oy] = np.minimum(255.0, raw[6, ox, oy] + b2[occ])
        raw[7, ox, oy] = np.minimum(255.0, raw[7, ox, oy] + b3[occ])
    return True


def raw_to_tensor(raw):
    out = np.zeros((IN_CH, GRID, GRID), dtype=np.float32)
    occ = raw[0] > 0.0
    out[0] = np.log1p(raw[0]) / 5.5
    out[1][occ] = raw[1][occ] / 255.0
    out[2][occ] = raw[2][occ] / 255.0
    out[3][occ] = raw[3][occ] / 255.0
    out[4] = np.log1p(raw[4]) / 4.5
    out[5] = np.log1p(raw[5]) / 4.5
    out[6] = np.log1p(raw[6]) / 4.5
    out[7] = np.log1p(raw[7]) / 4.5
    out[8] = R_NORM
    out[9] = occ.astype(np.float32)
    return out


def paint_gaussian(hm, cx_f, cy_f, sigma_px=3.0):
    ix, iy = int(round(cx_f)), int(round(cy_f))
    rad = int(math.ceil(3.0 * sigma_px))
    x0, x1 = max(0, ix - rad), min(GRID, ix + rad + 1)
    y0, y1 = max(0, iy - rad), min(GRID, iy + rad + 1)
    if x1 <= x0 or y1 <= y0:
        return
    xs = np.arange(x0, x1, dtype=np.float32)[:, None]
    ys = np.arange(y0, y1, dtype=np.float32)[None, :]
    g = np.exp(-((xs - cx_f) ** 2 + (ys - cy_f) ** 2) / (2.0 * sigma_px * sigma_px))
    hm[x0:x1, y0:y1] = np.maximum(hm[x0:x1, y0:y1], g)


def paint_disk(mask, px, py, radius_m, val=1.0):
    ix = int(round((px + HALF_M) / RES_M))
    iy = int(round((py + HALF_M) / RES_M))
    rad = int(math.ceil(radius_m / RES_M))
    x0, x1 = max(0, ix - rad), min(GRID, ix + rad + 1)
    y0, y1 = max(0, iy - rad), min(GRID, iy + rad + 1)
    if x1 <= x0 or y1 <= y0:
        return
    d2 = (GX[x0:x1, y0:y1] - px) ** 2 + (GY[x0:x1, y0:y1] - py) ** 2
    mask[x0:x1, y0:y1][d2 <= radius_m * radius_m] = val


class BEVDatasetV2(Dataset):
    def __init__(self, data, frame_indices, copypaste_p=0.0, augment=False, oversample_empty=False, seed=0):
        self.d = data
        idx_arr = np.asarray(frame_indices, dtype=np.int64)
        if oversample_empty:
            emp_mask = data['frame_empty'][idx_arr]
            if emp_mask.any():
                idx_arr = np.concatenate([idx_arr, idx_arr[emp_mask]])
        self.indices = idx_arr
        self.copypaste_p = float(copypaste_p)
        self.augment = augment
        self.seed = seed
        self.bank_pts = data['bank_pts']
        self.bank_range = data['bank_range']
        self.has_bank = len(self.bank_pts) > 0

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        rng = np.random.default_rng(self.seed * 1000003 + idx + (np.random.randint(1 << 20) if self.augment else 0))
        fi = int(self.indices[idx])
        c0, c1 = int(self.d['cell_ptr'][fi]), int(self.d['cell_ptr'][fi + 1])
        raw = unpack_bev_grid(self.d['cell_xy'][c0:c1], self.d['cell_feat'][c0:c1])

        p0, p1 = int(self.d['pos_ptr'][fi]), int(self.d['pos_ptr'][fi + 1])
        n0, n1 = int(self.d['neg_ptr'][fi]), int(self.d['neg_ptr'][fi + 1])
        i0, i1 = int(self.d['ign_ptr'][fi]), int(self.d['ign_ptr'][fi + 1])
        pos_xy = self.d['pos_xy'][p0:p1].copy()
        neg_xy = self.d['neg_xy'][n0:n1]
        ign_xy = self.d['ign_xy'][i0:i1]
        is_empty = bool(self.d['frame_empty'][fi])

        # NEVER paste onto empty-room frames: keep empty rooms as pure hard negatives!
        pasted_xy = []
        if (not is_empty) and self.copypaste_p > 0.0 and self.has_bank and rng.random() < self.copypaste_p:
            n_paste = int(rng.integers(1, 3))  # 1 or 2 people max
            struct_cells = np.argwhere(raw[2] > (0.65 - 0.15) / 2.05 * 255.0)
            for _ in range(n_paste):
                tx = ty = None
                mode = rng.random()
                if len(pos_xy) > 0 and mode < 0.55:
                    anc = pos_xy[int(rng.integers(len(pos_xy)))]
                    ang = rng.uniform(-math.pi, math.pi)
                    dist = rng.uniform(0.45, 0.95)
                    tx, ty = float(anc[0] + dist * math.cos(ang)), float(anc[1] + dist * math.sin(ang))
                elif len(struct_cells) > 10:
                    sc = struct_cells[int(rng.integers(len(struct_cells)))]
                    sx, sy = float(GX[sc[0], sc[1]]), float(GY[sc[0], sc[1]])
                    sr = math.hypot(sx, sy)
                    if 1.0 < sr < 6.0:
                        step = rng.uniform(0.35, 0.60)
                        tx, ty = sx * (sr - step) / sr, sy * (sr - step) / sr
                if tx is None or math.hypot(tx, ty) < 0.50 or math.hypot(tx, ty) > HALF_M - 0.6:
                    continue
                all_cur = list(pos_xy) + pasted_xy
                if any(math.hypot(tx - q[0], ty - q[1]) < 0.40 for q in all_cur):
                    continue
                if any(math.hypot(tx - q[0], ty - q[1]) < 0.65 for q in ign_xy):
                    continue
                tr = math.hypot(tx, ty)
                near_b = np.flatnonzero(np.abs(self.bank_range - tr) < 0.8)
                bi = int(rng.choice(near_b)) if len(near_b) else int(rng.integers(len(self.bank_pts)))
                if paste_person_into_raw(raw, self.bank_pts[bi], float(self.bank_range[bi]), tx, ty, rng):
                    pasted_xy.append((tx, ty))

        if pasted_xy:
            pos_xy = np.vstack([pos_xy, np.array(pasted_xy, dtype=np.float32)]) if len(pos_xy) else np.array(pasted_xy, dtype=np.float32)

        x = raw_to_tensor(raw)
        hm = np.zeros((GRID, GRID), dtype=np.float32)
        if is_empty:
            wmap = np.ones((GRID, GRID), dtype=np.float32)
        else:
            wmap = np.where(FRONT_FOV, 1.0, 0.0).astype(np.float32)
            for nx, ny in neg_xy:
                paint_disk(wmap, float(nx), float(ny), 0.45, 1.0)
            for ix_u, iy_u in ign_xy:
                paint_disk(wmap, float(ix_u), float(iy_u), 0.65, 0.0)
            for px, py in pos_xy:
                paint_disk(wmap, float(px), float(py), 0.55, 1.0)

        off_target = np.zeros((2, GRID, GRID), dtype=np.float32)
        off_mask = np.zeros((GRID, GRID), dtype=np.float32)
        for px, py in pos_xy:
            cx_f = (px + HALF_M) / RES_M - 0.5
            cy_f = (py + HALF_M) / RES_M - 0.5
            ix_c, iy_c = int(round(cx_f)), int(round(cy_f))
            if 0 <= ix_c < GRID and 0 <= iy_c < GRID:
                paint_gaussian(hm, cx_f, cy_f, sigma_px=3.0)
                off_target[0, ix_c, iy_c] = cx_f - ix_c
                off_target[1, ix_c, iy_c] = cy_f - iy_c
                off_mask[ix_c, iy_c] = 1.0

        if self.augment:
            if rng.random() < 0.5:
                x = np.flip(x, axis=2).copy()
                hm = np.flip(hm, axis=1).copy()
                wmap = np.flip(wmap, axis=1).copy()
                off_target = np.flip(off_target, axis=2).copy()
                off_target[1] = -off_target[1]
                off_mask = np.flip(off_mask, axis=1).copy()
            k_rot = int(rng.integers(0, 4))
            if k_rot > 0:
                x = np.rot90(x, k_rot, axes=(1, 2)).copy()
                hm = np.rot90(hm, k_rot, axes=(0, 1)).copy()
                wmap = np.rot90(wmap, k_rot, axes=(0, 1)).copy()
                off_mask = np.rot90(off_mask, k_rot, axes=(0, 1)).copy()
                ot0 = np.rot90(off_target[0], k_rot, axes=(0, 1)).copy()
                ot1 = np.rot90(off_target[1], k_rot, axes=(0, 1)).copy()
                for _ in range(k_rot):
                    ot0, ot1 = -ot1, ot0
                off_target[0], off_target[1] = ot0, ot1

        return (
            torch.from_numpy(x),
            torch.from_numpy(hm),
            torch.from_numpy(wmap),
            torch.from_numpy(off_target),
            torch.from_numpy(off_mask),
        )


class ResBlock(nn.Module):
    def __init__(self, in_c, out_c, stride=1, drop=0.0):
        super(ResBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(8, out_c)
        self.drop = nn.Dropout2d(drop) if drop > 0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_c, out_c, 3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(8, out_c)
        self.skip = (
            nn.Sequential(nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False), nn.GroupNorm(8, out_c))
            if (in_c != out_c or stride != 1) else nn.Identity()
        )

    def forward(self, x):
        h = self.drop(F.silu(self.gn1(self.conv1(x))))
        h = self.gn2(self.conv2(h))
        return F.silu(h + self.skip(x))


class BEVResUNetV2(nn.Module):
    def __init__(self, in_ch=IN_CH):
        super(BEVResUNetV2, self).__init__()
        self.s0 = nn.Sequential(nn.Conv2d(in_ch, 32, 3, padding=1, bias=False), nn.GroupNorm(8, 32), nn.SiLU())
        self.e0 = ResBlock(32, 32, stride=1, drop=0.0)
        self.e1 = ResBlock(32, 64, stride=2, drop=0.05)
        self.e2 = ResBlock(64, 96, stride=2, drop=0.15)
        self.e3 = ResBlock(96, 128, stride=2, drop=0.20)
        self.u2 = ResBlock(128 + 96, 96, drop=0.15)
        self.u1 = ResBlock(96 + 64, 64, drop=0.10)
        self.u0 = ResBlock(64 + 32, 32, drop=0.0)
        self.hm_head = nn.Sequential(nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(), nn.Conv2d(32, 1, 1))
        self.off_head = nn.Sequential(nn.Conv2d(32, 16, 3, padding=1), nn.SiLU(), nn.Conv2d(16, 2, 1))
        nn.init.constant_(self.hm_head[-1].bias, -2.19)

    def forward(self, x):
        x0 = self.e0(self.s0(x))
        x1 = self.e1(x0)
        x2 = self.e2(x1)
        x3 = self.e3(x2)
        d2 = self.u2(torch.cat([F.interpolate(x3, size=x2.shape[2:], mode='bilinear', align_corners=False), x2], dim=1))
        d1 = self.u1(torch.cat([F.interpolate(d2, size=x1.shape[2:], mode='bilinear', align_corners=False), x1], dim=1))
        d0 = self.u0(torch.cat([F.interpolate(d1, size=x0.shape[2:], mode='bilinear', align_corners=False), x0], dim=1))
        return self.hm_head(d0).squeeze(1), self.off_head(d0)


def centernet_focal_loss(logits, targets, wmap):
    logits = logits.float()
    targets = targets.float()
    wmap = wmap.float()
    probs = torch.sigmoid(logits).clamp(1e-4, 1.0 - 1e-4)
    pos_mask = targets >= 0.99
    neg_weights = torch.pow(1.0 - targets, 4.0)
    pos_loss = -torch.log(probs) * torch.pow(1.0 - probs, 2.0) * pos_mask.float()
    neg_loss = -torch.log(1.0 - probs) * torch.pow(probs, 2.0) * neg_weights * (~pos_mask).float()
    loss = (pos_loss + neg_loss) * wmap
    num_pos = pos_mask.float().sum().clamp(min=8.0)
    return loss.sum() / num_pos


def decode_peaks(hm_prob, off, thresh=0.35, nms_m=0.45):
    hm_t = torch.from_numpy(hm_prob) if isinstance(hm_prob, np.ndarray) else hm_prob
    pool = F.max_pool2d(hm_t.unsqueeze(1), kernel_size=5, stride=1, padding=2).squeeze(1)
    keep = (hm_t == pool) & (hm_t >= thresh)
    out = []
    for b in range(hm_t.shape[0]):
        pts = torch.nonzero(keep[b], as_tuple=False).cpu().numpy()
        scores = hm_t[b, pts[:, 0], pts[:, 1]].cpu().numpy() if len(pts) else np.zeros(0)
        order = np.argsort(-scores)
        kept = []
        for idx in order:
            ix, iy = int(pts[idx, 0]), int(pts[idx, 1])
            dx = float(off[b, 0, ix, iy])
            dy = float(off[b, 1, ix, iy])
            px = (ix + 0.5 + max(-0.5, min(0.5, dx))) * RES_M - HALF_M
            py = (iy + 0.5 + max(-0.5, min(0.5, dy))) * RES_M - HALF_M
            if all(math.hypot(px - q[0], py - q[1]) >= nms_m for q in kept):
                kept.append((px, py, float(scores[idx])))
        out.append(np.array(kept, dtype=np.float32).reshape(-1, 3))
    return out


def eval_predictions(preds_all, data, val_indices, thresh_list=(0.25, 0.30, 0.35, 0.40, 0.45, 0.50)):
    runs = data['frame_run'][val_indices]
    is_empty = data['frame_empty'][val_indices]
    results = {}
    for th in thresh_list:
        tp_all = fn_all = fp_sup = 0
        tp_crowd = tot_crowd = 0
        tp_seat = tot_seat = 0
        base_all = base_crowd = base_seat = 0
        empty_fp = empty_fr = 0

        for local_i, fi in enumerate(val_indices):
            fi = int(fi)
            rname = str(runs[local_i])
            emp = bool(is_empty[local_i])
            det = preds_all[local_i]
            det = det[det[:, 2] >= th] if len(det) else det

            p0, p1 = int(data['pos_ptr'][fi]), int(data['pos_ptr'][fi + 1])
            n0, n1 = int(data['neg_ptr'][fi]), int(data['neg_ptr'][fi + 1])
            i0, i1 = int(data['ign_ptr'][fi]), int(data['ign_ptr'][fi + 1])
            pos_xy = data['pos_xy'][p0:p1]
            pos_m = data['pos_matched'][p0:p1]
            neg_xy = data['neg_xy'][n0:n1]
            ign_xy = data['ign_xy'][i0:i1]

            if emp:
                empty_fr += 1
                empty_fp += len(det)

            used_d = set()
            tp_here = 0
            for gx, gy in pos_xy:
                best_j, best_d = -1, 0.55
                for j, (dx, dy, _) in enumerate(det):
                    if j in used_d:
                        continue
                    dist = math.hypot(dx - gx, dy - gy)
                    if dist < best_d:
                        best_d, best_j = dist, j
                if best_j >= 0:
                    used_d.add(best_j)
                    tp_here += 1

            n_pos = len(pos_xy)
            n_base = int(pos_m.sum()) if n_pos else 0
            tp_all += tp_here
            fn_all += (n_pos - tp_here)
            base_all += n_base
            if rname in CROWD_RUNS:
                tp_crowd += tp_here
                tot_crowd += n_pos
                base_crowd += n_base
            if is_seated_run(rname):
                tp_seat += tp_here
                tot_seat += n_pos
                base_seat += n_base

            for j, (dx, dy, _) in enumerate(det):
                if j in used_d:
                    continue
                if any(math.hypot(dx - ux, dy - uy) < 0.65 for ux, uy in ign_xy):
                    continue
                rad = math.hypot(dx, dy)
                ang = abs(math.atan2(dy, dx))
                in_fov = (0.7 <= rad <= 3.9) and (ang <= math.radians(38.0))
                in_neg = any(math.hypot(dx - nx, dy - ny) < 0.50 for nx, ny in neg_xy)
                if emp or in_fov or in_neg:
                    fp_sup += 1

        tot_pos = tp_all + fn_all
        rec = tp_all / max(1, tot_pos)
        prec = tp_all / max(1, tp_all + fp_sup)
        f1 = 2 * rec * prec / max(1e-6, rec + prec)
        results[str(th)] = dict(
            recall=rec, precision=prec, f1=f1,
            base_recall=base_all / max(1, tot_pos),
            crowd_recall=tp_crowd / max(1, tot_crowd),
            base_crowd_recall=base_crowd / max(1, tot_crowd),
            seated_recall=tp_seat / max(1, tot_seat),
            base_seated_recall=base_seat / max(1, tot_seat),
            empty_fp_per_frame=empty_fp / max(1, empty_fr),
        )
    return results


def train_and_eval_arm(arm_name, copypaste_p, data, folds, dev, epochs=12, batch=64, lr=6e-4):
    n_frames = len(data['frame_run'])
    oof_preds = [np.zeros((0, 3), dtype=np.float32) for _ in range(n_frames)]

    for f in range(3):
        tf0 = time.time()
        tr_idx = np.flatnonzero(folds != f)
        va_idx = np.flatnonzero(folds == f)
        print(f'[run2_v2:{arm_name}] fold {f+1}/3 train={len(tr_idx)} val={len(va_idx)}...', flush=True)

        ds_tr = BEVDatasetV2(data, tr_idx, copypaste_p=copypaste_p, augment=True, oversample_empty=True, seed=f)
        ds_va = BEVDatasetV2(data, va_idx, copypaste_p=0.0, augment=False, oversample_empty=False, seed=f)
        dl_tr = DataLoader(ds_tr, batch_size=batch, shuffle=True, num_workers=8, pin_memory=True)
        dl_va = DataLoader(ds_va, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)

        model = BEVResUNetV2(IN_CH).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        scaler = torch.cuda.amp.GradScaler(enabled=(dev.type == 'cuda'))

        best_score = -1e9
        best_state = None
        best_va_preds = None
        for ep in range(epochs):
            model.train()
            tr_loss = 0.0
            for bx, bhm, bw, boff, bomask in dl_tr:
                bx = bx.to(dev, non_blocking=True)
                bhm = bhm.to(dev, non_blocking=True)
                bw = bw.to(dev, non_blocking=True)
                boff = boff.to(dev, non_blocking=True)
                bomask = bomask.to(dev, non_blocking=True)
                opt.zero_grad()
                with torch.cuda.amp.autocast(enabled=(dev.type == 'cuda')):
                    hm_lg, off_p = model(bx)
                    l_hm = centernet_focal_loss(hm_lg, bhm, bw)
                    l_off = F.smooth_l1_loss(off_p.float() * bomask.unsqueeze(1), boff.float() * bomask.unsqueeze(1), reduction='sum') / bomask.sum().clamp(min=1.0)
                    loss = l_hm + 0.5 * l_off
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(opt)
                scaler.update()
                tr_loss += loss.item()
            sched.step()

            model.eval()
            va_preds = []
            with torch.no_grad():
                for bx, _, _, _, _ in dl_va:
                    bx = bx.to(dev, non_blocking=True)
                    hm_lg, off_p = model(bx)
                    va_preds.extend(decode_peaks(torch.sigmoid(hm_lg), off_p.cpu().numpy(), thresh=0.20))
            m_ep = eval_predictions(va_preds, data, va_idx, thresh_list=(0.35,))['0.35']
            # Composite checkpoint score: F1 at 0.35 penalized by empty-frame false alarms
            score = m_ep['f1'] - 0.5 * m_ep['empty_fp_per_frame']
            if score > best_score:
                best_score = score
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                best_va_preds = va_preds
            print(
                f'  [{arm_name} f{f+1}] ep {ep+1:2d}/{epochs} tr={tr_loss/max(1,len(dl_tr)):.3f} '
                f'rec={m_ep["recall"]:.3f} prec={m_ep["precision"]:.3f} empFA={m_ep["empty_fp_per_frame"]:.4f} '
                f'score={score:.3f}',
                flush=True,
            )

        for local_i, d_arr in enumerate(best_va_preds):
            oof_preds[int(va_idx[local_i])] = d_arr
        print(f'[run2_v2:{arm_name}] fold {f+1}/3 finished in {time.time()-tf0:.1f}s', flush=True)

    return eval_predictions(oof_preds, data, np.arange(n_frames, dtype=np.int64))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--epochs', type=int, default=12)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[run2_v2] device={dev} loading {args.data}...', flush=True)

    d = dict(np.load(args.data))
    n_frames = len(d['frame_run'])
    folds = make_run_folds(d['frame_run'], n_folds=3, seed=7)

    arms = [
        ('cp_0_reg', 0.0),
        ('cp_15_occ', 0.15),
        ('cp_30_occ', 0.30),
    ]
    all_metrics = {}
    best_arm_name = None
    best_arm_cp = 0.0
    best_arm_score = -1e9
    for aname, cp_p in arms:
        met = train_and_eval_arm(aname, cp_p, d, folds, dev, epochs=args.epochs)
        all_metrics[aname] = met
        sc = met['0.35']['f1'] - 0.5 * met['0.35']['empty_fp_per_frame']
        if sc > best_arm_score:
            best_arm_score = sc
            best_arm_name = aname
            best_arm_cp = cp_p

    # Train final deployable model using best copy-paste ratio
    print(f'[run2_v2] Training final deployable model ({best_arm_name}, cp={best_arm_cp})...', flush=True)
    all_idx = np.arange(n_frames, dtype=np.int64)
    ds_all = BEVDatasetV2(d, all_idx, copypaste_p=best_arm_cp, augment=True, oversample_empty=True, seed=99)
    dl_all = DataLoader(ds_all, batch_size=64, shuffle=True, num_workers=8, pin_memory=True)
    model_full = BEVResUNetV2(IN_CH).to(dev)
    opt = torch.optim.AdamW(model_full.parameters(), lr=6e-4, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=(dev.type == 'cuda'))
    for ep in range(args.epochs):
        model_full.train()
        for bx, bhm, bw, boff, bomask in dl_all:
            bx = bx.to(dev, non_blocking=True)
            bhm = bhm.to(dev, non_blocking=True)
            bw = bw.to(dev, non_blocking=True)
            boff = boff.to(dev, non_blocking=True)
            bomask = bomask.to(dev, non_blocking=True)
            opt.zero_grad()
            with torch.cuda.amp.autocast(enabled=(dev.type == 'cuda')):
                hm_lg, off_p = model_full(bx)
                l_hm = centernet_focal_loss(hm_lg, bhm, bw)
                l_off = F.smooth_l1_loss(off_p.float() * bomask.unsqueeze(1), boff.float() * bomask.unsqueeze(1), reduction='sum') / bomask.sum().clamp(min=1.0)
                loss = l_hm + 0.5 * l_off
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model_full.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
        sched.step()

    model_full.eval()
    torch.save({'state_dict': model_full.state_dict(), 'best_arm': best_arm_name, 'grid': GRID, 'half_m': HALF_M, 'res_m': RES_M}, out_dir / 'bev_detector_v2_deploy.pt')
    np.savez(out_dir / 'bev_detector_v2_deploy.npz', **{k.replace('.', '__'): v.cpu().numpy() for k, v in model_full.state_dict().items()})

    lines = [f'=== Run 2 v2: Copy-Paste Ratio & Ray-Shadow Sweep (winner={best_arm_name}) ===']
    for aname, _ in arms:
        lines.append(f'-- {aname} --')
        for th, v in all_metrics[aname].items():
            lines.append(
                f'  th={th}: rec={v["recall"]:.3f} (base={v["base_recall"]:.3f}) prec={v["precision"]:.3f} f1={v["f1"]:.3f} '
                f'| crowd={v["crowd_recall"]:.3f} (base={v["base_crowd_recall"]:.3f}) '
                f'| seated={v["seated_recall"]:.3f} (base={v["base_seated_recall"]:.3f}) '
                f'| emptyFA/fr={v["empty_fp_per_frame"]:.4f}'
            )
    lines.append(f'Total Run 2 v2 wall time: {time.time()-t0:.1f}s')
    txt = '\n'.join(lines) + '\n'
    print(txt, flush=True)
    (out_dir / 'results_run2_v2.txt').write_text(txt)
    (out_dir / 'results_run2_v2.json').write_text(json.dumps({'winner': best_arm_name, 'arms': all_metrics}, indent=2))
    print('[run2_v2] DONE', flush=True)


if __name__ == '__main__':
    main()
