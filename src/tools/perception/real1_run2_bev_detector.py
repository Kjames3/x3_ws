#!/usr/bin/env python3
"""Run 2: Learned BEV Multi-Slice Lidar Person Detector (Python 3.8 + CUDA).

Trains a lightweight CenterNet-style 2D ResUNet on 200x200 (0.08 m/cell, +-8 m)
8-band+range BEV grids extracted from 55 real runs, with strict supervised/ignore
masking and a 2-arm ablation (3-fold run-grouped CV):
  Arm 1: real_only      -- real BEV frames only (+ flip/90-deg rotation aug)
  Arm 2: real_copypaste -- real BEV frames + real-person copy-paste crowd &
                           beside-structure augmentation (zero synthetic sparsity gap)

Compares out-of-fold recall on crowds, seated people, and empty-frame false alarms
directly against the live heuristic `person_candidates.extract(peaks=True)`.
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
IN_CH = 10  # [log_n, min_z, max_z, mean_z, b0, b1, b2, b3, range_norm, occ]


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
    r_norm = np.clip(np.hypot(gx, gy) / HALF_M, 0.0, 1.5).astype(np.float32)
    bearing = np.arctan2(gy, gx)
    rad = np.hypot(gx, gy)
    front_fov = (rad >= 0.7) & (rad <= 3.9) & (np.abs(bearing) <= math.radians(38.0))
    return gx, gy, r_norm, front_fov


GX, GY, R_NORM, FRONT_FOV = precompute_static_chans()


def unpack_bev_grid(cxy, cfeat):
    """Return dense (8, GRID, GRID) raw feature grid: [n_pts, min_z_q, max_z_q, mean_z_q, b0..b3]."""
    raw = np.zeros((8, GRID, GRID), dtype=np.float32)
    if len(cxy):
        ix = cxy[:, 0].astype(np.int64)
        iy = cxy[:, 1].astype(np.int64)
        for ch in range(8):
            raw[ch, ix, iy] = cfeat[:, ch].astype(np.float32)
    return raw


def paste_person_into_raw(raw, pts_local, orig_r, tx, ty, rng):
    """Paste ray-aligned (96, 3) float16 crop (along, across, z) at robot-frame (tx, ty)."""
    tr = math.hypot(tx, ty)
    if tr < 0.35 or tr > HALF_M - 0.35:
        return False
    pts = pts_local.astype(np.float32)
    # Thin points if pasting farther out than original range (density ~ 1/r^2)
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
    ix = np.clip(np.floor((px + HALF_M) / RES_M).astype(np.int64), 0, GRID - 1)
    iy = np.clip(np.floor((py + HALF_M) / RES_M).astype(np.int64), 0, GRID - 1)
    qz = np.clip(np.rint((pz - 0.15) / 2.05 * 255.0), 0.0, 255.0)
    b0 = (pz < 0.60).astype(np.float32)
    b1 = ((pz >= 0.60) & (pz < 1.00)).astype(np.float32)
    b2 = ((pz >= 1.00) & (pz < 1.45)).astype(np.float32)
    b3 = (pz >= 1.45).astype(np.float32)

    for k in range(len(ix)):
        cx, cy = ix[k], iy[k]
        old_n = raw[0, cx, cy]
        z_val = qz[k]
        if old_n <= 0.0:
            raw[0, cx, cy] = 1.0
            raw[1, cx, cy] = z_val
            raw[2, cx, cy] = z_val
            raw[3, cx, cy] = z_val
        else:
            new_n = min(255.0, old_n + 1.0)
            raw[1, cx, cy] = min(raw[1, cx, cy], z_val)
            raw[2, cx, cy] = max(raw[2, cx, cy], z_val)
            raw[3, cx, cy] = (raw[3, cx, cy] * old_n + z_val) / (old_n + 1.0)
            raw[0, cx, cy] = new_n
        raw[4, cx, cy] = min(255.0, raw[4, cx, cy] + b0[k])
        raw[5, cx, cy] = min(255.0, raw[5, cx, cy] + b1[k])
        raw[6, cx, cy] = min(255.0, raw[6, cx, cy] + b2[k])
        raw[7, cx, cy] = min(255.0, raw[7, cx, cy] + b3[k])
    return True


def raw_to_tensor(raw):
    """Convert raw (8, G, G) into normalized (10, G, G) network input."""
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
    """Paint truncated 2D Gaussian onto hm (GRID, GRID) around float cell (cx_f, cy_f)."""
    ix = int(round(cx_f))
    iy = int(round(cy_f))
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


class BEVDataset(Dataset):
    def __init__(self, data, frame_indices, copypaste=False, augment=False, seed=0):
        self.d = data
        self.indices = np.asarray(frame_indices, dtype=np.int64)
        self.copypaste = copypaste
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

        # Copy-paste real person crops to form synthetic-free crowds & beside-furniture cases
        pasted_xy = []
        if self.copypaste and self.has_bank and rng.random() < 0.65:
            n_paste = int(rng.integers(1, 4))
            # Collect structure cells (height > 0.65 m) for beside-desk placement
            struct_cells = np.argwhere(raw[2] > (0.65 - 0.15) / 2.05 * 255.0)
            for k in range(n_paste):
                tx = ty = None
                mode = rng.random()
                if len(pos_xy) > 0 and mode < 0.50:
                    # Crowd neighbor: 0.42 to 0.95 m from an existing person
                    anc = pos_xy[int(rng.integers(len(pos_xy)))]
                    ang = rng.uniform(-math.pi, math.pi)
                    dist = rng.uniform(0.42, 0.95)
                    tx, ty = float(anc[0] + dist * math.cos(ang)), float(anc[1] + dist * math.sin(ang))
                elif len(struct_cells) > 10 and mode < 0.85:
                    # Beside real desk/wall: step 0.35-0.60 m toward robot
                    sc = struct_cells[int(rng.integers(len(struct_cells)))]
                    sx = float(GX[sc[0], sc[1]])
                    sy = float(GY[sc[0], sc[1]])
                    sr = math.hypot(sx, sy)
                    if 1.0 < sr < 6.5:
                        step = rng.uniform(0.35, 0.60)
                        tx, ty = sx * (sr - step) / sr, sy * (sr - step) / sr
                else:
                    r_t = rng.uniform(0.8, 6.0)
                    a_t = rng.uniform(-math.pi, math.pi)
                    tx, ty = r_t * math.cos(a_t), r_t * math.sin(a_t)

                if tx is None or math.hypot(tx, ty) < 0.45 or math.hypot(tx, ty) > HALF_M - 0.5:
                    continue
                # Ensure not overlapping existing/pasted person within 0.36 m or ign_xy
                all_cur = list(pos_xy) + pasted_xy
                if any(math.hypot(tx - q[0], ty - q[1]) < 0.36 for q in all_cur):
                    continue
                if any(math.hypot(tx - q[0], ty - q[1]) < 0.60 for q in ign_xy):
                    continue

                tr = math.hypot(tx, ty)
                # Prefer a real person crop recorded near this range
                near_b = np.flatnonzero(np.abs(self.bank_range - tr) < 1.0)
                bi = int(rng.choice(near_b)) if len(near_b) else int(rng.integers(len(self.bank_pts)))
                if paste_person_into_raw(raw, self.bank_pts[bi], float(self.bank_range[bi]), tx, ty, rng):
                    pasted_xy.append((tx, ty))

        if pasted_xy:
            pos_xy = np.vstack([pos_xy, np.array(pasted_xy, dtype=np.float32)]) if len(pos_xy) else np.array(pasted_xy, dtype=np.float32)

        x = raw_to_tensor(raw)

        # Build supervision heatmap, weight mask, and center offset map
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
            ix_c = int(round(cx_f))
            iy_c = int(round(cy_f))
            if 0 <= ix_c < GRID and 0 <= iy_c < GRID:
                paint_gaussian(hm, cx_f, cy_f, sigma_px=3.0)
                off_target[0, ix_c, iy_c] = cx_f - ix_c
                off_target[1, ix_c, iy_c] = cy_f - iy_c
                off_mask[ix_c, iy_c] = 1.0

        # Augment: left-right flip (y -> -y) and/or 90-degree rotations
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
    def __init__(self, in_c, out_c, stride=1):
        super(ResBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(8, out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(8, out_c)
        self.skip = (
            nn.Sequential(nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False), nn.GroupNorm(8, out_c))
            if (in_c != out_c or stride != 1) else nn.Identity()
        )

    def forward(self, x):
        h = F.silu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.silu(h + self.skip(x))


class BEVResUNet(nn.Module):
    def __init__(self, in_ch=IN_CH):
        super(BEVResUNet, self).__init__()
        self.s0 = nn.Sequential(nn.Conv2d(in_ch, 32, 3, padding=1, bias=False), nn.GroupNorm(8, 32), nn.SiLU())
        self.e0 = ResBlock(32, 32, stride=1)      # 200x200
        self.e1 = ResBlock(32, 64, stride=2)      # 100x100
        self.e2 = ResBlock(64, 96, stride=2)      # 50x50
        self.e3 = ResBlock(96, 128, stride=2)     # 25x25
        self.u2 = ResBlock(128 + 96, 96)
        self.u1 = ResBlock(96 + 64, 64)
        self.u0 = ResBlock(64 + 32, 32)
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
    num_pos = pos_mask.float().sum().clamp(min=1.0)
    return loss.sum() / num_pos


def decode_peaks(hm_prob, off, thresh=0.35, nms_m=0.45):
    """hm_prob: (B, G, G) numpy or tensor, off: (B, 2, G, G). Returns list of (K, 3) [x, y, score]."""
    if isinstance(hm_prob, np.ndarray):
        hm_t = torch.from_numpy(hm_prob)
    else:
        hm_t = hm_prob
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
    """Score BEV detections vs ground-truth pos_xy and compare with heuristic extract(peaks=True)."""
    runs = data['frame_run'][val_indices]
    is_empty = data['frame_empty'][val_indices]
    # Note: preds_all has detections at threshold >= 0.20 so we can sweep higher thresholds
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

            # Match detections to pos_xy (greedy nearest within 0.55 m)
            used_d = set()
            tp_here = 0
            for gx, gy in pos_xy:
                best_j = -1
                best_d = 0.55
                for j, (dx, dy, _) in enumerate(det):
                    if j in used_d:
                        continue
                    dist = math.hypot(dx - gx, dy - gy)
                    if dist < best_d:
                        best_d = dist
                        best_j = j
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

            # Count FPs only inside supervised regions (empty runs, front FOV, or neg_xy)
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
        results[str(th)] = dict(
            recall=rec, precision=prec,
            base_recall=base_all / max(1, tot_pos),
            crowd_recall=tp_crowd / max(1, tot_crowd),
            base_crowd_recall=base_crowd / max(1, tot_crowd),
            seated_recall=tp_seat / max(1, tot_seat),
            base_seated_recall=base_seat / max(1, tot_seat),
            empty_fp_per_frame=empty_fp / max(1, empty_fr),
            tot_pos=int(tot_pos), tot_crowd=int(tot_crowd), tot_seat=int(tot_seat),
            empty_frames=int(empty_fr),
        )
    return results


def train_and_eval_arm(arm_name, copypaste, data, folds, dev, epochs=16, batch=48, lr=1.5e-3):
    n_frames = len(data['frame_run'])
    oof_preds = [np.zeros((0, 3), dtype=np.float32) for _ in range(n_frames)]

    for f in range(3):
        tf0 = time.time()
        tr_idx = np.flatnonzero(folds != f)
        va_idx = np.flatnonzero(folds == f)
        print(f'[run2:{arm_name}] fold {f+1}/3 train={len(tr_idx)} val={len(va_idx)}...', flush=True)

        ds_tr = BEVDataset(data, tr_idx, copypaste=copypaste, augment=True, seed=f)
        ds_va = BEVDataset(data, va_idx, copypaste=False, augment=False, seed=f)
        dl_tr = DataLoader(ds_tr, batch_size=batch, shuffle=True, num_workers=8, pin_memory=True)
        dl_va = DataLoader(ds_va, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)

        model = BEVResUNet(IN_CH).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        scaler = torch.cuda.amp.GradScaler(enabled=(dev.type == 'cuda'))

        best_loss = float('inf')
        best_state = None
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
                scaler.step(opt)
                scaler.update()
                tr_loss += loss.item()
            sched.step()

            model.eval()
            va_loss = 0.0
            with torch.no_grad():
                for bx, bhm, bw, boff, bomask in dl_va:
                    bx = bx.to(dev, non_blocking=True)
                    bhm = bhm.to(dev, non_blocking=True)
                    bw = bw.to(dev, non_blocking=True)
                    boff = boff.to(dev, non_blocking=True)
                    bomask = bomask.to(dev, non_blocking=True)
                    with torch.cuda.amp.autocast(enabled=(dev.type == 'cuda')):
                        hm_lg, off_p = model(bx)
                        l_hm = centernet_focal_loss(hm_lg, bhm, bw)
                        l_off = F.smooth_l1_loss(off_p.float() * bomask.unsqueeze(1), boff.float() * bomask.unsqueeze(1), reduction='sum') / bomask.sum().clamp(min=1.0)
                        va_loss += (l_hm + 0.5 * l_off).item()
            va_loss /= max(1, len(dl_va))
            if va_loss < best_loss:
                best_loss = va_loss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            print(f'  [{arm_name} f{f+1}] ep {ep+1:2d}/{epochs} tr={tr_loss/max(1,len(dl_tr)):.3f} va={va_loss:.3f}', flush=True)

        model.load_state_dict(best_state)
        model.eval()
        cur = 0
        with torch.no_grad():
            for bx, _, _, _, _ in dl_va:
                bx = bx.to(dev, non_blocking=True)
                hm_lg, off_p = model(bx)
                dets = decode_peaks(torch.sigmoid(hm_lg), off_p.cpu().numpy(), thresh=0.20)
                for d_arr in dets:
                    oof_preds[int(va_idx[cur])] = d_arr
                    cur += 1
        print(f'[run2:{arm_name}] fold {f+1}/3 finished in {time.time()-tf0:.1f}s', flush=True)

    all_idx = np.arange(n_frames, dtype=np.int64)
    metrics = eval_predictions(oof_preds, data, all_idx)
    return metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--epochs', type=int, default=16)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[run2] device={dev} loading {args.data}...', flush=True)

    d = dict(np.load(args.data))
    n_frames = len(d['frame_run'])
    folds = make_run_folds(d['frame_run'], n_folds=3, seed=7)
    print(f'[run2] {n_frames} frames, {len(d["pos_xy"])} pos, {len(d["bank_pts"])} person crops', flush=True)

    m_arm1 = train_and_eval_arm('real_only', False, d, folds, dev, epochs=args.epochs)
    m_arm2 = train_and_eval_arm('real_copypaste', True, d, folds, dev, epochs=args.epochs)

    # Train final deployable Arm 2 model on all frames
    print('[run2] Training final deployable BEV model (real_copypaste) on all frames...', flush=True)
    all_idx = np.arange(n_frames, dtype=np.int64)
    ds_all = BEVDataset(d, all_idx, copypaste=True, augment=True, seed=99)
    dl_all = DataLoader(ds_all, batch_size=48, shuffle=True, num_workers=8, pin_memory=True)
    model_full = BEVResUNet(IN_CH).to(dev)
    opt = torch.optim.AdamW(model_full.parameters(), lr=1.5e-3, weight_decay=2e-4)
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
            scaler.step(opt)
            scaler.update()
        sched.step()

    model_full.eval()
    torch.save({'state_dict': model_full.state_dict(), 'grid': GRID, 'half_m': HALF_M, 'res_m': RES_M}, out_dir / 'bev_detector_deploy.pt')
    np.savez(out_dir / 'bev_detector_deploy.npz', **{k.replace('.', '__'): v.cpu().numpy() for k, v in model_full.state_dict().items()})

    # Benchmark latency (batch=1 frame)
    dummy = torch.randn(1, IN_CH, GRID, GRID, device=dev)
    with torch.no_grad():
        for _ in range(20):
            _ = model_full(dummy)
        if dev.type == 'cuda':
            torch.cuda.synchronize()
        tb = time.perf_counter()
        for _ in range(200):
            _ = model_full(dummy)
        if dev.type == 'cuda':
            torch.cuda.synchronize()
        gpu_ms = (time.perf_counter() - tb) / 200.0 * 1000.0

    lines = ['=== Run 2: 3-Fold Run-Grouped CV BEV Detector vs extract(peaks=True) ===']
    for arm_name, met in [('real_only', m_arm1), ('real_copypaste', m_arm2)]:
        lines.append(f'-- {arm_name} --')
        for th, v in met.items():
            lines.append(
                f'  th={th}: rec={v["recall"]:.3f} (base={v["base_recall"]:.3f}) prec={v["precision"]:.3f} '
                f'| crowd={v["crowd_recall"]:.3f} (base={v["base_crowd_recall"]:.3f}) '
                f'| seated={v["seated_recall"]:.3f} (base={v["base_seated_recall"]:.3f}) '
                f'| emptyFA/fr={v["empty_fp_per_frame"]:.4f}'
            )
    lines.append(f'BEVResUNet latency (1x{IN_CH}x{GRID}x{GRID}): GPU={gpu_ms:.2f} ms')
    lines.append(f'Total Run 2 wall time: {time.time()-t0:.1f}s')

    txt = '\n'.join(lines) + '\n'
    print(txt, flush=True)
    (out_dir / 'results_run2.txt').write_text(txt)
    (out_dir / 'results_run2.json').write_text(json.dumps({'real_only': m_arm1, 'real_copypaste': m_arm2, 'gpu_ms_b1': gpu_ms}, indent=2))
    print('[run2] DONE', flush=True)


if __name__ == '__main__':
    main()
