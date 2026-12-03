"""lidar_person_tracker.py -- people held by the Livox once the camera has confirmed them.

Why: in a busy lab (2026-10-22) the camera estimate had nobody 21% of the time; 139 of
354 dropouts began with the person closer than 1 m, where the camera cannot see them,
and 127 of the 142 long ones came back under a NEW id (684 ids in 3 h).  The Livox sees
the whole circle at 10 Hz and down to ~0.1 m, so it can hold the position and the
identity through those gaps.

Rules (scope approved 2026-10-30):

  * Birth only where a camera detection (C3, src/c3_live.py) lands on a person-sized
    lidar cluster (/livox/person_candidates).  Clusters alone never make a person.
  * After birth the lidar owns the track: id ('L<n>'), position and velocity.  A NEW
    camera id that lands on an existing track joins it (``relinked``) instead of
    starting over, which is the id-churn fix.
  * The track lives while the lidar keeps finding it (a gap > LIDAR_GAP_S ends it) and
    for at most HOLD_S after the camera last saw it -- LONG_HOLD_S once established
    (ESTABLISHED_HITS lidar frames with a camera on them): cameras lose people past ~4 m.
  * Ambiguity is left alone: a track, cluster or camera seed with a near rival, or two
    tracks inside one cluster (two people merged), gets no update this frame.

Everything is in odom (metres, seconds of ROS time = wall time on the robot).
Pure Python, no ROS: importable by tests.  Driven from server_x3.py.
"""
import math
import os

HOLD_S = 3.0             # longest lidar-only hold after the camera last saw the person
# Established tracks (>= ESTABLISHED_HITS lidar matches made while a camera also saw
# them, ~1 s) keep following their cluster for up to LONG_HOLD_S without a camera.  2026-11-23 courtyard: every id ended at 4.4-5.5 m,
# where no camera reported the person, while the Livox still saw a steady ~100-point,
# 1.4 m cluster on them; HOLD_S then dropped the track and they came back as a new id.
# Replay of those 5 runs: 14 ids -> 5 (one per run), empty run still 0.  Counting only
# camera-backed hits keeps a track born just before the camera lost it on the short hold.
ESTABLISHED_HITS = 10
LONG_HOLD_S = 30.0
LIDAR_GAP_S = 0.4        # a track not found by the lidar for this long ends
CAMERA_MAX_AGE_S = 0.65  # a camera observation older than this seeds/confirms nothing
CAMERA_STALE_PACKET_S = 0.5
GATE_M = 0.55            # track <-> cluster and camera <-> track association radius
RIVAL_MARGIN_M = 0.15    # the best match must beat the next by this much
MERGE_PAD_M = 0.20       # two predicted tracks inside one cluster box (+pad) = merged
CONFIRM_HITS = 3         # lidar frames before a track is reported confirmed
VEL_TRUST_HITS = 5       # lidar frames before its velocity is offered as trusted
POS_GAIN = 0.6           # alpha-beta position gain on the cluster centroid
VEL_GAIN = 0.12          # alpha-beta velocity gain
CAMERA_VEL_GAIN = 0.3    # pull toward the camera's (Kalman) velocity when it sees them
MAX_SPEED = 2.0
CAMERA_FRESH_S = 0.4     # camera seen this recently = 'camera + lidar', else 'lidar held'
RESET_GAP_S = 1.0        # a frame gap this long (or a stamp going back) clears everything
MIN_CONFIDENCE = 0.3
# Camera anchor -> the nearest candidate along its line of sight (update(origin=...)).
# C3 reads a seated person ~0.7 m too far (2026-11-22 lab desk), beyond GATE_M, so with
# origin given each anchor moves onto the nearest candidate within RAY_LAT_M of its ray,
# from RAY_BEFORE_M nearer to RAY_AFTER_M beyond the camera range.  Offline (desk) this
# took confirmed coverage 32% -> 96% (seeded_ray_replay.py); lateral 0.5 because the desk
# tracks sat a steady ~0.36 m to the side of the ray.
RAY_LAT_M = 0.5
# Revival: a birth within REVIVE_S of a track ending takes over that track's id when it
# carries one of its camera ids, or starts within REVIVE_M of where it would be by now
# (velocity extrapolated for at most REVIVE_PREDICT_S).  2026-11-22 lab walk: 15 ids in
# 2 min, most rebirths 0.1-1.5 m from a track that ended 0.2-2 s earlier, same C3 id.
REVIVE_S = 4.0
REVIVE_M = 0.8
REVIVE_PREDICT_S = 1.0
RAY_BEFORE_M = 1.2
RAY_AFTER_M = 0.5
# Side-camera anchors (X3_SIDE_PERSONS, update(side=...)): the left/right mono cameras
# give a bearing; livox_scan_node finds the body on that ray (ray_candidates) and the
# anchor is that body's XY.  No velocity, so they never pull a track's velocity.  One
# within SIDE_DEDUP_M of a C3 anchor is dropped: two anchors on one person would be
# rivals in _unique_pairs and neither would confirm.  For the same reason only the first
# of several side anchors within SIDE_DEDUP_M of each other is kept (two boxes, or two
# people in line whose rays both end on the nearer body).
SIDE_DEDUP_M = 0.5
# Match before birth: a camera anchor whose id already belongs to a live track within
# OWNED_BIRTH_M starts no new track (it is that person, mislocated -- C3 over-reads, a
# stale side ray).  2026-11-22 desk replay: C3 id 8/9, owned by L4, kept birthing tracks
# on a cluster ~0.93 m from it (45 extra births in 4 min); 2026-11-23 walk-round showed
# the same short duplicates near the front camera.
OWNED_BIRTH_M = 1.5


def _finite(*v):
    return all(isinstance(a, (int, float)) and math.isfinite(a) for a in v)


def snap_to_ray(anchors, candidates, origin, lat_m=RAY_LAT_M, before_m=RAY_BEFORE_M,
                after_m=RAY_AFTER_M):
    """Copies of anchors (dicts with x, y) moved onto the nearest candidate along the ray
    from origin through them; anchors with no candidate in the window are unchanged."""
    ox, oy = origin
    out = []
    for a in anchors:
        a = dict(a)
        rc = math.hypot(a['x'] - ox, a['y'] - oy)
        if rc > 1e-6:
            ux, uy = (a['x'] - ox) / rc, (a['y'] - oy) / rc
            best = None
            for c in candidates:
                dx, dy = c['x'] - ox, c['y'] - oy
                s, lat = dx * ux + dy * uy, -dx * uy + dy * ux
                if abs(lat) < lat_m and rc - before_m < s < rc + after_m and (best is None or s < best[0]):
                    best = (s, c)
            if best is not None:
                a['x'], a['y'] = best[1]['x'], best[1]['y']
                a['snapped_m'] = round(rc - best[0], 3)
        out.append(a)
    return out


def _unique_pairs(n_a, n_b, dist, gate=GATE_M, margin=RIVAL_MARGIN_M):
    """Pairs (i, j) whose nearest partner is each other, within gate, with no rival
    within margin on either side.  dist(i, j) -> metres."""
    d = [[dist(i, j) for j in range(n_b)] for i in range(n_a)]
    pairs = {}
    for i in range(n_a):
        opts = sorted((d[i][j], j) for j in range(n_b) if d[i][j] < gate)
        if not opts or (len(opts) > 1 and opts[1][0] - opts[0][0] < margin):
            continue
        j = opts[0][1]
        rivals = sorted((d[k][j], k) for k in range(n_a) if d[k][j] < gate)
        if rivals[0][1] != i or (len(rivals) > 1 and rivals[1][0] - rivals[0][0] < margin):
            continue
        pairs[i] = j
    return pairs


class _Track:
    __slots__ = ('id', 'x', 'y', 'vx', 'vy', 'at', 'hits', 'last_lidar', 'last_camera',
                 'camera_id', 'camera_ids', 'born', 'sigma', 'points', 'z_hi', 'held_s', 'cam_hits',
                 'clf_ema', 'clf_low_streak', 'siam_emb', 'siam_kf')

    def __init__(self, tid, cand, anchor, now):
        self.id = tid
        self.x, self.y = cand['x'], cand['y']
        self.vx, self.vy = anchor.get('vx', 0.0), anchor.get('vy', 0.0)
        self.at = now
        self.hits = 1
        self.last_lidar = now
        self.last_camera = anchor['last_seen']
        self.camera_id = anchor['id']
        self.camera_ids = {anchor['id']}
        self.born = now
        self.sigma = 0.3
        self.points = int(cand['n'])
        self.z_hi = cand['z_hi']
        self.held_s = 0.0
        self.cam_hits = 1
        pn = cand.get('pn')
        self.clf_ema = 0.7 if pn is None else float(pn)
        self.clf_low_streak = 0
        self.siam_emb = cand.get('_siam')
        self.siam_kf = cand.get('_kf')


class LidarPersonTracker:
    def __init__(
        self,
        hold_s=HOLD_S,
        long_hold_s=LONG_HOLD_S,
        *,
        lidar_gap_s=None,
        owned_birth_m=None,
        revive_s=None,
        veto_th=None,
        veto_k=15,
        veto_ema_alpha=0.35,
        veto_gap_s=None,
        siam_scorer=None,
        siam_th=0.55,
        siam_revive_m=3.5,
        lidar_birth_th=None,
        lidar_birth_k=8,
        lidar_birth_disp=0.20,
        lidar_birth_z_min=1.10,
        lidar_birth_z_max=2.05,
    ):
        self.hold_s = hold_s
        self.long_hold_s = max(hold_s, long_hold_s)
        self._lidar_gap_s = lidar_gap_s
        self._owned_birth_m = owned_birth_m
        self._revive_s = revive_s
        self.veto_th = veto_th
        self.veto_k = int(veto_k)
        self.veto_ema_alpha = float(veto_ema_alpha)
        # Camera silence before the veto may act; None = the young hold.
        self.veto_gap_s = hold_s if veto_gap_s is None else float(veto_gap_s)
        self.siam_scorer = siam_scorer
        self.siam_th = float(siam_th)
        self.siam_revive_m = float(siam_revive_m)
        self.lidar_birth_th = lidar_birth_th
        self.lidar_birth_k = int(lidar_birth_k)
        self.lidar_birth_disp = float(lidar_birth_disp)
        self.lidar_birth_z_min = float(lidar_birth_z_min)
        self.lidar_birth_z_max = float(lidar_birth_z_max)
        self.next_id = 1
        self.stats = {'frames': 0, 'births': 0, 'revived': 0, 'relinked': 0, 'hold_expired': 0,
                      'lost_lidar': 0, 'resets': 0, 'lidar_held_s': 0.0,
                      'side_births': 0, 'side_confirms': 0, 'veto_drops': 0, 'lidar_births': 0}
        self.clear()

    @classmethod
    def from_env(cls, env=None):
        """Construct tracker configured by X3_* runtime env flags (all off by default)."""
        e = os.environ if env is None else env
        sweep = e.get('X3_TRACKER_SWEEP_TOP', '0') == '1'
        gap = float(e['X3_LIDAR_GAP_S']) if 'X3_LIDAR_GAP_S' in e else (0.60 if sweep else None)
        own = float(e['X3_OWNED_BIRTH_M']) if 'X3_OWNED_BIRTH_M' in e else (1.80 if sweep else None)
        rev = float(e['X3_REVIVE_S']) if 'X3_REVIVE_S' in e else (6.0 if sweep else None)
        veto_th = float(e.get('X3_PERSON_VETO_TH', '0.15')) if e.get('X3_PERSON_VETO', '0') == '1' else None
        veto_k = int(e.get('X3_PERSON_VETO_K', '15'))
        veto_gap = float(e['X3_PERSON_VETO_GAP_S']) if 'X3_PERSON_VETO_GAP_S' in e else None
        birth_th = float(e.get('X3_LIDAR_BIRTH_TH', '0.90')) if e.get('X3_LIDAR_BIRTHS', '0') == '1' else None
        birth_k = int(e.get('X3_LIDAR_BIRTH_K', '8'))
        birth_disp = float(e.get('X3_LIDAR_BIRTH_DISP', '0.20'))
        siam_scorer = None
        if e.get('X3_SIAM_REVIVE', '0') == '1':
            try:
                from yahboomcar_bringup.person_scorer_numpy import SiameseAssocNumpy, resolve_model_path
                mpath = resolve_model_path('X3_SIAM_MODEL', 'assoc_scorer_v2_deploy.npz')
                if os.path.isfile(mpath):
                    siam_scorer = SiameseAssocNumpy(mpath)
            except Exception:
                siam_scorer = None
        return cls(
            lidar_gap_s=gap,
            owned_birth_m=own,
            revive_s=rev,
            veto_th=veto_th,
            veto_k=veto_k,
            veto_gap_s=veto_gap,
            siam_scorer=siam_scorer,
            siam_th=float(e.get('X3_SIAM_TH', '0.55')),
            siam_revive_m=float(e.get('X3_SIAM_REVIVE_M', '3.5')),
            lidar_birth_th=birth_th,
            lidar_birth_k=birth_k,
            lidar_birth_disp=birth_disp,
        )

    def clear(self):
        self.tracks = []
        self.ended = []          # (end time, track) of recently ended tracks, for revival
        self._cand_streaks = []  # unowned cluster streaks for optional lidar-only births
        self.last_stamp = None
        self.results = []

    # -- inputs ------------------------------------------------------------------
    @staticmethod
    def _anchors(camera, now, packet_age):
        """Fresh, measured camera tracks predicted to `now`."""
        out = []
        if packet_age >= CAMERA_STALE_PACKET_S:
            return out
        for c in camera or []:
            st, age = c.get('state_stamp_s'), c.get('obs_age_s')
            x, y, vx, vy = c.get('odom_x'), c.get('odom_y'), c.get('odom_vx'), c.get('odom_vy')
            if not _finite(st, age, x, y, vx, vy) or c.get('measured') is False:
                continue
            dt = now - st
            last_seen = st - age
            if dt < -0.15 or dt > CAMERA_MAX_AGE_S or now - last_seen > CAMERA_MAX_AGE_S:
                continue
            k = max(dt, 0.0)
            out.append({'id': str(c.get('id')), 'x': x + vx * k, 'y': y + vy * k,
                        'vx': vx, 'vy': vy, 'last_seen': last_seen})
        return out

    @staticmethod
    def _side_anchors(side, now, c3_anchors=()):
        """Fresh side-camera anchors (dicts id, x, y, last_seen), minus those on a C3 one
        or on an earlier side one."""
        out = []
        for a in side or []:
            x, y, seen = a.get('x'), a.get('y'), a.get('last_seen')
            if not _finite(x, y, seen) or now - seen > CAMERA_MAX_AGE_S or seen - now > 0.15:
                continue
            if any(math.hypot(x - c['x'], y - c['y']) < SIDE_DEDUP_M for c in list(c3_anchors) + out):
                continue
            out.append({'id': str(a.get('id')), 'x': x, 'y': y, 'last_seen': seen, 'side': True})
        return out

    # -- main entry point --------------------------------------------------------
    def update(self, now, candidates, camera, packet_age=0.0, origin=None, side=None):
        """now: frame stamp (s).  candidates: dicts with the person_candidates FIELDS
        (odom).  camera: c3_live.get_tracks()[0].  packet_age: C3 stats packet_age_s.
        origin: robot (lidar) XY in odom; given, camera anchors are snapped along their
        ray (snap_to_ray) before association.  side: side-camera anchors (dicts id, x,
        y, last_seen; ids namespaced like 'left:3'), already on a lidar body, so not
        snapped and not gated on the C3 packet age.  Returns self.results (see _result)."""
        if self.last_stamp is not None:
            dt = now - self.last_stamp
            if dt == 0:
                return self.results
            if dt < 0 or dt > RESET_GAP_S:
                self.stats['resets'] += 1
                self.clear()
        frame_dt = 0.0 if self.last_stamp is None else now - self.last_stamp
        self.last_stamp = now
        self.stats['frames'] += 1
        cands = list(candidates)
        anchors = self._anchors(camera, now, packet_age)
        if origin is not None and anchors and cands:
            anchors = snap_to_ray(anchors, cands, origin)
        if side:
            anchors = anchors + self._side_anchors(side, now, anchors)

        # 1. predict, then tracks <-> clusters
        pred = []
        for t in self.tracks:
            dt = min(0.4, max(0.0, now - t.at))
            pred.append((t.x + t.vx * dt, t.y + t.vy * dt, dt))
        matches = _unique_pairs(len(pred), len(cands),
                                lambda i, j: math.hypot(cands[j]['x'] - pred[i][0],
                                                        cands[j]['y'] - pred[i][1]))
        for i, j in list(matches.items()):
            c = cands[j]
            inside = sum(1 for px, py, _ in pred
                         if c['x_lo'] - MERGE_PAD_M <= px <= c['x_hi'] + MERGE_PAD_M
                         and c['y_lo'] - MERGE_PAD_M <= py <= c['y_hi'] + MERGE_PAD_M)
            if inside > 1:
                del matches[i]
        used = set(matches.values())
        for i, t in enumerate(self.tracks):
            px, py, dt = pred[i]
            j = matches.get(i)
            if j is None:
                t.x, t.y = px, py
                t.sigma = min(0.8, t.sigma + 0.12)
            else:
                c = cands[j]
                rx, ry = c['x'] - px, c['y'] - py
                t.x, t.y = px + POS_GAIN * rx, py + POS_GAIN * ry
                if dt > 0.05:
                    t.vx += VEL_GAIN * rx / dt
                    t.vy += VEL_GAIN * ry / dt
                t.hits += 1
                if now - t.last_camera <= CAMERA_FRESH_S:
                    t.cam_hits += 1
                t.last_lidar = now
                t.sigma = max(0.12, t.sigma * 0.8)
                t.points, t.z_hi = int(c['n']), c['z_hi']
                pn = c.get('pn')
                if pn is not None:
                    t.clf_ema = self.veto_ema_alpha * float(pn) + (1.0 - self.veto_ema_alpha) * t.clf_ema
                    if self.veto_th is not None and now - t.last_camera > self.veto_gap_s and t.clf_ema < self.veto_th:
                        t.clf_low_streak += 1
                    else:
                        t.clf_low_streak = 0
                if '_siam' in c and '_kf' in c:
                    t.siam_emb = c['_siam']
                    t.siam_kf = c['_kf']
            t.at = now

        # 2. camera -> tracks: confirmation, and a new camera id joins the lidar id
        cam = _unique_pairs(len(anchors), len(self.tracks),
                            lambda i, j: math.hypot(anchors[i]['x'] - self.tracks[j].x,
                                                    anchors[i]['y'] - self.tracks[j].y))
        for i, j in cam.items():
            a, t = anchors[i], self.tracks[j]
            t.last_camera = max(t.last_camera, a['last_seen'])
            if a['id'] not in t.camera_ids:
                self.stats['relinked'] += 1
                t.camera_ids.add(a['id'])
            t.camera_id = a['id']
            if 'vx' in a:
                t.vx += CAMERA_VEL_GAIN * (a['vx'] - t.vx)
                t.vy += CAMERA_VEL_GAIN * (a['vy'] - t.vy)
            if a.get('side'):
                self.stats['side_confirms'] += 1
        for t in self.tracks:
            s = math.hypot(t.vx, t.vy)
            if s > MAX_SPEED:
                t.vx, t.vy = t.vx * MAX_SPEED / s, t.vy * MAX_SPEED / s

        # 3. births: an unclaimed camera seed on an unclaimed cluster
        owned_m = OWNED_BIRTH_M if self._owned_birth_m is None else self._owned_birth_m
        revive_s = REVIVE_S if self._revive_s is None else self._revive_s
        gap_s = LIDAR_GAP_S if self._lidar_gap_s is None else self._lidar_gap_s
        free_a = [a for i, a in enumerate(anchors) if i not in cam
                  and not any(a['id'] in t.camera_ids
                              and math.hypot(a['x'] - t.x, a['y'] - t.y) < owned_m
                              for t in self.tracks)]
        free_c = [c for j, c in enumerate(cands) if j not in used]
        born = _unique_pairs(len(free_a), len(free_c),
                             lambda i, j: math.hypot(free_a[i]['x'] - free_c[j]['x'],
                                                     free_a[i]['y'] - free_c[j]['y']))
        self.ended = [(te, t) for te, t in self.ended if now - te <= revive_s]
        born_c_indices = set()
        for i, j in born.items():
            a, c = free_a[i], free_c[j]
            born_c_indices.add(j)
            self._spawn_track(a, c, now, side=bool(a.get('side')))

        if self.lidar_birth_th is not None:
            unclaimed = [c for j, c in enumerate(free_c) if j not in born_c_indices]
            self._update_lidar_births(unclaimed, now)

        # 4. endings
        alive = []
        for t in self.tracks:
            if now - t.last_lidar > gap_s:
                self.stats['lost_lidar'] += 1
                if t.hits >= CONFIRM_HITS:
                    self.ended.append((now, t))
            elif now - t.last_camera > (self.long_hold_s if t.cam_hits >= ESTABLISHED_HITS
                                        else self.hold_s):
                self.stats['hold_expired'] += 1
                if t.hits >= CONFIRM_HITS:
                    self.ended.append((now, t))
            elif self.veto_th is not None and now - t.last_camera > self.veto_gap_s and t.clf_low_streak >= self.veto_k:
                self.stats['veto_drops'] += 1
            else:
                if t.hits >= CONFIRM_HITS and now - t.last_camera > CAMERA_FRESH_S:
                    t.held_s += frame_dt
                    self.stats['lidar_held_s'] += frame_dt
                alive.append(t)
        self.tracks = alive
        self.results = [self._result(t, now) for t in alive]
        return self.results

    def _spawn_track(self, anchor, cand, now, *, hits=1, side=False, lidar_only=False):
        old = self._revivable(anchor, cand, now)
        if old is None:
            tid = f'L{self.next_id}'
            self.next_id += 1
        else:
            tid = old.id
            self.ended = [(te, t) for te, t in self.ended if t is not old]
            self.stats['revived'] += 1
        t = _Track(tid, cand, anchor, now)
        t.hits = max(hits, 1)
        if old is not None:
            t.camera_ids |= old.camera_ids
            t.born = old.born
            t.cam_hits = old.cam_hits
        self.tracks.append(t)
        self.stats['births'] += 1
        if side:
            self.stats['side_births'] += 1
        if lidar_only:
            self.stats['lidar_births'] += 1
        return t

    def _update_lidar_births(self, free_c, now):
        self._cand_streaks = [s for s in self._cand_streaks if now - s['last_t'] <= 0.35]
        matched = set()
        for c in free_c:
            pn = c.get('pn')
            if pn is None:
                continue
            if any(math.hypot(c['x'] - t.x, c['y'] - t.y) < 0.65 for t in self.tracks):
                continue
            bsi, bd = -1, 0.50
            for si, st in enumerate(self._cand_streaks):
                if si in matched:
                    continue
                d = math.hypot(c['x'] - st['x'], c['y'] - st['y'])
                if d < bd:
                    bd, bsi = d, si
            if bsi >= 0:
                matched.add(bsi)
                st = self._cand_streaks[bsi]
                st['x'], st['y'] = c['x'], c['y']
                st['ema'] = self.veto_ema_alpha * float(pn) + (1.0 - self.veto_ema_alpha) * st['ema']
                st['hits'] += 1
                st['last_t'] = now
                st['cand'] = c
                st['z_hi'] = max(st['z_hi'], c.get('z_hi', 0.0))
            else:
                self._cand_streaks.append({
                    'x': c['x'], 'y': c['y'], 'x0': c['x'], 'y0': c['y'],
                    'ema': float(pn), 'hits': 1, 'last_t': now,
                    'z_hi': c.get('z_hi', 0.0), 'cand': c,
                })
        surv = []
        for st in self._cand_streaks:
            disp = math.hypot(st['x'] - st['x0'], st['y'] - st['y0'])
            if (st['hits'] >= self.lidar_birth_k
                    and st['ema'] >= self.lidar_birth_th
                    and self.lidar_birth_z_min <= st['z_hi'] <= self.lidar_birth_z_max
                    and disp >= self.lidar_birth_disp):
                cand = dict(st['cand'])
                cand['pn'] = st['ema']
                anch = {'id': f'pn:{self.next_id}', 'last_seen': now, 'vx': 0.0, 'vy': 0.0}
                self._spawn_track(anch, cand, now, hits=st['hits'], lidar_only=True)
            else:
                surv.append(st)
        self._cand_streaks = surv

    def _revivable(self, anchor, cand, now):
        """The recently ended track a birth continues, or None.  Same camera id wins;
        otherwise the nearest within REVIVE_M of its extrapolated position, falling back
        to the learned Siamese scorer if configured."""
        best = None
        for te, t in self.ended:
            if anchor['id'] in t.camera_ids:
                return t
            k = min(now - t.at, REVIVE_PREDICT_S)
            d = math.hypot(cand['x'] - (t.x + t.vx * k), cand['y'] - (t.y + t.vy * k))
            if d < REVIVE_M and (best is None or d < best[0]):
                best = (d, t)
        if best is not None:
            return best[1]
        if self.siam_scorer is None or '_siam' not in cand or '_kf' not in cand or not self.ended:
            return None
        revive_s = REVIVE_S if self._revive_s is None else self._revive_s
        ce, ckf = cand['_siam'], cand['_kf']
        cands_t, eas, ebs, kins = [], [], [], []
        for _, t in self.ended:
            if t.siam_emb is None or t.siam_kf is None:
                continue
            dt = now - t.at
            if dt > revive_s:
                continue
            dist = math.hypot(cand['x'] - t.x, cand['y'] - t.y)
            if dist > self.siam_revive_m:
                continue
            kins.append(self.siam_scorer.pair_kinematics(t.siam_kf, ckf, dist, dt))
            eas.append(t.siam_emb)
            ebs.append(ce)
            cands_t.append(t)
        if not cands_t:
            return None
        ps = self.siam_scorer.score_embeddings(eas, ebs, kins)
        bi = max(range(len(cands_t)), key=lambda idx: float(ps[idx]))
        return cands_t[bi] if float(ps[bi]) >= self.siam_th else None

    def _result(self, t, now):
        camera_age = max(0.0, now - t.last_camera)
        lidar_age = max(0.0, now - t.last_lidar)
        if t.hits < CONFIRM_HITS:
            mode = 'tentative'
        elif lidar_age > 0.0:
            mode = 'coasting'
        elif camera_age <= CAMERA_FRESH_S:
            mode = 'camera + lidar'
        else:
            mode = 'lidar held'
        # Heuristic, not calibrated: identity confidence falls as the camera's last
        # confirmation ages toward the hold cap.
        conf = 1.0 if camera_age <= CAMERA_FRESH_S else max(
            MIN_CONFIDENCE, 1.0 - (1.0 - MIN_CONFIDENCE) * camera_age / self.hold_s)
        return {
            'id': t.id, 'camera_id': t.camera_id, 'camera_ids': len(t.camera_ids),
            'odom_x': round(t.x, 4), 'odom_y': round(t.y, 4),
            'odom_vx': round(t.vx, 4), 'odom_vy': round(t.vy, 4),
            'stamp': now, 'mode': mode, 'confirmed': t.hits >= CONFIRM_HITS,
            'vel_trusted': t.hits >= VEL_TRUST_HITS, 'hits': t.hits,
            'pos_sigma_m': round(t.sigma, 3), 'confidence': round(conf, 3),
            'camera_age_s': round(camera_age, 3), 'lidar_age_s': round(lidar_age, 3),
            'points': t.points, 'height_m': round(float(t.z_hi), 3),
            'held_s': round(t.held_s, 2),
        }


SEEDED_DEDUP_M = 0.5     # a seeded row this close to an ordinary candidate is dropped
SEEDED_MAX_AGE_S = 0.15  # seeded rows from a frame older than this are not used


def merge_seeded(candidates, seeded_rows, names, seeded_stamp, now):
    """Ordinary candidates plus camera-seeded rows (/livox/person_candidates_seeded).

    Seeded rows only exist where C3 sees a person, and births still need a camera
    detection on the cluster, so this adds no person the camera did not report.  The
    classifier is deliberately not consulted: on the 2026-11-22 couch runs it could not
    tell a seated person from the empty couch (seeded_zcap_check.py).  Rows from a frame
    more than SEEDED_MAX_AGE_S away, or within SEEDED_DEDUP_M of an ordinary candidate,
    are skipped.  Returns a new list."""
    out = list(candidates)
    if seeded_rows is None or seeded_stamp is None or abs(now - seeded_stamp) > SEEDED_MAX_AGE_S:
        return out
    for r in seeded_rows:
        c = dict(zip(names, map(float, r)))
        if not _finite(c.get('x'), c.get('y')):
            continue
        if all(math.hypot(c['x'] - o['x'], c['y'] - o['y']) >= SEEDED_DEDUP_M for o in candidates):
            out.append(c)
    return out


def to_local(results, pose):
    """Add robot-frame fields (fwd, left, vx, vy; velocity is the person's own, in base
    axes) given pose {'x','y','theta'} in odom.  Returns new dicts."""
    c, s = math.cos(pose['theta']), math.sin(pose['theta'])
    out = []
    for r in results:
        dx, dy = r['odom_x'] - pose['x'], r['odom_y'] - pose['y']
        vx, vy = r['odom_vx'], r['odom_vy']
        out.append(dict(r, fwd=round(c * dx + s * dy, 3), left=round(-s * dx + c * dy, 3),
                        vx=round(c * vx + s * vy, 3), vy=round(-s * vx + c * vy, 3),
                        speed=round(math.hypot(vx, vy), 3)))
    return out


def cbf_estimates(local_tracks, camera_estimates, now, max_age_s=0.3, dedupe_m=0.5):
    """Lidar-held people as velocity_estimator-style estimates for PersonMemory, only
    where the camera estimator has no person of its own (it stays the first source).
    local_tracks: to_local() output.  camera_estimates: velocity_estimator estimates."""
    cam = [(float(e.get('z', 0.0)), -float(e.get('x', 0.0))) for e in camera_estimates
           if e.get('category') == 'person' and e.get('age', 0) == 0]
    out = []
    for r in local_tracks:
        if not r['confirmed'] or r['lidar_age_s'] > 0.0 or now - r['stamp'] > max_age_s:
            continue
        if any(math.hypot(r['fwd'] - x, r['left'] - y) < dedupe_m for x, y in cam):
            continue
        trusted = r['vel_trusted']
        out.append({'id': r['id'], 'category': 'person', 'age': 0,
                    'z': r['fwd'], 'x': -r['left'], 'vx': r['vx'], 'vy': r['vy'],
                    'speed': r['speed'],
                    # PersonMemory/_cbf_movers trust gates: an untrusted lidar velocity
                    # enters as present-but-direction-unknown.
                    'person_frames': r['hits'] if trusted else 0,
                    'jump_age': 10 ** 6, 'source': 'lidar'})
    return out
