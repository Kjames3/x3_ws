"""Unit and round-trip wiring tests for Stage 1 (sweep_top) and Stage 2 (Clean128 + Siamese-v2)."""
import ast
import math
import pathlib
import struct
import sys
import threading
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'src' / 'yahboomcar_bringup')]

import lidar_person_tracker as lpt  # noqa: E402
from yahboomcar_bringup import person_candidates as pc  # noqa: E402
from yahboomcar_bringup import person_scorer_numpy as psn  # noqa: E402

DT = 0.1


def _cand(x, y, pn=None, z_hi=1.65, r=0.2, n=60, siam=None, kf=None):
    d = {
        'x': x, 'y': y, 'x_lo': x - r, 'x_hi': x + r,
        'y_lo': y - r, 'y_hi': y + r, 'z_lo': 0.15, 'z_hi': z_hi, 'n': n,
    }
    if pn is not None:
        d['pn'] = pn
    if siam is not None and kf is not None:
        d['_siam'] = siam
        d['_kf'] = kf
    return d


def _cam(cid, x, y, now, vx=0.0, vy=0.0):
    return {
        'id': cid, 'odom_x': x, 'odom_y': y, 'odom_vx': vx, 'odom_vy': vy,
        'state_stamp_s': now, 'obs_age_s': 0.0, 'measured': True,
    }


def _person_cloud(rng, cx, cy, n=180):
    xy = rng.normal(0.0, 0.10, size=(n, 2)) + np.array([[cx, cy]])
    z = rng.uniform(0.15, 1.70, size=(n, 1))
    return np.hstack([xy, z])


def test_from_env_defaults_and_sweep_top():
    base = lpt.LidarPersonTracker.from_env({})
    assert base._lidar_gap_s is None and base.veto_th is None and base.siam_scorer is None
    assert base.lidar_birth_th is None

    top = lpt.LidarPersonTracker.from_env({'X3_TRACKER_SWEEP_TOP': '1'})
    assert (top._lidar_gap_s, top._owned_birth_m, top._revive_s) == (0.60, 1.80, 6.0)

    # Track survives a 0.5 s lidar gap under sweep_top (>0.40 default, <=0.60)
    t = 10.0
    for _ in range(5):
        top.update(t, [_cand(2.0, 0.0)], [_cam('c1', 2.0, 0.0, t)])
        t += DT
    for _ in range(5):
        out = top.update(t, [], [_cam('c1', 2.0, 0.0, t)])
        t += DT
    assert len(out) == 1 and out[0]['id'] == 'L1'
    out = top.update(t, [_cand(2.0, 0.0)], [_cam('c1', 2.0, 0.0, t)])
    assert len(out) == 1 and out[0]['id'] == 'L1' and top.stats['lost_lidar'] == 0


def test_classifier_veto_drops_low_score_and_keeps_high_score():
    tr_drop = lpt.LidarPersonTracker(veto_th=0.15, veto_k=5, long_hold_s=30.0)
    tr_keep = lpt.LidarPersonTracker(veto_th=0.15, veto_k=5, long_hold_s=30.0)
    t = 0.0
    for tr in (tr_drop, tr_keep):
        for k in range(12):
            tr.update(k * DT, [_cand(2.5, 0.0, pn=0.9)], [_cam('a', 2.5, 0.0, k * DT)])
    t = 1.2
    # Camera leaves: drop tracker sees low pn=0.01 (desk clutter), keep sees high pn=0.92
    while t < 8.0:
        out_d = tr_drop.update(t, [_cand(2.5, 0.0, pn=0.01)], [])
        out_k = tr_keep.update(t, [_cand(2.5, 0.0, pn=0.92)], [])
        t += DT
    assert out_d == [] and tr_drop.stats['veto_drops'] == 1
    assert len(out_k) == 1 and tr_keep.stats['veto_drops'] == 0


def test_veto_gap_defaults_to_hold_and_delays_the_veto():
    assert lpt.LidarPersonTracker.from_env({}).veto_gap_s == lpt.HOLD_S
    assert lpt.LidarPersonTracker.from_env({'X3_PERSON_VETO_GAP_S': '10'}).veto_gap_s == 10.0

    def drop_time(**kw):
        tr = lpt.LidarPersonTracker(veto_th=0.15, veto_k=5, long_hold_s=30.0, **kw)
        for k in range(12):
            tr.update(k * DT, [_cand(2.5, 0.0, pn=0.9)], [_cam('a', 2.5, 0.0, k * DT)])
        t = 1.2
        while tr.update(t, [_cand(2.5, 0.0, pn=0.01)], []) and t < 25.0:
            t += DT
        assert tr.stats['veto_drops'] == 1
        return t

    early, late = drop_time(), drop_time(veto_gap_s=10.0)
    assert early < 6.0
    assert 11.0 < late < 13.0


def test_siam_revive_from_env_links_real_embeddings_and_rejects_mismatch():
    tr = lpt.LidarPersonTracker.from_env({'X3_TRACKER_SWEEP_TOP': '1', 'X3_SIAM_REVIVE': '1'})
    assert tr.siam_scorer is not None
    rng = np.random.default_rng(7)
    pts_person = _person_cloud(rng, 2.0, 0.0, n=160)
    cands_p = pc.extract(pts_person[:, 0], pts_person[:, 1], pts_person[:, 2], (0.0, 0.0))
    assert len(cands_p) == 1
    pb, fb = psn.extract_cand_inputs(pts_person[:, 0], pts_person[:, 1], pts_person[:, 2], cands_p, (0.0, 0.0))
    emb_p = tr.siam_scorer.encode(pb)[0]
    kf_p = fb[0, psn.KF_INDICES].astype(np.float32)

    t = 0.0
    for _ in range(6):
        r = tr.update(t, [_cand(2.0, 0.0, siam=emb_p, kf=kf_p)], [_cam('camA', 2.0, 0.0, t)])
        t += DT
    first_id = r[0]['id']

    # Occlusion gap > 0.6s ends track into self.ended
    for _ in range(8):
        tr.update(t, [], [])
        t += DT
    assert len(tr.ended) == 1

    # Reappears 1.8m away (> REVIVE_M=0.8m) with identical person appearance -> Siamese revives same ID
    pts_moved = _person_cloud(np.random.default_rng(7), 3.8, 0.0, n=160)
    cands_m = pc.extract(pts_moved[:, 0], pts_moved[:, 1], pts_moved[:, 2], (0.0, 0.0))
    pbm, fbm = psn.extract_cand_inputs(pts_moved[:, 0], pts_moved[:, 1], pts_moved[:, 2], cands_m, (0.0, 0.0))
    emb_m = tr.siam_scorer.encode(pbm)[0]
    kf_m = fbm[0, psn.KF_INDICES].astype(np.float32)
    r2 = tr.update(t, [_cand(3.8, 0.0, siam=emb_m, kf=kf_m)], [_cam('camB', 3.8, 0.0, t)])
    assert r2[0]['id'] == first_id and tr.stats['revived'] == 1


def test_lidar_only_births_require_motion_height_and_score():
    tr = lpt.LidarPersonTracker(lidar_birth_th=0.90, lidar_birth_k=6, lidar_birth_disp=0.20)
    t = 0.0
    # Stationary high-score cluster -> zero births
    for _ in range(15):
        out = tr.update(t, [_cand(2.0, 0.0, pn=0.96, z_hi=1.65)], [])
        t += DT
    assert out == [] and tr.stats['lidar_births'] == 0

    # Moving short clutter (z_hi=0.85) -> zero births
    for k in range(15):
        out = tr.update(t, [_cand(2.0 + 0.06 * k, 0.5, pn=0.96, z_hi=0.85)], [])
        t += DT
    assert out == [] and tr.stats['lidar_births'] == 0

    # Moving walking-height high-score cluster -> promotes to confirmed lidar birth
    for k in range(10):
        out = tr.update(t, [_cand(2.0 + 0.06 * k, -1.0, pn=0.96, z_hi=1.65)], [])
        t += DT
    assert len(out) == 1 and out[0]['confirmed'] and tr.stats['lidar_births'] == 1


def test_livox_scan_node_scores_and_server_cb_roundtrip():
    import json as _json
    try:
        from sensor_msgs.msg import PointCloud2, PointField
    except ImportError:
        class PointField:
            FLOAT32 = 7

            def __init__(self, name='', offset=0, datatype=7, count=1):
                self.name, self.offset, self.datatype, self.count = name, offset, datatype, count

        class PointCloud2:
            def __init__(self):
                self.header = NS(stamp=NS(sec=0, nanosec=0), frame_id='')
                self.height = self.width = self.point_step = self.row_step = 0
                self.fields, self.data = [], b''
                self.is_bigendian, self.is_dense = False, True

    node_src = (ROOT / 'src' / 'yahboomcar_bringup' / 'yahboomcar_bringup' / 'livox_scan_node.py').read_text()
    tree_n = ast.parse(node_src)
    cls_n = next(n for n in tree_n.body if isinstance(n, ast.ClassDef) and n.name == 'LivoxScanNode')
    cloud_data = next(n for n in tree_n.body if isinstance(n, ast.FunctionDef) and n.name == '_cloud_data')
    n_methods = ('publish_person_candidates', 'seeds_at', '_candidate_msg', 'side_rays_at', '_score_cand_rows')
    ns_n = dict(
        np=np, struct=struct, time=time, PointCloud2=PointCloud2, PointField=PointField,
        extract_candidates=pc.extract, seeded_candidates=pc.seeded_candidates,
        ray_candidates=pc.ray_candidates, CANDIDATE_FIELDS=pc.FIELDS,
        SIDE_FIELDS=pc.FIELDS + ('ax', 'ay', 'cam', 'tid', 'age'),
        SIDE_RAY_MAX_AGE_S=0.3, array=__import__('array').array, FAST_CLOUD=True,
    )
    exec(compile(ast.Module(body=[cloud_data] + [m for m in cls_n.body if isinstance(m, ast.FunctionDef) and m.name in n_methods], type_ignores=[]), 'n', 'exec'), ns_n)

    clf = psn.PartEdgeNetNumpy(psn.resolve_model_path('X3_PERSON_CLF_MODEL', 'clean_partnet128_deploy.npz'))
    siam = psn.SiameseAssocNumpy(psn.resolve_model_path('X3_SIAM_MODEL', 'assoc_scorer_v2_deploy.npz'))

    rng = np.random.default_rng(12)
    person = _person_cloud(rng, 2.5, 0.0, n=220) - [0.0432, 0.0, 0.31]
    pts = np.zeros(len(person), dtype=[('t', '<u4'), ('x', '<f4'), ('y', '<f4'), ('z', '<f4')])
    pts['x'], pts['y'], pts['z'] = person.T
    pts['t'] = np.linspace(0, 99_000_000, len(pts)).astype(np.uint32)

    sent = []
    pose = lambda s: (np.zeros(len(s)), np.zeros(len(s)), np.zeros(len(s)))
    obj = NS(
        cand_pub=NS(get_subscription_count=lambda: 1, publish=sent.append),
        cloud_R=np.eye(3), cloud_t=np.array([0.0432, 0.0, 0.31]), pose_at=pose,
        cand_ms=[], cand_n=[], cand_logged_ns=0, get_logger=lambda: NS(info=lambda *_: None),
        get_clock=lambda: NS(now=lambda: NS(nanoseconds=0)),
        person_peaks=True, seeds=None, seed_pub=NS(get_subscription_count=lambda: 0),
        side_rays={}, side_pub=NS(get_subscription_count=lambda: 0),
        person_clf=clf, person_siam=siam, _candidate_msg=ns_n['_candidate_msg'],
    )
    obj.seeds_at = lambda t: ns_n['seeds_at'](obj, t)
    obj.side_rays_at = lambda t: ns_n['side_rays_at'](obj, t)
    obj._score_cand_rows = lambda *a, **kw: ns_n['_score_cand_rows'](obj, *a, **kw)
    ns_n['publish_person_candidates'](obj, pts, struct.pack('<I i I', 256, 100, 0))
    assert len(sent) == 1
    m = sent[0]
    field_names = [f.name for f in m.fields]
    assert 'pn' in field_names and 'kf0' in field_names and 'se0' in field_names and 'se63' in field_names

    # Feed published PointCloud2 into server_x3 ROS2Bridge._person_candidates_cb
    srv_src = (ROOT / 'src' / 'server_x3.py').read_text()
    cls_s = next(n for n in ast.parse(srv_src).body if isinstance(n, ast.ClassDef) and n.name == 'ROS2Bridge')
    tracker = lpt.LidarPersonTracker(veto_th=0.15, veto_k=5, siam_scorer=siam)
    recorded = []
    ns_s = dict(
        np=np, math=math, time=time, json=_json, merge_seeded=lpt.merge_seeded,
        c3_live=None, SEEDED_TRACKER=False, SIDE_PERSONS=False, SIDE_ROWS_MAX_AGE_S=0.15,
        CAMERA_ROLES=('front', 'rear', 'left', 'right'),
        _lidar_persons=tracker, _lidar_persons_lock=threading.Lock(),
        _lidar_persons_logged={'t': 0.0, 'stats': None, 'rec_t': 1e18, 'rec_path': None, 'rec': None},
        LIDAR_PERSONS_RECORD_FLAG='/nonexistent', logger=NS(info=lambda *_: None, warning=lambda *_: None),
    )
    s_methods = ('_person_candidates_cb',)
    exec(compile(ast.Module(body=[m_ for m_ in cls_s.body if isinstance(m_, ast.FunctionDef) and m_.name in s_methods], type_ignores=[]), 's', 'exec'), ns_s)
    bridge = NS(
        _seeded={'rows': None}, _side={'stamp': None, 'rows': None, 'fields': None},
        _lidar_persons_record=lambda st, now, names, rows, *a: recorded.append((names, rows)),
    )
    ns_s['_person_candidates_cb'](bridge, m)
    assert len(recorded) == 1
    rec_names, rec_rows = recorded[0]
    assert 'pn' in rec_names and 'se0' not in rec_names and 'kf0' not in rec_names
    assert rec_rows.shape == (1, len(pc.FIELDS) + 1)
    # Person cloud should score well above veto threshold 0.15
    assert rec_rows[0, rec_names.index('pn')] > 0.5
