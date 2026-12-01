#!/usr/bin/env python3
"""Tools wrapper re-exporting pure-NumPy scorers from yahboomcar_bringup.person_scorer_numpy."""
import pathlib
import sys

import numpy as np

_SRC = pathlib.Path(__file__).resolve().parents[2]
if str(_SRC / 'yahboomcar_bringup') not in sys.path:
    sys.path.insert(0, str(_SRC / 'yahboomcar_bringup'))

from yahboomcar_bringup.person_scorer_numpy import (  # noqa: E402, F401
    PartEdgeNetNumpy,
    PointNet96Numpy,
    SiameseAssocNumpy,
    _batch_knn_features,
    _conv1d_bn_silu,
    _linear_bn_silu,
    _load_bn_linear,
    _masked_pool_np,
    _sigmoid,
    _silu,
    sample_cand_pts,
)


class WeightedEnsembleNumpy:
    """Logit-space weighted ensemble over multiple NumPy point classifiers."""

    def __init__(self, models_and_weights):
        self.items = list(models_and_weights)

    def predict_logits(self, pts, feat=None):
        if len(pts) == 0:
            return np.zeros(0, dtype=np.float32)
        tot = np.zeros(len(pts), dtype=np.float32)
        for mod, w in self.items:
            if isinstance(mod, PointNet96Numpy):
                lg = mod.predict_logits(pts)
            else:
                lg = mod.predict_logits(pts, feat=feat)
            tot += float(w) * lg
        return tot

    def predict_proba(self, pts, feat=None):
        return _sigmoid(self.predict_logits(pts, feat=feat))


def _self_test():
    import time
    import torch
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import real1_run1_v2 as r1
    import real1_run4_partnet_gru as r4
    import real1_run5_assoc_scorer as r5
    import real1_run6_crowd_hybrid as r6

    rng = np.random.default_rng(0)
    pts = rng.normal(size=(32, 96, 4)).astype(np.float32)
    feat = rng.normal(size=(32, 24)).astype(np.float32)

    npz_p = pathlib.Path('artifacts/overnight-livox-2026-11-27/out_run1_v2/pointnet96_deploy.npz')
    pt_p = pathlib.Path('artifacts/overnight-livox-2026-11-27/out_run1_v2/pointnet96_deploy.pt')
    if npz_p.exists() and pt_p.exists():
        np_mod = PointNet96Numpy(npz_p)
        pt_mod = r1.PointNetClassifier(feat_dim=24, emb_dim=128, use_feat=False)
        pt_mod.load_state_dict(torch.load(pt_p, map_location='cpu')['state_dict'])
        pt_mod.eval()
        with torch.no_grad():
            p_pt = torch.sigmoid(pt_mod(torch.from_numpy(pts), torch.from_numpy(feat))).numpy()
        p_np = np_mod.predict_proba(pts)
        diff = float(np.max(np.abs(p_pt - p_np)))
        print(f'PointNet-96 parity max_abs_diff = {diff:.2e}')
        assert diff < 1e-5

    def _torch_from_npz(cls, npz_file, **kw):
        d = dict(np.load(npz_file))
        m = cls(**kw)
        sd = {k.replace('__', '.'): torch.from_numpy(v) for k, v in d.items() if '__' in k}
        m.load_state_dict(sd)
        m.eval()
        return m, d

    for tag, npz_file, cls, kw in [
        ('Clean128', 'config/clean_partnet128_deploy.npz', r4.PartEdgeNet, {'emb_dim': 128, 'feat_drop': 0.50}),
        ('CrowdPartNet', 'artifacts/overnight-livox-2026-11-28/out_run6/crowd_partnet_deploy_s0.npz', r4.PartEdgeNet, {'feat_drop': 0.55}),
        ('PurePartNet', 'artifacts/overnight-livox-2026-11-28/out_run6/pure_partnet_deploy_s0.npz', r6.PurePointPartNet, {}),
    ]:
        p_f = pathlib.Path(npz_file)
        if not p_f.exists():
            continue
        np_m = PartEdgeNetNumpy(p_f)
        pt_m, raw = _torch_from_npz(cls, p_f, **kw)
        fn = (feat - raw['feat_mean']) / raw['feat_std']
        with torch.no_grad():
            lg_pt, _ = pt_m(torch.from_numpy(pts), torch.from_numpy(fn))
            p_pt = torch.sigmoid(lg_pt).numpy()
        p_np = np_m.predict_proba(pts, feat)
        diff = float(np.max(np.abs(p_pt - p_np)))
        print(f'{tag} parity max_abs_diff = {diff:.2e}')
        assert diff < 1e-4, f'{tag} parity failed: {diff}'

    siam_p = pathlib.Path('config/assoc_scorer_v2_deploy.npz')
    if siam_p.exists():
        np_s = SiameseAssocNumpy(siam_p)
        pt_s, raw = _torch_from_npz(r5.SiameseAssocNet, siam_p, kin_dim=9, use_pts=True)
        kin = rng.normal(size=(32, 9)).astype(np.float32)
        pts_b = rng.normal(size=(32, 96, 4)).astype(np.float32)
        kn = (kin - raw['kin_mean']) / raw['kin_std']
        with torch.no_grad():
            p_pt = torch.sigmoid(pt_s(torch.from_numpy(pts), torch.from_numpy(pts_b), torch.from_numpy(kn))).numpy()
        p_np = np_s.score_embeddings(np_s.encode(pts), np_s.encode(pts_b), kin)
        diff = float(np.max(np.abs(p_pt - p_np)))
        print(f'SiameseAssoc-v2 parity max_abs_diff = {diff:.2e}')
        assert diff < 1e-5

    pts16 = pts[:16]
    f16 = feat[:16]
    c_p = pathlib.Path('config/clean_partnet128_deploy.npz')
    if c_p.exists():
        m = PartEdgeNetNumpy(c_p)
        t0 = time.perf_counter()
        for _ in range(100):
            _ = m.predict_proba(pts16, f16)
        print(f'Pure-NumPy Clean128 latency (16 cands): {(time.perf_counter()-t0)/100*1000:.2f} ms')


if __name__ == '__main__':
    _self_test()
