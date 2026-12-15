"""Planar registration of level-floor 3D submaps against adjacent and revisited areas."""
import numpy as np
from scipy.spatial import cKDTree


def apply(points, delta, center):
    c, s = np.cos(delta[2]), np.sin(delta[2])
    xy = (points[:, :2] - center) @ np.array([[c, s], [-s, c]])
    return xy + center + delta[:2]


def refine(trajectory, clouds):
    """Fit small SE(2) offsets jointly. Keep SLAM priors, constrain only overlapping pairs."""
    poses = np.asarray(trajectory)[:, 1:]
    groups = []
    for i, pose in enumerate(poses):
        if not groups or np.linalg.norm(pose - poses[groups[-1][0]]) > .45:
            groups.append([])
        groups[-1].append(i)
    centers = np.array([poses[g, :2].mean(0) for g in groups])
    rng = np.random.default_rng(42)
    samples = []
    for g in groups:
        points = np.vstack([clouds[i] for i in g])
        points = points[(points[:, 2] > .1) & (points[:, 2] < 2.5)]
        samples.append(points[rng.choice(len(points), min(4000, len(points)), replace=False)])
    n = len(groups)
    corrections = np.zeros((n, 3))
    pairs = set()
    for i, center in enumerate(centers):
        distances = np.linalg.norm(centers[:i] - center, axis=1)
        for j in np.argsort(distances)[:4]:
            if distances[j] < 2:
                pairs.add((i, int(j)))
    for radius in [.14, .11, .09, .08, .07, .06]:
        current = []
        for p, d, center in zip(samples, corrections, centers):
            current.append(np.column_stack((apply(p, d, center), p[:, 2])))
        trees = [cKDTree(p) for p in current]
        # Small angle linearization around each group's own center.
        prior = np.tile([1/.05**2, 1/.05**2, 1/.02**2], n)
        H = np.diag(prior)
        b = -prior * corrections.ravel()
        accepted = 0
        for i, j in sorted(pairs):
            dist, idx = trees[j].query(current[i], distance_upper_bound=radius)
            mask = np.isfinite(dist)
            if mask.sum() < max(200, len(dist)*.25):
                continue
            p, q = current[i][mask, :2], current[j][idx[mask], :2]
            left = p - centers[i] - corrections[i, :2]
            right = q - centers[j] - corrections[j, :2]
            jac = np.zeros((len(p), 2, 6))
            jac[:, :, :2] = np.eye(2)
            jac[:, :, 3:5] = -np.eye(2)
            jac[:, :, 2] = left[:, ::-1] * [-1, 1]
            jac[:, :, 5] = right[:, ::-1] * [1, -1]
            weight = np.minimum(1., .04 / np.maximum(dist[mask], 1e-6))
            A = jac.reshape(-1, 6)
            AtW = A.T * np.repeat(weight, 2) / (.05**2 * 50)
            k = np.r_[3*i:3*i+3, 3*j:3*j+3]
            H[np.ix_(k, k)] += AtW @ A
            b[k] += AtW @ (q-p).ravel()
            accepted += 1
        corrections += np.linalg.solve(H, b).reshape(n, 3)
    for group, delta, center in zip(groups, corrections, centers):
        for i in group:
            clouds[i][:, :2] = apply(clouds[i], delta, center)
            trajectory[i][1:3] = apply(poses[i:i+1], delta, center)[0]
            trajectory[i][3] += delta[2]
    return dict(submaps=n, accepted_pairs=accepted,
                max_shift_m=float(np.linalg.norm(corrections[:, :2], axis=1).max()),
                max_yaw_deg=float(np.rad2deg(abs(corrections[:, 2])).max()))
