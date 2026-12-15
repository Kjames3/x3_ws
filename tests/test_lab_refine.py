import numpy as np

from refine_lab_map import apply, refine


def test_overlapping_submaps_reduce_small_shift():
    points = np.random.default_rng(5).uniform([-2, -2, .2], [2, 2, 2], (2500, 3))
    clouds = [points.copy(), points + [.03, -.02, 0]]
    trajectory = [[0, 0, 0, 0], [1, .55, 0, 0]]
    stats = refine(trajectory, clouds)
    assert stats["accepted_pairs"] == 1
    assert np.mean(np.linalg.norm(clouds[0] - clouds[1], axis=1)) < .005
    assert np.array_equal(clouds[0][:, 2], points[:, 2])


def test_no_overlap_keeps_prior():
    clouds = [np.zeros((3, 3)), np.ones((3, 3))]
    track = [[0, 0, 0, 0], [1, .6, 0, 0]]
    assert refine(track, clouds)["accepted_pairs"] == 0
    assert track == [[0, 0, 0, 0], [1, .6, 0, 0]]


def test_rotation_about_local_center():
    xy = apply(np.array([[2, 3, 4]]), np.array([.5, .5, np.pi/2]), np.array([1, 3]))
    np.testing.assert_allclose(xy, [[1.5, 4.5]])
