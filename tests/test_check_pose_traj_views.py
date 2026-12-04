"""The post-run view note: a camera that reports nobody while the lidar has a walker in its view."""
import math

import check_pose_traj as c


def walk(seen_by_left):
    """A person walking across the left view at 3 m; the robot at the origin facing +x."""
    lidar, side = [], []
    for k in range(100):
        t, x, y = k * 0.1, -2.4 + k * 0.048, 3.0
        lidar.append({'stamp': t, 'camera': [], 'results': [{'id': 'L1', 'odom_x': x, 'odom_y': y, 'confirmed': True}]})
        d = math.hypot(x, y)
        rays = [{'ux': x / d, 'uy': y / d}] if seen_by_left else []
        side.append({'stamp': t, 'cam': 'left', 'pose': {'x': 0.0, 'y': 0.0, 'theta': 0.0}, 'rays': rays})
    return lidar, side


def test_working_and_blocked_view():
    n, share = c.view_shares(*walk(True))['left']
    assert n >= c.MIN_IN_VIEW and share > 0.9
    n, share = c.view_shares(*walk(False))['left']
    assert n >= c.MIN_IN_VIEW and share == 0.0


def test_standing_clutter_is_not_counted():
    lidar, side = walk(False)
    for r in lidar:
        r['results'][0]['odom_x'] = 0.0
    assert c.view_shares(lidar, side)['left'][0] == 0


def test_front_box_bearing_is_positive_to_the_left():
    packet = {'k': 'pkt', 'cap': 5.0, 'intr': [680.0, 680.0, 240.0, 320.0, 480, 640],
              'raw': [[0.0, 0, 100.0, 600, 0.8], [0.0, 0, 100.0, 600, 0.2]]}
    got = c.front_boxes([packet], 100.0)
    assert len(got) == 1 and got[0][0] == 105.0 and 10 < got[0][1] < 20
