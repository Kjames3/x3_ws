"""Where the walk analysis reads and writes, and the parked robot's pose, per recording day.

WALK_DATA  recording folder, e.g. artifacts/person-lidar-2026-12-04 (required)
WALK_OUT   results and caches (default WALK_DATA/analysis)
WALK_RUNS  comma-separated run names, in order (default: every run with a bag and tracker log)
Runs where the robot's odometry moved are left out of the walker analysis, with a message (the veto replay
still uses them).
Run every script from the repository root.
"""
import functools, math, os, pathlib, sqlite3, sys
sys.path[:0] = ['src', 'src/tools/perception', 'src/tools/lidar', 'src/yahboomcar_bringup',
                str(pathlib.Path(__file__).parent)]
import numpy as np

DATA = pathlib.Path(os.environ['WALK_DATA'])
D = str(DATA) + '/'
OUT = os.environ.get('WALK_OUT', D + 'analysis').rstrip('/') + '/'
os.makedirs(OUT, exist_ok=True)


def has_run(p):
    return (p / 'lidar_persons.ndjson').exists() and (p / 'bag' / 'bag_0.db3').exists()


ALL_RUNS = ([r for r in os.environ.get('WALK_RUNS', '').split(',') if r]
            or sorted(p.name for p in DATA.iterdir() if p.is_dir() and has_run(p)))


def rot(th):
    """base -> odom; (odom - o) @ rot(th) gives base axes."""
    return np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])


@functools.lru_cache(None)
def pose(run):
    """Median /odom pose (x, y), yaw of a run.  The walker analysis assumes a parked robot."""
    import lidar_person_dataset as lpd
    db = sqlite3.connect(f'file:{D}{run}/bag/bag_0.db3?mode=ro', uri=True)
    tid = {n: i for i, n in db.execute('select id,name from topics')}
    a = np.array([lpd.parse_odom(x) for (x,) in db.execute('select data from messages where topic_id=?',
                                                             (tid['/odom'],))], float)
    med = np.median(a, 0)
    moved, turned = np.hypot(*(a[:, 1:3] - med[1:3]).T).max(), np.abs(np.angle(np.exp(1j * (a[:, 3] - med[3])))).max()
    if moved > 0.05 or turned > math.radians(1.5):
        raise ValueError(f'{run}: robot moved {moved:.2f} m / {math.degrees(turned):.1f} deg; parked runs only')
    return med[1:3], float(med[3])


def _parked(run):
    try:
        pose(run)
        return True
    except ValueError as e:
        print(f'left out: {e}', file=sys.stderr)
        return False


def cam_runs():
    return [r for r in RUNS if (DATA / r / 'cams' / 'frames.ndjson').exists()]


RUNS = [r for r in ALL_RUNS if _parked(r)]
