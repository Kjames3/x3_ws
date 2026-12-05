"""The single-walker event, pose and lidar-body scripts, run once per person of a two-walker run.

    WALK_DATA=<day folder> WALK_OUT=<day folder>/analysis-pairs WALK_RUNS=<pair runs> \
        python3 .../two_score.py <person for the left ear> <person for the right ear>

Each person gets WALK_OUT/<person>/ with the same .txt files as run_all.sh.  Paths come from two_walkers;
camera boxes are removed while the other walker is within APART_DEG of this one's bearing.  The signal
definitions are the single-walker ones, unchanged.  "cues followed" in events.txt is empty here (the
robot's cue log has none); two_walkers.txt has the per-ear check.
"""
import json, math, os, pathlib, runpy, subprocess, sys

APART_DEG = 15
HERE = pathlib.Path(__file__).resolve().parent
STAGES = ('events', 'lead', 'lidar_body', 'lidar_lead')


def stage(index, name):
    """In a fresh process: make walker.walker return this person's path, then run the script."""
    import common as C, numpy as np, walker as W, two_walkers as T2
    cache = {}

    def person(run, far=True):
        if run not in cache:
            w = T2.two(run)
            cache[run] = dict(w, xy=w['xy'][index], n=sum(lab == index for lab in w['labels']))
        return cache[run]

    W.walker = person
    if name == 'boxes':
        shared = pathlib.Path(os.environ['WALK_SHARED'])
        for run in C.cam_runs():
            w = T2.two(run)
            frames = list(np.load(shared / f'kp_{run}.npy', allow_pickle=True))
            gone = 0
            for f in frames:
                k = int(np.argmin(np.abs(w['T'] - f['t'])))
                me, other = w['xy'][index, k], w['xy'][1 - index, k]
                if np.isnan(me[0]) or np.isnan(other[0]):
                    continue
                if abs(T2.wrap(math.atan2(me[1], me[0]) - math.atan2(other[1], other[0]))) < math.radians(APART_DEG):
                    gone += 1
                    for key in ('box', 'conf', 'kp'):
                        f[key] = f[key][:0]
            np.save(C.OUT + f'kp_{run}.npy', np.array(frames, dtype=object), allow_pickle=True)
            print(f'{run}: boxes dropped in {100 * gone / len(frames):.0f}% of camera frames (walkers on a similar bearing)')
        return
    runpy.run_path(str(HERE / f'{name}.py'), run_name='__main__')


def main():
    if sys.argv[1] == '--stage':
        return stage(int(sys.argv[2]), sys.argv[3])
    people = sys.argv[1:3]
    shared = pathlib.Path(os.environ['WALK_OUT'])
    shared.mkdir(parents=True, exist_ok=True)
    runs = os.environ['WALK_RUNS'].split(',')
    if not all((shared / f'kp_{r}.npy').exists() for r in runs):
        subprocess.run([sys.executable, str(HERE / 'pose_extract.py')], check=True)
    for index, who in enumerate(people):
        out = shared / who
        out.mkdir(exist_ok=True)
        env = dict(os.environ, WALK_OUT=str(out), WALK_SHARED=str(shared), PYTHONPATH=f'{HERE}:' + os.environ.get('PYTHONPATH', ''))
        for run in runs:                                       # the raw candidates do not depend on the person
            link = out / f'far_{run}.npy'
            if (shared / f'far_{run}.npy').exists() and not link.exists():
                link.symlink_to((shared / f'far_{run}.npy').resolve())
        for name in ('boxes',) + STAGES:
            txt = out / f'{name}.txt'
            with open(txt, 'w') as f:
                subprocess.run([sys.executable, str(HERE / 'two_score.py'), '--stage', str(index), name], env=env, stdout=f, check=True)
            print('done', txt, flush=True)


if __name__ == '__main__':
    main()
