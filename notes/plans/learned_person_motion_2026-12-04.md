# Learned person motion on the new walking data (2026-12-04, plan only)

Question: with the Dec 2-4 walking runs added, does a retrained trajectory GRU beat the
straight-line prediction on a person it has never seen, without becoming less cautious
toward someone walking at the robot?

Offline only. Nothing goes to the robot, the CBF or Nav2 from this plan.

## Starting point (already in the repo)

- `src/tools/perception/trajectory_baselines.py`: window export and baselines
  (`cv_est`, `cv_fit`, `cv_damped`, `ctrv`). Ground truth is the tracker's own future.
- `src/tools/perception/train_traj_gru.py`: residual GRU on `cv_est`, run-grouped folds,
  `--nll` sigma head, `--deploy`.
- `src/traj_predictor.py`, `src/traj_shadow.py`: numpy runtime and live shadow logging.
- `config/traj_gru_deploy.npz` (2026-11-09, OAK windows): damps a steady walk hard
  (0.8 m/s -> ~0.8 m in 3 s), so it would make the CBF less cautious toward an
  approaching person (d7b5162).
- `config/traj_gru_person_paths.npz` (2026-11-27, Livox + C3, runs before 2026-11-10):
  display only. Gains are mostly slowing and stopping. It does not predict turns that
  have not started (`curved_person_trajectories_2026-11-27.md`).

The new runs are what both notes asked for: start/stop, turns, pass-by, approach, free
walking, a second person (`p02`) and two people together.

## Data split (fixed now, before any scoring)

- **TRAIN/TUNE:** every `person-lidar-*` run up to and including 2026-12-03, plus
  `2026-12-04/pose-trial-p01-r1`. Livox tracks (`--source lidar`). Exclude the
  `EXCLUDE_RUNS` of `overnight_tracker_bench.py`.
- **TEST (looked at once):** `p02`'s solo runs of 2026-12-04: `pose-approach-p02-r1`,
  `pose-passby-p02-r1`, `pose-startstop-p02-r1`, `pose-turns-p02-r1`. A new person,
  as `pose_trajectory_recording_2026-11-30.md` requires ("keep one person entirely
  out of training"). `p02`'s event analysis has been read, but no prediction has been
  scored on these runs.
- **Second report (no pass/fail):** `pose-free-p01+p02-r1/r2`. These include `p01`, who
  is in training, and two people close together.
- Robot parked in all of these. Results say nothing about a moving robot.

## Candidates

`cv_est` (live today), `cv_damped`, `ctrv`, the two existing GRUs, and **GRU-new**: the
same `train_traj_gru.py` settings as the 11-27 person-paths model, retrained on TRAIN.
Settings are chosen with run-grouped folds on TRAIN only.

## Pass rule for GRU-new (fixed now)

On TEST, MOVING windows (definitions as in the 11-27 note):

1. FDE at 1 s and at 2 s each at least **10 % lower** than `cv_est`.
2. **Not less cautious on approach.** On windows where the person is moving toward the
   robot, the median predicted closing distance at 1 s may not fall short of the true
   closing distance by more than `cv_est` does, plus 5 cm. This targets the
   damped-walk failure found on 2026-11-16.
3. 2-sigma coverage on MOVING windows between 80 % and 95 %.

Turning windows are reported but are not part of the pass. Nothing so far predicts a turn
before it starts.

If GRU-new passes, the next step is live shadow logging (`--traj-shadow`) with the robot
parked, then a separate decision about the CBF. If it fails, the deploy model stays as it
is, and these notes say why.

## Also serves the pose test

GRU-new trained on this split is the "same GRU without pose" that the pose recording
plan's pass rule compares against. Keep its weights and fold logs.

## Cost

Window export plus training: a few hours on the laptop CPU, or under an hour on REAL-1's
GPU. Check that the GPU is free first. Its driver was upgraded unattended on 2026-12-04
and needed a reboot.
