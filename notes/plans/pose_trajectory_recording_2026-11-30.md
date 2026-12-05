# Recording for the body-pose trajectory test

Question: does body pose predict starts, stops and turns that the Livox position history cannot?
Robot parked with movement disabled. Deploy + restart first (`src/camera_recorder.py`).

From the laptop:

    ssh jetson@orin 'cd x3_ws && bash scripts/record_pose_traj.sh trial p01' | bash scripts/speak_cues.sh

The trial must end with USABLE before anything longer. Then, per person (3 min each):

| Run | Where |
|---|---|
| `startstop` | 1.5-4 m, in front; repeat on one side |
| `starts` | added 2026-12-04: as `startstop` but 6-10 s stops; 2.5-5 m; stand naturally and wait for the cue |
| `turns` | 1.5-5 m, all around the robot |
| `passby` | pass 1-2 m from the robot |
| `approach` | start 4-5 m out |
| `free` | natural walking; two people together if possible (`p01+p02`) |

- Codes, never names. Keep one person entirely out of training. With one person only, the
  result cannot claim to generalise to other people.
- Say "left" and "right" as the walker's own; stop before anything unsafe, ignore the cue.
- React naturally. The label comes from the Livox path, the cue only marks the request.
- If a run says NOT USABLE, fix that before the next one.
- Lab recordings with other people need the advisor's and professor's permission.
- Runs are numbered automatically and nothing is overwritten.

Pass rule, fixed before recording: on people not used for training, error at 1 s on turns and
start/stops is at least 10 % lower than the same GRU without pose, or changes are detected at
least 0.3 s earlier at the same false-alarm rate, with real camera delay included.
