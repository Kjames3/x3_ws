# Person velocity measurements and uncertainty experiments

Implemented items 4 and 5 as reproducible offline experiments: raw person-measurement MLP inputs with shared association, and configurable centroid uncertainty with separate tuning and held-out recordings.

Results and reproduction commands: [RESULTS.md](../artifacts/person-velocity-2026-10-12/RESULTS.md).

The laptop has 25 lossless depth replay bundles (6,535 frames; 278.9 MB of depth archives) under `artifacts/c3-captures-segpose/`, plus cached masks, measurements, references and calibration. All depth frames were hash verified; 400 supporting files were checked against the robot. These are task-specific replay bundles, not complete RGB/ROS bag copies. Original recordings remain on the robot.

Cleaner person inputs improve crossing MLP recall from approximately 19% to 62–66% with the same association, while person Kalman reaches approximately 95%. References share the depth sensor and are proxies, not independent ground truth. Keep Kalman as the current person tracker.

Neither uncertainty candidate qualifies for promotion. Segmentation uncertainty is overconfident (87.5% coverage for its nominal 95% current-position region). Pose improves aggregate results but loses one of only eight close-crossing reference frames; that small subset warrants more evidence. Existing runtime defaults remain unchanged. These experiments were not deployed and did not restart the robot server.

Validation: 56 targeted tests passed; Python compilation and `git diff --check` passed. Test set covers person MLP, C3 tracker/live/golden replay, velocity timing, intrinsics and scoring.
