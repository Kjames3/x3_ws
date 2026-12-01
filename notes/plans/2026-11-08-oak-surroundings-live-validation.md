# Stationary live validation — 2026-11-08

Deployed src/oak_surroundings.py, verified matching SHA256
0cae22ff55cb38109622ccdc1551fb78440a3fb126125dfac20e0969f0f4ab50 and
remote compilation. Backup: robot artifacts/oak-refinement-2026-11-08/pre-backend/.
Restart activated PID 9096; service active at completion. No movement commanded.

Restart reliability issue: old service shutdown timed out at 90 seconds; systemd
killed remaining child processes. ToF callbacks referenced destroyed ROS objects.
New camera connected and normal data resumed. One initial missing-odom-transform
skip, then subsequent full logging windows had zero skips. Shutdown had a 0.18 s
loop stall; no new-process stall appeared in the collected journal.

Live Foxglove test ran on the robot (localhost, so excludes robot-to-browser WiFi
latency). First off phase overlaps startup and is not a baseline. Other clients
were already subscribing; off phases do not establish global idle or CPU savings.

90-second on phase: 269 clouds/poses, 2.987 Hz; cloud arrival age p95 243.75 ms;
scan 9.961 Hz, max gap 197.94 ms; RGBD metadata 12.038 Hz; cloud traffic ~260 kB/s.
After 20-second unsubscribe, 40-second resubscribe phase: 119 clouds/poses,
2.974 Hz, age p95 222.71 ms, scan 9.947 Hz, max gap 202.83 ms. Subscription
recovery passed; this is not a physical camera disconnect/reconnect test.

Captured cloud: 5415 finite points, odom frame, expected 16-byte layout and valid
stamp; 2884 neutral-color points. Real ROS deserialization and browser CDR parser
both pass. Gray-point count is not an accuracy score.

Stage timing identifies geometry/filtering as the largest wall-time stage:
steady windows p95 77.0–93.7 ms; total worker p95 100.3–123.7 ms. Own-thread CPU
p95 16.0–17.6 ms. TF/checks ~1 ms, publishing 1.5–3.1 ms. Investigate geometry
substeps and scheduling/native-library contention next. Do not equate wall time
with CPU cost or add component percentiles. No latency optimization claimed.

Evidence: artifacts/oak-refinement-2026-11-08/{websocket-check.json,
server-journal.txt,sample.cdr,validate_sample.py,websocket_check.py}.

Still pending: physical multi-range alignment, user-controlled translation/turn,
15-minute memory/browser-FPS test, camera reconnect and cold boot. Existing
raised-box full-edge alignment failure is not resolved by these stream checks.
