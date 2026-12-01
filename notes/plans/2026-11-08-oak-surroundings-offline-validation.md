# OAK / Livox display offline validation — 2026-11-08

Scope: local software checks before deploying backend timing instrumentation.
No robot access, service restart, deployment, camera capture or movement in this
validation session. Fine-dot frontend deployment belongs to the preceding session.

## Results

With /opt/ros/humble/setup.bash and /usr/bin/python3:

    python3 -m pytest tests/test_oak_surroundings.py tests/test_oak_color_cloud_refine.py tests/test_c1_alignment.py tests/test_surroundings_cloud.py -q

16 passed, no skips. Added publisher tests use real ROS message classes with
synthetic RGB/depth, a controlled clock and injected transforms; no ROS node or
camera is opened. They cover capture-time placement/stamping, depth correction,
RGB packing, point cap, duplicate suppression, session changes after reconnect,
bounded timing history, stale poses, clock discontinuity, stale processing,
missing transforms, future capture times, corrected-input rejection and mismatched
image dimensions. Existing Livox tests cover synthetic translation/turn deskew,
pose interpolation and serialization into the browser parser.

Also passed:

- node tests/web/surroundings_geometry_check.cjs
- node tests/web/surroundings_memory_check.cjs
- node tests/web/oak_cloud_cdr_check.cjs artifacts/oak-colored-cloud-2026-10-30/live/sample.cdr
- JavaScript syntax, Python compilation and git diff --check

The recorded OAK CDR fixture decodes to 5504 valid points. Browser-memory tests
exercise persistence, floor evidence, clearing, people masks, reset and limits.
These are bounded-state functional checks, not a 15-minute browser memory/FPS test.

## Limits and remaining evidence

The existing raised-box report still fails its 5 px full-edge alignment gate.
The underlying raised-box capture is documented as residing on the robot; local
reports/images are not a fresh replay or independent multi-distance validation.
No calibration parameters were changed. Smaller dots address raster overlap and
do not establish corrected geometry or RGB/depth registration.

Stage instrumentation remains local. Its timings are successful-publish samples
only; stale/failed work is counted as skipped by the existing loop but is absent
from stage percentiles. Each stage includes scheduling delays. The TF bucket also
includes metadata/time validation, and packing includes the world transform.
Component p95 values must not be added to estimate total p95. Laptop synthetic
runtime is not evidence of Jetson latency or sensor-to-browser latency.

Next hardware phase: collect stage timing, validate independently measured edges
at multiple ranges, user-controlled translation/turn, then sustained visible/hidden
operation and reconnect/cold boot. All remain pending; no hardware pass claimed.
