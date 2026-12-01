# OAK geometry substep profile — 2026-11-08

Ran src/tools/perception/oak_display_stage_profile.py on x3 using the existing
purple-box-raised-01 capture, with the live server still running. No camera
connection, service restart, runtime configuration change or movement.

Ten preloaded frames, six alternating-order sweeps (first sweep warmup),
50 timed samples per OpenCV thread setting. All four refine outputs matched
exactly against the reference for every run. Disk reads and rectification are
outside the timed region. Clock instrumentation records wall, process CPU and
thread CPU; projection/color is the total minus nested mask/sampling timings.

Default six threads: total wall p95 4.979 ms, mask 3.794 ms, sampling 0.525 ms,
projection/color 0.717 ms. One thread: total wall p95 5.032 ms. Process/thread
CPU closely track wall time in this standalone process. Individual stage p95s
are not additive. No meaningful benefit from reducing OpenCV threads here.

Conclusion: recorded geometry computation is inexpensive in isolation. This
supports investigating in-server contention, but does not establish its cause:
recorded and live inputs differ, and the isolated process does not reproduce
server GIL competition. No server-wide thread/switch-interval changes justified.
The existing server comment records a failed switch-interval experiment for the
historical tilt sampler; it is not a current OAK measurement.

Next diagnostic: capture identical input frames inside the display worker and
measure mask/sampling/projection wall and thread CPU there, then replay those
same frames outside the process. This isolates workload from scheduling before
considering process isolation. Preserve latest-only/drop-stale behavior if the
architecture changes. No optimization or live latency reduction claimed.

Evidence: artifacts/oak-refinement-2026-11-08/stage-profile.json.
Service remained active with PID 9096. Tool compiled and git diff --check passed.
