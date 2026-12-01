# Matched live-frame geometry profile — 2026-11-08

Implemented optional substep wall/thread-CPU timing in refine, a one-shot bounded
DisplayDiagnostic, and oak_matched_profile.py replay. 18 offline tests pass,
including unchanged outputs and capture bounds/copy ownership. Deployed three
runtime files after backing up the prior geometry/publisher under robot
artifacts/oak-refinement-2026-11-08/pre-matched. Restart completed cleanly;
service active as PID 10250 at completion. No motion commands.

Diagnostic armed via /tmp/x3_oak_profile_once (consumed on startup). After 15
eligible warmup calls, saved ten published frames with aligned RGB, raw depth,
support, K, correction, original geometry/colors/confidence/pixels, and timings.
Copies occur after publishing; writes begin after all samples. Capture can still
perturb scheduling. The diagnostic is now done and its trigger is absent; it
will not recapture on restart unless explicitly armed.

Capture: artifacts/oak-matched-profile-20261108-182016 (copied locally).
Ten live samples; 50 measured replay runs after warmup. Every output matches
exactly for every replay. Live OpenCV thread count is ONE (standalone default
had been six); replay explicitly uses the captured thread setting.

Geometry total p95: live wall 127.728 ms, live thread CPU 7.362 ms;
separate-process replay wall 5.416 ms, thread CPU 5.234 ms.
Live substep wall p95: mask 73.194 ms; sampling 28.188 ms; projection/color
38.956 ms. Separate replay: 4.143, 0.597, 0.697 ms respectively.
Percentiles are not additive. Matched inputs remove the earlier scene-content
confound. Different execution times/load and diagnostic overhead remain.
Wall-minus-thread-CPU is not a direct GIL-wait measurement; likely server
scheduling/GIL contention is an inference, not identification of one culprit.

Concurrent live stream check: 60 seconds, 178 clouds, 2.965 Hz, arrival age p95
293.146 ms; scan 9.994 Hz, max gap 202.215 ms. One startup TF miss, subsequent
full window zero skips. Pose/cloud count differs by one; boundary timing or
best-effort delivery may explain it, not a proven loss cause. Sample: 5504 finite
points, valid layout/frame/stamp; ROS deserializer and browser parser pass.
This run included capture/replay overhead, so do not claim a latency regression
or improvement against previous runs. No new-process loop stall in collected log.

Next experiment: bounded separate-process geometry worker, latest-only inputs,
no growing queues, acquisition timestamps preserved, stale results dropped,
subscriber-driven lifecycle, explicit shutdown. Benchmark IPC/copy overhead and
camera/scan/perception impact before replacing the current path. No process
isolation or latency improvement deployed in this test.
