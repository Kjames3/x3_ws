# Geometry worker trial — 2026-11-08

Battery-conscious standalone experiment only. No live publisher replacement,
service restart, camera connection, configuration change or motion command.
Ran oak_geometry_worker_trial.py locally then on x3 using ten saved live frames.
Robot server stayed active as PID 10250. Temporary child exited at completion.

Prototype uses multiprocessing spawn with one in-flight request plus one
replaceable pending input. Arrays copied on submit. Input/result freshness
checked against a 500 ms deadline. Pipe transfer is synchronous and may block;
this prototype must not run directly on the server event-loop thread.

Jetson: 10 warmup runs and 30 measured runs; startup 0.352 s.
Roundtrip (copy, IPC, compute, receive, polling) median 10.326 ms / p95 11.528 ms.
Submit copy/send median 2.896 / p95 3.174 ms.
Child geometry median 5.210 / p95 5.944 ms.
Components' percentiles are not additive. All arrays match same-host reference
exactly; XYZ also matches original live capture exactly on Jetson. Laptop XYZ
rounding differed by at most 1.192e-7 m; colors/confidence/pixel indices exact.

Assertions passed:
- Geometry/color/confidence/sample-index correctness for every frame/run.
- Burst of 20 requests yields first and newest (100,119), replacing 18 pending.
- Already-stale input and late-consumed result both dropped.
- Malformed input returns error; subsequent valid request succeeds.
- Child process shuts down and is no longer alive.

This tests a standalone parent, so it excludes in-server parent contention,
rectification, TF, live queue integration, subscriber lifecycle, camera latency,
network/browser latency and crash/hang recovery. Polling adds up to ~1 ms.
Synthetic capture times are used to exercise deadlines on old saved frames.
No live performance improvement claimed. Blocking sends and busy-child shutdown
need integration design/testing before production use.

Next session after charging: integrate an opt-in display-only worker behind a
bounded, nonblocking handoff; preserve acquisition timestamp and drop stale
results; test subscriber lifecycle and failure recovery, then measure live
cloud age and scan/camera/perception impact. Keep existing path available.

Evidence: artifacts/oak-matched-profile-20261108-182016/worker-trial.json
and worker-trial-laptop.json. No background test left running.
