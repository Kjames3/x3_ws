# Opt-in geometry process integration and live validation — 2026-11-09

## Result and current deployment

Display-only process path implemented and deployed on x3. Server PID 3748 active
at completion. `/tmp/x3_oak_geometry_process` is present (opt-in enabled); the
child starts only with a `/surroundings/oak/points` subscriber and exits when all
subscribers leave. User switched off other OAK views for the cleanup test.
No movement, camera configuration, calibration, CBF or navigation changes.

To enable/disable without restarting the service:

    ssh x3 'touch /tmp/x3_oak_geometry_process'
    ssh x3 'rm -f /tmp/x3_oak_geometry_process'

The normal code default is inline when the flag is absent. This file switch is
independent of the GUI OAK-color visibility toggle. Do not assume /tmp persistence
or removal across a reboot; inspect the flag. No systemd default was changed.

Deployed SHA256:
- oak_geometry_worker.py: 03092d50d2206360d5d46652b46e0f5687722add11cf8378a7867d9d4025f465
- oak_surroundings.py: 9dd4afbd8aa343e838d056ffcd7968cb8c085cf9a0ca82777469f1e125f1f27e

Prior publisher backup: robot artifacts/oak-process-2026-11-09/pre-deploy/.
Removing the flag selects inline; restoring that backup also requires a restart.

## Implementation

A dedicated executable Python child imports only geometry/OpenCV/NumPy, not the
server or camera pipeline. Private inherited socketpair, capped 8 MiB messages,
absolute request deadline bounded by 500 ms capture age, response sequence check.
One in-flight request, no pending work queue: the existing display thread takes
the latest pair on the next update. Blocking IPC is confined to that background
thread, never the asyncio/camera/ROS executor threads. Child process uses one
OpenCV and BLAS/OpenMP thread. Capture-time TF and timestamps remain in the
parent; geometry and color outputs retain the existing algorithm.

Failed or partial IPC closes the child; no stale response can be attached to a
new frame. Retry after 10 seconds while subscribed. Startup timeout 3 seconds;
shutdown closes socket, waits, then terminates/kills if necessary. No silent
fallback to inline on a process error; stale/failed display work is skipped.
Mode changes clear timing aggregations. Existing subscriber gating and final
stale-frame check remain in force.

## Local validation

26 tests passed under ROS Humble using /usr/bin/python3. Includes real child
exact-output tests, stale/future input rejection, killed/hung child, timeout and
cleanup, malformed input, byte cap, mode/subscriber lifecycle, publisher stamp/
geometry preservation and failure suppression, plus prior geometry/deskew tests.
All ten saved full-size live frames also matched same-host inline results exactly
through the new worker. Syntax and git diff checks passed.

## Live comparison

Local Foxglove client on the robot; excludes Wi-Fi and browser render delay.
Four sequential 35-second measured windows, eight seconds discarded after each
switch. Other viewer remained subscribed during comparison. Not a randomized
trial: scene/point count changed, so these numbers are observational. Two returns
to each mode nevertheless show the same direction of improvement.

| Mode | Cloud age median ms | Cloud age p95 ms | Cloud Hz | Scan Hz |
|---|---:|---:|---:|---:|
| inline 1 | 188.6 | 259.9 | 2.971 | 9.970 |
| process 1 | 167.5 | 218.2 | 2.969 | 9.965 |
| inline 2 | 183.9 | 247.3 | 2.942 | 9.997 |
| process 2 | 168.0 | 214.3 | 2.970 | 9.966 |

Camera RGBD metadata stayed ~12 Hz; all comparison scan gaps <200 ms. Pedestrian
state messages continued; first inline window had a 1.379 s message gap, subsequent
windows ~0.10–0.11 s. This is not a scored person-tracking regression test.

Approximate server+child CPU from /proc ticks: 106.3%,106.2%,104.5%,106.8% of one
core over the four windows. Combined RSS ~1028 MiB inline / 1089 MiB process,
about 61 MiB extra. Short windows do not establish long-duration memory bounds.
Steady log geometry bucket includes IPC: process p95 ~46–49 ms versus inline
~85–104 ms. It is not the child's isolated compute cost. Do not add stage p95s.

Process sample CDR: 4435 finite odom-frame points; ROS deserialization and the
browser parser pass. One phase has one fewer point message than pose messages;
window boundaries/best-effort transport are possible, not proven explanations.

## Recovery and subscriber tests

Deliberately terminated geometry PID 4523, leaving camera/server/ROS nodes alive.
New child 4577 appeared after cooldown; measured cloud gap 10.676 s. During that
window scan ~9.942 Hz (max gap 172 ms), RGBD metadata ~12 Hz, pedestrian states
~17.68 Hz. A 10-second display outage is the current intentional recovery tradeoff.

First unsubscribe check was confounded by another viewer. After the user turned
OAK color off in other tabs, BOTH resource samples in the unsubscribed window
showed no worker. Resubscribe created PID 4624, gave ~3 Hz clouds, p95 age 214.2 ms.
The test restored inline mode on exit, then we enabled the opt-in flag for use.
With no viewers, the child remains absent. No test client left running.

## Pre-existing transport interruption

First run discarded: camera metadata arrived, but scan and odom TF stopped.
Same symptoms existed before deployment; bringup logs show external-IMU input
staleness too. Restarting x3_server then foxglove_bridge restored streams. This
is consistent with the known intermittent ROS data-plane failure; its root cause
was not established.
No ROS transport configuration changed. Recovered run held streams throughout.
No steady-run loop stall in collected logs; shutdown stalls occurred in older PIDs.

## Evidence and remaining work

artifacts/oak-process-2026-11-09/live-ab.json, process{1,2}.cdr,
server-journal.txt, recovery/live-ab.json; scripts live_ab.py/live_recovery.py.
Robot retains failed-transport-run.json separately. Raw resource snapshots and
per-frame ages retained. This is a stationary latency/recovery pass, not physical
alignment, moving-robot registration, 15-minute memory/FPS, cold-boot, or camera
reconnect validation. Process isolation does not fix the prior full-edge alignment
failure. Remaining delay includes acquisition age, rectification, parent IPC/
packing, network and rendering; broader offload is not yet justified or tested.
