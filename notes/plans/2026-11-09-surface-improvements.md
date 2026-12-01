# Livox display resolution and splat coverage

## Implemented and deployed

Frontend files only: GUI.html, scene-view.js (v30), surroundings-memory.js (v2),
oak-splats.js (v2). Robot backups: artifacts/surface-improvements-2026-11-09/pre-change/.

Livox display defaults to Fine (5 cm), with Standard (10 cm) available. Both
instantaneous and persistent geometry use the selected grid, and instance scale
matches it. Changing resolution clears memory. Clearance stays on the original
10 cm grid, and its risk overlay is sampled independently. Ray clearing uses a
smaller step for fine cells. Memory remains capped at 12,000 cells / 8 seconds.
The upstream 5 cm sampling, 6,000 point cap, and 5 Hz stream are unchanged:
no additional network payload. Fine cells can consume the memory cap sooner.

Splat diameter uses the fourth nearest compatible neighbor when available,
otherwise the original nearest-neighbor fallback. Four-neighbor support prevents
one close pair collapsing a patch. Diameter = 1.5 * supported spacing, capped at
35 mm. Search gate remains 30 mm. Contrasting RGB (>0.25 max channel difference)
and uncertain neighbors constrain diameter to their distance, limiting the radius
to half that distance. Gray uncertainty samples remain 10 mm. This is a heuristic,
not a surface-normal estimate or a guarantee at same-color object boundaries.
No RGB/depth samples, calibration, bandwidth or Points defaults changed.

## Validation and limits

Node checks pass: display memory, fine/coarse voxelization, resolution resets,
ray clearing at both sizes, cap, invalid points, existing clearance geometry,
splat spacing/isolation/uncertainty/duplicates, dense-plane coverage despite a
close pair, color boundaries/depth gaps, and prior pose matrix equivalence.
JS syntax and git diff checks pass.

Isolated browser replay at 1280x800: synthetic 6,000-point Livox fixture plus
recorded 6,429-point OAK fixture (oak-detail-2026-11-09/detail2.cdr). Fine/coarse,
memory on/off, raw points and surface splats render with no captured window
errors. The UI says 'Live 3D' because replay supplies its normal data interface;
THIS IS NOT LIVE ROBOT EVIDENCE. Test tab closed afterward.

Synthetic memory ingest+snapshot (40 warm samples): median 2.4 ms coarse,
2.9 ms fine; cells 1,215 / 4,860. This excludes rendering and is not a live FPS
comparison. Initial splat sizing implementation was too slow (29 ms median),
optimized by early distance rejection and allocation-free four-neighbor ranking.
Final recorded-fixture browser sizing: 17.5 ms median, 17.9 ms p90 (10 warm
samples), versus original observed 14.3 / 14.6 ms. Short sequential microbenchmark,
not a controlled end-to-end comparison; sizing runs on new splat clouds only.
No claim of improved browser FPS or live latency.

## Live validation blocked by recurring ROS stall

Before deployment testing, GUI received telemetry/video but no scan or clouds.
Server logs show OAK capture timestamps current but odom transform frozen at
1794214754.263442. Existing recovery (restart x3_server, then foxglove_bridge)
was attempted twice. Each server briefly produced OAK clouds during startup,
then transform delivery froze again (1794215353.155916 and 1794215440.763939).
No further repeated restarts or transport/config changes. Original services
remain active. Resolve this separate data-flow failure before live performance
and user visual acceptance. Do not treat replay as qualification of live streams.

## RGB/depth alignment review

Reviewed both current Pro W purple-box reports, raised-target alignment.json,
and actual publisher rectification. Publisher remaps RGB using per-pair RGB K/D
and depth K; no arbitrary image shift. Prior measured side errors are opposite
outward offsets, not a uniform translation. Raised target still fails the
5-pixel edge gate. This evidence cannot justify a global shift or reducing the
uncertain-color margin. No calibration change applied.

After stream recovery, collect the same raised, flat colored target with clear
background at two measured distances and multiple image positions; independently
annotate RGB edges and compare signed depth transitions per edge. Separate a
consistent registration transform from depth silhouette broadening before
changing calibration. Existing owner/paired ROS recording only; no second camera
connection. This requires user target placement. Alignment remains open.

## Transport recovery follow-up

Removed server_x3.py's unconditional forced TCP profile in Simple discovery.
Explicit transport environment settings are still honored. Deployed matching
server source and restarted x3_server. Bringup previously logged repeated TCP
11812 binding conflicts; all sensor delivery froze shortly after startup.
With ROS default transports, a 120.77-second Foxglove check received scan, odom,
TF, Livox cloud/pose and OAK cloud/pose throughout all eight windows. Raw results:
artifacts/surface-improvements-2026-11-09/stream-check.json. This supports the
transport-profile change as a recovery; it does not prove the internal DDS cause.
Rates/ages remain imperfect and require live GUI performance testing.
On continuation, SSH connections timed out/closed and GUI loading timed out.
Current GUI readiness could not be verified despite the successful earlier
stream test. No further robot changes made after connectivity was lost.

## Reconnect and live GUI check

After reboot, restored /tmp/x3_oak_detail and /tmp/x3_oak_geometry_process (temporary
flags do not survive reboot). Streams healthy with default DDS transports.
Found separate HTTP stall: HTTPServer listener queue full, localhost requests
also timed out. Replaced it with ThreadingHTTPServer, deployed and restarted.
Regression check: held one incomplete HTTP request open while a second GET
returned 200. Shared browser then loaded GUI and displayed live Fine 5 cm
voxels (8,133 in one sample) and 6,756 OAK splats, with fresh arrivals.
Absolute laptop-vs-robot timestamp latency is invalid on this run due to clock
skew (negative odom ages); receive freshness and delivery rates remain valid.
No FPS improvement claim. Runtime higher-detail flags remain temporary.

## Clock-corrected latency check

Both hosts use active, synchronized systemd-timesyncd; no OS clock changes
needed. Persistent SSH timestamp exchange (24 samples after warmup), best RTT
midpoint estimates robot minus laptop offset. Add that offset to raw receive
minus capture age. Measure before/after each run; retain raw ages as well.
Offset before 122.942 ms, after 122.770 ms; conservative endpoint uncertainty plus observed drift 2.461 ms.
Four 15-second live windows completed with both clouds arriving.
Results: artifacts/surface-improvements-2026-11-09/stream-check-clock-corrected.json
and clock-correction-report.json. Measures capture-to-diagnostic-client receipt,
not browser paint latency. Assumes no unobserved clock steps within the run.
Clock offset must be remeasured for future runs, not hardcoded.
