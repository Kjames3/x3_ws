# Higher-detail OAK point comparison — 2026-11-09

User chose to keep higher detail as the working baseline after reviewing the
tradeoff. Robot `/tmp/x3_oak_detail` is PRESENT; geometry process opt-in remains
on. Standard 2.5 cm points is now the GUI default, with Fine and splats available.
Runtime still selects 6000 when the detail flag is absent; inspect/re-enable the
flag after reboot rather than assuming /tmp persistence. No persistent systemd
setting changed. Remove the detail flag to return to the lower budget.

Implementation: high flag passes 12000 budget to the same geometry function
through the existing process worker. OAK browser buffers/parser allow 12000;
Livox cap remains 6000. Diagnostic captures now retain budget and matched replay
uses it. Sampling algorithm unchanged. Due to whole-pixel grid spacing and invalid
depth, a 12000 budget does NOT mean 12000 returns: this scene gave ~6400 vs ~4455.
No calibration, camera settings, update-rate or robot motion changes.

Deployment backed up under robot artifacts/oak-detail-2026-11-09/pre-change.
One restart activated backend changes; final server PID 6231 active. GUI cache
versions main detail-13, scene-view 28. Browser experiment used OAK-only, Standard
2.5 cm points, fixed chase viewpoint and the same room/bags scene. No driving.

## Results

Four 30-second windows, eight seconds warmup per switch. Measurement on robot's
local Foxglove connection excludes network-to-browser latency and image rendering.

| Mode | Cloud median age ms | Cloud p95 age ms | Cloud kB/s (decimal) |
|---|---:|---:|---:|
| 6000 budget 1 | 171.5 | 213.9 | 210.9 |
| 12000 budget 1 | 171.1 | 213.2 | 306.4 |
| 6000 budget 2 | 166.2 | 215.2 | 211.6 |
| 12000 budget 2 | 172.5 | 218.5 | 307.2 |

Cloud rate ~3 Hz; scan ~10 Hz, largest scan gap under 195 ms; RGBD metadata ~12 Hz.
Bandwidth is cloud message traffic per subscriber, not total network/video usage.
No inference of perception accuracy from message rate.

## Browser responsiveness

1280x800 preview browser, DPR1, ANGLE NVIDIA GeForce RTX4060 Laptop GPU.
First baseline window had no animation frames because preview rendering was
inactive; first high window straddled activation. BOTH excluded from responsiveness
comparison (its 19.7 FPS aggregate includes the activation gap and is invalid).

Fully active second pair:
- baseline median 4455 points, 59.99 FPS, frame interval p95 24.3 ms, zero >50 ms.
- higher detail median 6400 points, 40.40 FPS, frame interval p95 60.6 ms,
  145 >50 ms intervals among 1212 frames. No >50 ms JS long tasks recorded.

Repeated with short active evaluation: baseline 59.96 FPS / p95 24.2 ms / zero
>50 ms; high 40.32 FPS / p95 60.6 ms / 37 >50 ms intervals. Repeat measured ~8 s
per mode, discarding two seconds after switching high. An initial 15-second
browser evaluation hit the automation timeout and was not used. These are rAF
frame-pacing measurements, not GPU profiling or physical-input latency tests.
Results may differ on the user's browser/display. No cause assigned to the
rendering slowdown beyond the observed density association.

Higher detail adds ~44% measured samples and ~45% cloud bandwidth with similar
cloud latency, but clearly worsens browser frame pacing here. User explicitly
accepted higher-detail setting for now. Visual sufficiency remains their judgment.

## Validation and evidence

21 targeted existing tests passed; added full-size process high-budget test also
passed, with >6000 output points and exact same-host inline/process equality.
Actual high CDR fixture: 6429 finite odom-frame points. Browser parser test updated
to 12000 colored cap and verifies rejection of 12001. Both old 5504-point and new
6429-point fixtures pass; JS syntax/diff checks pass. Live GUI rendered high
clouds without buffer errors. No claim of long-duration FPS/memory qualification.

Evidence: artifacts/oak-detail-2026-11-09/live-ab.json, browser-summary.json,
browser-repeat.json, detail2.cdr, live_ab.py. First two browser summary rows must
not be used as steady FPS figures. Raw robot-side per-frame ages are in live-ab.

Next potential work: optimize browser frame pacing while preserving this detail
and point size, or improve RGB/depth registration. Increasing circles further
would not add actual samples. No further density increase justified yet.
