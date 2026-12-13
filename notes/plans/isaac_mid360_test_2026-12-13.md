# Can Isaac Sim 5.1 reproduce our Mid-360S scan pattern?

Written 2026-12-13, **before anything was run in Isaac**. Do not edit the rules
after seeing results; add the results below them.

## References (real, our unit)

- Pattern source: `~/bags/room_inventory_2026-11-28/cap_0328` (A).
- Held-out score: `~/bags/room_inventory_2026-11-29/cap_0404` (B).
- A frame is 0.1 s: 20,064 points, 4 lines, one point per 4.95 us.
- A against B (`src/tools/lidar/mid360_pattern.py`, 0.5 deg cells): elevation
  histogram total-variation distance 0.017, largest coverage gap 0.009.
- The published `mid360.csv` scores 0.096 and 0.046 (azimuth mirrored to match
  the driver), so it is not used as the source.
- Person: `person-lidar-2026-11-23/yard-stand-r1`, standing still, robot parked.
  Median points per frame on the person: 326 at 2.31 m, 137 at 3.80 m, 112 at
  4.33 m.

## Setup

Headless `nvcr.io/nvidia/isaac-sim:5.1.0` on REAL-1, ROS 2 off. Sensor at
0.31 m. Closed room around it so every ray returns. Person stand-in: a box
0.45 m wide, 0.25 m deep, 1.75 m tall, at the three ranges above; count its
points above 0.15 m.

Two routes, scored separately: the RTX lidar with `emitterStates` built from A,
and a PhysX sensor fed A's ray directions.

## Pass rule

A route passes only if all of these hold.

1. Returned points per 0.1 s of **sim time** are within 10% of 18,000.
2. Elevation histogram distance to B is at most 0.04.
3. Coverage gap to B at 0.1, 0.5, 1, 2 and 5 s is at most 0.02.
4. 600 frames (60 s of sim time) run headless without a crash or the sensor
   being recreated.
5. Points on the box are within 25% of the real person at each range.

## What a pass does not show

The ray directions are fed in from a recording, so matching angles is close to
automatic; the test is whether Isaac keeps them at the right rate. A box is not
a person. Reflectivity, range noise, dropouts and self-blocking are not tested.

## Results (2026-12-13, added after the runs; the rules above are unchanged)

Run report: `artifacts/runs/2026-12-13_010358_isaac_mid360/` (tables, coverage
plot, `coverage_compare.mp4`). Scripts in `scripts/isaac/`.

| | rule | real A vs B | PhysX replay | RTX, as planned |
|---|---|---|---|---|
| Points per frame (median) | 18,000 +/-10% | 18,616 | 18,650 pass | 8,399 FAIL |
| Elevation distance to B | <= 0.04 | 0.017 | 0.016 pass | 0.050 FAIL |
| Largest coverage gap to B | <= 0.02 | 0.009 | 0.007 pass | 0.290 FAIL |
| Empty frames in 600 | 0 | | 0 pass | 54 FAIL |
| Points on box at 2.31 / 3.80 / 4.33 m | real 326 / 137 / 112, +/-25% | | 360 / 150 / 122 pass | 174 / 77 / 58 FAIL |

**PhysX route passes all five. RTX route fails**, in every setup tried:

- As planned (4 sensors, 50 frames each), 10 Hz rendering: whole lines drop out,
  CUDA `cudaMemcpyAsync` errors, frames come out of order.
- 25 frames: no CUDA errors but still drops lines. 10 and 15 frames on one
  sensor: still empty steps (30-60% of frames full).
- One frame repeated: every step full, but no non-repetition (coverage stuck at
  19%), so it fails rules 2 and 3.
- 60 Hz rendering: about 56,000 points per 0.1 s, roughly three times real. Not
  determined whether these are new firings or one buffer read repeatedly.
- `IsaacCreateRTXLidarScanBuffer` instead of the per-step output: same as before.
- CPU output buffer (maintainer's suggestion): the app crashed at startup, so
  the setting was never actually tested.

These are failures of our configurations, not proof that RTX cannot do it.
Isaac 6.0 was not tried.

Rules 1 to 3 pass largely by construction (A's directions, A's 7.1% no-return
share, a closed room). The evidence that PhysX keeps the rate is that every step
cast exactly 20,064 rays and the output repeated exactly every 50 steps: one
0.1 s pattern frame per 0.1 s of sim time. In an open scene the returned count
depends on the scene.

**Limits of the PhysX pass.**

- It is plain ray casting against collision shapes: no reflectivity, intensity,
  range noise or dropouts.
- Directions with no return in recording A stay empty in the replay, so that
  room's blind spots (7% of rays) appear in every sim scene.
- The sim loops the first 50 frames (5 s) of A.
- Boxes are not people, and moving people with realistic shapes are untested.
- Run time: 60 s of sim in 6 s of wall time on the RTX 4080, after app start.
