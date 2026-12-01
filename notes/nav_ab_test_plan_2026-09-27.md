# Separate Nav2 reactive/predictive experiment

Status: implementation plan; no hardware runs or runtime changes performed.

## Objective and decisions

Create a separate navigation A/B test that follows Nav2 goals using global and
local costmaps. Keep `ab_comparison_test.py` as the controlled straight-path
experiment. Reuse SmacPlanner2D and MPPI Omni, subject to installed Humble plugin
verification. Here, reactive/predictive describes obstacle-motion prediction;
both modes still use MPPI to predict the robot's own motion.

Treat mapping and prediction as independent settings:

| Mapping mode | Source and localization | Intended use |
|---|---|---|
| `saved` | Selected map + AMCL | Initial repeatable A/B baseline |
| `fresh-slam` | New SLAM Toolbox session + live `/map` | Navigation without a prebuilt map; primary live-map option |
| `rolling` | Live obstacle/inflation layers in `odom`, no static layer or AMCL | Later short-range, bounded navigation experiment |

Fresh SLAM defaults to discarding its map after the run. Optional saving writes
the occupancy image/YAML and serialized pose graph to a unique run directory.
The image is useful for map-server/AMCL; the graph supports continued SLAM.
Discarding a map does not discard experiment logs. Never overwrite an existing
map or reuse a previous graph implicitly.

## Findings in the current checkout

- `src/ab_comparison_test.py` subscribes to odometry/scans and writes `/cmd_vel`;
  it does not request global routes. Its predictive mode changes bypass margins
  as well as using velocities, confounding a prediction-only comparison.
- `src/server_x3.py` starts this test with a hard-coded RealLab2 map.
- `nav2_params_x3.yaml` already selects SmacPlanner2D, MPPI Omni, and DBaSCritic.
  This is configuration evidence, not proof those plugins load on the robot.
- `src/nav2_mppi_dbas_controller/src/dbas_critic.cpp` already compares sampled
  trajectories against constant-velocity pedestrian projections. It does not
  transform incoming states or reject stale messages. The server publishes
  `/pedestrian_states` in `base_link` with a zero header timestamp. Resolve the
  trajectory/state frame contract before enabling this critic in the new test.
- `x3_nav2.launch.py` forwards `slam` into generic Nav2 bringup. The separate
  minimal SLAM launch passes the dedicated SLAM parameters. Prefer explicit
  SLAM + navigation-only launches for fresh mapping.
- Current SLAM parameters use `/scan`; a scan resampler source exists but its
  console-script registration was not found. Historical hardware evidence says
  variable beam counts break mapping. Verify the actual installed pipeline;
  old notes describing `/scan_fixed` are not the current source configuration.

## Phase 1: isolated runner and common navigation baseline

Proposed deliverables:

- `src/nav_ab_test.py`: run lifecycle, Nav2 action goals, results, cancellation.
- `src/yahboomcar_nav/launch/x3_nav_ab.launch.py`: mapping-mode composition.
- Dedicated experiment parameter files and scenario YAMLs under `config/nav_ab/`.
- Run folders under `artifacts/nav-ab/<run-id>/`, with manifest, events, metrics,
  ROS logs, optional rosbag, and optional maps.

Use lifecycle states PRECHECK → STARTING → READY → RUNNING → STOPPING → SAVING
  → COMPLETE/FAILED/CANCELED. Track only owned subprocess groups for cleanup.
Do not kill unrelated navigation processes; detect conflicts before starting.

Precheck installed package/plugin versions, resolved parameters, fresh odometry
and sensor data, TF, costmap readiness, action availability, and a valid start
pose. Require one localization authority and one final motor-command owner.
Record configuration hashes, software revision, estimator version, mapping
mode, run order, initial pose, and sensor calibration identifiers.

Send NavigateToPose goals, capture action outcomes, and impose a wall-clock
deadline including waiting/recoveries. Choose an explicit experiment goal
tolerance rather than silently inheriting the current 0.25 m tolerance.
Fail a route if its required goal is not reached; no wall-triggered early success.
Cancel goals and send a final zero through the actual motor path on shutdown.

Route Nav2 commands through one shared final safety stage for both arms. Audit
the driver deadband and executed speed; do not assume the server's CBF intercepts
Nav2 `/cmd_vel`. Keep any motion-dependent safety policy identical between arms
and log its interventions separately. Preserve direct zero-stop semantics.

## Phase 2: controlled prediction comparison

Keep perception/tracking running in both arms; do not toggle the entire estimator
off for reactive trials. Feed identical current positions, radii, confidence,
freshness handling, and cost weights into the same critic:

- Reactive: hold each obstacle's current position constant over the rollout.
- Predictive: propagate obstacle motion over matching rollout timestamps.

Verify MPPI rollout coordinates against the installed Humble implementation.
Transform states at acquisition time to a common frame, compensate message age,
and distinguish robot-relative velocity from world velocity (including ego
translation/rotation). Add bounded track expiration, missing-stream detection,
and conservative common fallback. Start with constant velocity; add
uncertainty growth as a separately documented ablation after the baseline.

Audit plugin export/loading, rollout time indexing, and footprint collision
checking. Prefer vectorized/cached predictions outside trajectory loops.
Do not rasterize all predicted times into one permanent wall of occupied cells:
time-aligned trajectory scoring is the intended experiment.

## Phase 3: fresh live mapping and retention

Start the minimal asynchronous SLAM node with explicit parameters and
`use_sim_time=false` on hardware. Start Nav2 navigation servers without AMCL or
a map server. SLAM owns `map→odom`; its live occupancy grid feeds the global
static layer, while live sensors update obstacle layers. A static layer can
subscribe to a changing SLAM map; the name does not require a saved map.

Keep the lidar level and the full 2D scan stream available. Register/launch the
resampler if the verified beam-count path requires it. Gate READY on real map
content, TF, and advancing scan/map processing, not topic existence alone.
Reset run-owned costmaps and wait for fresh observations before movement.

Use goals in observed reachable space for the first version. A fresh map cannot
describe unseen rooms immediately. For unknown destinations, add a later
frontier/subgoal supervisor with explicit unknown-space rules, bounded retries,
and unreachable-goal reporting. Do not make unknown cells free by default.
Store goals in a well-defined map/session frame and handle SLAM corrections;
identical numeric coordinates across new SLAM sessions need not mean identical
physical targets. Use physical markers or surveyed anchors for repeated trials.

On completion/cancel/failure: stop motion first; if saving was requested, save
while SLAM is alive, check service results and output files, then stop owned
nodes. Report map-save failure separately from navigation outcome. Discard mode
starts every run without loading a prior map/graph and makes no map exports.

## Phase 4: optional rolling live-only mode

Configure both planning and control costmaps as rolling windows in `odom`, with
obstacle and inflation layers and no static-map dependency. Align navigator and
goal frames accordingly; no fabricated `map→odom` transform. Use bounded goals
inside observed connected free space. Later support distant targets via an
explicit subgoal manager, rather than sending out-of-window goals directly.

This reduces mapping overhead but accumulates odometry drift and forgets places
outside the window. It is not equivalent to room-scale SLAM navigation. Treat
it as a separate benchmark, not a replacement for global mapping by default.

## Phase 5: measurement and validation

Record scans, filtered ToF obstacles, TF, odometry, tracked states, global/local
costmaps, plans, requested/final commands, action outcomes, and safety events.
Report success rate, total goal time, path length, stops/wait duration, recovery
count, minimum footprint clearance, prediction error where reference data
exists, and controller latency/deadline misses. Camera-only distances cannot
establish ground-truth safety; use simulation truth or independent reference
measurements for strong claims. Mark unavailable clearance data as unavailable.

Validation order:

1. Unit tests for frame/velocity conversion, data age, expiration, time-aligned
   collision scoring, and artifact retention. A moving robot observing a static
   object is a required ego-motion case.
2. Simulation: empty route, wall detour, doorway, crossing in both directions,
   approaching/receding obstacle, stop/reversal, blocked goal, stale stream,
   cancel, and fresh-map restart. Test save/reload and absence of orphan nodes.
3. Stationary hardware readiness and timing check, then low-speed static route.
4. Paired dynamic trials with physical start/goal marks and a repeatable encounter
   trigger. Start with 10 paired trials per scenario as a pilot; use observed
   variance to determine the larger evaluation size. Alternate/randomize order.

Use one fixed map first to isolate prediction. Evaluate fresh-SLAM trials
separately because route-dependent map quality is another experimental variable.
Optionally build a map once at session start and reuse it for paired runs; label
this session-mapped benchmark distinctly from fresh-per-run mapping.

Profile on the Jetson: current MPPI configuration is 2000 samples × 56 steps at
10 Hz, with a 3 m local window. Measure p95/p99 loop time and deadline misses;
adjust sample count, horizon, map size, and update rates together. Ensure the
usable window covers robot footprint, rollout travel, and braking/latency margin.
Do not claim upstream desktop performance as Jetson performance.

Acceptance: both modes complete the same static routes; the same recorded inputs
produce identical pre-prediction data; no frame/stale-data errors; each stop path
halts commanded motion; each run reports an honest outcome and complete
manifest; save/discard behavior works; predictive benefit is measured rather
than assumed. Add GUI controls after the CLI lifecycle passes these gates.

## References

- [Nav2: navigating while mapping](https://docs.nav2.org/rolling/tutorials/general_tutorials/navigation2_with_slam/navigation2_with_slam/)
- [SLAM Toolbox Humble](https://github.com/SteveMacenski/slam_toolbox/tree/humble)
- [MPPI Humble implementation and tuning](https://github.com/ros-navigation/navigation2/tree/humble/nav2_mppi_controller)
- [Nav2 costmaps](https://docs.nav2.org/jazzy/configuration_and_development/configuration_guide/core_servers/costmap_2d/)

Rolling/Jazzy docs describe architecture; verify all APIs and parameters against
installed Humble packages before implementing. This plan is not a robot runtime
validation or an assertion that existing plugins are already functional.
