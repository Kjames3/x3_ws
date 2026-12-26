# Progress log

Newest entries at the top. Each entry: **Problem**, **Potential solution**, **Work done**, **Results**.
Dates are when the work happened. Commits are on `main` unless a branch is named.

---

## 2026-12-26: Front camera can read a person's nearer part (`--c3-depth-mode near_part`, off by default)
- **Problem:** the depth window sits at neck height on a seated person and reads the room behind them (entry below).
- **Work done:** new option `near_part` in `person_measurement`: central 40 % of the box width, 20-80 % of the height, only the pixels up to 15 cm behind the nearest quarter. The default (`window`) is unchanged. Three tests added. Checked against the lidar on 44 recordings (`walk_analysis/depth_modes_check.py`; tables and clip `near_part.mp4` in `artifacts/near-part-2026-12-26/`). The crowd and home recordings were not used when choosing it.
- **Results:** median distance error, share within 0.3 m of the lidar:

  | | Today | `near_part` |
  |---|---|---|
  | At a lab desk, 1-2 m (used to choose it) | +0.79 m, 4 % | +0.22 m, 76 % |
  | At a lab desk, 2-2.75 m (used to choose it) | +0.50 m, 11 % | +0.12 m, 62 % |
  | Upright, 2-2.75 m (used to choose it) | +0.22 m, 65 % | +0.14 m, 82 % |
  | Home, seated, 2-2.75 m (new) | +0.12 m, 100 % | -0.01 m, 100 % |
  | Home, seated, 2.75-3.5 m (new) | +0.15 m, 97 % | +0.16 m, 98 % |
  | Crowd, 1-2 m (new) | +0.08 m, 90 % | +0.08 m, 90 % |
  | Crowd, 2-2.75 m (new) | +0.10 m, 86 % | +0.10 m, 83 % |
  | Crowd, 2.75-3.5 m (new) | +0.16 m, 57 % | +0.09 m, 63 % |

  - At the desks the reading is also steadier: 95 % of picture-to-picture changes are under 7 cm, before 21 cm.
  - The big gain is only proven on the lab desk recordings that were used to choose it. On the new recordings it is about equal: there the old reading was already good.
  - Reading something in front of the person: it can happen when an object covers a quarter of the window (a test shows it). `apt-occluded-r1` and `apt-close-r1`, 2-2.75 m: 4 % of readings over 0.5 m too near, before 0 %. The samples looked at from `crowd-r1` and `pose-passby-p01-r1` were mostly lidar mismatches, not wrong readings.
  - Lidar tracks and ids hardly change. `hold45-r1` drops from 48 to 36 % of frames, but the person stands at the 4 m depth limit and a 0.1 s shift gives 95 % with both readings.
  - Past 3.5 m it does not help; depth stops at 4 m. Counting the readings past 4 m did not help either.
- Tests: the same 4 failures as before this change, no new ones.
- **Next:** one live check at a desk with `near_part` when the robot runs again, then make it the default if it holds.

## 2026-12-26: Desk recordings rechecked with the box fix: steadier, still too far
- **Problem:** the camera put a person at a desk 0.5-0.9 m too far. Was it the box bug?
- **Work done:** four desk recordings (11-20 `seated-r1`, `seated-r2`; 11-22 `seeded-desk-r1`, `seededlive-desk-r1`) recomputed with old and corrected boxes and compared with the lidar body (`walk_analysis/desk_recheck.py`, `depth_vs_lidar.py`, `depth_window.py`; output in `artifacts/desk-recheck-2026-12-26/`). The other desk runs have no front-camera person: 12-02 `desk-r1`, `leavedesk-r1`, 11-22 `side-sit-*`.
- **Results:**

  | Run | Too far: recorded live | Old boxes, recomputed | Corrected boxes | Camera ids, live / corrected |
  |---|---|---|---|---|
  | seated-r1 | 0.83 m | 0.45 m | 0.43 m | 10 / 1 |
  | seated-r2 | 0.93 m | 0.45 m | 0.31 m | 10 / 1 |
  | seeded-desk-r1 | 0.67 m | 0.67 m | 0.87 m | 2 / 1 |
  | seededlive-desk-r1 | 0.53 m | 0.54 m | 0.58 m | 4 / 1 |

  - The box bug is not the main cause. Sideways error falls from 0.16-0.31 m to 0.10-0.21 m. The lidar track itself hardly changes: 88-100 % of frames either way.
  - Live, the driver reported no person in 17-47 % of these pictures although the detector had one. Likely cause, not proven: other objects' oversized boxes overlapped the person's, and the overlap filter keeps only the best score whatever the class. The recordings hold only person boxes, so the "corrected" ids are a best case.
  - **Main cause: where the depth is read.** The window covers 20-55 % of the box height. For a seated person that is neck height, where the depth shows the background (`depth_window.jpg`). Lidar 2.0 m, camera depth on the same body points 2.15-2.20 m, window 2.3-2.85 m.
  - Other places to read it, distance error median and share within 0.3 m:

  | | Seated at a desk | Upright 1-2 m | 2-2.75 m | 2.75-3.5 m |
  |---|---|---|---|---|
  | Today | +0.54, 9 % | +0.11, 94 % | +0.30, 49 % | +0.32, 42 % |
  | `nearest_mode` (in the code, off) | +0.38, 9 % | +0.11, 95 % | +0.16, 63 % | +0.29, 51 % |
  | Lower, 45-75 % | +0.32, 48 % | +0.15, 94 % | +0.20, 69 % | +0.30, 40 % |
  | Nearer part of 20-80 % | +0.20, 64 % | +0.11, 96 % | +0.15, 83 % | +0.25, 47 % |

- **Limits:** one seated person at one desk, four choices tried on the same recordings, nothing held out. Past 3.5 m the 4 m depth limit skews the comparison. "Nearer part" could pick up something in front of the person (a desk, someone passing); not tested.
- **Next:** if wanted, add "nearer part" as an option in `c3_person_tracker.person_measurement` and check it on the crowd and home recordings before switching. Clip: `artifacts/desk-recheck-2026-12-26/desk_before_after.mp4`.

## 2026-12-26: Front camera direction starts lidar tracks out to 8 m (`X3_FRONT_RAYS`, not on the robot)
- **Problem:** past about 4 m a person straight ahead had a camera box but no position, so no lidar track started.
- **Work done:** boxes without depth now go to the lidar node as directions, the way the side cameras' do: `side_person_rays.FrontRays`, a callback in `c3_live.py`, topic `/side/front/person_rays`, and role `front` in `livox_scan_node.py`. Off unless `X3_FRONT_RAYS=1` (needs `X3_SIDE_PERSONS=1`). Replayed with the same code on 39 recordings (`walk_analysis/front_rays*.py`, output in `artifacts/front-rays-2026-12-26/`).
- **Found on the way: the front camera's tilt changes from day to day.** Against the calibration, from the floor in its own depth: about 0 deg on 11-20, +0.9 on 12-02, +2 on 12-03 and 12-04 (the walkers' feet agree), -2.5 on 12-21 (floor only). The lidar's floor ahead stays within about 0.6 deg, so the camera moves, not the robot (both OAKs hang on hinges; the user redesigns the mounts on 12-26). With 2 deg of error the first version found almost nobody past 4 m. `FrontRays` now measures the tilt once a second and sends nothing until it has seen the floor.
- **Results,** walker within 15 deg ahead, new person noticed within 1 s / 3 s (both columns include this morning's box fix):

  | Distance | Without directions | With directions |
  |---|---|---|
  | 2.75-3.5 m | 99 / 100 % | 99 / 100 % |
  | 3.5-4.25 m | 59 / 95 % | 100 / 100 % |
  | 4.25-5 m | 2 / 41 % | 100 / 100 % |
  | 5-6 m | 0 / 20 % | 100 / 100 % |
  | 6-7 m | 0 / 2 % | 100 / 100 % |
  | 7-8 m | 0 / 0 % | 100 / 100 % |

  - No track more than 1 m from the walker in any of these trials.
  - Nine empty-place recordings (19 min): no new tracks. The front detector rarely reports a person there, so this says little about the search itself.
  - Occupied rooms: tracked time in `walk-r1` 36 to 60 s and `walk-r2` 39 to 76 s with half the ids, `hold45` 43 to 89 s, `patrol-r2` 72 to 124 s.
  - In 8 of those runs, 80 to 100 % of the bodies found score 0.9 or more on the lidar person classifier, which the search does not use. Two short tracks in the 11-24 crowd runs (10 s and 4 s) are on fixed objects: score about 0.
- **Tests:** 34 related test files run; four tests fail, all four also on the committed code: the three in the entry below and one in `test_server_exploration_controls` (its stand-in for the server lacks `marker_patrol`; the server itself defines it). New tests cover the tilt at -2.5, 0 and +2 deg and waiting for the floor.
- **Limits:** recordings only. The walks are two people in one courtyard with the robot parked; the only driving test is three patrols. In a crowd the search can pick someone behind the person boxed: up to 27 % of boxes that also had depth. The floor fit takes 10 ms on the laptop, not timed on the robot.
- **Next:** check the front camera's mount for play. With the charger: deploy, restart `x3_server` and the lidar node, set `X3_FRONT_RAYS=1`, walk towards the robot from 8 m, read the logged tilt. Clip: `artifacts/front-rays-2026-12-26/before_after.mp4`.
- **Also:** new rule in `CLAUDE.md`: generated videos and clips are saved on the laptop when space allows.

## 2026-12-26: Lidar tracks at 5-6 m are good; the front camera's boxes were read wrong
- **Problem:** the avoidance simulations assume we know a person's position and speed at 5-6 m. Do we?
- **Work done:** 9 recorded courtyard walks (two walkers, robot parked) replayed through the lidar tracker with the robot's settings. Reference: the walker's path smoothed with past and future lidar. Tools in `src/tools/perception/walk_analysis/` (`range_quality.py`, `range_report.py`, `birth_cost.py`, `front_camera_fix.py`); output in `artifacts/lidar-range-2026-12-26/`.
- **Results, following someone already tracked** (median / 90th percentile):

  | Distance | Tracked | Heading error | Speed error | Predicted passing side wrong |
  |---|---|---|---|---|
  | 2-3.5 m | 96 % | 5 / 18 deg | 0.08 / 0.34 m/s | 5 % |
  | 3.5-5 m | 91 % | 4 / 17 deg | 0.10 / 0.37 m/s | 9 % |
  | 5-6 m | 96 % | 4 / 12 deg | 0.07 / 0.34 m/s | 2 % |
  | 6-7 m | 79 % | 4 / 13 deg | 0.10 / 0.36 m/s | 5 % |
  | 7-8 m | 70 % | 3 / 17 deg | 0.09 / 0.33 m/s | 16 % |

- **Results, noticing someone new at 5-6 m:** within 3 s, side cameras 95 %, rear 95 %, front 7 %. A lidar track only starts where a camera sees a person.
- **Cause, bug found:** the default front model (`yolo26n`) outputs box corners and `oakd_driver.py` read them as centre and size. Boxes were several times too big and mostly off the picture, so their depth was background. Every recording from 11-20 to 12-21 has it. It also explains the desk boxes that started 114-240 px above the picture (11-21 notes), but not most of the desk distance error (entry above on the desk recordings). Pose models are not affected.
- **Fix:** corners converted in `_decode`, two tests added. Person ahead, recorded data recomputed:

  | Distance | Camera gives a position, before / after | New person noticed within 1 s, before / after |
  |---|---|---|
  | 2-2.75 m | 81 / 100 % | 95 / 100 % |
  | 2.75-3.5 m | 13 / 96 % | 26 / 99 % |
  | 3.5-4.25 m | 4 / 44 % | 1 / 59 % |
  | 4.25-5 m | 0 / 1 % | 0 / 2 % |
  | 5-6 m | 0 / 0 % | 0 / 0 % |

  Past about 4 m the front camera still cannot start a track: its depth is only used to 4 m.
- **Two ways past 4 m, neither switched on:**
  - Front camera direction only, as the side cameras do: 100 % within 1 s at 5-7 m in an estimate, open courtyard only; wrong matches near furniture not measured.
  - `X3_LIDAR_BIRTHS=1`, lidar starts tracks alone: ahead at 5-6 m 76 % within 1 s, 95 % within 3 s. No false tracks in 11 minutes of two empty recordings, but one patrol gained 4 tracks nobody has checked.
- **Tests:** related test files pass except three (`test_oak_depthai_v3` x2, `test_oakd_cloud` x1), which fail the same on the committed code; `test_oak_pose_decode` and `test_oak_seg_decode` skip here (no onnxruntime).
- **Limits:** parked robot, two people, one at a time, open space. The reference uses the same lidar, so a constant offset would not show. At 2.75-3.5 m the camera position is still 0.47 m off after the fix. Not run on the robot. The desk recordings were not recomputed.
- **Next:** build the direction-only start and measure wrong matches in the lab and patrol recordings; recompute the desk runs; deploy and check live when the charger arrives. Clip: `artifacts/lidar-range-2026-12-26/front_box_before_after.mp4`.

## 2026-12-26: Review of the encounter simulations in the Researcher repo (llm_trial/motion, Codex)
- **Problem:** phase 8 there reports that an early warning raises contact-free runs from 50 to 60 of 72; is it the warning?
- **Work done:** read phases 1-9, ran its 35 tests, reran the 72 scenarios with two missing controls (`artifacts/encounter-ablation-2026-12-26/abl.py`). Its safety filter copy equals ours.
- **Results:** contact-free: adaptive 50, warning's braking alone 52, looking 5 m ahead without any warning 62, published early warning 60. The published 50 and 60 reproduce. The warning fires at the first step of every scenario, so it only ever meant the longer look-ahead. Same lesson as `aware35` against `aware60` on 12-25.
- **Limits:** 72 scripted scenarios, no noise in phase 8. Phase 9 (noise, gaps, clear paths) is not written up; its raw output is copied next to the script.
- **Next:** use "look 5 m ahead" as the baseline there; measure how good the lidar tracks are at 5-6 m on our recordings.

## 2026-12-25: Detector choice after the last training (no lab photos)
- **Problem:** choose the front and side detectors, knowing how they do in a room they never trained on.
- **Work done:** `nolab` (robot photos without the lab, 640 px) finished 50 rounds on REAL-1; compared with `compare.py`, and at 960 px through the server's own side path. Training photos, container and image deleted from REAL-1.
- **Results:**
  - Side cameras: `nolab` run at 960x608, cutoff 0.4, replaces `robot960` in the entry below. Desk left / rear / right 100 / 84 / 100 %, empty room 0 boxes, second walker 97 %, Cafeteria_3 seated 86 / 79 %, standing 95 / 90 % (near / far). `robot960` at 0.5 is similar (rear 97 %) but still marks the backpack (4 per 100).
  - Its 9 extra Cafeteria_3 boxes were viewed: most are real people missing from the labels, two are reflections in glass.
  - Front: `nolab` at 0.25 gives far seated 83 %, desk 100 / 79 / 100 %, empty 0; last night's gives 81 %, 100 / 100 / 100 %, 0. Keep last night's, whose blob is already built.
- **Limits:** cutoffs were read off the test photos; the desk photos are nearly identical; not run on the robot.
- **Next:** on the robot, build the engine with `trtexec --fp16`, set `X3_SIDE_MODEL=yolo26n-pose-nolab960`, check speed and people live; same for the front blob. Clip: `artifacts/robot-photos-compare-2026-12-25/side_today_vs_nolab960.mp4`.

## 2026-12-25: Pose model for the side cameras (code ready, not on the robot)
- **Problem:** the left, right and rear cameras run a stock yolo26n through TensorRT, and `trt_detector.py` could not read a pose model.
- **Work done:** `TRTDetector` reads person pose engines and can pad pictures instead of stretching them. `X3_SIDE_MODEL=<name>` makes the server load `src/yolo_models/side/<name>/` with its own cutoff; unset, nothing changes, and an unusable model falls back to yolo26n. `seated/to_engine.sh` makes the folder, `seated/side_check.py` scores the server's own code on the held-out photos. First model: `yolo26n-pose-robot960`, 960x608, cutoff 0.6.
- **Results:** (server's own path; yolo26n in ONNX Runtime, new model in a real half-precision TensorRT engine on the laptop's RTX 4060)

  | | yolo26n today (0.40) | new (0.60) |
  |---|---|---|
  | Desk, left / rear / right | 97 / 29 / 95 % | 100 / 90 / 83 % |
  | Boxes per 100 empty-room photos | 16.5 | 0 |
  | Second walker | 79 % | 96 % |
  | Cafeteria_3 seated near / far | 83 / 62 % | 75 / 79 % |
  | Cafeteria_3 standing near / far | 92 / 73 % | 94 / 82 % |

  - The new model is worse on two rows: seated near and the right desk camera.
  - yolo26n's rear desk figure is 29 % here, against 84 % in `compare.py`, which pads. Padding it in the server gives 19 / 83 / 22 %, so that is no fix.
  - 34 detector and side-ray tests pass, 13 of them new. Clip: `artifacts/robot-photos-compare-2026-12-25/side_today_vs_new.mp4`.
- **Limits:** few people and nearly identical desk photos; the cutoff was read off these photos; the desk corner is in the training photos. Speed on the Jetson is unknown (1.4 times the pixels of today's input).
- **Next:** compare with `nolab`, then on the robot build the engine with `trtexec`, set `X3_SIDE_MODEL`, and check speed and people live.

## 2026-12-25: Detector trained on the robot's photos: first comparison
- **Problem:** last night's detector was unsure about people at the desk.
- **Work done:** trained with the robot's own photos added, at 640 px (laptop) and 960 px (REAL-1); `compare.py` over ten cutoffs in `artifacts/robot-photos-compare-2026-12-25/`. The `nolab` model (no lab photos) is still training on REAL-1.
- **Results:** (far seated in Cafeteria_3 / desk left, rear, right / boxes per 100 empty rear photos, %)
  - Current front model at 0.35: 62 / 100, 81, 100 / 51. Side cameras' yolo26n at 0.40: 67 / 60, 84, 100 / 0, but 48 on the empty left camera.
  - Last night's at 0.25: 81 / 100, 100, 100 / 0.
  - Robot photos 640 px at 0.35: 83 / 100, 100, 100 / 47; at 0.50: 71 / 100, 83, 100 / 0.
  - Robot photos 960 px at 0.40: 83 / 100, 98, 100 / 50; at 0.60: 76 / 100, 90, 83 / 0.
  - The new false alarm is one object: a backpack on a chair, seen in 47 near-identical photos at confidence 0.43-0.49.
- **Limits:** the desk is the same person and corner as in some training photos. Cutoffs were read off the test photos.
- **Next:** add `nolab`, then choose. Nothing converted or sent to the robot.

## 2026-12-25: Push test script; should the robot be as fast as people?
- **Problem:** decide on motors with a measurement, and whether 1 m/s is worth having when people walk 1-1.5 m/s.
- **Work done:** `src/tools/hw_tests/push_test.py` with `scripts/push_test.sh` (luggage-scale pull and cable crossing, through the CBF gate, records wheel power and battery voltage). `src/tools/nav/speed_sim.py`: the 12-13 encounters at other driving and dodging speeds, seeds 4000-4039.
- **Results:**
  - Push test: 3 unit tests pass; pull, stuck, crossed, motors locked and Ctrl+C behave against a simulated driver. Not run on the robot.
  - Touches with partly reacting walkers (320 encounters each) at 0.26 / 0.5 / 0.8 / 1.2 m/s: today's CBF 78 / 69 / 75 / 68 %, map-aware planner 37 / 41 / 55 / 54 %. Robot moving into the person at the touch, today's CBF: 29 / 38 / 41 / 38 %.
  - Raising only the dodging limit from 0.5 to 1.5 m/s: 37 to 34 % for the planner, but needless moves rise from 19 to 89 %.
  - Stopping distance with 0.3 s delay and 1 m/s2: 0.11 / 0.28 / 0.56 / 1.08 m.
- **Limits:** simulated walkers; the planner was tuned at 0.26 m/s and not retuned.
- **Next:** run the push test when the charger arrives. A top speed near 0.5 m/s is enough, so slower-geared motors on the present board are an option.

## 2026-12-25: Wheel stalls in patrol-r2: one spot, probably a cable
- **Problem:** patrol-r2 lost over a minute with wheels stalled at full power; the question was motors, motor board, control code or floor.
- **Work done:** `artifacts/wheel-stalls-2026-12-25/` (`load.py, look.py, stats.py, gap.py`): commands, odometry, stall log, lidar room to the footprint and side pictures for the three 12-21 patrols.
- **Results:**
  - 79 s stuck in two episodes, both at map x 9.0-9.35, y -0.1 to 0.1. The other 11 crossings of that spot ran at the commanded speed, as did diagonal driving elsewhere (ratio 0.97-1.09 in r1/r3).
  - Lidar room beside the robot was 13 cm or more, so nothing tall touched it. The left camera shows a cable loop lying on the carpet into the aisle there, below what the lidar sees.
  - Commanded travel was about 50 deg off the nose, so two wheels did the driving. By the motor's rating that is about 44 N of push against 62 N straight ahead (robot weighs 142 N).
  - All pushing wheels were at full power together in several trips, so the staggered 1 s rests are not the main cause.
- **Limits:** the cable under a wheel was not seen directly. No wheel encoder, current or voltage topics were recorded, so a voltage drop is not excluded.
- **Next:** drive over a cable at home, nose-first and diagonally, and measure the push with a luggage scale before buying motors. Record `/wheel_encoders`, `/voltage` and `/driver_diag` on patrols.

## 2026-12-25: Avoiding people with the map and predicted paths (simulation)
- **Problem:** the CBF only pushes straight away from a person. It does not look at where there is room.
- **Work done:** `src/tools/nav/aware_sim.py`, a planner that tries 292 short manoeuvres 4 s ahead against known walls and several guesses of the person's path, with the CBF behind it. Tested in the 12-13 simulator under the same rule; tuned on practice encounters, then 200 new ones per case, run once. Plan and full table: `notes/plans/map_aware_planner_2026-12-25.md`.
- **Results,** touches with partly reacting walkers: today 54%, cone row 33%, ORCA 41%, planner 23% (sees people within 3.5 m) and 15% (6 m). Walkers who ignore the robot: 73% today, 51% and 39%.
- **Fails the rule:** for people who would pass anyway it moves in 20% (3.5 m) and 49% (6 m) of cases against 4% today, and touches 2.5% and 6.5% of them against 0.9%. The 3.5 m version misses the rule narrowly.
- **Found in the code:** Nav2's controller already plans 5.6 s ahead around moving people (`DBaSCritic`), but `/pedestrian_states` holds only the front camera's people. Lidar tracks reach the costmap as still disks. The penalty is all or nothing.
- **Limits:** one person, straight walls, assumed pedestrian behaviour, fixed heading. Nothing on the robot changed.

## 2026-12-25: DMap (photos to 3D) tried on the lab drive
- **Problem:** can photos alone give a usable 3D model, and would that help the digital twin?
- **Work done:** DMap `0892180` with Pi4 in its own container on REAL-1. 225 straightened rear-camera photos from `twin-2026-12-21/lab-r1` (one per 0.25 m of driving or the same amount of turning, photos with a large person box left out), our lens values held fixed. Compared with the lidar path (places driven twice agree to 0.9 cm) and lidar map. Everything is in `artifacts/dmap-lab-2026-12-25/`, not in git.
- **Results:** all 225 photos placed in 69 s with 8.8 GB of GPU memory. Camera positions are off by 1.7 cm (middle value), 4.5 cm at most, against 3.0 and 10.7 cm for Pi4 alone. On flat walls DMap's points are 2.3 cm off at right angles, 8 cm at the 90th percentile, counting only points within 15 cm of a wall patch. A 60-photo stretch gave 1.6 cm (path) and 2.0 cm (walls) and dropped 3 photos of a blank wall.
- **Score not used:** plain distance to the nearest lidar point is 1.4 cm, but it stays at 1.5-1.6 cm when the whole cloud is shifted by 5 cm (`control.py`), so it says little. The coverage below has the same weakness.
- **Coverage** within 4 m of the path: 85-93% of the lidar points below 1.2 m have a DMap point within 10 cm, 74% between 1.2 and 2 m. Behind desks and chairs it is ragged where the lidar is clean.
- **Size:** DMap does not know real size; the scale came from the lidar path. It stayed the same over both halves of the drive (0.1%).
- **Rear camera angle:** DMap says the rear camera points 2.4 deg to its right of `camera_lidar_extrinsics_2026-11-20.json` (tilt agrees). Lidar depth edges against photo edges, without DMap, point the same way: about 2.4-4 deg, but with a weak minimum. 2.4 deg is 13 cm at 3 m for rear person directions. Not changed; needs a proper check on the robot.
- **Mistake:** the 960 px training on REAL-1 ran out of its memory limit at the end of round 1 and stood still from 14:08 to 16:39. Validation uses twice the loader workers; restarted with 2 after a two-round test.
- **Next:** house photos from a phone, where higher viewpoints could show what the robot cannot see.

## 2026-12-25: Seated-person model converted for the OAK; bigger models do not fix the desk
- **Work done:** `seated/to_blob.sh` makes `src/blobs/yolo26n-pose-seated/` (8 and 4 SHAVEs, same input and output as the current blob). `compare.py` takes an input size. `scripts/pose_test.sh` accepts the new name.
- **Conversion check,** 40 photos from the robot's side and rear cameras: ONNX gives the same best scores as the trained weights; the converted model's person score differs by at most 0.006. Not run on a camera yet.
- **Correction to the entry below:** its desk and empty-lab photos come from the left, right and rear cameras, which run the `yolo26n` detector on the Jetson at cutoff 0.4, not the pose blob. That detector finds 81% of the desk photos (left 60, rear 84, right 100) and 16 false boxes per 100 empty photos. The new model at 0.25: 100% and 0. The robot shrinks those photos slightly differently, so live numbers may differ.
- **Untrained YOLO26-pose sizes, all at 640 px and 0.35,** desk left / rear / right: s 100/59/100, m 86/62/100, l 40/88/41, x 96/78/100. Trained nano: 95/90/100. Seated far (Cafeteria_3): s 74, m 79, l 76, x 79, trained nano 79%.
- **Larger input for the trained nano, 0.35:** seated far 79% to 83% (960 px) and 86% (1280 px), but the rear camera at 960 px boxes something in nearly every empty photo. It would need training at that size.
- **Next:** the side cameras need a TensorRT engine of this model, and `trt_detector.py` cannot read a pose output yet.

## 2026-12-25: Pose detector trained on seated people (offline, not on the robot)
- **Problem:** the current detector (`yolo26n-pose`) finds 62% of seated people farther away in a cafeteria clip, and takes the white blanket in the lab for a person.
- **Work done:** `src/tools/perception/seated/` (`prep.py`, `train.py`, `view.py`, `compare.py`). Fine-tuned on the SiT dataset plus 18,000 COCO photos, 50 rounds each: `main` leaves out Cafeteria_3, `strict` leaves out every cafeteria. The last round is the result. Lab recordings are only for testing.
- **Results** at the robot's cutoff 0.35, current to `main`, Cafeteria_3: seated far 62 to 79%, seated near 85 to 86%, standing far 71 to 89%, standing near 96 to 95%. Seated far over all three cafeterias, current to `strict`: 55 to 66%. Large model on Cafeteria_3: 79% seated far.
- **Lab photos:** false boxes in the empty lab 18.6 to 0 per 100. Seated at the desk 94 to 95%, but with less confidence: the left camera falls from 100 to 95%. At cutoff 0.25 `main` finds all 173 desk photos and still nothing in the empty lab. The blanket is still boxed in some desk photos.
- **Cost:** COCO pose score 57.4 to 54.8, box score 67.3 to 59.6. On COCO photos at 0.35 it finds about the same share of people (medium size 85 to 84%), false boxes 12.3 to 13.9 per 100; at 0.25 they are 21.7.
- **Limits:** Cafeteria_3 has 42 far seated people from one clip, and the desk and empty photos show few scenes. The 0.25 cutoff was found on these same photos, so it needs new recordings. No OAK blob and no live test yet; the robot waits for a charger.

## 2026-12-24: Digital twin rebuilt on the NKSR surface
- **Problem:** NKSR gave the most accurate surface in the comparison below, but without flat walls, glass, pictures or collision boxes.
- **Work done:** `nksr_points.py`, `nksr_mesh.py` and `mesh_pieces.py`; `build_twin.py --surface` puts the NKSR surface (5 cm cells) into our scene. Points within 3 cm of a wall plane move onto it, loose flakes are removed, and blocks fill what NKSR left out. Output `artifacts/eng2-twin-nksr-2026-12-24/`, not in git.
- **Results,** 297 left-out lidar positions, glass off, median error at right angles, old to new: all 1.8 to 1.6 cm, above 2.4 m 3.2 to 2.6 cm, walls 1.3 to 1.2 cm. Within 5 cm: 77% to 81%. Posts, railings and pillars are whole shapes instead of blocks.
- **Less than NKSR alone:** the raw surface scored 1.5 cm on the 424-position split; in our scene it scores 1.6 cm there. The cause was not found; flattening the walls is not it.
- **Checks:** glass, floor, barriers and collision boxes are the same as before. Recorded route clear, three Nav2 goals reached without contact, 99.6% of Isaac rays within 1 cm of MuJoCo.
- **Limits:** small objects, plants and the upper edges of walls look rough. Leftovers of a person near the start are still in the scene, as in the old twin.

## 2026-12-24: Other ways to build the digital twin's surface
- **Problem:** the twin has holes and blocky spots, and above 2.4 m it is off by 3 cm. Tested whether existing software does better than our own code.
- **Work done:** three programs, scored on the same 424 left-out lidar positions with glass off. HBA re-solves the lidar positions, NKSR builds the surface with a trained network, Cloud2BIM draws a clean building model. Scripts and scores in `artifacts/eng2-mesh-options-2026-12-24/`, not in git.
- **Results,** median error at right angles, all / walls / above 2.4 m: ours 1.8 / 1.3 / 3.2 cm; NKSR with 5 cm cells 1.5 / 1.1 / 2.4 cm; NKSR with 3 cm cells 1.4 / 1.0 / 2.3 cm.
- **NKSR is the best of them:** posts, railings and ceilings come out whole. Its flat walls are slightly wavy and its corners rounder than ours. The 3 cm version is rough on some walls.
- **No gain from HBA:** 1.9 cm. The lidar positions were already good enough.
- **Cloud2BIM is not usable here:** it found 126 walls but no doors or windows, and only 13% of rays land within 5 cm.
- **Not done:** the twin in use is unchanged. NKSR has no pictures, glass or flat walls yet, and was not loaded in Isaac.

## 2026-12-24: Nav2 settings tuned overnight for narrow gaps (`omni_narrow`)
- **Problem:** both settings files give up at doorways of 0.80 m and narrower (next entry), and the robot drives diagonally and swings its nose.
- **Work done:** `tune_nav.py` changed 13 Nav2 values over 112 tries in the digital twin. A try loses points for touching, giving up, being slow, driving diagonally and swinging. The best were repeated, then checked on hallways the tuner had not seen. `tune_view.py` shows progress in a browser.
- **Unseen hallways,** 42 doorways of 0.75 to 0.90 m: `omni_narrow` passed 29, `omni_face_path` 10, `omni_direct` 10. Nothing was touched. It passed all 18 at 0.85 and 0.90 m, 8 of 12 at 0.80 m and 3 of 12 at 0.75 m. The closest pass was 4.3 cm.
- **302 m tour,** two runs each: all goals reached without contact. Compared with `omni_face_path` it is 5% slower (20.2 against 19.3 min), is more than 30 deg off the nose 0.3% of the time against 5-6%, and stays 11-12 cm from walls against 0-2 cm.
- **Limits:** simulation only, not driven on the robot. No CBF gate, wheel stalls or people. The first lab drive needs someone next to the robot.
- **Mistake:** installing NKSR removed torch from the laptop's system Python, so the checks after about 6 AM failed. Torch was put back and those checks were run again.

## 2026-12-23: Narrow doorways in the digital twin
- **Problem:** it was not known how narrow a gap the robot can drive through with the current settings.
- **Work done:** `gaps.py` puts doorways of 0.70 to 1.00 m into the hallways, entered straight on or from the side. Six paired runs, 144 tries.
- **Results:** `omni_direct` and `omni_face_path` both pass every doorway of 0.90 m and wider. At 0.85 m both pass 5 of 6 straight on; from the side it is 0 of 6 and 2 of 6. At 0.80 m and below neither passes any.
- **Why they fail:** down to 0.75 m there is a planned path, but the controller stops in front of the gap and swings its nose. At 0.70 m there is no path.
- **Contacts:** three touches, all from the side at 0.70-0.75 m (two `omni_face_path`, one `omni_direct`).

## 2026-12-23: Flat walls, glass and camera pictures in the digital twin
- **Problem:** corners were rounded, windows and glass doors were missing, and everything was grey.
- **Work done:** `planes.py` (2,000 planes; walls flat, corners sharp, small gaps closed), `glass.py` (panes found by how the lidar return depends on angle, then checked on photos), `twin_photos.py` + `paint_twin.py` (13,218 photos from all four cameras, people masked, 1.5 cm pixels). Output `artifacts/eng2-twin-painted-2026-12-23/`, not in git.
- **Results:** 92% of the surface is painted and photo and scene line up. 133 panes, 104 m2; they stop the robot and simulated lidar sees them as the real one does (69% of rays returned straight on, 3-5% at a slant).
- **No accuracy gain:** on 424 left-out lidar positions the error is 1.8 cm against 1.7 cm before, with or without glass. Planes and glass help looks and collisions only.
- **Checks:** recorded route clear, drops and barriers unchanged, three Nav2 goals reached, 99.3% of Isaac rays within 1 cm of MuJoCo.
- **Mistakes corrected:** 16 panes that were concrete or open air were dropped by hand from photos. One "railing" was the driver walking through an open hallway; it touched the robot in a test drive, and the rule now excludes such cases. Smaller panes were not all looked at.
- **Limits:** shadows and reflections are baked in, color comes from the rear camera only, window areas are messy.

## 2026-12-23: `omni_face_path` against `omni_direct` in the digital twin
- **Problem:** the robot drives diagonally much of the time; `omni_face_path` had only been tried in a flat simulation.
- **Work done:** the same six-goal tour (302 m), six paired runs, both settings side by side with the same seed. `compare_nav.py` compares them. The last leg of pair six was cut off by a time limit.
- **Results:** both reached 35 of 35 goals without touching anything. Time more than 30 deg off the nose 27% to 5%, more than 20 deg 63% to 29%; lower in every pair. Cost: about 30 s per tour (3%), slower in every pair. Clearance, end error (15 cm) and typical localization error (6 cm) are the same.
- **Limits:** two runs at once slowed the simulated lidar to about 9 Hz for both. The route is mostly wide hallway; no people, CBF or wheel stalls. Not driven on the robot.

## 2026-12-23: Smooth surface for the digital twin
- **Problem:** the 5 cm blocks were the main error in the twin (3.5 cm on walls) and made everything look stepped.
- **Work done:** `smooth_surface.py` fits a small flat patch per lidar cell, blends patches that face the same way, and extracts one surface. Spots that are not flat (railings, legs, plants) stay blocks. Output in `artifacts/eng2-twin-smooth-2026-12-23/`, not in git.
- **Results:** on 424 left-out lidar positions, blocks to smooth, median error at right angles: walls 3.5 to 1.2 cm, below 0.5 m 4.0 to 1.3 cm, above 2.4 m 5.3 to 3.1 cm, all 3.9 to 1.7 cm. Along the ray 7.1 to 3.1 cm, and the 5 cm "too near" bias is gone. Settings were picked on a different split (every 10th position). About 40% fewer wall triangles.
- **Cost:** rays that go more than 20 cm too far rose from 8.3% to 10.4% (small gaps where surface and blocks meet); too short fell from 10.2% to 7.1%.
- **Checks:** recorded route clear, drops and barriers unchanged, two Nav2 legs reached with AMCL typically 5-6 cm off (7-9 cm before, one run each). The first Isaac run agreed on only 48% of rays because the triangles faced backwards, which MuJoCo does not notice; after the fix 99.4% agree within 1 cm.

## 2026-12-23: Nav2 drives the digital twin; twin loads in Isaac Sim
- **Problem:** Nav2 settings could only be tested on the robot, or in a flat simulation without localization.
- **Work done:** `twin_nav.py`/`twin_nav.sh` feed simulated Mid-360S frames (recorded firing pattern, all rays, 10 Hz) through the real `livox_scan_node` code into the real Nav2 and AMCL with the robot's `omni_direct` settings. Odometry has a deliberate 1% and 0.5 deg/min error. `scripts/isaac/run_twin_on_real1.sh` loads the meshes in Isaac Sim 5.1.
- **Results:** 6 of 6 goals reached over 302 m, longest leg 108 m, no recoveries, ending 4-28 cm from the goal. AMCL was typically 5-9 cm off, 31 cm at worst. One 1.3 s contact came from the stand-in being 0.46 m tall; corrected to 0.32 m, and that leg reran without contact. Nav2 crossed 5.7 m of unmapped floor in the open area (`allow_unknown`); the lidar had seen floor on 95% of it. Isaac and MuJoCo ranges agree within 1 cm on 99.99% of 60,000 rays; a ball rests on the floor and falls through a drop.
- **Refinement test:** on flat surfaces between 0.5 and 2.4 m, left-out scans sit 0.6 cm (median) from a smooth plane through nearby points, 0.8 cm using other visits only. The blocks give 3.5 cm on walls. The two numbers cover different points (the plane test used about half), but the blocks, not the lidar or the map, are the main limit.
- **Not covered:** CBF gate, wheel stalls, people, camera obstacles.

## 2026-12-23: Digital twin of the second floor, first version
- **Problem:** no offline world to test driving or lidar code in.
- **Potential solution:** turn the 12-22 floor map and its lidar points into a simulator scene.
- **Work done:** `src/tools/lidar/twin/` builds a MuJoCo scene (about 171 x 83 m) and OBJ meshes for Isaac Sim, scores it, drives a stand-in robot, and opens a walk-through window (`walk_twin.py`). Output in `artifacts/eng2-twin-2026-12-23/`, not in git.
- **Results:** scored on 297 lidar positions left out of the build (every 10th, so neighbours 30 cm away were used and this is not an unseen area): median error 3.9 cm at right angles to the surface, 7.0 cm along the ray, 82% within 20 cm. Surfaces read about 5 cm too near; 3 cm cells barely helped and doubled the size. The stand-in drove the whole recorded route (33 min) without touching anything. In 60 random straight drives, 44 ended at a wall and none went through. The one drop it could reach makes it fall without barriers, and the barriers stop it. Not tried in Isaac or with Nav2; glass is partly missing.

## 2026-12-23: Forward odometry scale corrected to 0.93
- **Problem:** wheel odometry read 6-7% long in every recording since the chassis rebuild; `linear_scale_x` was still 1.0.
- **Work done:** three 3 m runs at home and the three drives back, recorded in `artifacts/tape-2026-12-23/run1` (not in git), compared with a tape and with lidar scan matching. `linear_scale_x` set to 0.93 in `x3_bringup` and `x3_slam`.
- **Results:**
  - Wheels 3.149 / 3.147 / 3.160 m; lidar 2.931 / 2.935 / 2.923 m; tape 2.98 / 2.99 / 2.98 m.
  - True/odom by lidar over all six legs 0.925-0.933, mean 0.929. The second-floor recording gave 0.934. The tape alone gives 0.946.
  - The lidar was preferred: walls at both ends of the room line up at its distance and miss at the tape's. Start positions, set by eye, varied by a few cm.
  - With 0.93 the same six legs are within 1.6 cm (same data the value came from).
  - Fresh drive after the restart (`run2`, one round trip): out 2.957 m by wheels, 2.958 m by lidar; back 2.924 m against 2.934 m.
- **Not done:** one floor only, slow straight drives. Sideways scale and commanded speed unchanged.

## 2026-12-23: Tool to work on the robot over its own Wi-Fi
- **Problem:** away from campus the robot has no internet, so reaching it means moving the laptop to the robot's Wi-Fi and back by hand.
- **Work done:** `scripts/robot_run.sh` and the `robot-wifi` skill. It runs commands and copies, always returns to the previous network, and logs to `~/.local/state/x3-robot-runs/`.
- **Results (on the robot, no motion):** commands, scripts and copies both ways worked. Returned to the home network after a failed step, a step time-out, the job limit, an interrupt (6 s), and SIGKILL of the caller or the worker.
- **Not done:** not tested with the robot's signal lost mid-job, nor on campus, where it should leave the network alone.

## 2026-12-22: Battery monitor firmware for the Rev H carrier board
- **Problem:** the carrier that was built is Rev H, which puts the AGX serial link on Serial8 (RX 34, TX 35), not Serial1. With the screen's DC line on pin 10, ILI9341_t3 also froze while drawing.
- **Work done:** switched to Serial8 and drive DC as a plain output. The library hands pin 10 to the SPI block, and a register dump during the freeze showed 16-bit frames in hardware while the library assumed 8. Flashed to the Teensy with serial 20329070 (the old ToF one; those sensors are retired).
- **Results:**
  - Ran 60 s, then 20 s of constant text updates, without a freeze. A short fill-only test had passed even with the bug, so it does not prove a fix.
  - With the INA226 connected: 13.15 V, 0.01 A, 57.7 % over USB. The user confirmed the screen displays.
  - The rebuilt robot booted on the new power board: server up, /scan 9.9 Hz, /imu/data 200 Hz, /odom 50 Hz.
- **Not done:** Teensy readings not yet confirmed at the server over the UART. The 57.7 % comes from an old saved count. Power board not tested under driving load.

## 2026-12-22: Second-floor map rebuilt offline
- **Problem:** the live SLAM map from the 45 min second-floor recording had a false match that rotated the return by ~30 deg.
- **Work done:** rebuilt on the laptop from `twin-2026-12-22/eng2-r1`: odometry, scan matching, 309 loop closures. Scripts in `src/tools/lidar/floor_map/`; output (2D map 5 cm, 3D cloud 3 cm) in `artifacts/eng2-floor-map-2026-12-22/` on the laptop, not in git.
- **Results:**
  - Loop closures left out of the solve: 1.9 cm median, 4.3 cm p90, 25 cm worst. Path 766 m.
  - Wheel odometry reads long: true/odom 0.934 here, 0.93-0.945 in lab-r1 and patrol-r1/r2/r3. `linear_scale_x` is still 1.0.
  - Open drops and stairs showed as free space. The map now has solid barriers there; no drop is reachable at robot width.
- **Not done:** not loaded in Nav2 or AMCL, barriers not checked in person, odometry scale not checked with a tape.

## 2026-12-21: Navigation setting that faces the path, and recordings that survive a Wi-Fi drop
- **Problem:** the robot drove 30-60 deg off its nose for 33-61% of the lab patrols. Separately, a dropped SSH connection ended a recording.
- **Work done:**
  - `nav2_params_x3_omni_face_path.yaml`: today's `omni_direct` plus MPPI's PathAngleCritic. `/tmp/x3_nav2_params` selects a params file for the next Nav2 launch without touching the service; a reboot clears it.
  - `src/tools/nav/nav2_patrol_sim.py`: real Nav2 on a saved map with a kinematic robot. No CBF, wheel stalls, people or localization error.
  - `record_twin.sh` and `record_person_lidar.sh` run in tmux on the robot (`lib_survive_ssh.sh`); the same command goes back to a running recording.
- **Results (simulation, one run per setting):**
  - Patrol with the scooter tire in place, 6 legs: diagonal share per leg 15-61% now, 2-4% with the new setting. Leg time 38-44 s against 41-44 s. Closest pass 0.08 m against 0.12 m.
  - The standard file (rotation shim) still drove diagonally 15-37%, so switching to it alone is not the fix.
  - Obstacles leaving ~1 m gaps, 4 legs: 21-44% against 8-13%, all legs done, closest pass the same (0.10 / 0.09 m).
  - A 0.78 m gap (robot 0.59 m) stopped every setting for the full 150 s.
  - Short sideways goals still work but take about 1 s longer and turn more; a goal behind took 8 s against 16-19 s.
  - Recording: killing the SSH connection during `record_twin.sh` on the robot left it running, and Ctrl+C after going back finished it cleanly. 32 focused tests pass.
  - `record_person_lidar.sh` passed the same test later that night (45 s run, cut at ~20 s).
  - On the robot (e62ddc2, on a cart, no goal given): Nav2 started with the new file through the switch, all nodes active, PathAngleCritic loaded, no motor command above zero.
- **Not done:** not drive-tested.

## 2026-12-21: patrol-r3, first drive of the new patrol code
- **Work done:** 5 min on `lab_twin_1221_manual`, plain-click markers, server at f8db955. Copied and checksum-verified.
- **Results:**
  - Next-leg headings were sent as intended (179.7 / -0.3 deg). Turning per leg did not drop: 350-370 deg outbound, 520-590 deg on the return.
  - No stuck recovery fired and the driver logged no stalled wheel, so the back-out is still untested on the robot.
  - Three full legs took 45, 70 and 129 s. The slow ones were both returns.
  - The robot stood still for 87 s: Nav2 asked for about zero for 47 s and sent nothing for 17 s. The planner repeatedly found no valid path in an aisle it had just driven; in most of those moments a tracked person was in the aisle ahead. The user did walk past and across it several times, so those people were at least partly real.
  - The ~1 min stop (21:25-21:26) was the user's scooter tire, 0.5 m ahead. The robot was facing diagonally left into it; the user says the aisle itself had plenty of room. It moved on after the user walked up, it backed away, and the user went behind it. So here the diagonal heading cost the time, not a blocked aisle.
  - Still diagonal: 45% of commands were 30-60 deg off the nose.

## 2026-12-21: Patrol faces the next leg and recovers from a stall
- **Problem:** plain-click markers forced heading 0, and a stalled patrol pushed on until Nav2 gave up.
- **Work done:** a marker without a drawn heading now faces the marker after it. The Auto-Explore stuck check moved to `src/stuck_recovery.py`; the patrol uses it on the command after the CBF, backs out 0.3 m, retries, marks a keep-out only on a repeat at the same spot, and ends after 4 retries on one leg.
- **Results:** replay of the two patrol bags: r1 0 triggers, r2 fires 4 s into the first long stall. 46 focused tests pass; `operator_stop` still fails as before. Not deployed or drive-tested.
- **Limit:** this does not stop the diagonal driving between markers, and does not fix why the wheels stall.

## 2026-12-21 — Lab session: twin recording, walk-ups, first patrol runs
- **Problem:** last lab access before the break; the marker patrol had never been measured over a full route.
- **Work done:** `twin-2026-12-21/lab-r1` (564 s, four cameras), walk-ups with the lidar person feed off/on, `patrol-r1`/`patrol-r2` on the new map `lab_twin_1221_manual`. All copied to the laptop and checksum-verified.
- **Results:**
  - Auto-Explore on the finished map: 7 frontiers, none reachable, no motion.
  - Walk-ups: feed off 4 retreats / 1.74 m, feed on 3 / 1.78 m, no strafing in either. One run each, so no difference shown. `cbf-off-r1` is invalid (movement was disabled).
  - Patrol: all 10 full 11 m legs (and the short first one) succeeded; clean legs took about 42 s.
  - patrol-r2 lost ~90 s at map x 9-9.5, y 0: wheels commanded, stalled at full PWM and rested, over and over (46 trips in the driver log), and briefly at x 1. The user confirmed the robot was touching nothing, so the cause is in the drive, not an obstacle. Open.
  - It drove diagonally (user observation, confirmed): Nav2 asked for travel 30-60 deg off the nose 33% (r1) and 61% (r2) of the time. Near 45 deg two wheels carry almost all the drive. The long stalls began in that state, but other diagonal stretches ran at full speed.
  - Both markers had heading 0, so every return leg ended with a turn back: 510-600 deg of yaw against 200-370 outbound.
  - The map->odom correction jumped >0.1 m 59 times in the two runs; not investigated.
- **Next:** patrol headings along the route, stuck recovery outside Auto-Explore, the wheel stalls, diagonal driving, localization jumps.

## 2026-12-21: Lab session checks: rear camera freeze, and no furniture drive needed

**Problem.** The rear OAK froze 5 minutes after a restart (depthai XLink error, no exception), so rear people and rear recordings stopped silently. Separately, a drive was planned to view unseen furniture sides.

**Potential solution.** Reopen the rear camera when it goes silent. Check the unseen sides against where the robot fits before driving.

**Work done.** `_rear_preview` reopens after 8 s without a frame. Compared each saved piece's viewed sides in both recorded drives with the free space in `lab_master_1214_manual`.

**Results.** The reopen path has not been seen to recover from a real freeze. No unviewed table side has a useful viewing position the robot can reach (T8 has one or two map cells); most are against walls. Only chairs C1 and C6 gain anything, so roadmap step 2 is not worth a dedicated drive. First robot trial of `record_twin.sh` (12 s) recorded depth, lidar and three cameras; the rear was frozen and SLAM was off.

## 2026-12-21: Drive from a gamepad receiver plugged into the robot

**Problem.** The gamepad only worked through a browser on the laptop, so every stick movement crossed the Wi-Fi.

**Potential solution.** The Logitech F710 receiver (2.4 GHz, not Bluetooth) is now on the robot's USB hub. Read it in `x3_server` and use the browser gamepad's command path, so the CBF, Movement lock and motion watchdog still apply.

**Work done.** `src/robot_gamepad.py`, `robot_gamepad_loop` in `server_x3.py`, `tests/test_robot_gamepad.py`. Hold LB to drive; same sticks and speeds as the browser. A stops, START enables movement. 10 s of silence while moving counts as a lost pad. `X3_GAMEPAD=0` turns it off. The pad must be in X mode: in D mode the robot's kernel driver fails to probe.

**Results.** 9 new tests pass. On the real pad, read-only: LB, A, right stick and RT arrive on the expected channels over full range; left stick and START match the kernel's map but were not seen pressed. First drive the same evening worked, but a steadily held stick is silent, so the original 1 s cutoff stopped the robot after about 2 s; raised to 10 s. Battery-pull test (LB held, no sticks): the receiver reported LB released, then stayed silent. Repeated with the wheels up, LB held and the stick pushed: the wheels stopped about 2 s after the pull (user's estimate). The cutoff stays as a backup. User drove it on the ground after the 10 s change: control is good.

---

## 2026-12-16: Added the held-back and missed furniture to the lab survey

**Problem**
Several tables and chairs in the lab were missing from the saved survey. Most had been detected but were held back by `furniture-review.json` (T11 partial, T2 two desks in one box, C4 partial, C5 mislabelled as a table, C16 a fragment), and the review page only shows saved landmarks. One table, about 87 cm high on the north wall, had no detection at all.

**Potential solution**
Add them as a new survey version on top of v1, measuring boxes from `lab.ply` where the detected box was wrong or absent.

**Work done**
Saved `surroundings-measured.v2.survey.json` (local, under `artifacts/`) with seven additions: T13 (was T11), T14 and T15 (T2 split), T16 (corner table, from C16), T17 (the undetected table), C12 (was C5), C13 (was C4). Figures are in `notes/figures/furniture-survey-2026-12-16/`.

**Results**
23 landmarks. Both recorded drives confirm T13, T14, T15, T16, T17 and C12; C13 sits under T3 and is insufficiently observed. No addition is proposed for removal. v1 (the T8 move) and both original surveys are unchanged.

Later the same day, `surroundings-measured.v3.survey.json` added T18, an 81 x 63 cm desk against the east end of T17, measured from `lab.ply` and confirmed by both drives (24 landmarks, figure 5).

## 2026-12-15: Reviewed furniture changes as survey versions (roadmap step 6)

**Problem.** Change detection and the edge fit only print proposals. There was
no way to accept one, and editing a survey by hand would lose the original,
the evidence and any way back.

**Potential solution.** A local review page that shows each proposal with its
evidence and saves only the approved ones as a new survey file beside the old.

**Work done.** Added `http://127.0.0.1:8137/review` to the replay server
(`scripts/survey_review.cjs`, `survey_review.html`, `survey_versions.cjs`).
Proposals come from `landmark_changes.cjs` and `landmark_refine.cjs` on the
newest two recorded drives. Without a drive's `-furniture.json` track file a
moved piece shows up as a removal, to be re-added by hand at its new spot.
Tables and chairs can also be added by hand.

A version is an ordinary `x3-survey-1` file (`name.v1.survey.json`, `v2`, ...)
with a `revision` block holding the parent's sha256, the changes and their
evidence. Moves keep the landmark ID and measured parts. Removed IDs and labels
are not reused. Removing a landmark hides the saved surface patches inside its
footprint through `revision.hideBoxes`; the scan and fitted data are not edited.
Rolling back writes a new version with the earlier furniture. No existing file
is modified, and a save is refused if the survey changed after it was reviewed.

```powershell
node scripts/reality_replay.cjs
```

**Results.** On the measured lab survey the page proposes two changes: move T8
2.2 cm (edges agree at 2.3 and 2.2 cm across the drives) and remove C3 (seen
through in 801 and 911 scans, no full sightings). Neither has been approved.
C3 has no saved surface patches to hide.

Run in Chrome on a copy of the lab data: approving T8 changed only T8 and it
was not proposed again, removing T3 took Reality view from 907 to 888 surface
patches, rolling back restored all 16 landmarks, a hand-entered table saved,
and the master and measured surveys stayed byte-for-byte identical. Unit checks
are in `tests/web/survey_versions_check.cjs`.

Versions of the lab survey live in gitignored `artifacts/`, so their history
and rollback depend on those local files. A deployed GUI needs this commit's
`survey-live.js` to hide removed surfaces; an older one opens the file and
still draws them.

## 2026-12-15: Reality view polish (roadmap step 5)

**Problem.** In Reality view the wall glass hazes over live LiDAR returns, most
of all when the camera looks through a glass wall next to the robot.

**Potential solution.** Try lighting, material, shadow, fog and transparency
changes on identical recorded frames, and select by how much of the live LiDAR
stays visible and by frame time.

**Work done.** Rendered five frames from the two lab drives in the replay
viewer. Visibility was measured by rendering each frame with and without the
LiDAR layer. Added "Reality: clearer walls" (on by default), which changes wall
glass alpha from 0.85-0.45 to 0.65-0.30. Unchecking it restores the previous
look. The replay page has the same toggle. The replay-only host hook exposes the
renderer and a pause flag for measurements.

**Results.** Pixels visibly changed by live returns, before to after:

| Frame | Voxels | Raw points |
| --- | ---: | ---: |
| Next to glass wall | 15.94% to 21.03% | 3.20% to 4.40% |
| Among tables | 9.76% to 9.97% | 2.77% to 2.74% |
| Top view | 0.38% to 0.40% | 0.40% to 0.44% |
| Other drive | 17.07% to 17.66% | 3.93% to 4.00% |
| Zoomed out | 2.33% to 2.28% | 0.86% to 0.86% |

It is not an improvement on every frame. Zoomed-out voxels and raw points among
the tables show slightly fewer pixels, and mean luminance contrast on the
previously live pixels falls 5-7% among the tables and about 2% zoomed out. It
rises or holds on the other frames.

Median frame time on an RTX 4060 Laptop was unchanged (0.6-0.9 ms). SwiftShader
runs of the same glass uniform (set directly, combined with a saved-surface
opacity change that was later dropped) stayed within about 3%. No phones or
other GPUs were measured. Light theme is unaffected.

Not adopted: lighter saved surfaces (higher contrast but fewer visible returns,
and the opacity slider already exists), a 1024 px shadow map (40-67% more frame
time), slate furniture (lower contrast), stronger directional light (fewer
visible returns), longer fog (no measurable effect), removing contact shadows
(no gain).

## 2026-12-15: Offline Reality replay viewer (roadmap step 4)

**Problem.** Seeing how a change to furniture, trackers or the Reality view looks
required powering up the robot and driving. The recorded lab drives could only
be checked with node scripts or an older viewer that does not run Reality view.

**Potential solution.** Feed recorded scans and poses through the GUI's own
scene code in a local page. The trackers are stateful, so a seek has to rebuild
their history before drawing.

**Work done.** Added `scripts/reality_replay.cjs` (localhost server),
`reality_replay.html` (timeline, layers, side-by-side surveys with a shared
camera) and `reality_replay_view.js` (feeds frames, rebuilds history).
`scene-view.js`, `reality-mode.js` and `survey-live.js` gained small hooks that
are inactive unless the replay page is present. Survey alignment in replay is
the `corrected` pose saved with each scan. A seek replays the 30 seconds before
the target. Scan gaps (acquisition time) and reception gaps (arrival time) over
1 s have separate timeline lanes.

```powershell
node scripts/reality_replay.cjs
```

Then open `http://127.0.0.1:8137`.

**Results.** At 12 targets in each of the two main lab drives (24 total), seeking
drew the same furniture IDs at the same positions as replaying from the first
scan, in at most 2.1 s. Voxel counts differed by at most 3.8%. A full rebuild
takes about 27 ms per scan, which is why seeks use the window. Checked in the
browser: playback at 1.02x, stepping, seek away and back, layer toggles, two
surveys with a synced camera and drive switching. Neither main drive has a scan
gap over 1 s; they have 2 and 5 reception gaps. The scan-gap message was checked
with frames removed. New `tests/web/reality_replay_check.cjs` covers the server.

Recordings were sampled at about 2-3 Hz, slower than the live stream, so
tracker timing in replay is not identical to a live session. OAK color and
people are not replayed.

## 2026-12-15: Measured furniture models in the Reality view (roadmap step 3)

**Problem.** Saved tables and chairs were drawn as the same four-legged models
scaled to fit. Desks on end panels got legs they do not have, and every lab
office chair got four legs instead of a rolling base. Backrests, bases and leg
candidates were already detected, but the landmark registry dropped them.

**Potential solution.** Keep measured parts per landmark in its own frame and
draw those. Detected legs include false ones, so require a table support to
appear in the master scan and in both recorded drives.

**Work done.** Added `scripts/landmark_geometry.cjs`, which writes a copy of the
survey with a `parts` field on each landmark. A leg needs a column over 85% of
its height with 1.5 times the surrounding density in all three recordings. An
end panel needs 70% fill on one plane, at the same place within 4 cm in all
three. Chair backrests (extent and lean) and rolling bases come from the master.
`survey-live.js` validates and passes the field, and `reality-furniture.js` draws
it. Landmarks with parts use the V2 builder whether or not `furnitureLookV2` is
on. Slab and post thicknesses are nominal.

```powershell
node scripts/landmark_geometry.cjs artifacts/master_lab/manual01_map/surroundings.survey.json artifacts/master_lab/manual01_map artifacts/master_lab/drive-1797374819767.ndjson artifacts/master_lab/drive-1797378004002.ndjson --out artifacts/master_lab/manual01_map/surroundings-measured.survey.json
```

**Results.** 10 legs and 13 end panels kept on the 10 tables. T5, T7, T9 and T10
stand on panels only. Detected legs under T3, T4, T6, T7 and T8 were rejected.
All six chairs get a backrest and a rolling base with 3 to 5 measured arms.
Rendered T10, C1, T12, T5, T7 and C11 over the master cloud from three angles
in headless Chrome: panels, legs, backrests and arms sit on the returns. Chair
armrests are visible in the cloud and are not modeled. C11 shows only the three
arms that were measured. T1, T4 and T8 were also rendered: their drawn parts are
in place, but supports are missing on some sides, so those tops partly float.
A rejected leg means it was not confirmed in every recording (occlusion or
clutter around it can do that), not that the leg is absent. Under-desk
pedestals are not modeled.

The new survey is identical to the original apart from `parts`. Change report,
refinement and both association replays give byte-identical output on the two
files. All survey, landmark, Reality and lab web checks pass, including the new
`tests/web/landmark_geometry_check.cjs`. Not yet tried in the live GUI on the robot.

## 2026-12-15 — Fit landmark position and yaw to measured edges

**Problem** The grid fit found no correction that survived a 2 cm grid shift.
**Potential solution** Locate each edge continuously, where point density falls to half its interior level, which symmetric pose noise does not move. A centre shift needs both opposite edges.
**Work done** Replaced the grid fit in `scripts/landmark_refine.cjs`. The LiDAR is below the tabletops, and viewed from the far side the same edge read 8-13 cm inset in both drives (T1 +u, T5 -u), so each edge uses only frames with the sensor outside it. Edges with clutter beyond them, no plateau or too few views are rejected. A shift must agree between drives and hold across kernel width, level, slab and band.
**Results** One proposal on the lab drives: T8, short-axis shift +2.3 cm in drive A and +2.2 cm in B (+2.1 cm on the second half of each drive alone). T12 measured +3.3/+4.2 cm but changed with the analysis settings, so it is not proposed. C1 is within 2 cm on its measurable axis. No yaw was measurable. Most remaining axes lack an outside view of one edge; T1, T5 and T9 each have a side never viewed from outside. Nothing was applied to the survey, and there is no tape measurement to check T8 against.

---

## 2026-12-15 — Propose landmark corrections with held-out drives

**Problem** Saved furniture fits come from one master scan and have not been checked against later recordings.
**Potential solution** Fit each confirmed landmark to surface returns from one drive, score it on the other, then swap. Propose a correction only if both directions improve and the two fits agree.
**Work done** Added read-only `scripts/landmark_refine.cjs` and a synthetic check. Only landmarks confirmed in both drives are fitted. A correction must also survive a half-cell grid shift and a 2 cm grid, and corrections at a search limit are left for hand review.
**Results** No robust corrections on the lab drives. Several 2-6 cm shifts (T1, T3, T5, T10, C11) improved held-out IoU in both directions but changed with the grid, so they are not proposed. T12 hit the yaw limit. Length and depth are not fitted: when free, most tables grew by the full 12 cm allowance and still passed held-out scoring, consistent with pose noise smearing both drives. Nothing was applied to the survey.

---

## 2026-12-15 — Report changes to saved furniture landmarks

**Problem** A landmark without a match could be missing, blocked or simply not observed.
**Potential solution** Count full surface sightings separately from LiDAR rays that pass through a tabletop, seat or backrest, per visit and viewing angle.
**Work done** Added read-only `scripts/landmark_changes.cjs` and a synthetic check. Poor alignment, late scans, blocked views and missing returns count as unknown. A move needs a matching track at a place that was empty in the master scan; without that test, C3 was wrongly paired with existing unregistered chairs.
**Results** On both lab drives: T1, T3, T4, T5, T6, T8, T9, T10, C1, C10, C11 and T12 confirmed. C2 insufficiently observed. T7 and C6 conflicting: see-through frames are at least 20% of full sightings. C3 likely absent in both: no full sightings, see-through in 801 and 911 frames, no new destination. The master scan has seat and backrest points at C3. Thresholds were checked on these two drives only, with no physical ground truth.

---

## 2026-12-15 — Stabilize confirmed furniture during partial scans

**Problem** Intermittent tabletop and seat returns caused repeated appearances.
**Potential solution** Use recent confirmation duration to bound a longer hold.
**Work done** Partial surfaces can sustain an existing match for up to 4.25 seconds from strong support. They cannot initiate a match or mask live points.
**Results** Offline replay of 1,442 samples reduced appearance starts from 77 to 54. T10 had full surfaces in 269/1,058 nearby samples, C1 had 391/1,046 and C3 had 0/1,065. C3 stays unconfirmed.

---

## 2026-12-15 — Account for foreground occlusion in furniture persistence

**Problem** A nearer object can hide the entire saved surface.
**Potential solution** Check for foreground LiDAR returns along the sight line.
**Work done** Require returns in three projected width bins near the ray height from the 0.345 m sensor. Keep the same time cap. Added foreground, background and expiry tests plus replay gap and proximity counters.
**Results** In 1,442 lab samples, missing landmark samples between sightings at most 10 s apart fell from 332 to 226 with partial support and 217 with occlusion. Gaps up to 5 s went from 30 to 12 to 13 as longer gaps shortened. Starts stayed at 54 after adding occlusion. No repeated IDs or same-kind centers within 30 cm. All four survey checks passed offline. Live validation pending.

---

## 2026-12-15 — Associate live tracks and scan evidence with survey furniture

**Problem.** A partial detection could switch landmarks and the ordinary desk tracker missed tall surfaces.

**Potential solution.** Combine one-to-one track assignments with direct support from consecutive scans.

**Work done.** Added recent-match preference, overlap suppression, distinct scan checks and a bounded 1.25 s display hold. Held and scan-only fits preserve live voxels.

**Results.** In 1,239 replay frames, 15 of 16 fits received evidence, including T12. No duplicate landmark IDs appeared. There were 49 visibility starts versus 29 before with more models visible. C3 remained unmatched. Synthetic duplicate and adjacent-table checks passed. No live deployment.

## 2026-12-15 — Recover tall table surfaces over reviewed fragments

**Problem.** The ordinary desk band missed a tall open-frame table and its lower patch resembled a chair.

**Potential solution.** Search above the desk band for broad surfaces enclosing a reviewed table fragment.

**Work done.** Linked C14 to T12 in the local lab review and retained one fit per elevated surface. Added a multi-fragment regression test.

**Results.** The measured patch spans about 1.64 by 1.17 m at 1.15 m with four support candidates. The registry contains 16 landmarks. T12 has no ordinary table track matches.

## 2026-12-15 — Persistent survey furniture landmarks

**Problem.** Redetecting furniture on each load gave it order-dependent IDs and lost the reviewed full-resolution fits.

**Potential solution.** Save screened fits in survey coordinates and reuse their IDs through reloads and small refits.

**Work done.** Added a local registry, review and survey checks, persistent Reality view outlines, selection and replay matching. Deferred objects remain outside the model list. Robot navigation and the server landmark store are unchanged.

**Results.** Nine tables and six chairs retained identical IDs after a rebuild and reload. Twelve matched recorded tracks across 1,239 samples. T6, T10 and C3 are survey-only. Headless Chrome rendered all outlines. Live deployment remains pending.

## 2026-12-15 — Record nearby chairs separately from measured furniture fits

**Problem.** Equipment and boxes were mistaken for chairs, while a confirmed chair lacks an isolated seat fit.

**Potential solution.** Record the chair against its table without inventing a pose.

**Work done.** Added local equipment exclusions and survey-bound nearby chair annotations in the review tool.

**Results.** Furniture tests passed. Replaying 1,239 samples retained 286 chair and 1,930 table associations. No new landmarks were created.

## 2026-12-15 — Keep reviewed furniture identities separate from uncertain geometry

**Problem.** The automatic fit counted a rotated table as a chair and mistook a robot for storage.

**Potential solution.** Retain human identifications separately from the original geometric estimates.

**Work done.** Added survey-bound local reviews, grouped and partial annotations, and reviewed replay counts. No changes to live landmarks.

**Results.** All seven annotations were applied. Excluding the misclassified table removed 538 false chair associations, leaving 286 chair and 1,930 table matches. Stale and duplicate review tests passed.

## 2026-12-15 — Screen storage geometry and distinguish desk panels from legs

**Problem.** Vertical panels produced extra apparent legs and enclosed objects resembled seats.

**Potential solution.** Measure side coverage and separate horizontal levels.

**Work done.** Added storage screening, grouped panel evidence, synthetic checks and a clickable plan for reviewing fits.

**Results.** Three candidates were flagged as possible storage. Nine table and seven chair fits passed screening. Screened replay counts reached 1,930 and 824 respectively. No landmarks were published.

## 2026-12-15 — Separate obscured seat returns from overlapping desk planes

**Problem.** An overhead tabletop contaminated the seat clearance check.

**Potential solution.** Mask a desk only within its footprint and height band when enough returns overlap.

**Work done.** Fitted desks first and checked occluded chairs using separated supports and a back rising above the desk.

**Results.** Two candidates overlap a measured desk. C5 passed the geometry checks and accounts for 538 repeated associations. Its identity still needs visual verification. C4 remains under review.

## 2026-12-15 — Fit rolling chair hubs and observed radial supports

**Problem.** A vertical strip could represent either a desk leg or an office chair post.

**Potential solution.** Require a compact post and at least three distinct radial arms.

**Work done.** Fit the hub and low endpoints separately, drawing only supported arms in the offline inspector.

**Results.** Eight candidates have radial evidence, including all six previously screened chairs. A synthetic five-arm base passed and a bare post was rejected.

## 2026-12-15 — Separate joined desk surfaces using measured edges

**Problem.** A large L-shaped patch exceeded the single-desk size limit.

**Potential solution.** Look for a seam or sustained change in occupied width.

**Work done.** Added two-axis splitting with size and area checks. Continuous surfaces with extra supports stay under review.

**Results.** Two additional tabletop candidates. Screened table associations rose from 1,624 to 1,687. Rotated and continuous surface tests passed.

## 2026-12-15 — Full-resolution offline lab furniture review

**Problem.** The display cloud yielded only two chair fits. A seat under a desk can share its horizontal footprint.

**Potential solution.** Keep separate height layers in the 2 cm master, fit oriented surface edges and look for backrests and vertical supports in the surrounding returns.

**Work done.** Added an offline extractor, rotatable point-cloud review, conservative geometry checks and a comparison against the full drive. The tool writes separate review files and leaves the deployed survey unchanged.

**Results.** Six of sixteen chair candidates and six of nine table candidates passed. Across 1,239 samples, recomputed chair associations rose from 77 to 286 and table associations fell from 2,004 to 1,624. The original replay logged 2,027 table associations before missing seat heights were serialized as null. Repeated matches do not establish physical accuracy. Review the possible joined tabletops before promoting landmarks.

## 2026-12-15 — Moving alignment and survey furniture

**Problem.** After 7.2 m of travel the display pose differed from a fresh scan match by 48 cm. Live furniture estimates changed shape as the viewpoint changed.

**Potential solution.** Correct small odometry errors using each paired scan and associate live tracks with stable survey fits.

**Work done.** Added bounded local scan refinement and optional one-to-one survey matching for table and chair models. Unsupported models leave measured points visible. Display changes stay separate from navigation and landmark storage.

**Results.** Minimum overlap rose from 59.6% to 94.1% on replay of 783 samples. Synthetic furniture tests passed. The full lab drive still needs to check model coverage and stability.

## 2026-12-15 — Stationary live lab alignment

**Problem.** Broad scan overlap reached 97–99% while repeated alignment of a stationary robot varied by 20 cm along one axis.

**Potential solution.** Use a finer grid to distinguish poses that score similarly on the coarse map.

**Work done.** Added local refinement with 5 cm cells after the uniqueness check, retained the original overlap guard and added a stationary capture test.

**Results.** Across 16 live lab scans the fitted positions spanned about 2 cm per axis. A local Chrome WebGL check rendered fitted surfaces with 12 live frames from the Jetson. This measures repeatability at one spot. Absolute accuracy and moving alignment remain unverified. No robot software was changed.

## 2026-12-15 — Fitted survey surfaces in Reality view

**Problem.** The Drive overlay only showed saved points, losing the wall and furniture fits visible in offline replay.

**Potential solution.** Export each map's fitted rectangles and point classifications alongside its measured points.

**Work done.** Reality view draws blue wall panels and amber furniture surfaces with camera occlusion fading. Unfitted details stay visible. The relocation toggle swaps the points and panels together. Earlier files still show points.

**Results.** The updated apartment map rendered 433 wall sections and 123 furniture sections in a headless Chrome WebGL check. Tests verified both exported fits against replay, layer switching, transforms, cleanup and nine recorded alignment samples. Live alignment is deferred.

## 2026-12-15 — Saved survey overlay in Drive Surroundings

**Problem.** Rebooting changes the odometry origin. Drawing a previous survey directly can place furniture in the wrong room.

**Potential solution.** Match a fresh scan to the survey, follow synchronized odometry and hide the overlay when observations disagree.

**Work done.** Added local survey export and import, worker-based alignment, original and relocated point layers, opacity and object highlighting. The overlay is display only.

**Results.** Chrome matched one recorded apartment scan with 98% overlap. Nine sampled scans matched within 8.8 cm and 1.93 degrees of recorded poses. These scans contributed to the survey. Live validation on a new drive remains open.

## 2026-12-15 — Offline survey comparison and furniture replacement

**Problem.** A moved wagon left stale geometry where a leaning whiteboard was visible on the next drive. Their overlapping footprints made shape matching ambiguous.

**Potential solution.** Compare aligned surveys, inspect candidate objects and use repeated LiDAR observations plus confirmed identities to update a display copy.

**Work done.** Added survey health checks, fitted surfaces, grouped changes, an object inspector and replay controls. Confirmed replacements take priority when inserting second-pass geometry. The original survey stays available.

**Results.** Rebuilt the 820-frame apartment replay. The preview removed 426 points around the old wagon, added 745 at its destination and preserved 492 sampled whiteboard points. No exact old wagon samples remained. Survey object tests cover occlusion, adjacent points and insufficient evidence.

## 2026-12-13 — Recording script for 3D-twin source data

**Problem.** A twin needs raw lidar, IMU and camera data, and no script recorded them together over an open-ended mapping drive.

**Potential solution.** One command that runs beside SLAM / Auto-Explore.

**Work done.** `scripts/record_twin.sh <site> [seconds]`: raw Livox and IMU, odometry, tf, scan, map and low obstacles; all four cameras; front depth; calibrations. Prints per-stream counts at the end.

**Results.** Timed and Ctrl+C runs worked on the laptop against fake publishers and the real camera recorder. Passes CI's shellcheck gate. Not yet run on the robot, so depth capture and the load beside Nav2 are unchecked.

---

## 2026-12-13 — CBF, give-way cone row and ORCA against pedestrians who react (offline)

**Problem.** Earlier replays had a parked robot and walkers who ignored it.

**Potential solution.** Scripted encounters with a social-force pedestrian and a goal-driven robot, live CBF settings, and a pass rule written first: `notes/plans/reacting_pedestrians_2026-12-13.md`.

**Work done.** `src/tools/nav/scenario_sim.py`, `scenario_report.py`, `tests/test_scenario_sim.py` (the cone row is read from the `t3/cbf-give-way` worktree; its tests skip without it). 200 held-out seeds per cell plus four variations. Run report `artifacts/runs/2026-12-13_034553_scenario_sim/`, clip `renders/09_reacting_pedestrians_cbf_cone_orca.mp4`. Laptop only. Not committed.

**Results.** No controller passes the rule. Touches against walkers who ignore / fully avoid the robot: today 73 / 11.1 %, radial CBF seeing all round 72 / 10.6 %, cone row 61 / 5.3 %, ORCA 68 / 7.8 %. Same ranking at every reaction setting. The cone row is the best on touches but moves for people who would have passed (+47 points) and, when overtaken in a 2.2 m corridor, steps into the walker (26 % against 1 %). Against walking people today's stack is close to no person handling. A perfect tracker changes ORCA most (-35 points blind). Simulation with an assumed pedestrian model: a ranking and a list of failure cases, not real-world rates.

---

## 2026-12-13 — Isaac Sim can replay our Mid-360S pattern with PhysX, not with RTX (REAL-1)

**Problem.** Before building anything in Isaac Sim, check it can reproduce the Mid-360S scan pattern. Nothing published compares a simulated cloud with a real one.

**Potential solution.** Feed directions recorded from our unit into Isaac 5.1.0 and score against a second recording, with the pass rule written first: `notes/plans/isaac_mid360_test_2026-12-13.md`.

**Work done.** `src/tools/lidar/mid360_pattern.py` (compare patterns), `scripts/isaac/` (export, sim, score, run on REAL-1). Headless container; test files removed from REAL-1 afterwards. Run report `artifacts/runs/2026-12-13_010358_isaac_mid360/`.

**Results.** PhysX ray replay passes all five rules: 18,650 points per frame (real 18,616), largest coverage gap 0.007 (real vs real 0.009), 600 frames with none empty, points on a person-sized box 360 / 150 / 122 against 326 / 137 / 112 on a real standing person. The RTX lidar failed in every setup tried (lines dropping out, CUDA errors, frames out of order); 6.0 not tried. The published `mid360.csv` does not match our unit (coverage gap 0.046). PhysX has no reflectivity or noise, and the source room's blind spots carry into the sim.

---

## 2026-12-12 — CBF vs ORCA scored with social-navigation metrics (offline)

**Problem.** Try RESONATE-style metrics on our own runs before adopting its protocol.

**Potential solution.** Score the CBF vs ORCA replay with the same proxemic definitions. Its evaluation code was not used: it interpolates and holds a person track across gaps, so a briefly seen person would count for the whole run.

**Work done.** `src/tools/nav/social_metrics.py` (numpy, written from the definitions), `social_score.py` (tables, plots, one H.264 clip per run), `tests/test_social_metrics.py`. Ran on the 20 walk-up runs of 10-12 and 10-16: `artifacts/runs/2026-12-12_211313_social_score/`. Showcase clip `renders/08_cbf_vs_orca_walkup.mp4` (walk-pr-r2), also on the private viewing page.

**Results.** 914 s with a tracked person. Share of that time within 0.45 m body gap: recorded 21.9%, CBF 21.3%, ORCA 21.4%, ORCA reciprocal 22.0%; within 0.45–1.2 m: 14.8 / 15.0 / 17.0 / 16.5%. Under the benchmark's disc convention, contacts (gap < 2 cm) were 0 / 2 / 3 / 3 and the closest gap +0.03 / +0.01 / -0.03 / -0.03 m; these are not touches, the rectangular outline stayed at least 5 cm clear on those runs. ORCA kept a larger minimum gap than the CBF in 10 of 20 runs but had the worst single case. The zone shares barely separate the controllers on parked walk-ups; they need goal-driven runs. People are the robot's own tracker output (lidar had returns at the tracked spot in 99% of close ticks), walkers do not react to the simulated robot, and social work was not computed.

---

## 2026-12-12 — Model demo clips from real recordings (renders/)

**Problem.** Show what the models do in short clips; the run-report clip tools had never run on real data.

**Potential solution.** Render with `birdseye.py` / `run_report.py` plus two small scripts for the camera models.

**Work done.** Seven H.264 clips in `renders/` (videos not committed), with `showcase.py`, `compare.py`, `common.py` and `index.html`. Fixed a crash in the `lidar_person_replay.py` report (`frames` passed twice to `dict()`). Private viewing page: https://claude.ai/artifact/6aUzik2uoR57Pig9dE6RpD. Laptop only, robot not touched.

**Results.** `lidar_person_replay` and `c3_replay` reports now produce clips on real runs; one frame of each clip type was checked, colour order is correct. OpenCV writes `mp4v`, which iPhones do not play, so clips need an ffmpeg re-encode. The Drive connector takes file data inline, so no video upload was attempted (a doc there links to the page). Open: the replay counts a fresh camera person in only 2.6% of frames on `pose-free-p01+p02-r1`, although the recorded cameras see people often; not checked.

---

## 2026-12-08 — Sidestep replay against a virtual robot (offline)

**Problem.** The robot backs straight away from a head-on walker. Would stepping sideways clear them, and what if they curve?

**Potential solution.** Commit to a side from the lidar track and strafe, faster and from farther than today; rethink when the walker curves toward that side.

**Work done.** `~/llm_trial/motion/sidestep_replay.py`, `sidestep_rules.py` (laptop, not in the repo). Tables and clip in `artifacts/runs/2026-12-08_045505_sidestep_replay/` (clip not in git). 620 overlapping approach episodes, 11 parked runs, two walkers.

**Results.** Head-on contacts: back away (stand-in, not the CBF) 93 %; commit sidestep 0.26 m/s from 1.8 m 70 %; 0.45 m/s from 2.5 m 37 %. Side rules at 0.45 m/s from 2.5 m, every command 0.3 s late (head-on / new contacts to walkers who would have passed 1.2 m away, of 1240): commit 38 % / 18; stop while the move would head into their line 39 % / 3; switch side 39 % / 2; switch on a turn-rate guess 38 % / 1, but with more contacts on straight walkers (22 vs 16 %) and frequent side reversals (39 % of cases, counted with a start-only delay). The stop rule is the pick. No walls, no person reaction, delay and acceleration assumed. Nothing deployed.

## 2026-12-08 — Ellipse uncertainty for the trajectory GRU (offline)

**Problem.** A circle wide enough to cover walkers is large; sidestepping depends on the sideways width.

**Potential solution.** An ellipse along / across the current velocity, either by stretching GRU-new's sigma or retraining with two sigmas.

**Work done.** `~/llm_trial/motion/ellipse_sigma.py` (laptop, not in the repo); numbers in `CALIBRATION.md` there.

**Results.** Little gain: at equal coverage the sideways half-width drops from 1.13 to 0.98 m at 2 s (1 s: 0.39 to 0.37 m). Sideways error is nearly as large as along-track. At the planner's 0.26 m/s the robot covers less in 1 s than the 1 s half-width. Nothing deployed.

## 2026-12-08 — Trajectory GRU sigma calibration (offline)

**Problem.** GRU-new's 2-sigma region covers only 79 % / 74 % (1 s / 2 s) of moving p02 windows; rule 3 needs 80-95 %.

**Potential solution.** Scale sigma with factors fitted on the TRAIN out-of-fold predictions.

**Work done.** `~/llm_trial/motion/calibrate_sigma.py` and `CALIBRATION.md` (laptop, not in the repo). Ran in seconds on the laptop.

**Results.** One factor over all windows is worse (75 / 67 %). Fitted on moving windows it reaches 90 / 91 % but the 2 s radius goes 1.02 -> 1.82 m (standing 0.75 -> 1.33 m). By current speed: 80 / 77 %. Rule 3 selects windows by the person's future motion; selected by current speed > 0.4 m/s the numbers are 86 / 83 % (chosen after seeing results). p02 was already seen, so nothing here is a pass. Nothing changed on the robot or in `config/`. 

## 2026-12-06 — Timestamped run reports: tables, plots and annotated clips for the evaluation tools

**Problem:** model tests on recorded, synthetic or open data left their tables and metrics only in this file or in the agent's memory; nothing was saved per run, and there was no clip showing what a detector or tracker saw and how confident it was.

**Potential solution:** one shared helper that gives every evaluation run its own folder named by laptop local date and time, with the tables, plots and a short annotated clip, then wire the existing tools to it without changing their current outputs.

**Work done:** laptop-independent code, no robot involved. Pushed to `main`.
- `src/tools/common/run_report.py`: `RunReport` makes `artifacts/runs/YYYY-MM-DD_HHMMSS_<tool>/` with `meta.json` (start and end, argv, git sha and dirty flag, host, dataset, model), `write_table` (CSV plus Markdown), `save_plot` (matplotlib, skipped if missing). `ClipWriter` draws detector boxes coloured by confidence (red below the detector threshold, amber, green), class, confidence, optional track id, and a corner label with bag time and model name; mp4, falling back to avi.
- `src/tools/common/birdseye.py`: top-down odom-frame clips for the lidar tools. Draws lidar clusters, camera people, tracker tracks (colour = confidence, filled = confirmed, arrow = velocity, 3 s trail), robot pose and heading, classifier scores with dataset labels, an optional reference path, and the raw Livox points as a height-coloured background (last three frames, 4000 points per frame, read through `lidar_person_dataset.iter_frames`).
- Wired in, all with `--no-report`, `--clip-seconds` and (lidar) `--clip-start`, `--no-points`; existing `--output` paths behave as before:
  - camera: `c3_replay run`, `c3_score score` (reference boxes drawn thin white next to arm C's), `c3_seg_vs_pose`
  - lidar: `lidar_person_replay`, `lidar_person_ab`, `lidar_person_score_runs` and `lidar_person_classifier` (the last two draw raw points only with `--runs-dir`, since the npz has no points)
  - `walk_analysis/report.py`, called at the end of `run_all.sh`: copies each stage's txt/png, tables `path_coverage` and `events`, and a clip per run with the independent walker path over the live tracker
  - tables and plots only: `score_ab_logs`, `score_velocity_models`, `summarize_person_velocity`
- `evaluate_person_velocity.py` left alone: it is the frozen experiment and writes its own folder.
- `.gitignore`: `artifacts/runs/**/*.mp4` and `*.avi` (artifacts are committed; tables, plots and meta are tracked, clips are not).
- Tests: `tests/test_run_report.py`, `tests/test_birdseye.py`, `tests/test_velocity_reports.py`, 16 pass.

**Results, what was and was not checked:** only in the cloud container, with synthetic data. Folder naming, tables, box and label geometry, frame building from recorded NDJSON, the `lidar_person_ab` scoring on a synthetic bag, and the point background all pass, and single rendered frames were looked at. **Not run on any real recording**, and the camera tools (`c3_*`) and `lidar_person_classifier` were only syntax-checked there because the container lacks scipy, torch or sklearn data. Clip codec support (mp4v, avi fallback) and the colour order of the camera frames (assumed BGR, as the detector gets them) need a first run on the laptop. The clips show detector boxes on the camera tools, not the tracker's own output; track ids appear in the corner label.

**Next:** run one real recording through each family (for example `c3_replay run DATASET`, `lidar_person_replay RUN/lidar_persons.ndjson`, `walk_analysis/run_all.sh`) and fix whatever the first real data shows. The view is fitted to people and tracks, not to the points, so far walls can be clipped; fitting to the points is a one-line change if wanted.

---

## 2026-11-29 to 12-04 — Local LLMs on REAL-1, C3 and lidar-tracker tuning loops, person-motion plan

**Problem:** can an open model on REAL-1 (RTX 4080 16 GB) do useful unattended work for x3_ws, and can tracker settings be tuned automatically overnight?

**Work done:** everything is outside the repo, in `~/llm_trial/` on the laptop and REAL-1 (`x3-llm-trial` Ollama container, loopback port 11500; the loop container has no network and no repo access). x3_ws was read only, and nothing was deployed. The professor approved overnight use of REAL-1.
- 30-task trial (10 tasks x 3 seeds: seeded bug fixes graded by the repo tests in a sandbox, false bug reports, fact extraction). Pass bar 70 %, set beforehand.
- C3 overnight loop (11-29 22:48 to 11-30 07:00): random vs Optuna TPE vs gpt-oss-20b proposing the 10 Kalman parameters. Tuned on Oct pose r1+r2, held out on Oct r3 + Sept r2/r3.
- Lidar tracker loop (12-03): random vs TPE over 12 `LidarPersonTracker` settings. Scored against camera sightings. Tuned on 55 runs from Oct 30 to Nov 24, held out on the 9 runs of Dec 2-3.

**Results:**
- Trial: gpt-oss-20b 20/30; `nemotron-3.5-bolt:e4b` 22/30 (fits the GPU, ~236 tok/s, best at fact extraction); `nemotron-cascade-2:30b` 5/30, but that score is invalid: Ollama corrupts its text (doubled spaces, broken identifiers). None passed the bar, so no unattended code edits.
- C3: the LLM matched TPE on tuning (0.858 vs 0.861, live = 1.0) and was worse held out (1.232 vs 0.961). Each arm's winner failed held out: ID switches on the Sept approach runs went 35 -> 122 / 103, and random's winner cut crossing coverage from 91 % to 80 %. No C3 config adopted. Use TPE, not an LLM, for numeric tuning.
- Lidar tracker: TPE beat live on held-out in 10/10 rounds (J 0.936, random 0.968). The gains are small: IDs 38 -> about 31, recall +0.1 to 1 point, unsighted track time 501 -> about 440 s, empty lab still 0. The rounds agree on a longer revive window (6 -> about 12 s, at the bound), a tighter gate (0.55 -> about 0.4 m) and 2 confirm hits. Not deployed. Some rounds lengthen leftovers in `leavedesk-r1`, cameras are both the reference and an input, and a longer revive window is untested with crowds. Needs the crowd recording first.
- REAL-1 lost its GPU on 12-04 after an unattended NVIDIA driver upgrade (580.178 -> 580.196) until it was rebooted.

- Person motion (`notes/plans/learned_person_motion_2026-12-04.md`): the trajectory GRU retrained on REAL-1 with all runs before 12-04 (47k windows), tested once on `p02`. Error at 1 s / 2 s on moving windows is -28 % / -22 % vs the live straight line, and it is not less cautious on approach. It **fails the coverage rule** (2-sigma 79 % / 74 %, needs 80-95 %), so the deploy models are unchanged.

**Next:** fit a sigma scale on the TRAIN folds and confirm on new recordings. Possible overnight job for Bolt: summarizing recording-day logs (read only).

## 2026-12-04 — Analysis for two-walker runs; courtyard ground against the rear pitch

**Problem:** the two `free p01+p02` runs could not be scored (one walker only), and the rear pitch drift might be uneven ground.

**Work done:** laptop only. `walk_analysis/two_walkers.py` (moving tracklets cut where two come within 1 m; each piece given to an ear by how it follows that ear's cues; no overlap within an ear), `two_walkers_check.py` (ground truth from two solo runs laid on top of each other), `two_score.py` (existing event, lead and lidar-body scripts per person; camera boxes dropped while the walkers are within 15 deg in bearing), `tests/test_two_walkers.py` (3 pass). Existing scripts unchanged. Outputs in `artifacts/person-lidar-2026-12-04/analysis-pairs/`.

**Results, overlay test** (`p02` startstop + turns, 20 turn/shift variants): walker A found median 97% (worst 94%), B 98% (worst 84%); wrong walker median 0.0%, worst 2%. Optimistic: the two cue streams differ more than in a real pair run and occlusion is crude.

**Results, real runs:** r1 / r2 path known left 90 / 94%, right 96 / 93%; frames with the walkers within 1 m are dropped by design (closest among kept frames 1.57 / 1.01 m). Cue stamps are laptop time with no offset applied; first-cue delays of 0.4-1.5 s after the robot cue fit a small offset, and only the assignment uses cue times. Assigning from walk/stop cues only gives the same assignment on 100% of frames known to both, and the turn cues, unused then, follow their own ear: left path 8/8 and 8/9 (other ear's cues 0/7, 3/12), right path 10/11 and 14/17 (2/7, 3/11).

**Results, events and early signal** (definitions unchanged):
- `p01` 20 starts, 19 stops, 34 turns; `p02` 15, 12, 33.
- The early start hint **cannot be tested on these runs**: the camera leg signal had fired by +1 s after only 77% (`p01`) and 30% (`p02`) of starts (solo `p02` startstop: 100%), and camera-fit inliers fell to 54-80% (solo about 95%), so box matching is poorer with two people. As scored: camera path first, median -0.20 s (`p01`, 13 events, 12 control windows) and -1.10 s (`p02`, 10, 31); lidar leg envelope for `p02` by -0.8 s 33% against speed 22% (9 events). Free walking, not `startstop`. Hint unconfirmed either way. `p02`'s pair-run results have now been looked at too.
- Stops: path first for both. Camera shoulders on turns: path first.
- Small samples throughout.

**Results, ground:** the rear error also appears on the flat lab floor (12-02, +4.07 deg), and left and right cameras read within 0.3 deg in the courtyard (12-03, 12-04). So ground does not explain it. A per-box correction from lidar floor heights was tried and is not reliable (it made the side cameras worse); at most about 0.6-1.0 deg of the rear value could be floor. Mount reported tight.

**Next:** for start timing, stops of 6-10 s (chosen now, before such recordings): the current 2-5 s stops leave few standing control windows. Added as scenario `starts` in `scripts/record_pose_traj.sh` (stand 6-10 s, walk 2-4.5 s, random); the cue loop was run on the laptop, not yet on the robot, which needs a pull.

## 2026-12-04 — GUI: Surroundings view range selector (6 / 12 / 18 m)

**Problem:** the view stopped around 6 m, too little in the lab and courtyard.

**Cause:** several limits: Livox display cloud cut at 6 m (`livox_scan_node`), walls and rings at 6 m, browser cloud memory at 7 m, fog opaque about 6.5 m ahead in Chase view, Top view and zoom too low.

**Work done:** Layers & metrics -> View range (default 12 m; 6 m keeps the old fog and distances); fog, Top height, zoom, floor and memory follow it. `livox_scan_node` gains a live `display_range` parameter (default 18 m), point budget unchanged. Walls come from `/scan` and stop at 12 m.

**Tested:** `test_surroundings_cloud.py` 7 pass; surroundings memory, reality yaw and person motion web checks pass; headless Chrome render with a synthetic 10 m room, no page errors. Memory ingest in node, 24000 random points, 5 cm cells: 18 ms per cloud at 6 m, 20 ms at 12 m, 24 ms at 18 m. Not tried on live data; added bandwidth not measured. The 3D points beyond 6 m need `yahboomcar_bringup` rebuilt and the bringup restarted.

---

## 2026-12-04 — Rear OAK pitch changed in the URDF; second walker's solo runs scored

**Problem:** rear rays used a pitch that was 3.4-4.1 deg off, and the second walker's runs were unscored.

**Work done:** `oak_rear_pitch` -0.1019 -> -0.041 rad (`260c23b`; urdf and side-ray tests, 23 pass); robot pulled and `yahboomcar_description` rebuilt, **server restart still pending**. `run_all.sh` on `pose-turns`, `startstop`, `approach`, `passby` `p02-r1` (torso pooling 2 frames, fixed on 12-03 before these data); outputs in `artifacts/person-lidar-2026-12-04/analysis-p02/`.

**Results, events:** 36 starts, 38 stops, 71 turns; one camera had the torso for 70% of the 2 s around them for 29, 30 and 59. Cues followed within 3.5 s: turns 24/25, starts 26/26, stops 25/26.

**Results, early signal** (exploratory, this one walker, 10% control threshold, capture-time stamps, no camera delay; this is not the GRU pass test):
- Starts: camera leg signal fired by -0.8 s in 40% (path speed 7%), by -0.3 s 53% (13%), by +0.5 s 87% (93%); paired median lead +0.10 s (pose first 11, path 2, same 2; 15 events). Lidar leg envelope: by -0.8 s 30% (10%), median 0.00 s (20 events). Only 13 standing control windows, so the threshold is weak. First hint of an early start signal, not established.
- Stops: path first (camera leg 0/20 first, median -1.20 s; lidar 0/24, -0.60 s), as on 12-03.
- Turns: camera shoulder vs heading pose first 18, path 16, median +0.10 s (35); head 6 events. Lidar torso width behind (median -0.80 s, 28).
- Nothing reaches the 0.3 s of the pass rule, and these leads are at capture time (front camera age p95 about 150 ms), so real delay shrinks them.
- `p02` is the person kept out of training. These results have now been looked at: do not tune features, windows or thresholds on these four runs.

**Results, veto and phantoms** (recorded with the old pitch): 3 s veto drops 2 tracks, both beyond 9 m, none with the 7 m limit; 1 rear phantom birth, walker outside the box range window.

**Tests:** full suite 1192 passed, 5 failed (the same 5 as on `29be68f`). A first run also failed 4 more, including 3 in `test_surroundings_cloud.py`; those 3 passed alone and none of the 4 failed on the second full run.

**Next:** restart `x3_server`, check one `robot_state_publisher` and a rear extrinsic of about 2.35 deg up; on the next recording `camera_pitch.py` should read the rear near 0.

## 2026-12-04 — Courtyard recordings with a second walker; per-ear cues; rear pitch confirmed

**Problem:** the pose test needed a person kept out of training, and the rear camera pitch error needed another day.

**Work done:** professor and the second walker agreed to the recordings. Runs in `artifacts/person-lidar-2026-12-04/` (keep out of git and classifier training): `pose-trial-p01-r1`; `pose-turns`, `startstop`, `approach`, `passby` as `p02-r1`; `pose-free-p01+p02-r1`, `-r2`; `empty-court-r1`. Robot pulled to `aff1e48` (no restart). New `scripts/pair_cues.py` gives each earbud its own cues in a `free` run (logs in `artifacts/pair_cues/`). Copied to the laptop; an rsync dry run afterwards listed no differences.

**Results:** all pose runs USABLE. `empty-court-r1`: no camera person boxes and no tracker results, one lidar candidate frame with classifier score above 0.9. Walker path / live track within 0.5 m: trial 97/98%, turns 81/73% (2 pieces, range median 5.7 m, 39% beyond 7 m), startstop 97/100%, approach 96/98%, passby 99/100%. Camera pitch against the lidar walker (5 single-walker runs): rear +3.39 deg (572 boxes, per run 3.3-3.5), left -0.20, right -0.19. Rear ray search redone with 3.5 deg: walker found 52 -> 93% of 801 boxes. Single-frame search, not a tracker replay.

**Connection:** laptop to robot through the router's Wi-Fi read 340-950 ms at 15:28 (router drawing 1.5 A, user's report; cause not proven). Runs after that were started over campus Wi-Fi. Starting the recorder with `nohup` and `tail` keeps it going if the link drops.

**Next:** fix `oak_rear_pitch` in the URDF (about -0.041 rad if the 3.4-3.8 deg of 12-02..04 holds) and restart; extend the walk analysis to two walkers; run the event and body-pose scripts on today's single-walker runs.

## 2026-12-03 — Offline overnight list: range-limited veto, repeatable analysis, rear-camera pitch, blocked-view note

**Problem:** the veto decision was open, the courtyard analysis had today's paths and robot pose typed into it, the 3 s phantom tracks were unexplained, and the USABLE check cannot catch a blocked view.

**Work done:** laptop only, nothing changed on the robot. The analysis now lives in `src/tools/perception/walk_analysis/` (`run_all.sh <day folder>`; robot pose from each bag's odometry; runs where the robot moved are left out of the walker analysis). New: range arms in `full_replay.py`, `phantoms.py`, `camera_pitch.py`, `ray_repitch.py`. `check_pose_traj.py` prints a per-camera view note (`tests/test_check_pose_traj_views.py`). Outputs in `artifacts/person-lidar-2026-12-03/analysis/`.

**Results, regression:** on the 12-03 runs the moved scripts reproduce `drops`, `lead`, `lidar_body`, `lidar_lead` and the earlier replay arms exactly; two camera-fit lines in `events` differ in the third decimal, event and visibility tables identical. The new `pn_range.py` keeps only the score-by-range table (the one-off L29 and fixed-spot sections stay in the old copy under `artifacts/`). For recordings from 12-04 on `run_all.sh` pools the torso shoulder band over 2 frames (aligned on the body-point median; tested on synthetic points and run through on 12-02, not scored).

**Results, range-limited veto** (classifier ignored and no veto streak beyond the limit; 7 m declared first, 6 and 8 m give the same numbers):
- 12-03, veto off / 3 s / 3 s within 7 m: frames with a track 73.6 / 66.8 / 73.6%; drops 0 / 7 / 2 (the two near ones in passby: one leftover, one unclear).
- 12-02 is unchanged by the limit: desk-r1 at 3 s still 7 drops and 8 ids (1 id with the veto off), leavedesk-r1 5 drops.
- 60 older runs (includes 12-02): 3 s 25 drops, 3 s within 7 m 24. Crowd runs identical (sighted hit 84.1% off, 89.2% at 3 s).
- 15 s gap: no drops in desk-r1, 1 each in hide-r1 and leavedesk-r1; adding the range limit changes 10 older-run drops to 9.
- So the limit fixes the courtyard far drops only. It does not make a 3 s veto safe near a seated person.

**Results, 3 s phantom tracks** (9 reproduced under the criteria in `phantoms.py`; the earlier count was 10):
- The rear camera sends a bearing only; the lidar searches along it inside a range window computed from the box bottom. In 8 of 9 the walker was nearer than the window, so a farther object was picked; in 1 the walker's cluster failed the height test.
- Cause: the rear camera pitch in use is wrong. Against the lidar walker position its boxes sit +3.8 deg off on 12-03 (360 boxes) and +4.1 deg on 12-02; left camera +0.25 deg. The URDF has -5.84 deg (nose up), set on 11-24 when the same method read -4.7 deg against the previous -1.84; the 12-02/12-03 data fit about -2.0 deg. Same table, implied true pitch (deg nose up): 11-23 about 4.7, 11-24 about 6.5, 12-02 about 1.8, 12-03 about 2.0, so it has not held one value (11-23 was outdoors and these two days have no classifier filter). Why is not known; a moving mount is the likely guess, not checked. A floor fit on raw Livox points on 12-03 puts the courtyard floor within 0.5 deg fore-aft in the robot frame, so a tilted robot does not explain 3.8 deg.
- Ray search redone with the pitch corrected by 3.84 deg: body found on the walker 12-03 47 -> 96% of 547 boxes (picked something behind: 7 -> 0%); 12-02, not used for the estimate, 33 -> 92% of 177. At the 9 phantom births: walker 7, nothing 2, wrong object 0. This is the single-frame search, not a full tracker replay.

**Results, view note:** moving lidar-tracked person in a camera's view vs that camera reporting them. 12-03: left 100%, front 100% (38 deg wide, from the C3 boxes), right 81%, rear 83-99%. It reports "not tested" when nobody was tracked in a view, which is what happened to the blocked 12-02 views, so walk through all four views to get them checked.

**Next:** check the rear OAK mount and measure its pitch on the robot (gravity reading, or `camera_pitch.py` on the first trial run) before editing the URDF. Recording is not blocked: boxes and extrinsics are logged, so the pitch can be corrected offline. The view note needs a pull on the robot.

## 2026-12-03 — Offline: two body measures from the lidar points

**Problem:** the camera body measures showed no early signal; the leg-speed one barely detected stops.

**Work done:** `artifacts/person-lidar-2026-12-03/analysis/lidar_body.py` (walker points per frame; de-skew from each cluster's own point times; visible torso width at 1.30-1.48 m; leg spread at 0.15-0.50 m as a 0.6 s max-min envelope) and `lidar_lead.py` (same events, baseline, windows and 10% control threshold as `lead.py`). Definitions and range cutoffs (legs < 7 m, torso < 5 m, from the point-count table) fixed before the timing run; only that one variant set was run: leg envelope, torso width residual against walking direction 1.2 s earlier, raw width. Today's four runs, one walker. Nothing on the robot.

**Results, measure checks (before timing):**
- De-skew velocity from point times alone, walking 1-5 m: correlation with path velocity 0.91 (x), 0.77 (y); median error 0.35 m/s (1.07 uncorrected).
- Leg envelope, standing vs walking: median 0.025 vs 0.340 m, separation AUC 0.99; raw spread rhythm peaks at 1.72 Hz. De-skew made no measurable difference to the legs (without it: raw-spread AUC 0.82 vs 0.81, envelope 0.98 vs 0.99, same rhythm peak), and its velocity reads 0.23 m/s median while standing.
- Torso width on straight walking: side-on 0.23 m, oblique 0.30, toward/away 0.37.
- Shoulder-band frames with enough points: 96% at 1.5-2.5 m, 73% at 2.5-4, 61% at 4-5, 37% at 5-7. Leg band: 99-100% to 5 m, 83% at 5-7.

**Results, timing (relative to the path-event mark; body / path speed or heading):**
- Stops, 23 events: leg envelope fired by 0 s 17%, by +0.5 s 22%, by +1 s 83%; path speed 30%, 96%, 100%. Body first 1, path first 22, median lag 0.5 s. The envelope itself adds lag. Far better detection than the camera leg measure (20% by +1 s on its 20 stops; lidar on 13 of those: 77%).
- Turns, only 9 usable of 42 (15 out of range, 14 too few shoulder points, 4 other): torso residual 22% by +1 s, raw width 0%, path heading 100%. Only 1 of the camera test's 22 turns was usable. Per-frame torso width is too sparse to judge here.
- Starts not scored (9 control windows, 10 needed).
- No early signal. Capture-time stamps. For stops this was to be expected: step length times cadence is the walking speed, so leg spread is not a likely way to get ahead of the path; it says little about pose.
- Next, fixed before any new data: for torso turns, pool the shoulder band over 2 frames (adds 0.1 s lag). Not implemented and not run on today's runs. Record turns at about 2.5-3 m.

---

## 2026-12-03 — Offline on the courtyard runs: veto on/off, events and body pose, early-signal test

**Problem:** today's runs were unscored, and it was unknown whether they hold enough starts, stops and turns with the body visible.

**Work done:** laptop only; scripts and outputs in `artifacts/person-lidar-2026-12-03/analysis/`. `full_replay.py` (Siamese on, live bag embeddings) with the veto off and at 3/6/10/15 s camera gap, `drops.py` (camera frames at each drop). `walker.py`: the walker's path from Livox candidates re-extracted offline to 12 m (live limit 8 m), fixed clutter removed. `pose_extract.py` (yolo26n-pose, keypoints kept), `events.py`, `lead.py`. Runs: `pose-trial-p01-r4`, `startstop`, `turns`, `passby`. One walker, other people in the background.

**Results, veto:**
- Gate: replay with the veto off matches the live tracks (same id counts, any-track agreement 99.9-100%).
- 3 s veto: 7 drops. Camera frames show a person at the drop spot, about 9-11 m out, for 5: 4 broke a track that with the veto off lived 23-132 s more and got a camera again 7-14 s later (startstop 59, 89, 158 s; turns 166 s), 1 cost about 2 s (turns 72 s). Of the other 2, both 1.3 m to the wall side in passby, one removed a real leftover and one is unclear.
- Walker's classifier score by range (`pn_range.py`, offline candidates): median 1.00 to 5 m, 0.99 at 5-7 m, 0.68 at 7-8 m (32% under 0.15), 0.01 at 8-10 m (69%), 0.00 at 10-12 m (95%). A veto limited to about 7 m is the next arm to test offline.
- The trial leftover L29 (26 s, about 3.6 m behind-left, born from rear id 103) survived every veto arm. It was held mostly on camera-seeded candidates (median score 0.2, above the veto's 0.15; the few ordinary candidates there scored 0.99), 1.4-2.0 m tall, with no person in rear frames at 52-60 s. Separately, a fixed cluster at odom offset (-4.9, 0.5) is a candidate in 88-91% of frames of all four runs with median score 0.96-0.97.
- Frames with any track, off / 3 s / 15 s: startstop 85.7 / 71.2 / 85.7%, turns 38.2 / 29.6 / 38.2%. Sighted hit over four runs 70.6 / 69.8 / 70.6% (sightings barely exist at that range).
- 15 s: 1 drop, the passby leftover. 6 and 10 s lie between.
- Out of sample for the classifier. No swaps or crowd.
- 10 short static tracks (about 3 s, 9 in passby, 1 in startstop) were all born from rear-camera ids, within 13 deg of the walker's bearing and farther out (3.8-5.0 m, walker 1.9-2.4 m). 7 of them sit on clusters the classifier scores 0.9 or more (one unscored), 3 on clusters near 0. They die at the 3 s hold, before the veto can act. Likely the rear camera's range for a near, cut-off walker lands on the background; mechanism not verified.

**Results, events and pose:**
- Events from the path (thresholds set before running): 38 starts, 36 stops, 47 turns. Spoken cues followed within 3.5 s: start 32/34, stop 32/32, turn 18/19; "keep straight" followed by a turn 0/7.
- One camera had shoulders to ankles for 70% of the 2 s around the event: starts 31/38, stops 26/36, turns 36/47. At 2.5-7 m 70/76; under 2.5 m 11/26; beyond 7 m 12/19.
- Live tracker was within 0.5 m of the offline path in 87-96% of path frames except turns (51%), where the walker was often beyond 8 m. Offline path covers startstop 97% (78% with the 8 m limit), turns 66%.

**Results, does pose move first (exploratory, one person, capture-time stamps so any lead is an upper bound):**
- Same causal 0.5 s mean and baseline for pose and path; threshold set to fire in 10% of control windows.
- Stops (20 events): leg motion fired by path-onset 5%, by +1 s 20%; path speed 65% and 100%. This leg feature hardly detects stops at all.
- Turns (22 events): shoulder-width ratio fired by -0.8 s 9%, by 0 36%, by +1 s 73%; path heading 27%, 59%, 100%. Pose first in 5, path first in 17.
- Starts not scored: standstills (2-5 s) left 3 usable control windows.
- No early signal from these simple features. Not evidence that pose cannot help.
- After the first look: the walker-path filter was widened to keep long moving tracklets with low classifier score, and more control windows were sampled. Event thresholds unchanged.

---

## 2026-12-03 — Courtyard pose trial (cloudy, drizzle, robot under an awning)

**Problem:** last night's lab pose trial had three of four camera views blocked.

**Work done:** `pose-trial-p01-r4` (USABLE; r1-r3 are unfinished attempts without a recorder report), copied to `artifacts/person-lidar-2026-12-03/`, `analysis/pose_check.py` on the laptop. One person, 60 s.

**Results:**
- Any camera, 0.2 s bins with exactly one lidar track: person detected 100% at all distances; full body 0% under 1.5 m, 75% at 1.5-2.5 m, 100% at 2.5-12 m.
- Front: full body in 100% of detections from 2.5 m. Left: 97% at 2.5-4 m. Rear detects the walker but its per-distance rows are mostly empty because a second track excluded those frames. Right: no detections (wall side).
- A second track (L29) starts behind-left at about (-3.7, 1.4) at 44 s and stays to the end while the walker is elsewhere in frames at 56 and 66 s; the bench and planter are on that side. Other people were occasionally in the background (user), but rear frames at 52-60 s show nobody at the bench; camera frames end about there, so the rest of its life is unchecked. Likely a leftover on furniture.
- `pose-startstop-p01-r1` (3 min): USABLE (checked on the laptop copy); four cameras, Livox 10 Hz. Not scored yet.
- `pose-turns-p01-r1` and `pose-passby-p01-r1` (3 min each) copied to the laptop; not scored yet. In `passby` the walker mixed up left and right at the start (consistently, per the walker): take direction from the Livox path, not the cue text.
- All three 3-minute sets checked USABLE on the laptop copies. Session stopped about 4:15 pm (laptop battery); more courtyard recordings planned for 2026-12-04: `hold45-r1`, `empty-court-r1`, `approach`, `free` (none recorded today).

---

## 2026-12-03 — Robot readiness check before the daylight recordings

**Problem:** the camera views were blocked in last night's pose trial, and the robot had just booted with a clock jump in its journal.

**Work done:** read-only checks on the robot at 15:40, including a few seconds of all four cameras into `/tmp` (deleted afterwards).

**Results:** checkout at `20a96d8`, so last night's GUI changes and `X3_PERSON_VETO_GAP_S` are on the robot now (the entries below say not deployed); veto still off, gap at its default. `/livox/lidar`, `/scan`, person candidates 10 Hz, `/odom` 50 Hz, 13.0 V. Clock NTP-synced; camera stamps within 0.2 s of it. Robot still in the lab: left view filled by the blanket-covered chair, right view under a table with a box and cables in front, rear and front open.

---

## 2026-12-02 (night) — GUI: squircle corners, four-camera grid by default, new camera picker

**Problem:** rounded corners looked plain, the camera panel opened on Front only, and the native camera dropdown did not match the dashboard.

**Potential solution:** CSS `corner-shape: squircle` with larger radii, select the grid automatically, replace the dropdown with a segmented control.

**Work done:** new `src/web/polish.css` (squircle rules inside `@supports`, so Safari and Firefox keep the old rounding). `main.js` picks the grid once two cameras have sent a frame, unless the user already chose a view or WebRTC video is configured; one camera still shows alone. The `<select id="camera-role">` stays hidden and drives segmented buttons.

**Results:** tested in headless Chrome on a local copy of `src/web` with four synthetic JPEG feeds at 1440x900 and 400x850: grid selected by default, Left and All buttons switch views, reset clears the buttons. Not tested against the robot, on a phone, or in WebRTC mode.

## 2026-12-02 (night) — GUI: smoother live person avatars (`?smoothPeople=1`)

**Problem:** avatars in the Surroundings view stutter. The GUI snapped each one to the newest C3 sample (about 6 Hz in the pose trial, capture-to-tracker about 430 ms) while the walk clip kept playing.

**Potential solution:** predict each avatar in the odom frame between samples, blend out the correction at each new sample, and pace the walk cycle by the distance drawn.

**Work done:** `src/web/person-motion.js` (lead up to 0.35 s of sample age, coast up to 0.45 s, correction decay 0.2 s, velocity faded out below 0.25-0.5 m/s), wired into `scene-view.js` for C3 and lidar tracks behind `?smoothPeople=1`. Test `tests/web/person_motion_check.cjs`. Not deployed to the robot.

**Results:**
- Offline replay at 30 fps of the recorded C3 runs (tracker re-run for velocities, 207 track segments; reference = the tracker's own later position at each capture time, not ground truth). Walking frames, current vs smoothed: position error median 17.8 to 14.5 cm, p95 75 to 70 cm; frame-to-frame step change p95 18.6 to 1.8 cm; frames with no movement 80% to 20%.
- Standing frames: error p95 11.8 to 15.0 cm (worse), step p95 1.8 to 1.4 cm.
- Largest single-frame jump 206 to 275 cm (rare; prediction adds to a large track jump).
- The constants were chosen on these same runs.
- Headless Chrome with synthetic tracks: no page errors, avatar advances 2.9-4.6 cm every frame at 1 m/s. Not tried live.

---

## 2026-12-02 (night) — Offline: body pose on the trial, full replay with re-identification, veto on older runs

**Problem:** tonight's replays skipped Siamese revival, the veto gate had only four runs behind it, and the pose recorder's image content was unchecked.

**Work done:** `artifacts/person-lidar-2026-12-02/analysis/pose_check.py` (yolo26n-pose on the four trial streams, laptop) and `full_replay.py` (Siamese on; live bag embeddings for today's runs, deploy weights on raw points for 55 older runs; veto camera gap 3/6/10/15 s). Added `X3_PERSON_VETO_GAP_S` / `veto_gap_s` to `lidar_person_tracker.py` (default = the 3 s hold, so unchanged) with a test; not deployed.

**Results:**
- Pose, front camera: full body (shoulder, hip, knee, ankle) in 100% of detections at 2.5-12 m and 1.5-2.5 m, 0% under 1.5 m (cut at the shoulders). At 4-12 m it detected 208 of 244 tracked frames.
- Pose, other cameras: right 0 detections in 919 frames, left 7, rear 53. Frames show a wagon in front of the rear camera, a blanket-covered chair filling the left view, a table and box in front of the right. One 60 s run, one person.
- Replay with Siamese matches live: desk 90.9% / 8 ids (live 91.0 / 8). Recomputed pn agrees with live pn on the 0.15 threshold in 98% of samples.
- `hide-r1` did not test revival: the gaps between tracks were about 19 s, beyond the 6 s window.
- Older 55 runs, veto off / 3 s / 15 s: sighted hit 61.95 / 63.21 / 62.05%, per-camera-id recall 61.81 / 62.64 / 61.84%. The crowd-run difference comes from one run, `busy-r2` (1 drop: sighted hit 68.2 / 83.7 / 69.4%, per-id 55.2 / 63.3 / 55.8%); the other six crowd runs change by under 1 point, slightly down where they change. Five empty runs: no tracks in any arm. Seated/desk runs (21): no veto drops.
- The deployed classifier (`clean_partnet128_deploy.npz` = `clean_partnet128_s0.npz`) was fit on all 55 of those runs, so the older numbers are in-sample; today's desk drops are on data it never saw.
- Tests: tracker, wiring and side-person files 47 passed, 2 skipped.
- No gate value chosen; veto stays off on the robot; compare arms on the next crowd and swap recordings.

---

## 2026-12-02 — Lab recordings: person veto drops a seated user

**Problem:** the 11-29 tracker stack (sweep timings, Clean128, Siamese revival, veto) had not been scored on new recordings.

**Work done:** robot parked in the lab: `pose-trial-p01-r1`, `desk-r1`, `leavedesk-r1`, `hide-r1`, `empty-lab-r1` (600 s). Copied to `artifacts/person-lidar-2026-12-02/` (checksums match). Replayed each with settings toggled (`analysis/arms.py`, no Siamese because the ndjson lacks embeddings) and checked rear-camera frames (`analysis/rear.jpg`). These runs are new to the classifier; keep them out of training until scoring is finished.

**Results:**
- Pose trial: USABLE (four cameras, Livox 10 Hz).
- Empty room (600 s): 0 tracks live, 0 lidar-only births with births on in replay.
- `desk-r1`, one seated person: live 91.0% of frames with a track, 8 ids. Replay: veto on 90.9% / 8 ids / 7 drops; veto off 99.3% / 1 id. Rear frames in three drop gaps show the user seated. Clean128 median score at the desk is 0.001.
- `leavedesk-r1`: veto dropped the track three times while the user sat at the desk, and cut a leftover at the door that otherwise ran to 130 s. Frames with any track (73.0% off, 54.7% on) include time the user was away, so they are not recall.
- Scored against side-camera sightings (confirmed track within 0.5 m of a sighting from the last 2 s, `analysis/score.py`), veto off vs on: desk 97.9 / 97.0%, leavedesk 87.1 / 85.4%, hide 77.2 / 77.2%, pose trial 59.4 / 59.4%. Sightings only cover frames a camera saw the person.
- Veto camera-gap gate (replay only; today it starts after 3 s without a camera): at 10 s desk has 2 ids and 1 drop; at 15 s desk has 1 id and 0 drops, the hide leftover at (0.8, 0.6) ends at 69 s instead of 83 s, the door leftover at 126 s instead of 130 s. Tuned on these runs only.
- Lidar-only births (replay, no Siamese): sighted hit rate +0.0 to +4.8 points; frames with any track rose much more, partly a track at the door from 46 to 70 s in `leavedesk-r1` with no sighting near it.
- 21:08, on the robot: set `X3_PERSON_VETO=0` in `x3_server.service.d/zz-person-tracker-v2.conf` (backup `~/zz-person-tracker-v2.conf.bak-2026-12-02`) and restarted `x3_server`. `server_x3` and `livox_scan_node` both run with it; `/livox/lidar`, `/scan`, person candidates 10 Hz, `/odom` 50 Hz. Classifier, Siamese revival and sweep timings stay on. Not yet checked with a person-tracking run.

---

## 2026-11-30 — Recorder for the body-pose trajectory test

**Problem:** no recorder kept all four cameras with capture times; side images were saved at about 1 fps.

**Work done:** `src/camera_recorder.py` (idle until `/tmp/x3_cam_record` exists), capture time on the front mono frame, `scripts/record_pose_traj.sh` (random cues, wraps `record_person_lidar.sh`), `scripts/speak_cues.sh`, `src/tools/perception/check_pose_traj.py`, shot list in `notes/plans/pose_trajectory_recording_2026-11-30.md`.

**Results:** 3 unit tests pass; dry run with fake cameras and a fake bag passes, and TERM/INT/HUP/broken pipe leave no flag or process. The three failing tests in `test_oakd_cloud.py` and `test_oak_depthai_v3.py` also fail without this change. Server patch applies to the robot's locally edited files. Not run on the robot.

---

## 2026-11-29 — Stage 1 & 2 Livox tracker + Clean128/Siamese-v2 runtime wiring and Orin profile

**Problem**

The offline 55-run & 57-linger winner stack (`sweep_top` timings + `Clean128` classifier + `Siamese-v2` revival) was only in offline scripts (`src/tools/perception/`), and live AGX Orin CPU/GPU headroom for running `Clean128` + `Siamese-v2` in production hadn't been measured.

**Potential solution**

Profile the live AGX Orin (`jetson@192.168.1.50`, `MAXN`), promote the pure-NumPy inference stack into `yahboomcar_bringup`, and wire Stage 1 (`X3_TRACKER_SWEEP_TOP=1`) and Stage 2 (`X3_PERSON_CLF=1`, `X3_SIAM_REVIVE=1`, `X3_PERSON_VETO=1`, `X3_LIDAR_BIRTHS=1`, all OFF by default) across `livox_scan_node.py`, `lidar_person_tracker.py`, and `server_x3.py`.

**Work done**

- **Live AGX Orin profile (`orin`, `MAXN`, GUI client connected in `high` stream profile):** `~19%` total CPU across 12 cores @ `2201 MHz` (`server_x3.py` `92.1%`, `Mcnamu_driver_X3` `28%`, `livox_scan_node` `23%`, `livox_imu_relay` `18%`), `<5%` avg `GR3D_FREQ` (short `14–29%` bursts from `trt_detector.py`), `~13.7 W` rail power. On-device 1-thread CPU pure-NumPy timing: `Clean128` `8.92 ms` (`B=8`) / `16.73 ms` (`B=16`), `Siamese-v2` `1.06–2.04 ms` encode + `0.10 ms`/4 pairs (`0.74 ms` for CUDA `cdist+topk` at `B=16`).
- **Deploy weights & shared runtime scorers:** installed [clean_partnet128_deploy.npz](file:///home/kamren/x3_ws/config/clean_partnet128_deploy.npz) and [assoc_scorer_v2_deploy.npz](file:///home/kamren/x3_ws/config/assoc_scorer_v2_deploy.npz) in `config/`; created `src/yahboomcar_bringup/yahboomcar_bringup/person_scorer_numpy.py` (re-exported by `pointnet_numpy.py`).
- **Stage 1 + 2 runtime wiring:** updated `src/yahboomcar_bringup/yahboomcar_bringup/livox_scan_node.py` (appends `pn` / `kf0..4` / `se0..63` `PointField`s when enabled), `src/lidar_person_tracker.py` (`LidarPersonTracker.from_env()`, `siam_scorer` fallback in `_revivable`, matched-cluster `clf_ema` linger veto, and gated `_update_lidar_births`), and `src/server_x3.py` (reads `from_env()`, unpacks embeddings into `_siam`/`_kf` while stripping them from NDJSON logs).
- Added `tests/test_person_tracker_ml_wiring.py`. **Stage 3 deployed live to `orin` (`jetson@192.168.1.50`):** synced Stage 1–2 files + weights, rebuilt `yahboomcar_bringup`, enabled `X3_TRACKER_SWEEP_TOP=1`, `X3_PERSON_CLF=1`, `X3_SIAM_REVIVE=1`, `X3_PERSON_VETO=1` (`X3_LIDAR_BIRTHS=1` left commented for a separate empty-room check) in `/etc/systemd/system/x3_server.service.d/zz-person-tracker-v2.conf`, and restarted `x3_server`.

**Results**

- `pointnet_numpy.py` pure-NumPy vs PyTorch parity: `Clean128` `2.59e-06`, `SiameseAssoc-v2` `2.98e-07`, `PointNet-96` `9.36e-14`.
- On the live Orin (ROS2 Humble sourced): `colcon build --packages-select yahboomcar_bringup` succeeded (`1.55 s`) and **`77 passed, 0 skipped`** across `test_person_tracker_ml_wiring.py`, `test_lidar_person_tracker.py`, `test_server_side_persons.py`, `test_person_candidates_seeded.py`, `test_person_candidates_ray.py`, and `test_server_perf_flags.py` (laptop without ROS ran `75 passed, 2 skipped`).
- Live Orin post-restart telemetry (`PID 15279 server_x3`, `PID 15337 livox_scan_node`): `Clean128` + `Siamese-v2` both logged loaded from `/home/jetson/x3_ws/config/`; over 601 live frames (`1.7` cands/frame), `livox_scan_node.publish_person_candidates` averaged **`14.7 ms` (`23.5 ms` max)** at `26.3%` CPU (up from `22.7%` baseline), `server_x3` at `80.3%` CPU, GPU `GR3D_FREQ 0%` idle, WS `:8081` live readout clean with zero errors.
- Production `LidarPersonTracker.from_env()` 55-run replay: `default` `comb=67.54% totIDs=216 emp=0`, `sweep_top` `comb=68.49% totIDs=182 emp=0`, `sweep+siam2` `comb=68.49% totIDs=162 emp=0`, `sweep+siam2+veto` `drops=10 emp=0`, `sweep+siam2+births` `comb=78.73% crowd=94.22%(ids=103) seat=77.17% totIDs=211 emp=1(true=0)`.

---

## 2026-11-29 — Phantom walls from walkers; second room-inventory capture

- **Phantom wall:** `WallHistory` sums 2.5 s of scans, so a walker's trail filled in as a 1.2-1.7 m wall held ~3 s. Replaying the 11-28 walk: 57 wall ids, 43 under 8 s. Now a column counts only if its hits span >= 1.0 s (`minSpanS`, on with `furnitureYawV2`): 18 ids, 6 under 8 s, none of those 6 identified as a walker trail; real walls kept, first shown 0.6 s later. Flag off: same 57/43. Test `tests/web/reality_wall_walker_check.cjs`. Checked on the one walk it was tuned on. **Deployed to the robot 2026-11-29** (only `reality-structure.js` and `reality-mode.js` from 13bba76; served hashes match; no restart; backup in robot `~/bags/webbackup_*`). `GUI.html` there has another session's edits and was left alone, so its `?v=` is unchanged: hard refresh. Not yet checked with a live walk.
- **Capture 2:** `~/bags/room_inventory_2026-11-29/cap_0404`, 148 lidar frames, robot still. Inventory alone is worse: YOLO calls the sofa + round table one "bed", one dining chair missed, "tv" box is too low (on the storage box).
- **Two captures together** (`reg.py` in that folder; wall search + ICP): 83% of voxels within 10 cm, 2.4 cm median among matches under 20 cm. Circle fit on the 0.40-0.46 m slice: round table r 0.39-0.42, centre (1.77, 0.33) in cap 1 (0.94-0.97 fill, full rim) from each capture and the merged cloud. Cap 1's box had put it at (2.01, 0.40), 1.18x0.75. No measured truth. Not in `room_inventory.py` yet.

---

## 2026-11-28 — Livox person tracker & classifier GPU training (Runs 1–7b) and 55-run replay benchmark

**Problem**

Camera-assisted tracking on the Livox works well, but without or between camera sightings we want better crowd separation, lower false positives on empty scenes, higher seeded/seated recall, and fewer vacated-desk linger tracks. Point-cluster classification (`HGB-24`) also triggered false alarms (`0.4755/frame` on empty runs at `th=0.50`) and missed partially occluded people in crowds.

**Potential solution**

Train GPU point-cloud, temporal-tracklet, BEV-UNet, and pairwise-association models on `REAL-1` (RTX 4080, Python 3.8 `graspnet` env) using 5-fold run-grouped CV across 55 recorded runs (`clf_points_55runs.npz` / `bev_frames_55runs.npz`), and evaluate promising classifier/tracker changes end-to-end across all 55 real runs plus 57 synthetic vacated-desk linger episodes before touching runtime `src/lidar_person_tracker.py`.

**Work done**

Created and ran the REAL-1 GPU training queue and local 55-run verification suite:
- Classifier runs (5-fold run-grouped CV, `src/tools/perception/real1_run1_pointnet_temporal.py`, `real1_run1_v2.py`, `real1_run1_v3_seeded.py`, `real1_run4_partnet_gru.py`, `real1_run6_crowd_hybrid.py`, `real1_run7b_clean128.py`): compared `HGB-24`, `PointNet-96` + causal EMA (`alpha=0.20/0.35/0.50`), `FusionNet`/`FusionNet-Reg`, seeded-augmented 3-seed `PN96-SeededEMA`, `PartEdgeNet-96` (`k=6` local geometry + `[legs, torso, head, global]` vertical pooling, `w_seed=0.0` vs `0.35`), crowd-occlusion/clutter-augmented `CrowdPartNet` & box-feature-free `PurePartNet`, strictly leak-free single-model `Clean128` (`PartEdgeNet(emb_dim=128)` with crowd-occlusion aug + `w_empty=2.8, w_crowd=1.8, w_seed=0.18`), leak-free out-of-fold `TrackletGRU-v2`/`v3`/`v4`, and pure-NumPy inference (`src/tools/perception/pointnet_numpy.py`, PyTorch parity `<=2.4e-6`, `5.01e-9` for `Clean128`).
- BEV multi-frame detector runs (3-fold run-grouped CV, `real1_run2_bev_v2.py`): compared `BEVResUNet` across `real_only`, `real_copypaste`, and copy-paste/ray-shadow ratio arms (`cp_0_reg`, `cp_15_occ`, `cp_30_occ`) against `extract(peaks=True)`.
- Learned association & revival scorer (5-fold CV, `real1_run5_assoc_scorer.py` & `real1_run7_distill_and_siam2.py`): compared Euclidean distance (`-dist`), `Kinematics-MLP`, `Siamese-PN+Kin` (`dt<=2.5 s`, `230,853` pairs), and extended-horizon `Siamese-v2+Kin` (`dt<=6.0 s, dist<=3.5 m`, `330,395` pairs).
- Local 55-run tracker & 57-episode synthetic linger verification (`overnight_tracker_bench.py`, `targeted_check_1128.py`, `eval_v4_v6_tracker.py`, `eval_run7_tracker.py`, `eval_run7b_clean128.py`, outputs under `artifacts/overnight-livox-2026-11-27/` and `artifacts/overnight-livox-2026-11-28/`). `src/lidar_person_tracker.py` is unchanged pending review/integration.

**Results**

1. **Cluster & tracklet classifiers (5-fold run-grouped CV on 55 runs):**

| Model (Run) | AP (all) | Crowd AP | Seated AP | Mov / Park AP | Empty FP / fr | Seeded rec@0.5 |
|---|---:|---:|---:|---:|---:|---:|
| `HGB-24` (Run 1) | 0.7860 | 0.5745 | 0.9496 | 0.9397 / 0.7736 | 0.0462 | 0.654 |
| `PointNet-96` (Run 1 v2) | 0.8458 | 0.6216 | 0.9431 | 0.9635 / 0.8366 | 0.0218 | 0.376 |
| `PointNet-EMA35` (Run 1 v2) | 0.8603 | 0.6583 | 0.9527 | 0.9644 / 0.8517 | 0.0160 | — |
| `TrackletGRU-v2` (Run 1 v2) | 0.8594 | 0.7059 | 0.9250 | 0.9335 / 0.8538 | 0.0710 | — |
| `PN96-SeededEMA` (Run 1 v3) | 0.8396 | 0.6124 | **0.9748** | **0.9900** / 0.8218 | 0.0174 | 0.855 |
| `partnet_base_EMA` (Run 4) | 0.8589 | 0.6421 | 0.9430 | 0.9755 / 0.8443 | 0.0109 | 0.574 |
| `partnet_wseed35_EMA` (Run 4) | 0.8393 | 0.6185 | 0.9719 | 0.9772 / 0.8236 | **0.0069** | **0.947** |
| `GRU3_pw1.5` (Run 4) | 0.8582 | 0.6676 | 0.9254 | 0.9633 / 0.8458 | 0.0161 | — |
| `CrowdPartNet_EMA` (Run 6) | 0.8490 | 0.6474 | 0.9455 | 0.9850 / 0.8299 | 0.0081 | 0.843 |
| `PurePartNet_EMA` (Run 6) | 0.8398 | 0.6528 | 0.9441 | 0.9634 / 0.8302 | 0.0197 | 0.823 |
| `Crowd+Pure_EMA` (Run 6) | 0.8553 | 0.6567 | 0.9540 | 0.9845 / 0.8419 | 0.0082 | — |
| `Crowd+Pure+GRU4` (Run 6) | 0.8613 | 0.6603 | 0.9566 | 0.9854 / 0.8486 | 0.0278 | — |
| `Clean128` (Run 7b, single) | 0.8599 | 0.6932 | 0.9492 | 0.9821 / 0.8458 | 0.0140 | 0.846 |
| `Clean128_EMA` (Run 7b, single) | **0.8724** | **0.7065** | 0.9614 | 0.9852 / **0.8592** | 0.0081 | — |

- `Clean128_EMA` (strictly leak-free single `PartEdgeNet-128`, Run 7b, `342.9 s`) reached new highs across `AP` (`0.8724`), `crowd` (`0.7065`), and `4–6 m` (`0.879` vs `PointNet-EMA35` `0.658`), while keeping `empFP=0.0081` and `seeded_recall@0.5=0.846`.
- Across `3,729` live empty-run frames at `th=0.90`, false alarms dropped from `PointNet-96` `101` (`0.0271/fr`) to `PartEdgeNet(R4)` `31` (`0.0083/fr`), `Clean128(1-seed)` `35` (`0.0094/fr`), and `Clean128(2-seed)` **`31` (`0.0083/fr`)**.

2. **BEVResUNet detector vs `extract(peaks=True)` (Run 2 & Run 2 v2):**
- Best arm was `cp_0_reg` (`BEVResUNet`, no copy-paste augmentation): at `th=0.35`, `rec=0.772`, `prec=0.723`, `f1=0.746`, `crowd=0.797`, `seated=0.654`, `emptyFA/fr=0.1148` vs `extract(peaks=True)` `rec=0.864`, `crowd=0.938`, `seated=0.715`. Copy-paste arms (`cp_15_occ`, `cp_30_occ`) raised empty FAs without beating `cp_0_reg`; `BEVResUNet` does not replace `extract(peaks=True)`.

3. **Learned pairwise association & revival scorer (Run 5 & Run 7, 5-fold CV):**

| Scorer | All AP / AUC | Short (`<=0.45s`) AP | Occlusion (`0.5–2.5s`) AP | Crowd AP / AUC |
|---|---:|---:|---:|---:|
| `NegDist (-m)` | 0.9662 / 0.9476 | 0.9999 | 0.9572 | 0.9948 / 0.9924 |
| `Kinematics-MLP` | 0.9947 / 0.9934 | 0.9997 | 0.9922 | 0.9979 / 0.9977 |
| `Siamese-PN+Kin` | **0.9990 / 0.9987** | **1.0000** | **0.9985** | **0.9983 / 0.9982** |

- **Extended-horizon `Siamese-v2+Kin` (`dt <= 6.0 s`, `dist <= 3.5 m`, Run 7, `330,395` pairs):** `all AP=0.9969`, `short=1.0000`, `mid(0.5–2.5 s)=0.9987`, `long(2.5–6.0 s)=0.9932` (`AUC=0.9922`, vs `NegDist` `0.8803` / `AUC=0.8128`), `crowd=0.9932`. Exported `assoc_scorer_v2_deploy.npz` (pure-NumPy parity `<9e-7`).

4. **End-to-end 55-run `LidarPersonTracker` & 57-episode linger replay (`targeted_check_1128.py`, `eval_v4_v6_tracker.py`, `eval_run7_tracker.py`, `eval_run7b_clean128.py`):**
- `sweep_top` (`LIDAR_GAP_S=0.60, OWNED_BIRTH_M=1.80, REVIVE_S=6.0`) improved every real-run metric over `base_default` (`comb 67.54% → 68.49%`, `crowd_ids 81 → 62`, `crowd_lost 108 → 78`, `seat 68.30% → 69.35%`, `totIDs 216 → 182`, `emp=0`), with synthetic `outlived>2s` moving `24 → 28` out of 56 tracked.
- Adding `Siamese-PN+Kin` / `Siamese-v2` revival (`siam_rev_th55` / `siam2_only`) kept full `comb=68.49%` / `crowd=86.70%` / `seat=69.35%` while cutting total track IDs `182 → 158–162` (`emp=0`).
- Adding long-hold linger veto (`veto_k=15, veto_th=0.15`) on `Clean128(1-seed)` or `Crowd+Pure(R6)` cut synthetic `outlived>2s` from `28/56 → 9/56`; inspecting dropped tracks on the 55 real runs showed they were almost all stationary (`v ~ 0`) post/desk linger tracks (`ema=0.000..0.039`, `z_hi=1.09..1.24` in `busy-r1`, `crowd-r3`, `crowd-r4`, `seededlive-walk-r1`) rather than moving people.
- Enabling lidar-only births + `Siamese-v2` revival with `Clean128` (`c128_s0_lb90_k8` / `c128_ens_lb90_k8`) lifted `comb` to **`76.40%`** / **`76.27%`** (`crowd 92.66%` / `92.67%`, `crowd_ids 111` / `106`, `seat 74.77%` / `74.54%`) while keeping `totIDs=228` / `218` (`vs 468` on `PointNet-96` without Siamese) and `emp=1` (`true_emp=0` on `empty-r1`, `yard-empty-r1`, `seeded-couch-empty-r1`; the 1 birth on `seeded-empty-r1` was the operator walking out in the first `3 s`).
- Note: Run 7 Part A (`PartNet128_Dist`) had cross-fold OOF soft-target overlap in its raw CV score (`0.9111`) and was replaced by leak-free Run 7b `Clean128` (`artifacts/overnight-livox-2026-11-28/out_run7b/clean_partnet128_s*.npz`). Ready next (not yet wired into runtime `src/lidar_person_tracker.py`): integrate `sweep_top` params + `Clean128` (`veto_k=15` + gated lidar-only births) + `Siamese-v2` revival behind flags and verify on Jetson CPU budget.

---

## 2026-11-28 — Room inventory from a parked 10 s scan (steps 1-2)

Branch `overnight/surroundings-combined-2026-11-27` (a9ccaea, ea2cd29, d1700d2).

**Problem**

The live furniture tracker places objects from one depth point per camera box plus the nearest lidar cluster. So the couch and armchair land slightly off and face the wrong way.

**Potential solution**

Park, capture 10 s of raw Livox plus every camera, segment the frames, project the lidar into the masks through the camera-lidar calibration, and fit each object from its own points.

**Work done**

- `src/tools/perception/room_capture.py` saves the camera frames from the GUI websocket. Its header holds the paired raw-Livox bag command.
- First capture: `~/bags/room_inventory_2026-11-28/cap_0328` (apartment, 128 scans, all four cameras).
- `config/oak_front_eeprom_calib.json` holds the front OAK factory calibration. The GUI "front" stream is the left mono camera (CAM_B), and it needs that camera's transform to the colour camera (CAM_A).
- `src/tools/perception/room_inventory.py`:
  - segmentation with yolo11x-seg (nano models score these mono frames at 0.25-0.4, the x model at 0.55-0.8);
  - the nearest connected lidar piece per mask, merged across frames;
  - a lidar table search, chairs seated at tables, a 0.15 couch floor, and duplicate-label removal.

**Results**

- The inventory has 7 objects that match the user's description:
  - the dining table, found by the lidar;
  - its two chairs, at its ends and facing it;
  - the sofa, back to the table's wall;
  - the armchair, back to its wall and facing the robot;
  - the TV;
  - the round table, in the right place.
- The round table is still fitted as a 1.18x0.75 rectangle, because one viewpoint sees only its near half. The sofa length is a default.
- Next: load `inventory.json` into the GUI as saved room furniture behind a flag; a second viewpoint or the right camera; lab and courtyard captures.

---


## 2026-11-28 — Overnight surroundings branch: first live walk, fan hold

Branch `overnight/surroundings-combined-2026-11-27` (7a454e8, then f40e8f0), deployed on the robot.

**Problem**

The overnight furniture and curved-path work had only been tested offline.

**Potential solution**

Deploy behind its flags (`X3_PERSON_PATH=gru`, `?furnitureYawV2=1&furnitureLookV2=1&curvedIntent=1`) and record a walk.

**Work done**

- Recorded a 5 min walk: bag plus full GUI telemetry in `~/bags/surroundings_walk_2026-11-28/` (robot and laptop). `/livox/lidar` is missing: no `livox_ros_driver2` msgs in the robot's ROS env.
- Added fan hysteresis behind `X3_PERSON_PATH_FAN_HOLD=1` (0.5 s on, 1.0 s off) and a 30 s `person_paths stats` log line.

**Results**

- 1,236 lidar and 389 C3 rows had paths, 88% of the lidar ones from the GRU. While moving >0.3 m/s: median bend 2.9°, 12% bend >15°.
- The fan toggled 113 times in about 155 s. Replaying the walk with the hold: lidar toggles 82→15 and fan rows 359→354. Path cost 0.15 ms/tick on the laptop.
- x3_server at ~112% CPU with a person in view.
- Furniture judged by eye: tables in the right places and the right table correct; chairs inside the table and facing wrong; the round table flipping to square; the couch facing the wall; chairs briefly in walls while turning.
- Replay tools: `src/tools/viewers/export_surroundings_frames.py` and `furniture_replay.cjs` (frames in `frames_0140.ndjson`). The replay reproduced each problem. Fixes are in f40e8f0, behind `?furnitureYawV2=1`; with the flag off, output is byte-identical:
  - The left table had been re-created 6 times, because without a map furniture is deleted 3 s after leaving view. Now it is one track, round in 100% of frames.
  - The two chairs at the right table sit at its ends, facing it.
  - The armchair keeps its back to the wall for the whole replay.
  - The couch never passes the 0.5 camera confidence cutoff (peak 0.40), so its wall rule is untested offline.

---

## 2026-11-26 — Perf flags and omni-direct Nav2 tested on the robot

**Problem**

At idle `server_x3.py` used about 4.7 cores, mostly numpy's OpenBLAS pool spinning. Nav2 would not strafe: the RotationShimController turned the robot to face side goals first.

**Potential solution**

Opt-in prototype flags (see `notes/plans/overnight_prototypes_2026-11-26.md`), and `X3_NAV2_PARAMS=omni_direct` (plain Omni MPPI, no shim).

**Work done**

A/B on the AGX in the apartment (idle, Nav2 off), restarting x3_server per phase. Strafe and rear-goal tests on newApartment1 with AMCL localized, recorded to `~/bags/strafe_2026-11-26/` on the robot. Merged to main.

**Results**

- server_x3 CPU 465% baseline, 98% with `X3_BLAS_THREADS=1`, 96% with the stall flags, 76% with all flags. `/cmd_vel_safe` 27.6 to 28.6 Hz, max gap 89 to 39 ms. No stalls in any phase, so the stall flags are unproven.
- Default params reproduce the bug (1.4 s turn in place, 86° excursion, 8.2 s). omni_direct strafes 0.8 m in 3.9-4.6 s at 0.23-0.26 m/s, 3/3, still yawing 36-51° mid-move.
- Rear goals 1.0 m on omni_direct both succeed (15 s, 26 s), moving within 0.4 s; no DiffDrive-era stall. MPPI turns around rather than reversing.
- Follow-up lab/courtyard tests: `notes/plans/lab_followup_perf_strafe_2026-11-27.md`.

## 2026-11-26 — On-demand camera decode prototype

**Problem**

On the robot the Arducam capture thread used about 14% CPU. It decoded every 1280x800 MJPEG frame with `cap.read()`, but the side person detector samples it at 5 Hz. The left camera also read and rotated every frame.

**Potential solution**

Call `grab()` on every frame to keep the buffer fresh, and call `retrieve()` (plus the rotate) only at a capped rate or when a consumer asks for a frame.

**Work done**

Added `X3_CAM_DECODE_ON_DEMAND=1` and `X3_CAM_DECODE_HZ` (default 10) on `t3/camera-decode-on-demand` (`src/cam_decode.py`). The flag is off by default, which keeps the old behaviour. `AstraCamera.get_frame*`, the side detector and the GUI feed loop request decodes. Frames are stamped at grab time. Both cameras now log their capture backend, FOURCC and fps when opened. Added 15 tests that use a fake capture to count calls, and `src/tools/perf/cam_decode_bench.py`.

**Results**

These are laptop numbers for 300 synthetic 1280x800 MJPEG frames at 30 fps with a 10 Hz cap. The V4L2 model (raw packets plus `imdecode`) dropped from 2.12 to 0.71 ms of CPU per frame, 3.0x less. The FFmpeg file backend decodes inside `grab()`, so it saved only 1.5x. The full suite went from 992 to 1007 passing tests and kept the same 4 failures and 8 URDF errors. The change has not been deployed or tested on the robot. The saving needs the V4L2 backend (check the open log line) and applies only when no GUI is connected, because `broadcast_loop` requests a frame on every cycle while a client is connected.

## 2026-11-26 — Server event-loop performance prototypes

**Problem**

The parked AGX Orin journal captured a 150 ms stall during the OLED network lookup and a 220 ms stall while the standalone test scanner started a thread. The server also checks the CBF override file on every motion command.

**Potential solution**

Skip network lookups for an absent OLED, move connected-display lookups to the executor, reuse one process scanner thread, and cache CBF override checks for one second.

**Work done**

Added three independent, default-off flags on `t3/server-perf-prototypes`. `X3_OLED_GUARD=1` skips absent-display updates and runs the two network commands off the loop for a connected display. `X3_PSUTIL_SCAN_THREAD=1` starts the daemon at startup and keeps the same process matching. `X3_CBF_FLAG_CACHE=1` caches override creation and removal for up to one second.

**Results**

The full laptop suite went from 992 to 1,000 passing tests with the same four failures and eight URDF errors. On the i9-14900HX, median OLED first-turn time fell from 1,526 to 14 µs unplugged and from 1,492 to 41 µs connected. The due standalone check fell from 212 to 0.64 µs, and the warm CBF override check fell from 0.803 to 0.084 µs per call. Run `python3 src/tools/perf/server_loop_bench.py` to repeat the isolated measurements. Robot checks are pending.

---

## 2026-11-26 — Livox point cloud processing prototype

**Problem**

The parked AGX Orin profile put 21% of samples in the PointCloud2 data setter and 15% in first-point-per-cell selection. The Livox node used about 40% of one core.

**Potential solution**

Send a byte array through Humble's typed setter and use a stable NumPy sort to pick the original first point in each voxel.

**Work done**

Added `X3_LIVOX_FAST_CLOUD=1` on `overnight/perf-proto`. The fast path handles display, obstacle, and person-candidate payloads and preserves voxel output order. The laptop benchmark uses 20,000-point clouds at 10 Hz and the installed Humble message type.

**Results**

Laptop medians were 6,824 to 13 µs for payload creation and assignment, 9,027 to 2,561 µs for single-grid voxelization, and 15,856 to 2,940 µs for display voxelization plus payload assignment. ROS-sourced focused tests passed 48 checks, including byte parity and browser decoding. The standard full suite retained the same four failures and eight URDF errors and increased from 985 to 992 passing tests. The profile suggests a saving of roughly 0.12 core at the sampled load, pending Jetson measurement.

---

## 2026-11-26 — Server OpenBLAS thread limit prototype

**Problem**

The parked AGX Orin server profile showed 11 OpenBLAS workers using roughly 3.6 cores.

**Potential solution**

Cap the pool before NumPy loads and preserve any explicit OpenBLAS or OpenMP limits.

**Work done**

Added `X3_BLAS_THREADS` and a commented systemd setting on `overnight/perf-proto`. The benchmark sets the environment in fresh processes and measures process CPU and call latency under a periodic NumPy workload.

**Results**

On the i9-14900HX laptop with OpenBLAS 0.3.29, small calls used 0.96% of a core with the default pool and 1.24% with one thread. Adding a 512 × 512 multiply at 10 Hz reproduced spin, taking 30.27 cores with the default pool and 0.055 cores with one thread. Four startup tests passed. Robot deployment and measurement are pending.

---

## 2026-11-26 — Reality view: furniture models hold still

**Problem:** Live in the apartment the chair/table models kept rotating, or appeared and disappeared. Causes: the ~78 cm square dining table's "length" side flipped with noise (90 degree turns); every new fit moved confirmed furniture 25% toward it; an off-centre fit started a duplicate, and the most recently seen duplicate was drawn, so they swapped.

**Work done:** Near-square tables fold heading by 90 degrees (L/D swapped to match). Confirmed furniture: position/size gain 0.05 per cloud, heading fixed; it only re-heads after 20 consecutive fits > 25 degrees off (really turned). Heading at confirmation is the median of the candidate fits. Round tops never rotate. Fits overlapping confirmed furniture update it instead of starting a duplicate; among overlapping copies the established one is drawn. Camera-labelled tracks get the same heading lock.

**Results:** New 15 s noise test (30% dropout, 2 cm jitter, robot turning +-17 degrees): heading wander before/after by track = 42 -> 0 deg and 91 -> 0 (tables; which is the dining table was not recorded, the 91 one is probably the round one), 59 -> 0 (chair); same ids throughout after the change (not measured before). The real-turn check is loose: it accepts 40 or 50 degrees. A 40 degree real turn is still followed. All reality checks pass. Live check pending.

---

## 2026-11-26 — Reality view: furniture sized to the apartment tape measurements

**Problem:** Measured in the apartment (user tape): dining table 76 x 76 x 76 cm square, round coffee table 81 cm across, 46 cm tall. The robot reported the dining table as 98 x 64 x 72 and missed the coffee table. Causes: tables had to be >= 82 cm long (the 76 cm table only passed when a pushed-in chair stretched it); sizes came from 12 cm grid cells; a seat-height surface without a backrest was discarded; a tabletop overhanging a pushed-in seat counted as its backrest.

**Work done:** Table minimum length 60 cm. Table and chair extents from the surface points (2-98 percentile) instead of grid cells. Tabletop cells with vertical structure above them (a backrest) are excluded. A backrest must span >= 12 cm of height. Seat-height, backless, table-sized surfaces become low tables. Round tops (no points in the box corners) are flagged and drawn as a round top on a pedestal; the flag is kept in the session memory (server keeps `round` after the next restart).

**Results:** New `tests/web/reality_apartment_furniture_check.cjs` built from the measurements: dining 78 x 78 x 74 cm, coffee 75 x 75 x 46 cm round, chair seat 46 cm; all reality checks pass. The old furniture fixture's single-point backrest got a second point at 62 cm so it is vertical. Live check pending.

---

## 2026-11-26 — Reality view: stop lidar furniture flicker

**Problem:** With detection off, furniture models briefly appeared then disappeared (map newApartment1 loaded). Unconfirmed lidar candidates were drawn after 4 hits and dropped after a 1.6 s gap, which also reset them before the 3 s promotion.

**Work done:** Candidates are no longer drawn; they survive 4 s gaps and are drawn only once promoted. Server copy at the time held 4 camera-labelled objects (chair, couch, 2 plants) at minimum clamp sizes and no colour models.

**Results:** New intermittent-sighting case (1.5 s on/off bursts) promotes with nothing drawn early; all reality checks pass. Live check pending.

---

## 2026-11-26 — Reality view: lidar-only furniture becomes landmarks

**Problem:** No furniture models appeared live. The OAK on-device YOLO reported nothing in 20 s of live data (threshold 0.5) and the host YOLO only "bottle"/"refrigerator" at 0.3: from 0.21 m the camera mostly sees legs.

**Potential solution:** Do not require a camera label for chairs and tables; the Livox already finds seats and table tops.

**Work done:** A lidar-only surface track seen in >= 10 clouds over >= 3 s is promoted to a landmark (`lidarOnly`), so it is kept in the session memory, hides its voxels, and gets the OAK colour model. It keeps updating from later surface fits.

**Results:** New case in `tests/web/reality_furniture_check.cjs` (promoted after 3 s, not before, held 25 s unseen on a map); all reality checks pass. Not yet seen live. The scene "vibration" with detection on is still open.

---

## 2026-11-26 — Reality view: look-alike furniture from OAK color points (Codex)

**Problem:** Furniture showed as generic stand-ins even though the OAK sees the real objects.

**Potential solution:** Fuse OAK colored points inside each confirmed landmark's box into an object-local voxel model and show it once seen from enough sides.

**Work done:** `reality-lookalike.js` (2.5 cm object-frame grid, running colour, 4000-voxel cap, floor and people masked, 8 view sectors, viewpoint proposals for missing sectors, not wired to Nav2). Models ride the session landmark messages; `_clean_landmarks` validates them (<= 37 KB each). Built by Codex gpt-6.2-astra on `t3/reality-lookalike-models` (d60e20a), reviewed and fast-forwarded here.

**Results:** Five `tests/web/reality_*.cjs` checks and `tests/web/reality_cleaner_check.py` pass; ~1.1 ms/frame median for 5 objects on the laptop. Shown after 64 repeat-seen voxels from >= 2 sectors. Not yet seen live.

---

## 2026-11-26 — Reality view: occupancy-map wall overlay removed

**Problem:** The saved-map wall overlay drew every occupied map pixel row as an extruded box, giving thick stair-stepped walls that did not match the live scan (screenshot, apartment).

**Potential solution:** Remove it; walls come from the lidar wall planes (WallHistory) instead.

**Work done:** Deleted the map-wall mesh, its voxel filter (`isKnownWall`) and the "Use occupancy map instead of lidar wall planes" checkbox. The map is still used for the map-frame furniture memory and the cabinet.

**Results:** The four `tests/web/reality_*.cjs` checks pass (map-wall asserts dropped). Pulled on the robot; needs a browser refresh.

---

## 2026-11-25 — Reality view: session furniture memory

**Problem:** Furniture in the Reality view was forgotten on a page refresh, and there was no way to compare its measured size with the real object.

**Potential solution:** Keep confirmed furniture per loaded map on the server until it stops, and add a readout of the measured dimensions.

**Work done:** `Tracker.exportLandmarks/importLandmarks` in `reality-structure.js`; the browser sends confirmed camera-labelled objects every 2 s (`reality_landmarks_put`) and asks for the room's copy when a map is loaded (`reality_landmarks_get`); the server holds them in memory (`_REALITY_LANDMARKS`). A "Show furniture measurements" button lists kind, map position, heading and L/D/H/seat in cm. This builds on the uncommitted 2026-11-24 work (measured chair seat/back, map-frame tracks, evidence-based removal).

**Results:** `tests/web/reality_landmarks_check.cjs` passes (round trip, held 60 s out of view, unmapped 3 s expiry kept, cleared when the lidar sees through a moved chair); the other three reality checks still pass. Not yet tested live; needs an x3_server restart for the server messages.

---

## 2026-11-26 — Costmap cells left by a passer-by

**Problem:** With Nav2 running and the robot parked, the cells where someone walked took about 10 s to clear. Where they paused, the cells stayed 10–15 s. `/people/obstacles` never published.

**Potential solution:**
- Let the Livox low band clear its own marks.
- Make the low-band memory forget a person's shoes once their legs have gone.
- Draw lidar person tracks in the people costmap layer.
- Publish that layer while parked.

**Work done:**
- a528b26: `livox_low` now clears in both costmaps, from `livox_frame`. `/people/obstacles` also publishes on a 10 Hz timer when no drive command has published it recently.
- ff6e852: new `obstacle_memory.ObstacleMemory` in livox_scan_node. When a 15 cm cell that held points at 0.2 m or higher has been in view and unhit for 1 s, together with its neighbours, the hidden low voxels within 0.2 m of it are forgotten. `obstacle_tall_m:=0` restores the old rule.
- ff6e852: confirmed lidar tracks join the people costmap layer only (`X3_LIDAR_PEOPLE_COSTMAP`). Before this, person memory took people from the camera estimator alone, and the primary camera is the side one.

**Results:**

Replay of old versus new memory (`src/tools/lidar/obstacle_memory_replay.py`):
- On the three empty lab runs, 100%, 100% and 96% of remembered cells were kept.
- On four runs with people, lingering went down by 25–72%.

Live walk-bys while parked (`artifacts/costmap-clear-2026-11-26`):

| | walkby-r1, before | walkby-r2, after |
|---|---|---|
| Livox cells 1–2 m out lasting > 5 s | 37 | 1 |
| Longest-lasting cell | 64 s | 20 s |
| `/people/obstacles` messages | 0 | 995 (disks followed the walker) |

- The headphone case stayed in the costmap after the clearing change. It hasn't been re-checked since the memory change.
- The costmap itself wasn't recorded in r2, because Nav2 wasn't running.

---

## 2026-11-24 — Synthetic crowd checks before the live re-test

**Problem:** The crowd left before the head-peak split and track seeds could be tested live. Track seeds could also keep a track alive on furniture after the person leaves.

**Potential solution:** Insert synthetic people into real empty lab frames with `synthetic_people.py`, then compare each change on and off on identical scenes.

**Work done:** Added `src/tools/perception/crowd_synth_check.py`:
- `split` scores `extract` with the peak split off and on. Scenes are tight groups (2–4 people, 0.35–1 m apart), people 0.25–0.45 m from the real lab benches, and people beside synthetic desks or shelves.
- `linger` runs the live chain frame by frame: extract, then seeds, then `seeded_candidates`, then `merge_seeded`, then the tracker. A person stands at a desk for 8 s in view of the camera, then walks away at 1 m/s. The camera loses them at once, and 4 s later they vanish.

Backgrounds were the empty-r1 run from 11-20 and the seeded-empty-r1 and seededlive-empty-r1 runs from 11-22.

**Results:**

Synthetic people are about 40% sparser than real ones, so only the on-versus-off differences count.

Split, 2533 people:

| Scene | Found, split off | Found, split on |
|---|---|---|
| Tight groups | 51% | 67% |
| Tight groups, nearest person < 0.6 m | 34% | 56% |
| Real-bench people | 57% | 59% |
| Synthetic desk | 82% | 83% |

- No person that was found with the split off was lost with it on.
- Empty frames gained 0.43 candidates per frame (9.43 → 9.86).

Linger, 115 episodes:

| Track seeds | A track stays on the vacated spot | A track outlives the person by > 2 s |
|---|---|---|
| Off | 0 episodes | 14 |
| On (as deployed) | 2/60 at real benches, ~29 s each | 54 |
| On only if the camera saw the track within 3 s | 0 episodes | 22 |

With seeds on, the extra tracks lock onto clutter at the last place the person was seen. Vanishing mid-room is harsher than leaving through a door.

Replayed on the real bags, the 3 s gate keeps the gains on crowd-r2 and r4, and on crowd-r3 losses go 3 → 5. On the 11-22 desk run, losses go 0 → 2 and ids go 1 → 2.

The gate is **not deployed**; that decision is pending. Tomorrow's Part D check ("track ends within 30 s of the person leaving the desk") is the live test of this.

---

## 2026-11-24 — Crowd tracking: head-peak split on, lidar tracks seed their own body

- **Problem:** crowd-r3 lost tracked people 17 times in 2 min. At every "cluster gone"
  loss the person was still in the raw Livox cloud (400-530 points at 1.7 m, top 1.7 m):
  standing against the desks they joined one 7-9 m component that `extract` rejects, and
  close-standing groups formed blobs the default path does not split (`peaks` was off).
- **Work done:** `livox_scan_node` param `person_peaks` (default True) turns on
  `_peak_split`. `server_x3` adds confirmed lidar tracks (predicted to now, not within
  0.5 m of a camera seed) to `/c3/person_seeds` (`X3_TRACK_SEEDS`, default on with the
  seeded tracker), so `seeded_candidates` cuts each tracked body out of a merged cluster.
- **Results (offline, regenerated candidates, live-like replay):** lidar losses / ids,
  base -> peaks+track seeds: crowd-r2 11/14 -> 3/6, crowd-r3 17/12 -> 3/9, crowd-r1 2/8 ->
  1/7, crowd-r4 0/7 unchanged, 11-22 desk 3/2 -> 0/1, 11-22 walk 11/7 -> 3/6. Empty runs
  (11-20 lab, 11-22 lab, 11-23 yard): 0 tracks in every arm. Cost +0.3 ms peaks, ~1.2 ms
  for 6 seeds per frame. Risk: a track can now hold onto furniture until the 30 s camera
  hold ends it; not yet tested live.

## 2026-11-24 — Recorder summary replays the tracker the way the robot runs it

- **Problem:** `lidar_person_replay.py` (printed after every `record_person_lidar.sh` run)
  fed the tracker only the ordinary candidates, so crowd runs looked far worse than live.
- **Work done:** by default it now adds the seeded and side-camera rows, the side anchors,
  and ray snapping from the bag's /odom, as x3_server does; `--base` keeps the old arm. The
  header prints which inputs were used and both holds (3 s young / 30 s established).
- **Results:** crowd-r1..r4 lidar ids replay 8/13/13/8 vs live 7/13/14/7 (old summary
  6/6/12/4). 63 related tests pass.

## 2026-11-24 — Lab crowd runs; rear OAK pitch corrected

- **Problem:** four lab crowd recordings (crowd-r1..r4, 2–4 people standing close). The
  recorder summary showed lidar losses (r2 28 births) and rear-camera rays matching a lidar
  body only 0.2–81%, worse with distance.
- **Potential solution:** replay with the seeded candidates the robot uses live; compare
  rear rays' foot depression against the Livox clusters on the same bearing.
- **Work done:** replays (`seeded_tracker_replay.py`): with seeded candidates r2 births
  28 -> 8, camera-seen people with a track on them 90 -> 99.8% (r3 74 -> 88%, r4 98 -> 99.4%);
  the summary script ignores seeded rows and understated tracking. Rear bearings were within
  ~1° of the lidar, but feet sat a steady 4.7° low in all runs: the IMU-derived rear pitch
  (-1.84°) is wrong. Swept pitch/yaw offline with the recorded boxes; set the URDF rear
  pitch to -5.84° (nose up) and yaw +1.0° (`oak_rear_yaw_trim`).
- **Results:** rear rays with a lidar body found r1 81 -> 97%, r2 27 -> 79%, r3 36 -> 99%,
  r4 0.2 -> 99.7%; wrong picks 0% before and after. Interim: a Livox solve for the rear
  camera goes on the next lab list. r3 losses remain (people hiding each other from the lidar).

## 2026-11-24 — Reality view: merge stacked wall panels, reject blob lines

- **Problem:** live run: 2–3 parallel panels 20–40 cm apart for one wall; a panel cutting
  diagonally through a dense furniture area.
- **Work done:** parallel panels within 5°, 40 cm offset and 30 cm end gap merge into one;
  a panel needs a mostly empty strip (<= 50% tall columns, 25–55 cm out) on at least one
  side, so lines inside dense blobs drop; off-grid lines dropped entirely; the square grid
  is seeded from the strongest single wall and refined from walls within 8° (one clutter
  line had tilted every wall 3–8°).
- **Results:** synthetic thick wall + dense tall blob, 60 seeds: one panel for the thick
  wall 60/60 (was 5/30), no panel inside the blob 57/60, worst tilt 1.5° (was 10°); rotated
  apartment 5.0 panels/room, worst 1.0°; chair room 30/30. Not yet re-checked live.

## 2026-11-24 — Reality view: wall panel fixes (diagonals, height)

- **Problem:** live apartment run showed diagonal panels cutting across rooms and 2 m
  near-opaque panels hiding the interior.
- **Work done:** panels must be >= 55% filled with columns along their length (sparse
  RANSAC lines through clutter rejected); walls snap to the room's dominant square grid
  within 15° (off-grid walls kept only if >= 80% filled and >= 1.2 m); minimum panel 4
  columns / 0.6 m; panels capped at 1.0 m and fade 85% -> 45% opacity toward the top.
- **Results:** synthetic rotated apartment with 25 tall clutter columns, 29 seeds: off-grid
  panels 4 (worst 42°) -> 0 (worst 0.8°), ~5.1 panels per 5-wall room; chair room 30/30.
  Not yet re-checked live.

## 2026-11-24 — Reality view: wall panels + furniture stand-ins from live data

- **Problem:** map walls did not match the live scan; the live Livox voxels look better.
- **Work done:** `src/web/reality-structure.js` (pure, node-testable). Wall panels: RANSAC
  lines (seen from above) over 20 cm voxel columns topping out >= 1.2 m, column position =
  mean of its cells, split at 45 cm gaps, drawn as flat panels with a lit top edge.
  Furniture: an OAK spatial detection (chair/couch/tv/table/bed/plant, conf >= 0.5) seeds a
  connected cluster of object-height columns (>= 2 cells each); PCA + 5–95th-percentile
  extents give box, heading and height (clamped per class); held 3 s in odom, shown after
  2 hits; drawn as procedural low-poly models facing the robot. Voxels explained by a panel
  or a model are hidden; the rest stay as voxels. Toggle "Reality: wall panels + furniture
  models" (on). Saved-map walls are now an opt-in localization-check overlay; floor no
  longer turns white in Reality view.
- **Results:** synthetic L-room + chair with noise: 2 walls and chair within 12 cm, size
  <= 0.62 m, in 60/60 trials (was 20/60 before singleton-column and percentile fixes);
  odom hold keeps the chair in place after a 90° turn + move; ~1.4 ms per 3.8k cells.
  Headless render looks right. Not yet seen on live data.

## 2026-11-24 — Reality view: walls from the map

- **Work done:** with a map loaded and a map pose, Reality view extrudes occupied cells into
  0.5 m dark walls with a cyan top edge (row runs merged into one box each; cells with < 2
  occupied neighbours not drawn). The /scan wall panels hide while map walls show, and in
  clean-voxel mode live voxels within 10 cm of a map wall are dropped, so the voxels left are
  what the map does not explain (furniture, people, clutter). Sub-toggle "Reality: walls
  from the map", on by default. Raw-points mode is not filtered.
- **Results:** headless render on `apartment3_test`: all 891 drawn wall boxes test as map
  walls in the voxel filter, and 34/34 occupied cells transformed independently in Python
  land on walls. Not yet seen live; alignment depends on AMCL/SLAM being converged.

## 2026-11-24 — Reality view: intent trails + mannequins

- **Work done:** each moving person (> 0.15 m/s) gets a 2 s predicted floor trail (constant
  velocity from the avatar's track; widens 0.22 to 0.55 m, fades, ring at the predicted
  spot). Amber, red if the prediction passes within 0.6 m of the robot. Soft cyan halo under
  every person. Avatars restyle to light-grey mannequins (`X3Humanoid.setStyle`, smoother
  16-segment geometry in both modes); the red velocity arrow and ghost hide in Reality view.
  `reality-mode.js` takes an optional `path` per person so GRU predictions can replace
  constant velocity once the server sends them (today they only go to the shadow log).
- **Results:** headless-Chrome render with synthetic people looks right; not yet seen live.

## 2026-11-24 — Surroundings "Reality view" prototype (FSD-style)

- **Problem:** wanted a Tesla FSD-style visualization from data the GUI already gets.
- **Work done:** `src/web/reality-mode.js` + a "Reality view" checkbox under Surroundings →
  Layers & metrics (off by default). Dark theme (walls/voxels tinted, keeps height colour);
  Nav2 global plan as a glowing ribbon with chevrons flowing to a goal light pillar
  (`state.nav.path` moved into the robot frame through `robot_pose_map`); CBF shield ring
  around the robot from `readout.cbf` (cyan clear, amber pulse limiting, red blind, grey hold).
  Display only.
- **Results:** shaders compile and render in headless Chrome with a synthetic path; not yet
  viewed on the live robot, so the path-to-robot-frame transform is unchecked against real
  Nav2 output. Not deployed.

## 2026-11-24 — Left camera recalibrated for the new lens

- 35 checkerboard views (`~/calib/left_views_newlens` on the robot). The tool's all-views fit
  was 1.61 px: 5 views at 2.8–5.2 px each (board cut off at the frame edge), the other 30
  at <= 0.25 px. Without those 5: **0.13 px**, fx 891 (old lens ~1120), cx 691, cy 381;
  horizontal field ~87° (-47.5° to +39.7° at mid-height), was ~60° (800b510).
- Gap: the board never reached the far left 185 px of the image (beyond -34°), so
  distortion there is extrapolated.
- Deployed; x3_server restarted. Alignment checked live (apartment, `left-check-r1`): left
  ray vs the person's confirmed lidar track, centre of the image -0.35° (median of 134),
  front-left at 2.4 m 64.5° vs 63.5° (~1°). Larger offsets only with the person <= 1.4 m and
  the box cut off by the image edge (the box centre moves inward), not a calibration error.
  No mount-angle correction needed.

## 2026-11-23 (night) — GUI: right camera at full resolution; robot boots in HQ

- The GUI was in the boot-default `low` profile (JPEG quality 70, primary 384x240). The
  right Arducam captures 1280x800. `high` now sends it at the native 800 px (was 480), and
  `X3_STREAM_PROFILE=high` in the robot's override makes HQ the boot profile (c7af367).
  The HQ Stream toggle still switches back to `low` live. Deployed; not yet looked at in the GUI.
- Left camera: new lens fitted. Its fisheye intrinsics (`config/left_u20cam_intrinsics.json`,
  11-21, old lens) are now wrong until it is recalibrated.

## 2026-11-23 (night) — Lidar person tracks into the CBF: simulated on the courtyard runs

- New `src/tools/nav/lidar_cbf_sim.py`: a simulated robot (0.1 s delay, 1 m/s² limit, X3 v2
  live CBF tuning) driven through the recorded courtyard world, with three arms: scan only,
  + front camera people (today), + lidar tracks (`X3_LIDAR_PERSONS_CBF=1` path: to_local ->
  cbf_estimates -> PersonMemory -> mover gate). 34 pushes: whenever a person is within 2.5 m,
  the robot is asked to drive at them at 0.3 m/s for 4 s, from any direction.
- Geometry gate: replayed tracks sit on the walker's lidar returns (median 6–9 cm).
  Harness constants updated for v2 inside the new tool only (orca_cbf_compare.py keeps the
  old X3 values for its October bags).
- Results (scan / camera / cam+lidar): median min clearance 0.57 / 0.69 / **0.72 m**; time
  under 0.5 m **15.9 / 12.9 / 5.8 s**. Front pushes: lidar adds nothing (camera already
  there). Side and rear pushes: e.g. 0.12 -> 0.31, 0.26 -> 0.64, 0.25 -> 0.70, 0.17 -> 0.39 m;
  reaction starts at ~1.2–1.3 m instead of ~0.25 m (the scan gate).
- Parked robot (zero request): empty run 0 m in every arm; walk-by 0.26 -> 1.16 m total,
  all real walkers heading at it at ~1 m/s within 1.6 m, two from behind. One duplicate
  (camera + lidar, 0.59 m apart, just outside the 0.5 m dedupe) doubled one push.
- Head-on 1 m/s walkers still reach ~0 clearance in all three arms (walker paths are
  replayed, they don't react to the simulated robot). Feed NOT enabled on the robot.

## 2026-11-23 (night) — eno1 UDP offload fix made persistent

- `deploy/systemd/x3_eno1_offload.service` (oneshot, bound to the eno1 device) runs
  `ethtool -K eno1 tx-udp-segmentation off` at boot; added to `install_service.sh`.
- Installed and enabled on the robot. Tested by turning the offload back on and restarting
  the unit: it went off again. Not yet checked across a real power-off.

## 2026-11-23 (night) — No duplicate tracks from a camera id a track already owns

- Pattern (replay of all 24 recorded tracker runs): a front-camera (C3) id already on a
  live track also landed ~0.9–1.1 m away on a second cluster and started a new track there,
  over and over. Worst: the 11-22 live desk run, C3 id 8/9 on L4 -> 45+ extra births.
- Fix (1a33b96): an anchor whose camera id belongs to a live track within 1.5 m
  (`OWNED_BIRTH_M`) starts no track; a different id still can.
- Replay: desk 67 -> 5 births, 10 -> 2 confirmed ids, coverage 86% unchanged; lab walk
  9 -> 6 ids; the other 22 runs (empty runs included) unchanged. Deployed; live test pending.
- Courtyard runs with bags copied to the laptop (`artifacts/person-lidar-2026-11-23/`, 2.3 GB).
  The copy ran at ~200 KB/s until `ethtool -K eno1 tx-udp-segmentation off`: the offload
  was back on after the overnight power-off (still not persistent).

## 2026-11-23 (courtyard) — Person ids survive walking out of camera range

- Five courtyard runs (`artifacts/person-lidar-2026-11-23/yard-*`): empty, walk-by, circle,
  stand at 2/4 m, start-stop. Live: 0 false tracks on the empty run; one id held 97 s round
  every camera on the circle. But every id ended at **4.4–5.5 m**: no camera reported the
  person there while the Livox still saw a steady ~100-point, 1.4 m cluster, so the 3 s
  lidar-only hold dropped them and they came back as a new id.
- Fix (bbdc01e): a track with >= 10 lidar matches made while a camera saw it now holds
  up to **30 s** without a camera (`LONG_HOLD_S`); younger tracks keep the 3 s cap.
- Replay (matches the live tracker exactly at the old setting): ids 5/3/2/4 -> **1/1/1/1**,
  confirmed coverage 76–87% -> 97–100%, empty run still 0. Older lab runs: unchanged except
  the live desk run (11 -> 10 ids). Deployed and running; not yet re-tested live.

## 2026-11-23 (evening, lab) — GUI lag: Tailscale robot→laptop throttled by eno1 UDP segmentation offload

**Problem.** In the lab the GUI lagged: every camera feed arrived at ~1.4 fps (low profile) while telemetry kept ~15 Hz. The question was whether the Slate's USB power was the cause.

**Potential solution.** Measure each hop separately rather than swapping hardware.

**Work done.**
- Laptop on Slate 5 GHz (-53 dBm, 720 Mb/s PHY), ping to the robot 3–4 ms, no loss. Robot not CPU-starved (py-spy: GIL ~43% held, executor threads idle).
- Bulk transfer robot→laptop: plain LAN (192.168.1.50) **227 Mb/s**, raw UDP 73.5 Mb/s with zero loss, but over Tailscale (`orin`, direct path 192.168.1.50:41641) only **2–4 Mb/s**. Laptop→robot over Tailscale was 190 Mb/s. Restarting `tailscaled` on the robot did not help.
- The Orin's `eno1` had `tx-udp-segmentation: on`, and Tailscale sends WireGuard with UDP GSO. Ran `ethtool -K eno1 tx-udp-segmentation off` (runtime only).

**Results.**
- Robot→laptop over Tailscale 2–4 → **152 Mb/s**; GUI feeds 1.4 → 14–16 fps on all four cameras; Livox unaffected (`/scan` 9.6 Hz, `/imu/data` 202 Hz).
- Not the router's power: the Slate carried 227 Mb/s TCP and lossless UDP throughout.
- Why it worked the night before with the same setting is unexplained.
- The fix is **not persistent** yet (lost on reboot).

## 2026-11-23 — Surroundings view: avatars for people the front camera can't see

**Problem.** Surroundings avatars came only from the front camera's C3 tracks, so a person behind or beside the robot showed only as a ring.

**Work done.** `avatarEntries` (scene-view.js) now adds a default-pose avatar for every confirmed lidar person track with no front avatar within 0.7 m (5f5a0c7).

**Results.** User test: the avatar followed the user all the way round the robot. Some ghost detections around the front camera while walking round it. These are probably the same front-C3 duplicate tracks noted below, but that's not checked. Left for now.

## 2026-11-23 — Rear OAK joins the lidar person tracker (X3_REAR_PERSONS)

**Problem.** Only the front, left and right cameras fed the tracker; a person behind the robot had no camera anchor.

**Potential solution.** Reuse the side-camera path: a person box on the GPU becomes a ray, and livox_scan_node finds the body along it.

**Work done.**
- `_rear_preview` adds a 1280x720 output. `side_person_loop` runs the same TensorRT yolo26n on it as role `rear`, so anchors are named `rear:<n>`.
- `side_person_rays` gained a pinhole/rational lens path. `config/oak_rear_rgb_intrinsics.json` holds the EEPROM values with fx/fy ×0.958, which matches today's TV solve at 1080p (1094.4 vs 1094.6).
- livox_scan_node listens on `/side/rear/person_rays`. Enabled on the robot with `X3_REAR_PERSONS=1` (f3a7ddf).
- **First live test:** the rear found the user (279 boxes per 60 s, 16 ms per detect), but the search window ended at 1.7 m for a person at 2 m. The rear camera frame had sagged about 10° up from loose mounting screws. The user re-tightened it back to about 2°.
- **Ray age 0.3 → 0.6 s** (c684cc0). The rear detects at about 3.3 Hz and the Livox runs at 10 Hz, so some lidar frames had no ray. A body found only through a ray then crossed the 0.4 s lidar gap and was reborn.

**Results.**
- **Crouched beside a table at 2 m:**
  - Before the ray-age change: a track was present in 51% of frames, with 5 ids in 20 s.
  - After: present in 94%, but still 4 ids in 30 s. The cluster is probably mixing with the furniture. Open.
- **Standing, then walking behind → left side → front → back to rear (75 s):** a track was present in 85% of frames, and one id (L24) held 64 s through rear, left, front and rear again. Its camera ids were `rear:1/3/4/5`, `left:1/2` and front C3 `0/1`.
- **Leftovers:** five 1–4 s duplicate tracks while L24 was lidar-held near the front. Front C3 anchors started their own track instead of joining L24. That's the next thing to fix: check for an existing track before a birth.

## 2026-11-23 — Slate AX router on the robot; GUI "HQ Stream" profile

**Problem.** GUI streams were sized for the school's congested WiFi 4 (15 fps, JPEG 70, small frames, 12000-point Surroundings cloud). The new GL.iNet Slate AX now carries the laptop–robot traffic locally.

**Potential solution.** Put the Orin and the Livox on the Slate's LAN ports, then add a live switch between the old settings and a high-quality profile for the local link.

**Work done.**
- Slate LAN set to 192.168.1.1/24, DHCP .200–.250; Orin `eno1` (static .50) in LAN1, Livox (.192) in LAN2, WAN empty; Slate repeats the school WiFi. Orin network config unchanged (its internet stays on UCR-SECURE). Powered from the USB hub for now; that port is limited to 1.5 A, so a dedicated 5.1 V buck is planned.
- Checked: Livox ping ~2 ms, `/scan` 10 Hz, `/imu/data` 200 Hz. The laptop on the Slate WiFi reaches `orin` over Tailscale *direct* via 192.168.1.50, at 322 Mb/s (SSH bulk transfer).
- 27418c1, 171773b: `--stream-profile low|high` and a GUI **HQ Stream** toggle (server-global, synced through the readout). 'high' = 30 fps, JPEG 85, 480p primary camera, 960x600 rear OAK, 24000-point Surroundings (`livox_scan_node` `display_cap` is now a live parameter). The net-tile thresholds follow the profile. New `src/tools/viewers/stream_bench.py` measures per-camera fps, frame size and Mb/s at the client.

**Results** (30 s each, laptop on Slate WiFi, same scene):

| | low (old) | high |
|---|---|---|
| Total WebSocket | 7.7 Mb/s | 23.4 Mb/s |
| front OAK 640x400 | 15.3 fps, 26 KB | 21.4 fps, 43 KB |
| rear OAK | 480x300, 14.2 fps | 960x600, 24.9 fps |
| left 640x400 | 15.6 fps | 29.1 fps |
| right (primary) | 384x240, 16.2 fps | 768x480, 14.2 fps |
| frame gap p95 | 105–122 ms | 76–112 ms |
| Surroundings points | 12000 (capped) | ~15300 (uncapped scene) |
| x3_server CPU | ~484–516% | ~520–550% |

- Gains: 3x bandwidth for sharper, larger frames; left camera now at its full 30 fps; rear at 4x the pixels; Surroundings no longer truncated (~28% more points).
- Costs: ~+0.4 cores on `x3_server`; still only 7% of the measured link capacity.
- Not reaching 30 fps: front OAK (~21, the driver delivers ~27–28) and right (~14, limited by the primary camera loop). Still open.
- Bugs found and fixed while testing: the first cap change after a restart was dropped (the parameter service wasn't discovered yet; it now retries for 15 s), and a 20 ms poll held 'high' to 20–24 fps.
- Default stays `low`: on school WiFi the old limits still apply. Switching profile reopens the rear OAK (~2 s USB re-enumeration). If `livox_scan_node` restarts, the cap falls back to 12000 until the toggle is flipped again.

## 2026-11-23 — Rear OAK stereo recalibrated on the 55" TV

**Problem.** The rear OAK-D Pro W (14442C103181D7D600) gave wrong stereo depth.

**Potential solution.** Recalibrate it against a ChArUco board shown full-screen on the apartment TV, without the Luxonis `calibrate.py` (which needs depthai v2 and a desktop).

**Work done.**
- The board was 11x8 squares, DICT_4X4_1000, marker 0.75 of the square, square 7.5 cm (caliper).
- Captured 40 synced left/right/RGB views with `src/tools/calibration/oak_tv_charuco_capture.py`.
- Solved with `oak_tv_charuco_solve.py` and flashed with `oak_tv_charuco_flash.py --stereo-only`.
- Backups of the user and factory EEPROM are in `~jetson/calib_backup/` and `artifacts/rear-oak-tv-calib-2026-11-23/`. Restore with `--restore`.

**Results.**
- **Old calibration:** triangulating the board with it made each 7.5 cm square 8.72 cm, so depth read about 16% far.
- **Cause:** the stored left→right yaw was 0.46° off, a disparity shift of about 4.6 px.
- **Full re-solve, not flashed:** the board covered only the image centre (radius ≤ 391 px), and the free rational lens model drifted 30–58 px from the factory one at the edges.
- **What was flashed:** the factory lens values fit the views at 0.19 px rms, so they were kept, along with the RGB calibration. Only the left→right extrinsics and rectification were replaced: baseline 7.49 cm, triangulated square 7.51 cm, rectified row error 0.16 px median.
- **Live check:** on-device StereoDepth at the board matched the board's own distance to within 1.3% (ratio 1.013, ~1 m, 219 frames).
- **2 m check:** tape 2.0 m, board distance from a single camera 1.99 m, stereo/board ratio 1.001 (only 7 frames with the board detected).
- **3 m check:** tape 3.0 m, median stereo depth over the board 3.008 m, 291 frames, p10–p90 3.008–3.015 m. The mono cameras can't read the markers at 3 m, so this was measured over a fixed box on the screen.

## 2026-11-22 — Side cameras live: seated runs, left and right

**Problem:** first live test of X3_SIDE_PERSONS: can a seated person seen only by a side camera be tracked?

**Work done:** robot parked; the user sat working at a desk on the left (`side-sit-left-r1`, 120 s), then on the right (`side-sit-right-r1`, 120 s). Analysed the recorder summary and the live tracker output (`lidar_persons.ndjson`) and checked a recorded side JPEG.

**Results:**

| run | rays | ray found a body | agrees with the track | live confirmed track | ids |
|---|---|---|---|---|---|
| left | 1172 | 98.1% | 98.1% | **100%** of 1191 frames | 1 (L1) |
| right | 1121 | 98.0% | 98.0% | **99.0%** | 1 (L2) |

- No frames had a second track.
- Off-person bearings that found a "body": 7.2% (left) and 9.8% (right).
- The JPEG shows the user seated at the desk, side-on.
- The recorder's "camera coverage 0% / births 0" summary is the front-camera (C3) offline replay and does not include side anchors; nobody was in front of the robot.
- **Next:** courtyard walks past each side, standing at taped 1/2/4 m, and an empty run for side false births.

## 2026-11-22 — Side-camera tracking merged and enabled on the robot

**Problem:** the side-camera branch had to be merged with today's id revival and set up on the AGX.

**Work done:**
- Merged `t3/side-camera-livox-tracking` (a08485c). The conflicts in the tracker stats, the log line, the tests and PROGRESS were resolved keeping both sides. 65 tests pass (tracker + all side-camera tests).
- Robot:
  - colcon-built `yahboomcar_bringup`;
  - rebuilt `yolo26n.engine` on the AGX with trtexec `--fp16` from `yolo26n.onnx`. The old engine warned "built on a different device"; it is kept as `.2026-11-20-bak`;
  - added `X3_SIDE_PERSONS=1` to the x3_server override (with `X3_SEEDED_TRACKER=1`; the CBF feed is still off);
  - restarted x3_server (which launches the bringup, i.e. the scan node) and foxglove_bridge.

**Results:**
- The new engine runs at 8.7 ms/frame with no device warning.
- The log shows `[side-persons] TensorRT detector ready` and `side-camera people ON for left, right`.
- `/side/left/person_rays` and `/side/right/person_rays` publish at ~4.8 Hz.
- `/livox/person_candidates_side` is silent with nobody beside the robot. Live recordings with people are next.

## 2026-11-22 — Lidar person tracker: revive recently ended ids

**Problem:** live walk run: 15 confirmed ids in 2 min. Most restarts came 0.2–2 s after a track ended, 0.1–1.5 m from it, often with the same C3 camera id. The C3 ids themselves also change between walks.

**Potential solution:** a birth within 4 s of a track ending takes over that track's id. It qualifies if it carries one of the old track's camera ids, or starts within 0.8 m of where the old track would be by now (velocity extrapolated ≤ 1 s).

**Work done:** `LidarPersonTracker` keeps recently ended confirmed tracks (`self.ended`). Births call `_revivable()`, and the new `stats['revived']` counter is in the server log line. Revived tracks go through the 3-hit confirmation again. Three tests (same camera id far away → same id; new camera id nearby → same id; new camera id far away → new id); 28 pass. `seeded_ray_replay.py --no-revive` gives the baseline.

**Results (replay, live config, confirmed ids):**

| run | before | after |
|---|---|---|
| live walk | 14 | 11 |
| live desk | 12 | 7 |
| shadow walk | 5 | 5 |
| empty | 0 | 0 |

- Coverage is unchanged (walk 94.4%, desk 98.0%).
- Most remaining new ids follow gaps > 4 s, with the person out of the front camera's view. Side-camera tracking (in progress on a separate branch) is the fix for those.

## 2026-11-22 — Side cameras feed the lidar person tracker (X3_SIDE_PERSONS, branch t3/side-camera-livox-tracking)

**Problem:** only the front camera (C3) can start a lidar person track. Someone beside the robot, seen only by the left or right mono camera, never becomes a track.

**Potential solution:** a side-camera person box gives a bearing but no range. Search the whole Livox ray for the nearest person-sized upper body, and use that body both as a candidate and as the camera anchor.

**Work done:**
- `person_candidates.ray_candidates()`: searches the ray from 0.4 to 6 m, or a window from the box, and takes the nearest body. A wrong pick becomes a wrong person, so it rejects structure itself:
  - the object runs at most 1 m along the ray;
  - it does not continue sideways at its depth;
  - its top is 1.0–1.95 m (lower up close, where the Livox FOV cuts the head);
  - n·s² ≥ 300;
  - its top matches the head height implied by the box top, when the box top is in the image.
- `livox_scan_node` subscribes `/side/{left,right}/person_rays` and publishes `/livox/person_candidates_side` (FIELDS + ax, ay, cam, tid, age).
- `LidarPersonTracker.update(side=...)` takes side anchors with ids `left:<n>` / `right:<n>`. They bypass the C3 packet gate, are not snapped, do not pull velocity, and are dropped within 0.5 m of a C3 anchor (two anchors on one track would block each other's confirmation).
- `side_person_rays.py` turns a box into a ray (fisheye K, D, extrinsics from /tf_static) with a coarse range window from the feet and a 2 m person-height bound, and keeps per-camera IoU ids, ready after 2 sightings.
- `server_x3` with `X3_SIDE_PERSONS=1` (default off) runs a dedicated yolo26n TensorRT detector on each side camera at 5 Hz, confidence ≥ 0.4; with no engine the feature is off.
- Recording: `side/side_rays.ndjson` plus every 5th frame as JPEG. `record_person_lidar.sh` bags the new topics.
- `side_ray_eval.py` replays recorded side rays. On older runs it casts each C3 person as a bearing-only ray instead.
- 35 new tests: ray search, config-file geometry, tracker side anchors, scan node, server wiring.

**Results** (no bag has side-camera images yet, so this is the same lidar code on the 11-22 runs, C3 people as bearing-only rays, range discarded, no box top; reference = the live confirmed track on the ray):

| run | rays | body found | agrees with track | wrong body | missed | person-free bearings that found a "body" |
|---|---|---|---|---|---|---|
| seededlive-desk | 2380 | 100% | 100% | 0% | 0% | 5.6% |
| seededlive-walk | 759 | 82.5% | 77.0% | 8.9% | 14.1% | 29.6% |
| seeded-walk | 179 | 94.4% | 96.0% | 0% | 4.0% | 9.4% |
| seeded-couch | 818 | 8.4% | (24 with a track) | | | 21.3% |
| empty runs (3) | – | – | – | – | – | 3.0–21.9% |

- The top and area rules were **fitted on these runs**. They took the person-free picks from 22–61% to 3–30% and kept 99.8% of the bodies that match a track.
- **Held out** (not used to fit):

  | run | rays | found | agree | wrong | missed | person-free picks |
  |---|---|---|---|---|---|---|
  | 11-20 lab walk-r1 / r2 | 47 / 51 | 94% / 92% | 100% / 83% | 0 / 6% | 0 / 11% | 40% / 41% |
  | 11-20 lab seated-r1 / r2 | 552 / 576 | 100% | 100% | 0 | 0 | 26% |
  | 11-20 lab empty-r1 | – | – | – | – | – | 51% |
  | 10-30 walkup-r1 / r2, circle-r1 (old chassis, people walking up close) | 350 / 347 / 159 | 100% | 100% | 0 | 0 | 46–54% |

  On-person picks hold, including close walk-ups, where the Livox FOV cuts the head. But in the lab and on the old runs, half of the person-free bearings still find something person-shaped. **The ray search is only as good as the side-camera detection that starts it.**
- Side rows are accepted one Livox frame late (0.15 s): on the live desk run ~30% of seeded rows arrived after their candidates message. Side anchors are also deduplicated among themselves.
- The walk run's wrong and missed rays are one parked track at ~3.95 m. The ray takes a body 0.8–1.3 m nearer, and it is not clear which is the walker.
- Couch-seated people are mostly not found, as with the classifier.
- Shape alone cannot reject everything: the side camera's detection (confidence 0.4, 2 sightings) and the box's range window are the rest of the protection.

**Next (robot):**
- colcon-build `yahboomcar_bringup` (scan node and person_candidates).
- Check that the AGX has `yolo26n.engine`, and that the Arducam is not held by `--webrtc-camera`.
- Run with `X3_SIDE_PERSONS=1` (plus `X3_SEEDED_TRACKER=1`) and record walks and sits on the left and right.
- Keep `X3_LIDAR_PERSONS_CBF` off with this flag until validated: a side-born track confirms itself.
- Untested anywhere: the detector loop, YOLO on these mono fisheye frames (TRTDetector stretches 640×400 to 640×640), the recorder and the eval tool's side mode.

## 2026-11-22 — Line-of-sight tracker, live lab runs (X3_SEEDED_TRACKER=1)

**Problem:** do the seeded candidates and ray association hold up live over minutes, and do they add false tracks?

**Work done:** recorded `seededlive-desk-r1` (300 s: working, leaning, turning, standing up once), `seededlive-walk-r1` (120 s: crossings at 1.5/3 m, close approach, partial occlusion, sitting at the end) and `seededlive-empty-r1` (90 s, user left at the start). Analysed the live tracker output in `lidar_persons.ndjson`.

**Results:**

| run | camera frames | confirmed track | confirmed ids | longest id |
|---|---|---|---|---|
| desk | 2665 | **98.2%** | 15 | 196 s (then 45 s, 18 s) |
| walk | 857 | **95.2%** (shadow walk earlier: 77%) | 15 | 21 s |
| empty | 14 (user leaving) | 1 frame, at t≈0 while leaving | 1 | 0 s |

- **Desk:** three ids cover ~258 of the 300 s; the other 12 lasted under 3 s. Most uncovered frames cluster at t≈18–30 s.
- **Walk:** ids churn: 15 in 2 min, longest 21 s.
- **Empty:** no false tracks after the user left.
- 29 frames per run had two confirmed tracks at once (a duplicate or a second object).
- **Next:** id continuity on walks (relink after a loss) and the short-lived extra ids; then consider X3_LIDAR_PERSONS_CBF.

## 2026-11-22 — Line-of-sight tracker: first live check at the lab desk

**Problem:** confirm live that a seated desk user keeps a lidar track with X3_SEEDED_TRACKER=1.

**Work done:** the user sat at their desk and watched the GUI Surroundings view; I checked the server log.

**Results:**
- The user reports the track is solid and has not dropped.
- Log: 9 births and 8 lidar-lost endings in the first ~70 s after the 16:27 restart (people moving around, settling in). No new births or endings after 16:28:21, so a single track has held since. 0 tracker errors.
- The CBF feed is still off. Next: longer desk/walk runs with the flag on, then consider turning on X3_LIDAR_PERSONS_CBF.

## 2026-11-22 — Line-of-sight camera association in the live tracker

**Problem:** the camera over-reads seated people by ~0.7 m, so it could not confirm desk tracks (0.55 m gate).

**Potential solution:** snap each camera anchor onto the nearest candidate along its ray before association (offline test: desk 32% → 96%).

**Work done:**
- `lidar_person_tracker.snap_to_ray()` (lateral 0.5 m, 1.2 m nearer to 0.5 m beyond). `update(..., origin=None)` uses it when an origin is given.
- `server_x3.py` passes the /odom robot XY as the origin when `X3_SEEDED_TRACKER=1`. One flag now covers seeded candidates and ray association.
- Two tests (snap window; an over-read camera confirms a track only with an origin). 25 pass. `seeded_ray_replay.py` now uses the tracker's own code.
- Deployed with `X3_SEEDED_TRACKER=1` in the x3_server override. The CBF feed stays off.

**Results (replay, confirmed track on the person's ray):**

| run | base | live config |
|---|---|---|
| desk | 20.2% | **96.1%** |
| walk | 76.8% | 81.9% |
| couch | 3.6% | 98.7% |
| both empty runs | 0 | 0 |

- Births: desk 12 (was 21 at lateral 0.35, 27 seeded-only), 6 ids.
- Live check in the lab still pending.

## 2026-11-22 — Camera↔track association along the camera ray (offline test)

**Problem:** at the desk, the camera reads the seated person ~0.7 m too far away. That is beyond the tracker's 0.55 m camera↔track gate, so seeded tracks lose their camera confirmation and restart.

**Potential solution:** move each camera anchor onto the nearest candidate along its ray (lateral < 0.35 m, from 1.2 m nearer to 0.5 m farther than the camera range) before the tracker sees it.

**Work done:** `src/tools/perception/seeded_ray_replay.py` replays a run three ways: base, +seeded, and +seeded+ray. The robot origin comes from the bag. Also fixed the import path in `seeded_tracker_replay.py`.

**Results** (confirmed track in camera frames; births):

| run | base | +seeded | +seeded+ray |
|---|---|---|---|
| desk | 21.4% (9) | 32.4% (27) | **96.3% (21)** |
| walk | 76.8% (4) | 80.2% (5) | 81.0% (5) |
| couch | 3.6% (1) | 99.0% (3) | 99.0% (3) |
| lab empty / couch empty | 0 confirmed | 0 | 0 |

- **Desk tracks are on the person:** all lie within 0.5 m of the camera ray (median 0.36 m to the side) and a median 0.64 m nearer than the camera range, which is the over-read. The "on the ray" metric in the script uses the 0.35 m cut and reports only 39%, which undercounts.
- The consistent ~0.36 m sideways offset suggests a small C3 bearing bias at the desk. Widen the lateral window to 0.5 m.
- **Still open:** the desk has 21 births / 9 ids in 90 s (id churn). Nothing is live yet. Next is to put the ray association in the tracker/server behind the same flag and test it live.

## 2026-11-22 — Seeded tracker, lab desk / walk / empty runs (replay)

**Problem:** does feeding seeded candidates into the tracker (X3_SEEDED_TRACKER) also help in the lab, and does it add false tracks?

**Work done:** recorded `seeded-desk-r1`, `seeded-walk-r1` and `seeded-empty-r1` in shadow mode. For the empty run, the user left the room at the start. Ran `seeded_tracker_replay.py` and `camera_seed_eval.py`; seeded-empty-r1 was added to EMPTY_RUNS. Output: `artifacts/person-lidar-2026-11-22/seeded_lab_eval.txt`.

**Results:**

| run | camera frames | base: track on person | seeded: track on person | births (base → seeded) |
|---|---|---|---|---|
| desk | 868 | 0.5% (21% any track) | 3.2% (32% any track) | 9 → 27 |
| walk | 237 | 68.4% | 71.3% | 4 → 5 |
| empty | 13 (user leaving) | 0 | 0 | no confirmed track |

- **Walk:** a small gain and no harm.
- **Empty:** no false tracks.
- **Desk:** the seeded search finds a body on the camera ray in 100% of instances. But in 406 of 703 it is suppressed as a duplicate of an ordinary candidate (the desk/chair cluster), and the body is a median **0.73 m** from the camera XY. That is the known camera range over-read on seated people. It is beyond the tracker's 0.55 m camera↔track gate, so the camera rarely confirms the track it found. Tracks start, lose their camera confirmation and die, which gives 27 births.
- The classifier scores 72% of the new desk rows above 0.5 (trimmed). Unlike the couch, the desk body does look like a person.
- **Next:** association has to use the camera ray, not the camera XY. Either snap each camera anchor to the body the seeded search found on its ray, or match camera to track by lateral offset from the ray plus a range window.

## 2026-11-22 — Auto-Explore stuck recovery; OAK floor threshold back to 3 cm

**Problem.** In the first lab run, 8 of 17 Auto-Explore goals ended in 30 s no-progress TIMEOUTs. With the 12 mm OAK threshold an extension cord became lethal, so the robot stalled at it and then drove over it anyway. The user is fine driving over cords; power strips should be avoided.

**Potential solution.** Put the OAK threshold back to 3 cm. Detect "commanded but not moving" early, back out, and keep the planner off that spot for a while.

**Work done.** OAK floor threshold 3 cm, +1 cm per metre beyond 1 m (0f47601). Stuck = Nav2 commanding at least 0.05 m/s or 0.25 rad/s for 4 s while the SLAM map pose moves less than 4 cm and turns less than 0.15 rad. Recovery cancels the goal, backs out about 0.3 m opposite the commanded direction through the CBF motion queue, and drops a 0.15 m disc 0.42 m ahead on `/explore/keepout` (map frame, new mark-only costmap source). The frontier counts as a failed try. First live run: the disc trapped the robot. It came back to the stuck spot, and the disc was inside its 0.44 m turning radius, so every goal aborted "obstacle too close". Fix (67f166d): discs expire after 90 s and are dropped within 0.6 m of the robot after any failed goal. 2 new explorer tests; 13 pass.

**Results.** The cord 0.5 m out peaked at 3.1 cm, at the threshold. Bare carpet stayed under 1 cm. First run: one STUCK fired with back-out and disc, then 4 ABORTED (the trap above). After the fix: the first 6 goals all succeeded, with no TIMEOUT or STUCK, on a fresh SLAM map after the restart. The power strip has not been placed in front of the camera yet, so avoidance of it is untested.

**Lab check.** Put the power strip 0.5–1 m ahead and confirm it is marked. Watch the next STUCK event to confirm the back-out moves the robot backward.

## 2026-11-22 — Front-OAK floor obstacles (power strips, extension cords)

**Problem.** A power strip and an orange extension cord sit below the Livox low band (0.06 m) and are only lidar-visible from ~2 m, so Auto-Explore could drive into them.

**Potential solution.** Use front-OAK stereo depth within ~1.35 m of the bumper, measure height above a floor plane fitted in each frame, and remember marks in odom like the Livox band.

**Work done.** `src/oak_floor_obstacles.py`, started by server_x3, publishes `/oak/obstacles` (odom, 4 cm voxels, at least 2 returns per cell). It is the mark-only `oak_low` source in both costmaps (088889a, 8f7878f, 9ccdeac, 16d045e). With the URDF floor height the lab carpet read +5.7 cm: the fitted plane sits 7.3 cm above the URDF floor, likely because B1F4 depth is uncorrected. The plane fit is flat to ±5 mm. The threshold is 12 mm plus 1 cm per metre of depth beyond 1 m. Marks are made only where the camera can also clear them. Before that fix, people standing at 1.6 m stayed marked for 30 s. Also fixed: `ValueError` from an empty `asyncio.wait` on every x3_server shutdown.

**Results.** 1 m past the bumper, the cord read no higher than carpet (2–4 mm; depth steps there are about 5 cm). 0.5 m past the bumper it read 13–31 mm. It was marked, and the local costmap had cost 100 at 0.80–0.95 m. Auto-Explore then ran to completion: 9 goals succeeded and 8 timed out, with no aborts. Map saved as `RealLab4_explore_2026-11-22`, with posegraph. The robot's path was not logged, so I can't confirm here whether it went near the cord.

**Lab check.** Send one goal just past the cord and watch it route around. Find what causes the TIMEOUT stalls. Depth only covers ±15 cm to each side near the bumper. A colour detector for cables is the next step if thin cords are still missed.

## 2026-11-22 — Livox low band into the costmaps; laptop_viz on the AGX

**Problem.** In the new lab, Auto-Explore hit table and truss bases and caught on cables. Nav2 and the CBF see only `/scan`, a 0.26–0.36 m slice of the Livox cloud, and the ToF arrays are off the chassis. Separately, `laptop_viz.sh` found no topics on the AGX.

**Potential solution.** Publish the cloud's 0.06–0.45 m band as a costmap source and remember it inside the lidar's blind radius. Make `laptop_viz.sh` join the AGX discovery server.

**Work done.** `livox_scan_node` publishes `/livox/obstacles` in `odom`. It remembers 5 cm voxels until their spot is back in view (-7° lowest ray) and empty, for at most 20 s, so `/scan` raytracing can't erase a bar the lidar no longer sees. It is a mark-only `livox_low` source in the local and global costmaps (e200e9b, bf0df38). The floor cutoff is 0.06 m plus 1.5 cm/m beyond 2 m: parked on lab carpet, floor returns peaked at -0.02–0 and 0.02–0.05 m out to 4.5 m. `laptop_viz.sh` probes robot:11811 and becomes a discovery-server client (03a59dc). Plan for cables: `notes/plans/low_obstacle_and_cable_detection.md`.

**Results.** Parked in the lab, `/livox/obstacles` held about 1,450 points: walls, cabinets, and chair and truss bases, with no floor speckle. Nav2 was not running, so the costmap and driving are untested. The CBF does not use this source yet. From the laptop over Tailscale, `/odom`, `/scan`, `/tf`, `/map` and `/robot_description` arrived. `/livox/lidar` did not.

**Lab check.** Run Auto-Explore near the truss and the chair bases. Watch the local costmap in `laptop_viz.sh orin nav` and confirm low bars stay marked as the robot closes in.

## 2026-11-22 — Auto-Explore stop handling, frontier selection and simulation

**Problem.** The operator could stop the wheels while Nav2 retained a goal. The explorer could mark a failed approach as visited or aim at a centroid across a wall. Mapping and saved-map localization could also launch simultaneously from the GUI.

**Potential solution.** Give each navigation action an identity, inhibit motion throughout cancellation, and select reachable approach cells using a fresh map and map-frame pose.

**Work done.** Global Stop latches movement off. Stop Auto-Explore cancels its owned goal. The selector scores known-free approaches by grid travel cost and estimated information gain, checks footprint clearance and visibility, and runs on a worker with a map-revision cache. The explorer retries failed goals, distinguishes unresolved frontiers and monitors progress, map age and TF freshness. GUI SLAM Mode starts one mapper with navigation-only Nav2. Gazebo now receives gated velocity and supplies a usable simulation clock, odometry TF, laser frame and bounded room.

**Results.** On this workstation, 354 focused tests and the simulated Nav2 action lifecycle harness passed. A headless Fortress run used the GUI WebSocket commands, SLAM Toolbox, Nav2 and the server velocity gate. In a 90-second mapping run, known cells grew from 5,608 to 24,730. Four frontier goals succeeded. After a planner abort, the explorer selected another goal and left the visited count unchanged. Global Stop canceled the active goal and all 26 sampled driver commands during continued nonzero input were zero. A separate run verified dedicated Stop, explicit explorer restart, then global Stop. The CBF reported infeasible constraints during a close obstacle approach. A fresh mapping session started at the previous obstacle-side stopping point waited for mapped clearance around the base. Start the lab trial on open floor. Physical stopping distance, clearance and whole-room completion remain unverified.

**Lab check.** Build the changed ROS packages on the Jetson and load the updated server. Select SLAM Mode, Launch Nav2, then Start Auto-Explore. With room to stop, verify Stop Auto-Explore cancels the action and Global Stop holds the base still until Enable Movement. Then observe one doorway or obstacle approach, record minimum physical clearance and map growth, and check the displayed reason for any blocked frontier. Hardware deployment is pending.

## 2026-11-22 — Seeded candidates into the tracker (item 1), behind X3_SEEDED_TRACKER

**Problem:** seated people on the couch got a lidar track in only ~3% of camera frames. The classifier cannot confirm seeded couch clusters (see the height-cap entry), so they can't be gated on shape.

**Potential solution:** feed the camera-seeded rows into `LidarPersonTracker` as extra candidates. The tracker already requires a camera detection on a cluster to start a track, so nothing new can appear without the camera.

**Work done:**
- `merge_seeded()` in `src/lidar_person_tracker.py`: adds seeded rows from the frame (≤ 0.15 s old), dropping any within 0.5 m of an ordinary candidate. The input list is not modified.
- `server_x3.py`: `X3_SEEDED_TRACKER=1` turns it on (off by default). The startup log says `[seeded] ... FEED` or `shadow`.
- Tests: merge/dedup/stale, and a seeded-only track ends once the camera stops (the lidar gap of 0.4 s). 23 pass.
- `src/tools/perception/seeded_tracker_replay.py` replays a recorded `lidar_persons.ndjson` both ways.

**Results (replay):**
- Couch seated, 838 camera frames: confirmed track on the person **2.9% → 98.7%**, 3 track ids (births) in 90 s.
- Empty couch: 0 tracks either way.
- Not yet tested live. Camera false positives would now turn into tracks, so check the lab empty runs before turning on the CBF feed.

## 2026-11-22 — Height cap on seeded couch clusters (item 2): does not help

**Problem:** the classifier accepted only 0.6% of seeded couch clusters, and those clusters reach ~1.97 m. Is the couch back or wall behind the person the reason?

**Potential solution:** drop the points above a cap before computing features, then rescore.

**Work done:** `src/tools/perception/seeded_zcap_check.py` caps at 1.1–1.6 m. As a control, it seeds the EMPTY couch run at the person's median position (1.25, -2.70) every frame.

**Results** (share of clusters scoring > 0.5):

| cap | occupied couch (798) | empty couch (438) |
|---|---|---|
| none | 0.6% | 0.0% |
| 1.6 m | 75.3% | **96.1%** |
| 1.4 m | 1.1% | 13.9% |
| 1.3 / 1.2 / 1.1 m | 0.6–0.9% | 0.0% |

- The point profile is almost the same with and without the person: about 20 points in every 0.2 m band from 0.4 to 2.0 m. Something tall stands right there (wall/couch back), and the seeded search finds it even when the couch is empty.
- The 1.6 m jump is the classifier reacting to standing-person height. The empty couch scores *higher* than the occupied one, so no cap separates person from furniture.
- **Conclusion:** at this spot, the lidar shape adds no confirmation. Retraining (item 3) would have to learn from geometry that doesn't differ either, so it is unlikely to work here. The viable route is item 1: a camera detection plus a seeded cluster becomes a track, with the lidar supplying the position. The camera must stay the gate, so camera false positives matter (lab empty runs).

## 2026-11-22 — Classifier scores on the seeded couch clusters

**Problem:** seeded candidates covered 86% of the seated frames, but their clusters reach about 1.97 m high. Does the classifier see a person in them?

**Potential solution:** score them with model_base_1121.joblib, using the offline evaluator `camera_seed_eval.py`.

**Work done:** replayed both couch bags through the evaluator (`--jobs 2`). Added `seeded-couch-empty-r1` to EMPTY_RUNS. Output is in `artifacts/person-lidar-2026-11-22/seeded_couch_eval.txt`.

**Results:**
- Seated run (818 camera-person frames): the base extractor matched you in 2.0% of frames. Seeded search found a body on the camera ray in 100%, adding a new row in 97.6% (median 0.05 m from the camera XY).
- **The classifier scored only 0.6% of the 798 seeded rows above 0.5 (0.4% on box features).** So it rejects seated-on-couch clusters almost always.
- Empty run: 0 seeds, 0 false alarms; the base extractor made 0 false alarms too.
- Runtime: seeded search 0.27 ms per frame.
- **Conclusion:** the camera finds the person and the lidar finds a body there, but the classifier does not confirm it. The model was trained mostly on standing people and desk sitters, so a body merged with the couch back does not look like a person. Options: (1) trust camera + seeded body without the classifier (a camera-gated track); (2) retrain with seeded couch rows as positives; (3) crop the cluster at a seated height before featuring.

## 2026-11-22 — Nav2 launch from the GUI sometimes loaded no nodes
- **Problem:** twice in one evening "Launch Nav2" left `nav2_container` running with no AMCL, map server, planner or controller, and no error anywhere (the server sent Nav2's output to /dev/null). The GUI still looked localized from the previous session.
- **Potential solution:** the launch logs in `~/.ros/log/<stamp>/launch.log` showed the bad launches stuck waiting on `/nav2_container/_container/load_node` (no response, ever), while good ones loaded 11 nodes in seconds: the composition service lost a request or reply during discovery over the FastDDS discovery server. Run Nav2 without composition.
- **Work done:**
  - `x3_nav2.launch.py`: `use_composition` argument, default **False**, passed to nav2_bringup (11 separate processes, no load_node service).
  - `nav2_client.py`: Nav2 output goes to `~/.ros/log/x3_nav2_launch.log` (overwritten each launch). Nav2 runs in its own process group; stop sends SIGINT to the group, then SIGKILL after 10 s, so no node outlives a stop and doubles up with the next launch.
  - `server_x3.py`: the GUI's stop_nav2 runs in an executor, so a slow shutdown no longer blocks the event loop (and the /cmd_vel heartbeat).
- **Results:** 4 launch/stop cycles through the server's WebSocket on the robot: AMCL and bt_navigator active within 2 s each time, 11 Nav2 processes, 0 left after each stop. Not yet seen over many sessions; the failure was intermittent.
  - Open: on launch the server seeded the initial pose at (0.25, 0.29), near the doorway runs' start, while the robot had been left at the goal; check the GUI arrow after every Nav2 launch and set the pose by hand if it is wrong.
- Also: the last doorway bag (`doorway_20261122_022333`) crashed with "database is locked" because the bag was read while still recording; reindexed, it ends before the successful run. Never open a bag that is still being written.

## 2026-11-22 — Doorway, part 2: no deadband with closed-loop wheels; map doorway widened
- **Problem:** after the footprint/margin change the robot got through the 0.88 m doorway, but crawled at 0.02–0.05 m/s for ~15 s, and the next run stalled at the threshold ("Starting point in lethal space"), backed up and spun before passing.
- **Potential solution:** replay the bags through the CBF to find what cut the speed; compare the saved map's doorway with the lidar's.
- **Work done:**
  - `CMD_DEADBAND_MPS` default 0.14 -> **0.0**. The 0.14 m/s is the open-loop driver's min_pwm; the bringup runs closed-loop wheel speed control (`speed_control: True`), which executes the command. Replaying bag `doorway_20261122_020804`: the CBF's own bound through the door was 0.14–0.19 m/s, minus 0.14 = the 0.00–0.05 m/s sent. `X3_CMD_DEADBAND_MPS=0.14` restores it for the open-loop driver; the deadband tests now set it explicitly.
  - `newApartment1.pgm`: cleared one jamb cell each side (19 cells, doorway rows y -0.93..-1.78 only). The map's opening was ~0.65–0.70 m; the lidar measures 0.80–0.86 m in it. Original kept in `artifacts/doorway-2026-11-22/newApartment1.orig.pgm`.
  - Reverted the global costmap resolution to 0.05: the static layer resizes the global costmap to the map's resolution, so 0.025 never took effect (correction to the entry below).
- **Results:**
  - Deadband fix (bag `doorway_20261122_021503`): through the door at 0.15–0.26 m/s, no crawl; the stall that run was the planner (map too narrow).
  - With the map edit (bag `doorway_20261122_022333`): goal **SUCCEEDED in 16 s**, no replanning failures or recoveries.
  - Two attempts before that one aborted on a lidar cluster in the doorway (~1.5 m ahead, 0.2–0.4 m wide) with nobody there; it was gone a few minutes later. Cause unknown.
  - Open: the GUI's Nav2 launch twice came up with an empty container (no AMCL/planner); the same launch by hand loaded everything. Nav2 output goes to /dev/null, so the reason is not logged.

## 2026-11-22 — Doorway: x3_v2 robot now drives through the 0.88 m apartment doorway
- **Problem:** Nav2 could not take the robot through the 0.88 m (measured) doorway into a room.
- **Potential solution:** find the blocker from a bag first, then shrink the clearances that the x3_v2 geometry does not need.
- **Work done:**
  - Bag 1 (`~/bags/doorway/doorway_20261122_014046` on the robot) was useless for the door: AMCL started at the map origin (no pose set, auto-pose ambiguous), so the robot drove its plan in the wrong frame. A second attempt found the Nav2 container empty (relaunched 8 s after stop, no nodes loaded; the server sends Nav2 output to /dev/null).
  - Bag 2 (`doorway_20261122_015832`): the CBF passed Nav2's commands unchanged; the **global planner** lost the path ~0.5 m from the door (`GridBased: no valid path found`, then a spin recovery). The saved map's opening is ~0.75 m (5 cm wall cells), and inscribed inflation at 0.30 m left a one-cell corridor that a live scan hit closed.
  - Changes: global costmap resolution 0.05 -> 0.025; footprint half-width 0.30 -> 0.293 (measured wheel faces) in both costmaps and the CBF default; CBF margin 0.10 -> 0.05 (`X3_CBF_MARGIN_M` still overrides).
- **Results:**
  - Bag 3 (`doorway_20261122_020804`): goal **SUCCEEDED**, robot through the centre of the doorway without touching it (user-observed), ended 0.2 m from the goal.
  - Still slow: through the doorway the CBF cut Nav2's 0.26 m/s to 0.02–0.05 m/s for ~15 s, with three "CBF infeasible" stops (nearest obstacle 0.54 m), and the planner still logged 6 "no valid path" replans. Possible next steps: a larger CBF gamma near static walls, or widening the map's doorway cells.
  - The pre-existing failure `test_cbf_tof_safety::test_pose_follows_fused_odom_not_raw` is unrelated (fails without this change too).
## 2026-11-22 — Nav map robot marker: map frame and correct rotation
- **Problem:** in the GUI, dragging a heading for Set Initial Pose seemed to do nothing, and the blue robot arrow moved wrongly compared with the real robot.
- **Cause:** the arrow was the raw `/odom` pose drawn as if it were the map frame, so an initial pose or any AMCL correction never moved it; and it was rotated by `theta + π`, which mirrors turns (left turn showed as a right turn). The lidar dots on the map used the same hand-tuned signs. The pose and heading WERE being sent to AMCL.
- **Work done** (bbce983, x3_server restarted):
  - Server: `robot_pose_map` = odom pose through AMCL's map<-odom (slam_toolbox `/pose` while SLAM runs, stored separately so the ToF exempt zones never use a SLAM frame); `laser_yaw` = laser_link's yaw from /tf_static (-3.057 rad, the ~175° mount); `/amcl_pose` subscribed unconditionally (it only was when ToF exempt zones were configured).
  - GUI: arrow and scan dots rotated with standard CCW math through the same world->screen transform as everything else; with no map pose the arrow is drawn hollow (odom, not map-corrected). Follow uses the map pose.
- **Results:** server fields verified (`laser_yaw` -3.057 matches `tf2_echo`, map pose None until AMCL publishes). **Not yet tested live:** set an initial pose with a drag and drive/rotate the robot to confirm the arrow and dots track it.

## 2026-11-22 — Seeded candidates, couch run (home)

**Problem:** the lidar extractor almost never produces a candidate for someone seated on the couch, so the tracker loses them.

**Potential solution:** camera-seeded candidates (shadow mode, f2b21a9): search for a cluster along the C3 line of sight.

**Work done:** recorded `seeded-couch-r1` (90 s, seated, leaning/shifting) and `seeded-couch-empty-r1` (45 s, nobody). Analysed `lidar_persons.ndjson`.

**Results:**
- Seated run: C3 saw the person in 838 of 892 frames. A lidar track existed in only **32 (4%)**. A seeded candidate filled the gap in **692 more**, so coverage would go **4% → 86%**. In 114 camera frames neither produced anything.
- Seeded rows sit on the camera estimate: median 0.04 m, p90 0.11 m (max 1.28 m). One row per frame.
- Empty run: C3 reported nothing, so there were 0 seeds and 0 seeded false alarms. This only shows that seeding cannot invent a person without a camera detection. It is not a test of camera false positives.
- Caveat: the seeded clusters have median z_hi 1.97 m, too tall for a seated head. The cluster probably merges with the couch back or wall. Gate on the classifier or crop z before the tracker uses these.
- Next: score seeded clusters with the classifier, then put tracker use behind a flag. Lab desk, walk and empty runs come later.

## 2026-11-22 — Camera-seeded lidar candidates live in shadow mode
- **Problem:** a seated person merges with the desk or chair in the lidar clusters, so no candidate exists and the tracker loses them. The camera still sees them.
- **Potential solution:** `seeded_candidates()` (merged from `t3/camera-seeded-lidar-person`; offline: home seated 7–30% → ~99%) cuts a body out of the cloud along each camera person's line of sight.
- **Work done:**
  - x3_server publishes C3 camera people (odom XY + velocity) on `/c3/person_seeds` at 10 Hz.
  - `livox_scan_node` predicts the seeds to the lidar frame end (it ignores seeds more than 0.3 s old). It then runs `seeded_candidates` and publishes the extra rows on `/livox/person_candidates_seeded`. `/livox/person_candidates` is unchanged.
  - The server records the seeded rows in `lidar_persons.ndjson` (`seeded`) and logs `[seeded-shadow]` counts every 60 s. **The tracker does not use them yet.**
  - `record_person_lidar.sh` now bags both new topics. Test extended (seeds used when fresh, ignored when stale).
  - Deployed (ce33a58).
- **Results:**
  - Live on the robot: seeds at ~9 Hz while someone is in view. In the first minute, 220 frames had a seeded body, and none of them was within 0.5 m of an existing lidar track.
  - Clocks line up: seed stamps are within 0.07 s of the lidar frame stamps.
  - The 4 failing test files (cbf_tof_safety, oak_depthai_v3, robot_constants, velocity_timing) also fail without this change.
  - **Next:** recorded shadow sessions (seated at a desk, walking, empty room), then classifier scores on seeded rows, then enable.

## 2026-11-22 — Navigation map: zoom, pan, follow, goal heading, scale bar
- **Problem:** the nav map was fixed at whole-map scale, goals always had heading 0, and nothing showed distance.
- **Potential solution:** a view layer (zoom + pan) on top of the existing fitted map transforms, and RViz-style press-drag for heading.
- **Work done** (975164a, 862acff; GUI only, no restart):
  - `canvasPxToWorld` / `worldToCanvasPx` now include the view, so every overlay and click follows zoom and pan; the map background is drawn under the view transform, overlays stay a fixed on-screen size.
  - Wheel or pinch zoom about the cursor (1-30x), right/middle-drag or two-finger pan, + / − / Fit / Follow buttons on the map (Follow keeps the robot centred and turns off on manual pan).
  - Left press-drag sends the goal, or the initial pose in Set Initial Pose mode, with the drag direction as `theta` (map frame); a plain click still sends 0. A heading arrow is drawn for the goal and while dragging. Scale bar bottom-left (0.1-50 m).
  - Fixed: `setPointerCapture` could throw and abort the press handler.
- **Results:** checked in a browser against the robot with RealLab3 loaded (sends stubbed, no goal reached Nav2): drag right -> 0°, drag up -> 90°, click -> 0°; the world point under the cursor stays fixed while zooming; screen/world round trip exact; right-drag pan and zoom compose correctly. **Not tested:** a real touch device (pinch) and a dragged goal executed by Nav2.

## 2026-11-22 — Navigation tab: goal progress, failure reasons, Navigate / Map modes
- **Problem:** the Nav tab showed only distance remaining, so a stopped robot gave no reason; Nav2, SLAM and Auto-Explore controls sat in one long column.
- **Potential solution:** surface the NavigateToPose feedback, infer the abort reason from Nav2's own log lines (Humble's result has no error code), and split the tab into two modes.
- **Work done** (0741a11, 5312e47, d849766):
  - `nav2_client.py`: elapsed time, ETA and recovery count from the feedback; a `/rosout` listener collects WARN/ERROR lines from Nav2 nodes during a goal and `classify_nav_failure()` maps them to a reason (no progress, no path, goal or robot in an obstacle, controller failed, TF). Test: `tests/test_nav_failure_reason.py`.
  - Speed from `/odom` in `nav_health`; a stats row and a red failure line in the GUI.
  - Navigate / Map toggle (CSS-only hiding, every id kept), remembered; starting SLAM or launching Nav2 switches mode.
  - Fixed the Nav2 status badge, which was never coloured (`'nav-badge' + state` had no space).
- **Results:**
  - Checked in a browser against the robot at desktop and phone sizes; 889 tests pass (failures are the pre-existing ones).
  - The first deploy compared `Log.WARN` (bytes in rclpy) with an int, which raised in the rclpy spin thread and stopped all ROS callbacks for about a minute; fixed in 5312e47 and the callback is now guarded.
  - Live test 2026-11-22 (apartment): goal clicked inside a wall -> the GUI showed "Planner found no path to the goal" (server log: infeasible / no path). The "stopped making progress" case is not yet seen live.
  - Seen in the same run: the robot could not drive through the 35 in (0.89 m) doorway into a room. Likely the CBF still sized for the old chassis; left for a separate thread (resize to the x3_v2 footprint and tune).

## 2026-11-22 — Navigation tab: hide dead 3D controls, SLAM health, localization badge
- **Problem:** with the tilt mount removed, 3D Scan / 3D Mapping / Save 3D Map do nothing; nothing showed whether SLAM was mapping or whether AMCL was localized (the A/B test drove on an unconverged AMCL).
- **Work done** (ec6433c, 0335d8c):
  - `hello` carries `tilt_available` (`/dev/openrb150`); without it the tilt-only controls are hidden.
  - `readout_slow` carries `nav_health`: `/scan` rate, `/map` count and age, `/amcl_pose` covariance.
  - GUI: a SLAM line (green mapping / amber starting or idle map / red no scans or no map after 15 s) and a LOCALIZED / CONVERGING / LOST / NOT LOCALIZED badge (0.15 m and 8°, 0.5 m and 25°) shown only while Nav2 is launched.
- **Results:** deployed; fields verified over the WebSocket (`/scan` 10.3 Hz, no tilt). Two old notes were stale: the `set_amcl_map` (Load map) handler exists again, and SLAM does get `/scan` from the Livox node.

## 2026-11-22 — GUI Shut down button, and the poweroff stall in x3_server
- **Problem:** no way to power the Orin off safely from the GUI; once added, the first GUI poweroffs never finished (fan and LEDs stayed on).
- **Potential solution:** a confirmed button that runs `systemctl poweroff`; persistent logs to see where shutdown stops.
- **Work done:**
  - Header button with a confirm dialog (01edea8, dialog-order fix 690a3dd); server stops the wheels, then `sudo -n systemctl poweroff`, allowed by `deploy/sudoers/x3-poweroff` (installed on the robot).
  - Made the AGX journal persistent (`/etc/systemd/journald.conf.d/persistent.conf`, `SyncIntervalSec=1s`); it was RAM-only, so every power cut erased the evidence.
  - The logs showed x3_server ignoring SIGTERM during poweroff (camera thread still running 86 s later; a plain stop took 4 s). Added a 12 s exit watchdog with a thread dump (0dbff25), then a 3 s cancel that logs where each straggling loop is parked (f28c4fc). That named `log_push_loop`, blocked forever sending to a browser after Tailscale had stopped; its send now has a 2 s timeout (2129ac7). A websocket close timeout (89423f1) was a wrong first guess and is harmless.
- **Results:** a GUI poweroff now completes in about 5-7 s (fan and LEDs off). The final send-timeout fix is deployed but has not been through another real poweroff.

## 2026-11-21 — Surroundings 3D: 2.5 cm near-field option
- **Problem:** the Surroundings view's 5 cm voxels are coarse up close (request from the calibration thread).
- **Potential solution:** 2.5 cm cells within 3 m, 5 cm beyond, at no more than 2x the current bandwidth.
- **Work done** (e56736e): `livox_scan_node.display_voxels()` publishes the mixed cloud with a 12000-point cap; the GUI adds a "Near (2.5 cm…)" option (5 cm stays the default), the stabilising memory keeps near cells only in that mode, and the buffers were raised.
- **Results:** measured on live data: before 6000 points / 352 KB/s (always capped); uncapped mixed ~15k points (2.5x), so the cap is 12000: ~700 KB/s (2.0x), ~15 ms per frame. Deployed (colcon build + restart); `/surroundings/points` verified at 12000 points, 4.9 Hz.

## 2026-11-21 — GUI camera grid, restyle, OAK feed frame rate
- **Problem:** camera feeds scrolled and lost aspect ratio; colours were hard-coded; front/rear feeds ran at ~8 fps.
- **Work done:** a camera grid that fits the panel with offline cameras as chips and a Hide-offline toggle, a near-black restyle with one accent (#d9773f) and status colours as tokens (e514d56); OAK feed throttle fixed (574056f, c742e81).
- **Results:** profiling showed the AGX ~90% idle and the laptop browser at 165 fps; the fps cap was server-side. Feeds now 15 / 15 / 17 fps, ~1.34 MB/s total.

## 2026-11-22 — Synthetic seated people and furniture for the lidar person classifier (step 0 of the Isaac Sim plan)
- **Problem:** the lidar person classifier fails on seated people merged with desks and chairs, close range and crowds. `notes/plans/2026-11-21-isaac-sim-lidar-people.md` asks whether synthetic seated and furniture content helps before anyone spends 4 days on an Isaac Sim spike (branch `t3/synthetic-seated-furniture`, nothing on main).
- **Potential solution:** extend `synthetic_people.py` (ellipsoid bodies cast onto the real Livox rays of recorded frames) with seated poses, furniture and close-range placements, then retrain with it and score on the real runs only.
- **Work done:**
  - `synthetic_people.py`: a seated body (seat height, torso lean/slouch, thighs forward, forearms on the desk or in the lap), box raycasting (`raycast_boxes`), furniture (office/dining chair, desk with legs/panels/pedestal/monitor, couch, tables, bookcase, partition), scene samplers (`sample_furniture_scene`: desk, chair, couch, standing person beside or behind furniture; `sample_close_group`: 0.4-1.5 m). Furniture can abut real clutter, nothing may touch the sensor. 24 unit tests in `tests/test_synthetic_people.py`; the standing body is bit-identical to before.
  - `synthetic_seated_experiment.py`: builds the datasets (3 generator seeds, 13k scenes each, real backgrounds from all 36 runs) and runs leave-one-run-out. Synthetic rows are labelled from point counts (>= 0.6 of a candidate's points are one person's, the sitter's own chair counted as neutral; negatives are furniture-only or person-free copies of the same scenes), and the held-out run's own backgrounds are dropped from its fold. The existing generator never fed training (`synth.npz` has no labels), so arm b is regenerated through the same path.
  - Arms, all scored on the 36 REAL runs: a real only; b + existing synthetic; b_big (same, std A+B: 4.4k rows against c_all's 8.7k, so c_all - b_big is NOT volume-controlled); c_all (+ new content); c_new, c_pos (positives only), c_neg (negatives only), c_loose (purity 0.35), b_w25/c_w25 (weight 0.25); d synthetic only. Go/no-go rule written into the script before the first run.
- **Results** (`artifacts/lidar-person-classifier-2026-11-01/results_synth_seated_2026-11-22.txt`):
  - **No arm helps; most lose.** Overall AP, mean of the three per-seed LORO values (a's seeds are the HGB fit seed; seed 0 reproduces the 0.904 baseline, the HGB seed alone spans 0.892-0.904): a 0.897, b 0.869, b_big 0.850, c_all 0.831; down-weighted b_w25 0.880, c_w25 0.853; synthetic only 0.50. Paired run-bootstrap on the seed-averaged probabilities: b_big - a -0.036 [-0.089, +0.008] (includes zero), c_all - a -0.052 [-0.102, -0.004]. The loss sits mostly in the three crowd runs of one lab, so "hurts" is a point estimate; "does not help" is solid.
  - Seated runs (16, pooled; here and below AP of the seed-averaged probabilities): a 0.980, b_big 0.979, c_all 0.971; c_all - a -0.010 [-0.052, +0.014], c_all - b_big -0.010 [-0.052, +0.013] (inside the noise against every reference). The classifier already scores real seated candidates at recall 0.98, so there is nothing to win there. Subsets (exploratory): apartment chair/couch/desk +0.021 [-0.004, +0.052], lab desk 11-20 -0.037, furniture-r1 + goal-on-r4 -0.088 [-0.142, -0.013].
  - The loss on furniture-r1 comes from the furniture negatives (seated recall 1.00 -> 0.07 with c_all; negatives-only c_neg 0.00 on furniture-r1, positives-only c_pos 0.98). Not caused by contaminated negatives: requiring 80% furniture points instead of 30% (drops 9% of the y=0 rows) leaves c_neg at 0.05 and c_all at 0.49. Likely reason, not proven: its real sitter is a 0.71 m tall, 1139-point blob at 0.69 m (z_hi 1.0), closer to the synthetic empty chairs (height 0.94) than to the synthetic sitters (1.08, z_hi 1.27).
  - Crowd runs lose with every synthetic arm (0.727 -> 0.636 for c_all); close runs are flat (+-0.002).
  - Fidelity gap: a classifier separates synthetic from real person candidates at AUC 0.98-1.00 (random halves of the real runs: 0.42). Real standing people carry ~40% more points and wider legs than the bodies; seated medians differ by > 10% in all three range bands.
  - Extractor on synthetic seated people: found 50% desk / 66% chair / 29% couch, 76-80% without the furniture, so furniture costs 10-30 points, mostly as no candidate rather than a merge. Real numbers from earlier notes are 0.95-1.0 (apt-desk2 back view) and ~5-10% (apartment chair/couch): the generator is too pessimistic for desks and too optimistic for chair/couch, so its extractor rates cannot steer `person_candidates.py`.
  - **Go/no-go for the Isaac Sim spike: NO-GO** under the rule written beforehand (seated gain >= +0.02 with the CI above 0: got -0.010 [-0.052, +0.013]; overall AP -0.06; furniture-r1 collapses). A fidelity gap remains (AUC 0.98), so this cannot tell "synthetic content does not matter" from "content at this fidelity does not transfer"; the plan only starts the spike when content helps first, and it did not. What the result does remove is the classifier-side case: real seated candidates already score about 0.98 AP and recall with real data only, so there is little for any synthetic data to add there. The extractor-side case is untested: this generator's extractor rates are uncalibrated in both directions (too pessimistic for desks, too optimistic for chair/couch), and the extractor-side seated gap is already being closed by the camera-seeded candidates on `t3/camera-seeded-lidar-person` (home seated 7-30% -> ~99%). A spike would first have to pass the plan's fidelity gate (medians within 10% at 1-4 m), which this ellipsoid generator fails.
  - Limits: 0.31 m sensor height used for the 0.302 m v2 chassis, no robot ego-motion, solid-box furniture, three generator seeds, subset numbers rest on few runs.

## 2026-11-22 — Simulation for lidar person training: step 0 started, REAL-1 prepared for Isaac Sim
- **Problem:** the person classifier lacks seated, furniture-adjacent, close-range and crowd examples.
- **Potential solution:**
  - Step 0: add seated people and furniture to the existing synthetic generator, rendered on real Livox rays, and retrain.
  - Step 1, if step 0 shows realism is the gap: an Isaac Sim 5.1 trial on REAL-1.
- **Work done:**
  - Step 0 delegated to a background agent on branch `t3/synthetic-seated-furniture`.
  - On REAL-1, with shash's verbal permission: logged out his session (his 6-day-old `thesis_robot` detection nodes were holding ~3 GB of the GPU) and added `kinova` to the docker group.
  - Started pulling `nvcr.io/nvidia/isaac-sim:5.1.0`; no NGC login was needed.
- **Results:** pending. On REAL-1 the GPU is free (RTX 4080 16 GB, driver 580.178) and Docker has the NVIDIA runtime.

## 2026-11-21 — Left camera ↔ Livox extrinsic
- **Problem:** the left camera needs its pose relative to the Livox before lidar points can be matched to people it sees.
- **Potential solution:** the same 8-station capture as the other cameras, solved with koide3.
- **Work done:**
  - Captured 8 stations (`calib_capture.py --cameras left`, rotated 180°) and rectified them with the new intrinsics; door edges come out straight.
  - The first seed had the image upside down. With the corrected seed, koide3 still returned NaN on the first step every time, even though the data looked clean.
  - Instead, solved with a Python edge alignment: lidar depth-edge points against camera edges, starting from a seed mirrored from the right camera.
- **Results:**
  - T_lidar_camera = (0.005, 0.057, -0.077) m, about 0.7° from the seed.
  - Mean edge distance 8.7 → 7.1 px; the table legs, wagon and door frame overlay correctly.
  - Saved as `left` in `config/camera_lidar_extrinsics_2026-11-20.json`.
  - Added to the URDF the same evening (92343aa, deployed): `left_cam_link` and `left_cam_optical_frame` hang off `livox_frame`, and the live TF matches the JSON. A 2.1 mm M12 lens (~110° HFOV, matching the right camera) is planned, after which the lens calibration and extrinsic will be redone.
  - The koide3 NaN cause is still open.

## 2026-11-21 — Left camera lens (fisheye) calibration
- **Problem:** the left camera needs a lens model before it can be calibrated against the lidar.
- **Work done:**
  - Captured 35 checkerboard views on the robot (9x6 board, 23.3 mm squares), rotated 180° to match the published image.
  - Refit on the laptop without views whose per-view error was > 1 px. The 9 dropped views mostly had the board partly out of frame.
  - Saved `config/left_u20cam_intrinsics.json`.
- **Results:**
  - Error went from 1.57 px on the robot's fit to **0.47 px** on 26 views.
  - fx 1119.7 px, centre (687.8, 378.2); the lens covers about 69° horizontally and 42° vertically, a much narrower lens than the right Arducam's ~112°.
  - Pinhole models fit worse (0.70 px).
  - The image corners are thinly covered (6–8 corner points in the top-left and bottom-right cells), so the edge distortion is extrapolated. The right camera reached 0.09 px, so this fit is **provisional**.
  - **Top-up (same day):** 15 more views with the board near the corners (robot fit 2.0 px). Merged refit: **0.43 px on 36 of 50 views**, fx 1119.8 / fy 1119.0, centre (687.8, 378.2). The parameters barely moved, so the fit is stable. Top-left coverage 6 → 31 points, bottom-right still thin (11). Good enough for the lidar extrinsic.

## 2026-11-21 — ROS data-plane stall: root cause found and fixed (logind RemoveIPC)
- **Problem:** every ROS topic went silent about 1–3 minutes after a restart, while the Livox kept sending (~2,300 packets/s on eno1).
- **Potential solution:** find what breaks FastDDS. Its shared-memory transport carries all on-robot traffic.
- **Work done:**
  - Saw that the `/dev/shm/fastrtps_*` files were gone during the stall, with the processes still running.
  - Reproduced it: 50 files before an SSH session ended, 0 after.
  - systemd-logind's default `RemoveIPC=yes` deletes a user's shared memory when that user's last login session closes. The services run as `jetson`, and every SSH command opens and closes a `jetson` session.
  - Fix on the robot: `loginctl enable-linger jetson` (takes effect immediately) plus `/etc/systemd/logind.conf.d/10-x3-keep-ipc.conf` with `RemoveIPC=no` (persists; copy kept in `deploy/logind/`).
- **Results:**
  - After the fix, the files survived two SSH sessions closing and the watchdog stayed quiet.
  - This explains the "~1 in 3 startups" pattern: the stall happened whenever someone's SSH session to the robot ended after the services had started.
  - Restarting the services only worked because it recreated the files.
  - The watchdog stays as a guard.

## 2026-11-21 — Data-plane stall came back after server restarts (watchdog caught it)
- **Problem:** the Surroundings view was empty on the laptop.
- **Work done:** read the watchdog log. Then restarted x3_server and, 15 s later, foxglove_bridge.
- **Results:**
  - The watchdog logged an ERROR after **both** left-camera deploy restarts (21:39:53, 21:41:56). In both, /scan and /odom delivered data for about a minute (345–485 scans), then stopped. Earlier stalls never delivered anything, so this is a new pattern.
  - After the restart, no stall in 90 s.
  - The detector works. Auto-recovery and a GUI banner are now more urgent, since a plain server restart can trigger the stall.
  - Bringup was running with `floor:=lab_carpet` in the apartment (strafe scale and ToF baseline).

## 2026-11-21 — Left camera feed in the server and GUI
- **Problem:** the new left camera (Innomaker U20CAM-9281M) was plugged in but unused, and its image is rotated 90°.
- **Potential solution:** capture it in the existing role-tagged camera feed loop as the `left` role (the GUI already understands it) and rotate each frame 90°.
- **Work done:** `_left_capture()` in `server_x3.py` (2e3da35, deployed). It opens the camera by its by-id path at 640x400, rotates the frame, and reopens the camera if it drops. `X3_LEFT_CAM=none` turns it off.
- **Results:**
  - On the robot websocket, front, left, right and rear all arrive at about 14–17 fps. The first rotation (clockwise) was upside down; the user then remounted the camera landscape, and raw frames are upside down, so they are now rotated 180°.
  - **Next:** the user adjusts the lens. Then intrinsics, a Livox extrinsic, and the URDF.

## 2026-11-21 — Clip fix deployed; left camera (Innomaker U20CAM-9281M) connected
- **Problem:** the C3 box-clip fix was merged but not on the robot. A new left camera was plugged in.
- **Work done:** robot pulled to 95b2c49 and x3_server restarted. Identified the new camera and grabbed test frames.
- **Results:**
  - x3_server is up with the C3 tracker running, and the stall watchdog logged no error.
  - The left camera shows up as `0c45:636d` "USB 2.0 Camera", serial SN0001, at `/dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._USB_2.0_Camera_SN0001-video-index0` (video0). It does not collide with the right Arducam (`0c45:6366`, UC599), which the server finds by its "Arducam" by-id name.
  - It gives mono 1280x800 and 640x400 at 10 fps (V4L2 default, MJPG not yet tried). The image is rotated 90° (the outlet appears sideways), so the camera is mounted sideways.
  - **Not done yet:** the camera isn't used by the server or GUI, has no intrinsics or Livox extrinsic, and is not in the URDF. A live re-check of the seated-range fix also hasn't happened.

## 2026-11-21 — Livox position in the person dataset tool was the old chassis'
- **Problem:** `lidar_person_dataset.py` placed the Livox at x = +0.0432 m (old chassis). On x3_v2 it is at x = -0.0025 m, so every 11-20 lidar range was ~4.6 cm off. The lidar height also disagreed between files: the URDF says 0.2731 m, the perception tools 0.31 m.
- **Potential solution:** pick the Livox position per chassis from the run date (rebuild 2026-11-13). Measure the height from floor returns.
- **Work done:** `livox_xyz_for()`: old chassis (0.0432, 0, 0.31), x3_v2 (-0.0025, 0.0003, 0.302). Test added. The floor was measured in the recorded bags.
- **Results:**
  - Floor sits 0.302 m below the Livox on x3_v2 (11-20 lab) and 0.305 m on the old chassis (11-09). The 0.31 m used by the extractor and features is within 1 cm.
  - The URDF's 0.2731 m is ~3 cm low; probably the housing, not the measurement origin. **The URDF is not changed yet.**
  - 11-20 labelling barely changes, because the camera range error dominates.

## 2026-11-21 — Camera (C3) reads seated people ~0.8 m too far
- **Problem:** at the lab desk, the camera put the seated user 0.74–0.93 m behind where the lidar sees them. Lidar candidates then failed to match the camera person, so the desk runs gave almost no training labels.
- **Potential solutions:** focal-length (fx) scale error; constant offset; depth read off the person.
- **Work done:**
  - Offline comparison of camera range vs lidar front-surface range across all runs (branch `t3/analyze-camera-range-error`, ade5ee8).
  - C3 box-clip fix plus an optional nearest-surface depth mode (`t3/c3-depth-roi-fix`, f2e4608, **merged into main**).
- **Results:**
  - Cause: every 11-20 person box starts 114–240 px above the image, so the torso depth window read the ceiling and partition behind the user.
  - Clipping the box to the image halves the error (+0.87 → +0.41 m).
  - fx scale and constant offset were **ruled out**.
  - Nearest-surface mode did not help (left off).
  - Walkers still read +0.2 m too far beyond 1.5 m (cause open).
  - C3 discards depth beyond 4.0 m.
  - **Next:** read depth only from the person's segmentation outline, then fuse the lidar range.
  - The clip fix is **not deployed yet** (robot was off).

## 2026-11-21 — Isaac Sim / Lab for lidar person training (feasibility)
- **Problem:** the classifier lacks seated, crowd and close-range examples. Could simulation supply labelled data?
- **Potential solution:** Isaac Sim with a Livox Mid-360 model and animated or seated people.
- **Work done:** feasibility study (`t3/isaac-sim-lidar-study`, 26d8647): `notes/plans/2026-11-21-isaac-sim-lidar-people.md` and `scripts/isaac_sim_preflight.sh`.
- **Results:**
  - The laptop (RTX 4060, 8 GB) is below the 16 GB minimum. The AGX is unsupported. REAL-1 (RTX 4080 16 GB) is OK and now free to use.
  - There is no official Livox model, only an unverified community profile.
  - Plan: step 0 first (seated people and furniture in `synthetic_people.py`, laptop, ~3 days). Then an Isaac Sim 5.1 trial on REAL-1 only if step 0 shows realism is the gap.

## 2026-11-21 — Camera-seeded lidar person extractor (offline)
- **Problem:** the lidar extractor merges a seated person with the desk or chair, so no candidate is produced.
- **Potential solution:** search the lidar along the camera person's line of sight and cut out a body-sized blob.
- **Work done:** `seeded_candidates()` in `person_candidates.py`, off by default (`t3/camera-seeded-lidar-person`, c0af8e4 and b4fb458), plus an eval over 27 runs.
- **Results:**
  - Apartment seated people found: 7–10% → 99–100% of frames.
  - Standing people found: 82% → 92%; a group run 75% → 99%.
  - Cost: +0.1–0.3 candidates per frame, +0.4 ms per frame.
  - Lab desk unchanged, because of the camera range error above.
  - A camera false positive in apt-desk2-empty-drive-r1 was really the user (confirmed), so false alarms are ~0.007 per frame.
  - **Next:** shadow-mode live test after the range fix.

## 2026-11-21 — Person classifier: reflectivity features and 11-20 lab runs
- **Problem:** does Livox reflectivity help the classifier, and do the lab runs add seated data?
- **Potential solution:** six reflectivity statistics per candidate; retrain on 36 runs.
- **Work done:** dataset and classifier changes (fc5c376); `near_camera` label overrides for parked runs whose odom heading had drifted.
- **Results:**
  - Leave-one-run-out AP: base 0.904; with reflectivity 0.871 (worse, so it stays off).
  - The lab desk runs added few seated rows (extractor gap and camera range).

## 2026-11-21 — Surroundings 3D view goes white (ROS data-plane stall)
- **Problem:** after a boot or restart, every ROS topic sometimes delivers nothing (/livox/lidar, /scan, /odom), while the Livox answers ping and its driver runs. The GUI silently falls back to "3D unavailable/stale".
- **Potential solution:** detect it and alert; later, restart the bringup and foxglove_bridge automatically.
- **Work done:** `src/ros_data_watchdog.py` plus a 1 Hz loop in `server_x3.py` (a05a48c, deployed). It logs an ERROR and sends `ros_data` in the readout.
- **Results:**
  - Restarting x3_server and then foxglove_bridge fixed tonight's stall.
  - Detection only; auto-recovery and a GUI banner are still to do.
  - The 2.5 cm near-field cloud option was handed to the GUI thread.

## 2026-11-21 — Front OAK calibration into the URDF; gyro check in the apartment
- **Problem:** the URDF front OAK pose came from CAD and the camera's IMU, not the lidar calibration.
- **Work done:** `oak_center_joint` now hangs off `livox_frame` with the lab-solved pose (3bac3ec, deployed). A test pins it to the calibration JSON.
- **Results:**
  - The live TF matches the calibration.
  - Parked heading drift on the apartment wood floor: −0.012° in 59 s (the gyro bias fix holds).

## 2026-11-20 — Lab session (UCR)
- **Problems:** the front camera-lidar extrinsic was provisional. Parked heading drifted (AMCL wall fit 67% → 21% in 2 min). The robot moved between runs.
- **Work done:**
  - Front OAK re-calibrated (10 stations, koide3).
  - /imu/data yaw bias tracked and subtracted in `livox_imu_relay` (d995fb8).
  - Person recordings: empty, walk, and seated (desk and open floor).
  - Person spatial prior (`person_spatial_prior.py --parked`).
- **Results:**
  - Front extrinsic corrected by 1.4° yaw and 1.8 cm.
  - Parked heading drift 0.17°/s → 0.0° in 59 s.
  - Robot moves explained: a CBF retreat from the walking user, and the user's GUI drive.
  - Seated at a desk: the camera sees the user on 85–88% of frames, a lidar track exists on only 23–27%.
