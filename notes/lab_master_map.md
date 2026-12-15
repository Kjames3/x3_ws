# Lab survey, 14 December 2026

Open `artifacts/master_lab/manual01_map/display/viewer.html` locally in a WebGL browser.
The white marker follows the retained robot poses. The environment is static.
Use Overhead for the floor plan, or lower Cut height to see through tall walls.
The viewer bundles Three.js and its controls and works offline.

## Surroundings replay

Open `artifacts/master_lab/manual01_map/surroundings.html` for the robot-relative
Drive renderer. Compare all shares the camera and timestamp between four panes.
Use the dropdown to expand one style. Toggle Saved map and Recorded LiDAR separately. The grey map
uses 4.5 cm display cells and the colored layer samples up to 3,000 returns
per displayed scan. Both layers show heights from 6 cm to 2.15 m. The
recorded layer uses the static mount and mid-scan pose, so motion during a
scan may cause slight offsets relative to the deskewed master. Playback skips
long gaps in the selected poses and ends at the last synchronized sample.
The replay has no robot connection. It does not supply clearance measurements.

Enhanced points face the camera. Surfels orient each disk using a local plane
fit within 10 cm. Both discard samples with fewer than five neighbours including
the point itself. Architectural mesh fits tall near-axis-aligned vertical patches
and floor tiles while keeping irregular objects as surfels. Hybrid Reality also
fits 58 ochre horizontal patches between 36 cm and 1.15 m. These can include
desks, seats and shelves. The fits do not identify individual objects. Use
Cutaway to fade the robot sightline and trim tall geometry in overhead view.

Differences highlights repeated discrepancies in pink. For this drive, 57 of
784 sampled frames have at least one qualifying cluster. A return must be
within 5 m, at least 12 cm high, over 18 cm from the sampled display map,
and share an 18 cm cell with two other discrepant returns. The same cell
must have been flagged by at least one return in the preceding sample less
than 650 ms earlier. This is a same-session diagnostic. Occlusion, cropping
and motion during acquisition can all cause discrepancies.

In a short headless Chrome test on Intel UHD graphics, median synchronous
render times at 720 by 400 were 9.6 ms for enhanced points, 6.4 ms for surfels,
6.5 ms for architecture and 7.7 ms for hybrid. Each style used two warmups and
seven draws at the initial pose with a one-pixel readback. The small sample
and variable timing do not establish a reliable speed ranking. The in-view
CPU timings measure render submission only. FPS covers the combined display.

Rebuild with Node 24 from the workspace root after generating the display copy.

```bash
node scripts/lab_surroundings.cjs artifacts/master_lab/manual01
node tests/web/survey_layer_check.cjs
node tests/web/lab_surfaces_check.cjs
```

## What to use

All paths below are relative to `artifacts/master_lab/`.

| File | Use |
| --- | --- |
| `manual01_map/lab.ply` | Full reconstruction, binary little-endian XYZ in metres in the manual SLAM map frame |
| `manual01_map/display/lab.ply` | Display copy limited to the map rectangle and a ten-cell margin around known cells |
| `manual01_map/poses.csv` | Selected timestamp, x, y, yaw in radians after local refinement |
| `manual01_map/slam.csv` | Corresponding poses before refinement |
| `manual01/` | ROS 2 Humble bag, six SQLite segments and metadata |
| `lab_master_1214_manual.yaml` | Navigation grid with companion PGM, posegraph and data files. Also saved on the robot under the same name |
| `lab01_map/` | Earlier aisle run from a separate SLAM session |
| `compare.json` | Rigid planar transform from aisle to manual coordinates and cross-pass checks |
| `manual_checksums.txt`, `nav_checksums.txt` | SHA-256 manifests from the robot |

The data is local. The earlier raw aisle recording remains on the robot in
`~/x3_ws/artifacts/master_lab/lab01`. Its recorder exited during a live database
read after the aisle drive. All four segments passed SQLite quick checks and
ROS bag reindexing restored the metadata. A short stationary diagnostic bag
named `lab02` was excluded. The manual run followed a service restart.

## Interpretation

The manual recording lasted about 350 seconds with 3,491 raw scans and
70,028 Livox IMU samples. The reconstruction transforms raw per-point timestamps
using the static mount, planar odometry and SLAM corrections. It limits repeated
stationary frames and reserves every tenth selected scan for validation.
It adjusts local planar poses over overlapping 3D submaps, including revisits.
It retains the mean position of cells with at least three returns at 2 cm spacing.
The IMU is archived for future reprocessing. This version assumes level floors.

The 2,341 fitted scans contributed 41,941,699 filtered returns, producing
2,318,041 points. The path estimate is 36.25 m. The nearest-point residual
on sampled returns from 260 reserved scans between 0.1 and 2.5 m high was
1.03 cm median and 2.63 cm at the 95th percentile. These scans contributed
to live 2D SLAM, so this measures reconstruction consistency.

The separate aisle cloud was aligned to the manual cloud using alternating
one-metre tiles. Of 195,845 test points in the other tiles between 0.1 and
2.4 m high, 99.69% were within 5 cm of the manual map. That comparison
covers overlapping geometry only. It does not measure completeness.

For absolute validation, independently measure wall-to-wall spans in both axes,
a doorway width and one long diagonal. Compare the same physical faces at the
same height. Glass, moving people, occlusion and returns through openings may
leave artifacts. The display crop is a convenience for visualization. Keep
navigation and live clearance independent of this static geometry.

## Repeat a survey

With an updated checkout on the Jetson, start SLAM in the GUI and run
`bash scripts/record_lab.sh lab_run_02` from the workspace. Verify subscriptions
and scan health before supervised Auto-Explore or manual driving. Save the
navigation map in the GUI and close the recorder with Ctrl+C. Never query an
active recording database. Use a unique run name per SLAM session.

## Offline rebuild

Use the sourced ROS 2 Humble workspace on the Jetson with NumPy and SciPy.
The scripts read closed bags directly and publish no ROS messages.

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
source ~/ws_livox/install/setup.bash
cd artifacts/master_lab
OPENBLAS_NUM_THREADS=1 python3 ../../src/tools/lidar/build_lab_map.py manual01 rebuild
OPENBLAS_NUM_THREADS=1 python3 ../../src/tools/lidar/compare_lab_passes.py lab01_map rebuild
```

From the workspace root on the laptop, regenerate the default display with Node.js.

```bash
node scripts/lab_crop.cjs artifacts/master_lab/manual01_map artifacts/master_lab/lab_master_1214_manual.yaml
node scripts/lab_viewer.cjs artifacts/master_lab/manual01_map/display
```

For ROS playback, use a separate offline ROS domain with no hardware bridges.
The bag includes recorded velocity commands. Restrict playback to sensor topics.

```bash
unset ROS_DISCOVERY_SERVER FASTDDS_DEFAULT_PROFILES_FILE FASTRTPS_DEFAULT_PROFILES_FILE
export ROS_DOMAIN_ID=77 ROS_LOCALHOST_ONLY=1
ros2 bag play artifacts/master_lab/manual01 --topics /livox/lidar /livox/imu /odom /tf /tf_static /scan /map
```
