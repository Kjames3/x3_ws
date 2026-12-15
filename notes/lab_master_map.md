# Lab survey, 14 December 2026

Open `artifacts/master_lab/manual01_map/display/viewer.html` locally in a WebGL browser.
The white marker follows the retained robot poses. The environment is static.
Use Overhead for the floor plan, or lower Cut height to see through tall walls.
The viewer bundles Three.js and its controls and works offline.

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
