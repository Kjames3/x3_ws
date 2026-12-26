# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a **Yahboom X3 Mecanum Robot** workspace running on a **Jetson AGX Orin 64GB** (L4T R36.5.2 / Ubuntu 22.04). It combines a Python WebSocket server, ROS2 Humble middleware, and a browser-based GUI for real-time control, SLAM, and autonomous navigation.

## Build Commands

### Build ROS2 packages (run from workspace root)
```bash
source /opt/ros/humble/setup.bash
source ~/ws_livox/install/setup.bash    # Livox driver, built in its own workspace
colcon build --packages-select yahboomcar_msgs x3_msgs yahboomcar_description yahboomcar_base_node yahboomcar_bringup yahboomcar_nav nav2_mppi_dbas_controller
```

### Full build with dependency installation (includes YDLidar SDK)
```bash
bash scripts/build_ros2.sh
```

### Run tests
```bash
source install/setup.bash
colcon test --packages-select <package_name>
colcon test-result --verbose
```

## Running the System

ROS2 hardware bridge mode is the **default**. The `--sim` flag disables it for simulation.

### Option A — Physical robot with full ROS2 stack (default)
```bash
bash scripts/jetson_bringup.sh [DOMAIN_ID]          # default domain 42
python3 src/server_x3.py --domain-id 42
```

### Option B — Simulation on laptop (cross-machine)
```bash
bash scripts/laptop_sim.sh [DOMAIN_ID]              # on laptop
python3 src/server_x3.py --domain-id 42             # on Jetson
```

### Option C — Full simulation on one machine
```bash
python3 src/server_x3.py --sim
```

### Auto-start via systemd
```bash
# Service file: deploy/systemd/x3_server.service (runs with --domain-id 42 by default)
# Override mode via /etc/systemd/system/x3_server.service.d/override.conf
systemctl start x3_server
# View logs:
journalctl -u x3_server -f
```

## Architecture

### Control Flow
```
Browser (HTTP :8080 for GUI files, WebSocket :8081 for control)
    │
    └─ src/server_x3.py          # Main async WebSocket server
         ├─ Direct serial ──────→ Rosmaster controller (/dev/rosmaster)
         │                        └─ Motors, battery, OLED
         └─ ROS2Bridge (default) → /cmd_vel_safe pub (the driver's only input; the
                                    CBF gate filters everything arriving on /cmd_vel, incl. Nav2);
                                    /scan /odom /odom_raw
                                    /map /voltage /camera/image_raw subs
```

### Repository layout
- `src/*.py` (top level only): the **runtime**, meaning `server_x3.py`, everything it
  imports, and `dynamixel_tilt.py`. systemd units point at these paths.
- `src/tools/<group>/`: everything run by hand. The groups are `calibration`,
  `hw_tests`, `perception` (C1/C3, velocity scoring), `lidar`, `nav` and
  `viewers`. Tools import runtime modules by bare name through a `sys.path`
  header. `tests/conftest.py` puts `src/` and every tools group on the path.
  `server_x3.py` launches `tools/hw_tests/point_to_point_test.py` and
  `tools/perception/ab_comparison_test.py` from the GUI.
- `deploy/`: `systemd/` units, `udev/` rules, `install_service.sh` (copies them into `/etc`).
- `notes/` (incl. `notes/plans/`, `notes/ee244/`), `ideas/` (monthly logs), `scripts/`, `config/`, `tests/`.

### Key Source Files
- **[src/server_x3.py](src/server_x3.py)** — Main WebSocket server. Handles browser connections, telemetry broadcast loop, ROS2Bridge initialization, YOLO inference dispatch, motion watchdog queue (100 Hz drain), SLAM/Nav2 lifecycle.
- **[src/drivers_x3.py](src/drivers_x3.py)** — Hardware abstraction: Rosmaster serial (motors, battery), battery and ToF readers, OLED (its YDLidar and Astra classes are for the old robot), mecanum kinematics.
- **[src/nav2_client.py](src/nav2_client.py)** — Nav2 action client: `navigate_to()`, `set_initial_pose()`, goal tracking with path sampling.
- **[src/navigation_fsm.py](src/navigation_fsm.py)** — YOLO-driven target tracking FSM (IDLE → SEARCHING → APPROACHING → ARRIVED → AVOIDING → RETURNING).
- **[src/frontier_explorer.py](src/frontier_explorer.py)** — Autonomous frontier-based exploration: finds free/unknown boundaries on the SLAM OccupancyGrid, clusters them, and sends nearest centroid to Nav2.
- **[src/trt_detector.py](src/trt_detector.py)** — TensorRT YOLO wrapper loading `.engine` files, mimics Ultralytics API.
- **[src/Rosmaster_Lib.py](src/Rosmaster_Lib.py)** — Yahboom official low-level serial protocol library (motors, IMU, battery).

YOLO models live under `src/yolo_models/` in subdirectories (`cans_models/`, `default/`). The active model is resolved by `find_model_path()` which recursively searches for `<name>.pt`.

### ROS2 Packages
- **yahboomcar_base_node** (C++) — Dead-reckoning odometry from encoder ticks; publishes `/odom_raw` and TF.
- **yahboomcar_msgs** — Custom message types: `Target`, `TargetArray`, `ImageMsg`, `PointArray`, `Position`.
- **yahboomcar_bringup** (Python) — Mcnamu driver node and calibration tools.
- **yahboomcar_nav** (Python) — Launch files for SLAM, Nav2, Gazebo simulation; nav params, EKF config.
- **x3_msgs**, **nav2_mppi_dbas_controller** (C++): person states and the MPPI pedestrian critic; both are needed on the robot.
- **livox_ros_driver2**: in `~/ws_livox`, not this repo. `livox_scan_node` (bringup) turns its cloud into `/scan`.
- **ydlidar_ros2_driver** (C++) — driver for the old lidar, not used.

### Odometry Stack
```
Encoder ticks → base_node_X3 → /odom_raw
Livox IMU → livox_imu_relay → /imu/data_raw → Madgwick filter → /imu/data
/odom_raw + /imu/data → robot_localization EKF → /odom + TF
```

### Multi-Domain ROS2
Default domain is 0. Scripts use domain ID 42 for Jetson/laptop isolation. Server accepts `--domain-id N` flag.

## Hardware
- **Robot**: X3 v2, X-shaped frame, 4-wheel mecanum. Geometry comes from `src/yahboomcar_description/config/x3_v2_cad_frames.yaml` (generated, do not edit) through `x3_v2.urdf.xacro`.
- **Compute**: Jetson AGX Orin 64GB, `jetson@orin` over Tailscale. It has NVENC. The Orin Nano (`x3`) is retired.
- **Controller**: Rosmaster board on `/dev/rosmaster` (`deploy/udev/63-rosmaster.rules`)
- **Lidar**: Livox Mid-360S, fixed and level, optical centre 0.273 m above the floor, on the Orin's Ethernet port. 10 Hz. `livox_scan_node` slices it into `/scan` and publishes the low band as `/livox/obstacles`.
- **IMU**: the Livox's own, 200 Hz, accel in g (`imu:=livox`, the default). The ICM-42688-P is not mounted (`imu:=icm` if it returns).
- **Cameras**: two OAK-D Pro W (front `14442C10B1F4D2D600`, rear `14442C103181D7D600`) and left and right side cameras. The OAK mounts are being replaced (2026-12): measure lens height and pitch before trusting older extrinsics.
- **Power**: 2x 12.8 V 10 Ah LiFePO4 in parallel, power board `X3_RevF`, monitored by a Teensy 4.1 on `X3_Carrier_RevH` over `/dev/ttyTHS1`.
- **Gamepad**: Logitech F710 receiver on the robot's USB hub, X mode, hold LB to drive.

**Not on the robot any more:** YDLidar, Dynamixel tilt mount and OpenRB-150, Astra Pro, both ToF arrays, the optical flow sensor, the OLED. Code for them remains, and the missing-port messages at startup are expected. Before remounting any of them, read `notes/retired_tilt_and_tof_hardware.md`.

**Low obstacles:** without the ToF arrays the CBF does not see low objects near the bumper. `/livox/obstacles` and `/oak/obstacles` feed only the Nav2 costmaps, so manual driving has no such protection. Nothing on the robot detects a drop or stairs.

**Base driver:** it adds about 0.14 m/s (`min_pwm` 28) to any nonzero command when wheel speed control is off. The CBF output is re-checked at the executed speed (`_limit_for_deadband`).

### Settled hardware facts (do not re-derive)
- `base_joint` z = **0.0815 m**: kept as the base frame offset in the v2 model. Sensor heights are measured from the floor.
- Forward odometry scale `linear_scale_x` = **0.93**, measured with lidar and tape 2026-12-23. Multiply forward distances in older recordings by it.
- Rosmaster S1–S4 are PWM-only with **no read-back**; a bus servo there is
  unreachable. `Rosmaster_Lib.__arm_convert_angle` is calibrated for the YB-SD15M
  only. The Orin 40-pin GPIO is **not 5 V tolerant**.
- The 2 ms write gap in `Rosmaster_Lib` is load-bearing; don't delete it. The
  `/cmd_vel` watchdog stops the motors after 500 ms, so scripts must resend at 20 Hz.
- SoC is coulomb-counted on the Teensy because LiFePO4 voltage is nearly flat. The Rosmaster voltage is not a charge reading.
- `ROS2Bridge.stop()` publishes a zero Twist directly and bypasses the CBF. Never
  route a stop through `move(0,0,0)`: the CBF's proactive repulsion can produce motion.
- There is no OLED, so `OLED init failed 0x3C` at boot is expected.

## Key Configuration Files
- **[src/yahboomcar_description/urdf/x3_v2.urdf.xacro](src/yahboomcar_description/urdf/x3_v2.urdf.xacro)** — Robot model and sensor mounts
- **[config/camera_ground_plane.json](config/camera_ground_plane.json)** — Front camera height and pitch; moves together with the URDF
- **[src/yahboomcar_nav/params/nav2_params_x3.yaml](src/yahboomcar_nav/params/nav2_params_x3.yaml)** — Nav2 DWA planner/controller tuning
- **[src/yahboomcar_nav/params/ekf_x3.yaml](src/yahboomcar_nav/params/ekf_x3.yaml)** — EKF fusion config
- **[src/yahboomcar_nav/params/slam_toolbox_params.yaml](src/yahboomcar_nav/params/slam_toolbox_params.yaml)** — SLAM Toolbox config

## Web GUI
- **[src/web/GUI.html](src/web/GUI.html)** — Single-page app: joystick control, camera feed, lidar visualization, SLAM map canvas, Nav2 goal clicking, telemetry display. Served via HTTP :8080 (required so Web Workers can load `lidar-worker.js`).
- **[src/web/main.js](src/web/main.js)** — WebSocket client; camera frames received as **binary** WebSocket messages (not JSON).
- **[src/web/lidar-worker.js](src/web/lidar-worker.js)** — Web Worker that decodes and transforms lidar point arrays off the main thread.

## Maps
Saved maps are stored as `.pgm`/`.yaml` pairs in `src/yahboomcar_nav/maps/`. New maps are created via the "Start SLAM" button in the GUI and saved through the server's map-save handler.

## Videos and clips
- Save every generated video or clip on the laptop, in the run's `artifacts/<name>-<date>/` folder (showcase clips in `renders/`), as H.264 `.mp4`. Never leave the only copy in a temp or scratch folder, on the robot, or on another machine: copy it back.
- Check free space first (`df -h ~`). If saving would leave less than 50 GB free, ask the user before saving; do not delete older clips to make room.
- Give the user the full path. Clips stay out of git unless the user asks.

## Performance Notes (from notes/plans/PERFORMANCE_PLAN.md)
- Camera frame encoding (`cv2.imencode`) runs in a thread executor to avoid blocking the async event loop.
- JPEG frames are sent as **binary WebSocket messages** (not base64 JSON) to save 2–5 ms/frame.
- Lidar point conversion uses vectorized numpy operations.
- Battery voltage is read at 1 Hz (cached), not per-loop.
