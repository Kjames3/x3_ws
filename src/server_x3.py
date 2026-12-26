"""
Viam Rover Control Server - YAHBOOM X3 (Jetson Orin)

This WebSocket server specifically controls the Yahboom X3 robot.
Features:
- 4-Wheel Mecanum Drive (Holonomic)
- Serial Communication with ROS Controller Board
- YDLidar 4ROS Support
- Orbbec Astra Pro (RGB + Depth) Support
- YOLOv11 Detection
"""

import os

# Apply before importing NumPy or anything else that may initialize BLAS.
if 'X3_BLAS_THREADS' in os.environ:
    os.environ.setdefault('OPENBLAS_NUM_THREADS', os.environ['X3_BLAS_THREADS'])
    os.environ.setdefault('OMP_NUM_THREADS', os.environ['X3_BLAS_THREADS'])

import asyncio
import time
import json
try:
    import orjson
    def orjson_dumps(msg):
        return orjson.dumps(msg).decode('utf-8')
except ImportError:
    def orjson_dumps(msg):
        return json.dumps(msg)
import logging
import argparse
import base64
import functools
import http.server
import struct
import numpy as np
import cv2
import websockets
import sys
import signal
import threading
import socket
import re
import subprocess
from multiprocessing import shared_memory
import math
try:
    from dynamixel_servo import (
        XL430, DynamixelError, COUNTS_PER_DEG,
        OPERATING_MODE_POSITION, deg_s_to_profile_velocity,
    )
except ImportError:
    pass

# Shared Memory Buffers for zero-copy IPC (Idea 145)
_shared_bgr_shm = None
_shared_depth_shm = None
_shared_bgr_array = None
_shared_depth_array = None
import yaml
try:
    import torch
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

# Ultralytics SAM3 does a bare `import torchvision` at module load time.
# Mock it if the real package isn't installed so the server still starts.
try:
    import torchvision  # noqa: F401
except ModuleNotFoundError:
    import sys
    from unittest.mock import MagicMock
    _tv = MagicMock()
    _tv.__version__ = "0.15.0"
    sys.modules["torchvision"]            = _tv
    sys.modules["torchvision.ops"]        = MagicMock()
    sys.modules["torchvision.transforms"] = MagicMock()
    sys.modules["torchvision.models"]     = MagicMock()

from ultralytics import YOLO


# =============================================================================
# LOGGING CONFIGURATION
# =============================================================================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

# GUI log console: the server's own records plus the test scripts' output, kept
# in memory and pushed only to clients that have the console open.
from log_stream import LogRing, RingHandler, pump_process
LOG_RING = LogRing(maxlen=2000)
logging.getLogger().addHandler(RingHandler(LOG_RING))
_log_subscribers = {}          # websocket -> last seq sent
LOG_PUSH_INTERVAL_S = 0.3
LOG_BACKLOG_LINES = 500

# Import X3 specific drivers
import cam_decode
from drivers_x3 import (
    Rosmaster, MecanumDrive, YDLidarDriver, AstraCamera, OLEDDisplay, SERIAL_PORT,
    INA226BatteryMonitor, TeensyToFArrays, TEENSY_TOF_PORT, tof_valid_mask,
    frame_to_points, tof_zone_low_edge_points
)
import tof_exempt_zones
from nav2_client import Nav2Client
from frontier_explorer import FrontierExplorer
from marker_patrol import MarkerPatrol
from velocity_estimator import VelocityEstimator
from velocity_timing import PoseHistory, ros_stamp_ns
from person_memory import PersonMemory
from lidar_person_tracker import (CONFIRM_HITS as LIDAR_CONFIRM_HITS, LidarPersonTracker, merge_seeded, to_local as lidar_persons_local,
                                  cbf_estimates as lidar_cbf_estimates)
from people_buffer import people_cloud, merge_lidar_people, cap_velocity as people_cap_velocity
from pathlib import Path

# =============================================================================
# CONFIGURATION
# =============================================================================
parser = argparse.ArgumentParser(description='Yahboom X3 Control Server (ROS2 hardware mode by default)')
parser.add_argument('--sim', action='store_true', help='Run in simulation mode (laptop, Gazebo on demand)')
parser.add_argument('--domain-id', type=int, default=42, dest='domain_id',
                    help='ROS_DOMAIN_ID for multi-machine ROS2 (must match laptop). '
                         'Overrides the ROS_DOMAIN_ID environment variable.')
parser.add_argument('--no-tof', action='store_true', dest='no_tof',
                    help='Disable the dual VL53L5CX ToF arrays (Teensy over USB).')
parser.add_argument('--tof-baseline', default=None, dest='tof_baseline',
                    help='Bare-floor baseline for the lower ToF array, recorded by '
                         'src/tools/calibration/tof_floor_baseline.py. Default config/tof_floor_baseline.json; '
                         'point it at a per-floor copy (e.g. ..._lab_carpet.json) instead of '
                         'copying files around. Missing file = height test only.')
parser.add_argument('--floor', default=None, choices=['apartment_wood', 'lab_carpet', 'auto'],
                    help='Floor surface. Selects the strafe odometry scale in x3_bringup '
                         '(mecanum slip differs ~27%% between them) and, unless '
                         '--tof-baseline is given, config/tof_floor_baseline_<floor>.json. '
                         'auto: start on the last floor (~/.x3_floor.json), then recognise '
                         'the site from the scan (config/site_maps.json "floors") and switch '
                         'both live if it differs.')
parser.add_argument('--tof-port', default=TEENSY_TOF_PORT, dest='tof_port',
                    help='Serial port of the ToF Teensy. Default /dev/teensy_tof from '
                         'deploy/udev/65-teensy-tof.rules; /dev/ttyACMn swaps with the OpenRB-150.')
# CAM1 binary envelope: role index, flags (bit 0 = detection source), JPEG.
CAMERA_ROLES = ('front', 'rear', 'left', 'right')
parser.add_argument('--camera-role', choices=CAMERA_ROLES, default=os.environ.get('X3_PRIMARY_CAMERA_ROLE'),
                    help='Physical role of the primary RGB feed. Enables tagged JPEGs.')
parser.add_argument('--battery-port', default='/dev/ttyTHS1', dest='battery_port',
                    help='UART (or USB) port of the X3 v2 Teensy battery monitor '
                         '(src/battery_monitor). Its SoC replaces the old-pack estimator '
                         'while it streams. "none" disables it. ttyTHS1 is unverified.')
parser.add_argument('--no-oak', action='store_true', dest='no_oak',
                    help='Disable the OAK-D Lite driver (stereo + depth + IMU). '
                         'When enabled (default), the OAK-D is the depth source.')
parser.add_argument('--no-oak-spatial', action='store_true', dest='no_oak_spatial',
                    help='Disable on-device YOLO spatial detection on the OAK-D '
                         '(still streams stereo/depth/IMU).')
parser.add_argument('--c1-recording', action='store_true',
                    help='Enable timestamp-paired OAK RGB/depth diagnostic topics in the existing camera owner.')
parser.add_argument('--c1-subpixel', action='store_true',
                    help='Use 3-bit subpixel stereo for the C1 recording experiment; requires --c1-recording.')
parser.add_argument('--oak-ros-publish', action='store_true', dest='oak_ros_publish',
                    help='Republish the OAK-D streams on ROS2 topics (/oak/depth/image_raw, '
                         '/oak/left|right/image_raw, /oak/imu, /oak/detections) so they can be '
                         'recorded with "ros2 bag record" or viewed in RViz. Off by default — '
                         'the images cost real CPU/bandwidth. See record_bag.sh.')

def _valid_oak_ros_rate(val_str):
    import math
    val = float(val_str)
    if math.isnan(val) or math.isinf(val) or val <= 0.0:
        raise argparse.ArgumentTypeError(f"oak_ros_rate must be a positive finite float, got '{val_str}'")
    return val

parser.add_argument('--oak-ros-rate', type=_valid_oak_ros_rate, default=10.0, dest='oak_ros_rate',
                    help='Publish rate (Hz) for --oak-ros-publish. Default 10.')
parser.add_argument('--oak-ros-no-stereo', action='store_true', dest='oak_ros_no_stereo',
                    help='With --oak-ros-publish, skip the mono left/right images '
                         '(roughly halves the bag size; keeps depth + IMU + detections).')
parser.add_argument('--stream-profile', choices=('low', 'high'),
                    default=os.environ.get('X3_STREAM_PROFILE', 'low'),
                    dest='stream_profile',
                    help="GUI stream quality at startup; the GUI can switch it live. 'low' suits "
                         "a shared/congested WiFi; 'high' (30 fps, larger, sharper frames, denser "
                         "Surroundings cloud) suits a fast local link such as the Slate router.")
parser.add_argument('--webrtc-camera', action='store_true', dest='webrtc_camera',
                    help='Serve the color camera over WebRTC (via mediamtx) instead of '
                         'base64/WebSocket. Releases the Astra so ffmpeg can capture it at '
                         'full framerate; launches mediamtx. GUI shows the WebRTC <video>.')
parser.add_argument('--auto-nav2-map', type=str, default=None, dest='auto_nav2_map',
                    metavar='MAP.yaml',
                    help='Launch Nav2 + AMCL on this map at startup, or "auto" to '
                         'recognise the site (config/site_maps.json) from the '
                         'first scans and use its map for the session. OFF by '
                         'default: AMCL publishes map->odom, and so does '
                         'slam_toolbox, so leaving this on breaks mapping and '
                         'makes RViz drop odom-framed messages.')
parser.add_argument('--oak-cloud', action='store_true', dest='oak_cloud',
                    help='Enable OAK-D point cloud publishing.')
parser.add_argument('--oak-model', default='yolo26n',
                    choices=['yolo26n', 'yolo11n-pose', 'yolo26n-pose', 'yolo26n-pose-512', 'yolo26n-seg', 'yolo11n-seg'],
                    help='On-device OAK YOLO blob under src/blobs/<name>/. The pose '
                         'models also detect people (label "person") and add '
                         'COCO-17 "keypoints" to each detection.')
parser.add_argument('--oak-det-log', default=None, metavar='DIR',
                    help='Append every OAK NN packet (detections, keypoints, depth) '
                         'as NDJSON to DIR/<model>-<time>.ndjson. Summarize with '
                         'src/tools/perception/oak_pose_summary.py.')
parser.add_argument('--traj-shadow', default=None, metavar='DIR', dest='traj_shadow',
                    help='Trajectory GRU shadow mode: predict every tracked person from the '
                         'velocity estimator + /odom and log to DIR/traj-shadow-<time>.ndjson. '
                         'Never touches control. Score with '
                         'src/tools/perception/traj_shadow_score.py.')
parser.add_argument('--traj-model', default=None, metavar='NPZ', dest='traj_model',
                    help='GRU for --traj-shadow (default config/traj_gru_deploy.npz).')
parser.add_argument('--no-c3-live', action='store_true', dest='no_c3_live',
                    help='Disable the diagnostic C3 person tracker (OAK YOLO boxes + '
                         'Kalman). It never reaches the CBF; it only feeds the GUI.')
parser.add_argument('--c3-depth-mode', choices=('window', 'nearest_mode', 'near_part'), default='window',
                    dest='c3_depth_mode',
                    help='How C3 reads a person box\'s depth: fixed torso window median '
                         '(default), the nearest substantial mode of the in-box depth '
                         'histogram (nearest_mode), or the nearer part of a taller '
                         'window (near_part, for people seated with a room behind them).')
parser.add_argument('--c3-no-box-clip', action='store_true', dest='c3_no_box_clip',
                    help='Debug: window the unclipped person box (the pre-fix behaviour '
                         'that slid the torso window onto the wall for top-clipped boxes).')
parser.add_argument('--no-foot-diagnostic', action='store_true',
                    help='Disable read-only depth-backed foot/CBF diagnostic telemetry.')
args = parser.parse_args()
if args.c1_subpixel and not args.c1_recording:
    parser.error("--c1-subpixel requires --c1-recording")
SIM_MODE  = args.sim
ROS2_MODE = not args.sim  # ROS2 hardware bridge is the default; only --sim disables it
OAK_ENABLED = not args.no_oak  # OAK-D Lite supplies stereo/depth/imu unless --no-oak
TOF_ENABLED = not args.no_tof   # dual VL53L5CX 8x8 arrays via the Teensy
OAK_SPATIAL = not args.no_oak_spatial  # on-device YOLO spatial detection (if blob present)
OAK_ROS_PUBLISH = args.oak_ros_publish or args.c1_recording      # republish OAK streams as ROS2 topics (bagging/RViz)
OAK_ROS_RATE = args.oak_ros_rate
OAK_ROS_STEREO = not args.oak_ros_no_stereo
WEBRTC_CAMERA = args.webrtc_camera  # color via WebRTC/mediamtx instead of base64 (releases Astra)
AUTO_NAV2_MAP = args.auto_nav2_map  # None = do not auto-launch Nav2/AMCL (see --auto-nav2-map)

# Apply ROS_DOMAIN_ID early — must be set before rclpy.init() inside ROS2Bridge
if args.domain_id is not None:
    os.environ['ROS_DOMAIN_ID'] = str(args.domain_id)

# Honor explicitly configured DDS transports. Simple discovery uses the ROS
# defaults unless a profile is supplied by the environment; forcing the same
# TCP listening port onto every bringup participant causes binding conflicts.

def _resolve_discovery_server() -> str:
    """Resolve the active IP address to use for the FastDDS Discovery Server.
    Avoids 127.0.0.1 loopback locator advertising to ensure multi-machine connection works.
    """
    env_val = os.environ.get('ROS_DISCOVERY_SERVER')
    if env_val:
        return env_val
    try:
        result = subprocess.run(
            ['hostname', '-I'], capture_output=True, text=True, timeout=2
        )
        ips = result.stdout.strip().split()
        if ips:
            # Filter out docker interface IP if possible, prefer 10.x or 192.x
            for ip in ips:
                if not ip.startswith('172.'):
                    return f"{ip}:11811"
            return f"{ips[0]}:11811"
    except Exception:
        pass
    return "127.0.0.1:11811"

# Opt-out of the FastDDS discovery server in favour of default ROS2 Simple
# discovery.  Set X3_SIMPLE_DISCOVERY=1 to enable.  This is required for
# cross-machine RViz over unicast initial peers: the discovery server's EDP
# forwarding between clients is broken (subscribers stay invisible to
# publishers, so data never flows), whereas Simple discovery + unicast peers
# delivers /tf, /scan, /map reliably.  When unset, behaviour is unchanged.
SIMPLE_DISCOVERY = os.environ.get('X3_SIMPLE_DISCOVERY', '').lower() in ('1', 'true', 'yes', 'on')

if ROS2_MODE:
    if SIMPLE_DISCOVERY:
        os.environ.pop('ROS_DISCOVERY_SERVER', None)
    else:
        os.environ['ROS_DISCOVERY_SERVER'] = _resolve_discovery_server()

# Hardware Ports
# SERIAL_PORT auto-detected in drivers_x3 (/dev/ttyCH341USB0 or /dev/ttyUSB0)
LIDAR_PORT = "/dev/ttyUSB0"   # YDLidar (ROSMASTER is on ttyCH341USB0, so USB0 is free)

# Detection Config
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'yolo_models')

def find_model_path(model_name):
    # Search recursively for {model_name}.pt
    for root, _, files in os.walk(MODELS_DIR):
        if f"{model_name}.pt" in files:
            return os.path.join(root, f"{model_name}.pt")
    # Fallback default
    return os.path.join(MODELS_DIR, f"{model_name}.pt")

YOLO_MODEL = find_model_path("yolo26n")
CONFIDENCE_THRESHOLD = 0.25
INFERENCE_SIZE = 640

# WebSocket port (must match GUI DEFAULT_PORT)
WS_PORT = 8081
# HTTP port for serving static GUI files (required for Web Workers to load)
HTTP_PORT = 8080

# =============================================================================
# GLOBAL STATE
# =============================================================================
ros_board = None
ros_bridge = None   # ROS2Bridge instance (always active unless --sim); used for map streaming
drive = None
lidar = None
camera = None
oak = None          # OakDCamera instance (stereo + depth + IMU); depth source when present
ina226 = None       # INA226 Battery Monitor
teensy_batt = None  # teensy_battery.TeensyBatteryMonitor (X3 v2 pack, own SoC)
tof_array = None    # upper + lower VL53L5CX arrays (see TeensyToFArrays)
_tof_state = None   # {"upper": frame|None, "lower": frame|None} for the readout lane
battery_estimator = None   # battery.BatteryEstimator — coulomb-counted SoC
_batt_cache_a = None       # last measured pack current (A), None = no sensor
_batt_cache_w = None       # last measured pack power (W)
_batt_cache_a_time = 0.0   # own clock: the voltage lane resets _batt_cache_time
_batt_state_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "config", "battery_state.json")
_batt_state_last_save = 0.0
oak_surroundings = None
oak_ros_pub = None  # OakRosPublisher — republishes /oak/* topics (--oak-ros-publish only)
model = None
oled = None
nav2_client = None    # Nav2Client instance (ROS2/sim modes only)
frontier_explorer = None  # FrontierExplorer instance (ROS2/sim modes)
marker_patrol = None      # MarkerPatrol instance (ROS2/sim modes)
_gazebo_proc    = None   # subprocess handle when --sim auto-launches Gazebo
_ros2_stack_proc = None  # subprocess handle for x3_bringup (launched by default in ROS2 mode)
_mediamtx_proc = None    # subprocess handle for mediamtx (WebRTC camera, --webrtc-camera)
_slam_proc      = None   # subprocess handle when SLAM Toolbox is running
_slam_stopping = False
_nav_launch_lock = threading.RLock()
_octomap_proc   = None   # subprocess handle for 3D SLAM (octomap_server)
_shutting_down  = False  # set on SIGINT/SIGTERM/cleanup so motion_loop stops publishing
                         # to /cmd_vel before rclpy is torn down (avoids a publish-on-dead-
                         # context RCLError → C++ abort that orphaned the bringup stack)
velocity_estimator = None  # VelocityEstimator instance (EE244 project)
c3_live = None             # diagnostic C3 person tracker (src/c3_live.py), GUI only
traj_shadow = None         # traj_shadow.TrajShadow: GRU predictions logged, never acted on
person_paths = None        # person_paths.PersonPaths (X3_PERSON_PATH): GUI path ribbons, display only
foot_diagnostic = None     # isolated shadow evaluator; NEVER passed to drive/CBF
active_velocity_model_name = "velocity_mlp_v3"  # currently loaded torchscript velocity model
# v3 deployed 2026-09-04. Measured against v1 on one recorded capture replayed
# offline (src/tools/perception/score_velocity_models.py): closer to truth at range (+15% vs
# +33% at a 4.0 m gate) and far fewer phantoms on a static scene (raw p95
# 0.179 vs 0.728, 7 vs 69 frames >0.30 m/s). Its scaler is paired by name --
# do NOT point this at a model whose scaler_params_<suffix>.json is missing.
velocity_estimation_enabled = True  # A/B toggle: False = reactive, True = predictive
# Range limit for obstacles fed to the CBF, in metres. Deliberately SEPARATE
# from the estimator's own range: this one is a safety parameter and 1.8 m
# preserves the behaviour the CBF was tuned against. Raising it is a driving
# change and needs a driving test -- see F7, where a stale obstacle set drove
# the robot into a wall.
CBF_SPEED_RANGE_M = 1.8
# Slowest estimated speed that counts as moving for the CBF.
CBF_MOVER_MIN_SPEED = 0.15
# A track's velocity moves the robot, so it has to be a velocity of that
# person. Frames are the estimator's (10 Hz).
CBF_MOVER_MIN_PERSON_FRAMES = 5   # tagged a person for this long
CBF_MOVER_JUMP_HOLD_FRAMES = 10   # since the track last jumped: one history window


# How hard the CBF is overriding the commands it gets (Nav2's above all). An
# infeasible solve is logged by cbf_filter, but a feasible solve that shrinks
# Nav2's command to near zero -- what a planner/CBF disagreement looks like --
# was silent. One INFO line per window while commands are being cut.
CBF_CUT_LOG_PERIOD_S = float(os.environ.get('X3_CBF_CUT_LOG_PERIOD_S', 10.0))
_cbf_cut = {'n': 0, 'cut50': 0, 'stopped': 0, 'asked': 0.0, 'got': 0.0,
            'yaw_cut': 0, 'since': time.monotonic()}


def _log_cbf_cut(asked, got, w_asked, w_got):
    """Count one filtered command; log the window when any were cut hard."""
    st = _cbf_cut
    if asked > 0.02:
        st['n'] += 1
        st['asked'] += asked
        st['got'] += got
        if got < 0.5 * asked:
            st['cut50'] += 1
        if got < 0.01:
            st['stopped'] += 1
    if w_asked > 0.05 and w_got < 0.5 * w_asked:
        st['yaw_cut'] += 1
    now = time.monotonic()
    if now - st['since'] < CBF_CUT_LOG_PERIOD_S:
        return
    if st['n'] and (st['cut50'] or st['yaw_cut']):
        logger.info("[cbf-cut] %.0f s: %d moving cmds, %d cut >50%% (%d to a stop), "
                    "mean speed asked %.2f got %.2f m/s, %d yaw cuts",
                    now - st['since'], st['n'], st['cut50'], st['stopped'],
                    st['asked'] / st['n'], st['got'] / st['n'], st['yaw_cut'])
    st.update(n=0, cut50=0, stopped=0, asked=0.0, got=0.0, yaw_cut=0, since=now)


def _cbf_movers(estimates):
    """Velocity-estimator tracks the CBF treats as MOVING obstacles.

    Returns [((x, y), (vx, vy)), ...] in base axes.  The estimator's history is
    ego-compensated, so this is the obstacle's own velocity: the v_i of the
    constraint n.(u - v_i) + gamma*h/(2d) >= 0.  (Until 2026-10-11 a mover's
    positions 0.5/1.0/1.5 s ahead were added as three static points instead.)

    Everything left out here still reaches the CBF at its current position
    through /scan and the ToF arrays; it only loses the velocity term.

    - Range.  The gate used to live inside the estimator, which meant the
      limit the CBF needs also silenced telemetry and made every accuracy
      measurement wrong (a walker at 1.5-3.5 m read -30% because 82% of its
      frames were forced to 0.0).  It is applied HERE, at the only
      safety-critical consumer.
    - People only.  A velocity now moves the robot directly, command or no
      command, so only tracks the camera's detector confirmed as a person
      carry one.  "static" depth blobs (door frames, chair legs, wall ends)
      jitter past 0.15 m/s and made the robot swerve at nothing; on 2026-10-11
      a "dynamic" track -- a shopping bag stirred by the air conditioner --
      made the parked robot back away.  Untagged tracks (no live detector)
      are left out for the same reason.
    - That person's own velocity.  Crossing 1 m in front of a bag 2.4 m away
      (2026-10-12, walk-pr-r4) pulled the bag's track to the walker's depth
      and handed it the person tag: a 1 m/s head-on approach that was not
      there, kept for another second after the walker had gone. The parked
      robot backed off 0.25 m. So no velocity from a track that was not
      matched this frame, that has been a person for under half a second, or
      that jumped within the last history window.
    """
    movers = []
    for est in estimates:
        if est.get("z", 0.0) > CBF_SPEED_RANGE_M:
            continue
        if est.get("category") != "person":
            continue
        if (est.get("age", 0) > 0
                or est.get("person_frames", CBF_MOVER_MIN_PERSON_FRAMES) < CBF_MOVER_MIN_PERSON_FRAMES
                or est.get("jump_age", CBF_MOVER_JUMP_HOLD_FRAMES) < CBF_MOVER_JUMP_HOLD_FRAMES):
            continue
        if est.get("speed", 0.0) > CBF_MOVER_MIN_SPEED:
            x = float(est.get("z", est.get("y", 0.0)))
            y = -float(est.get("x", 0.0))
            movers.append(((x, y), (float(est.get("vx", 0.0)), float(est.get("vy", 0.0)))))
    return movers
# People the tracker loses or re-labels stay in the CBF (person_memory.py): a mover that
# vanishes is held ~1.5 s as a person-sized obstacle, and a new track id near a recent
# one inherits its velocity while its own is still gated.  Lab logs 2026-10-22: 21% of the
# time without a person estimate, 39% of dropouts started inside 1 m, 89% of long ones
# came back under a new id.  X3_PERSON_MEMORY=0 restores _cbf_movers() alone.
PERSON_MEMORY_ENABLED = os.environ.get('X3_PERSON_MEMORY', '1') != '0'
_person_memory = PersonMemory(range_m=CBF_SPEED_RANGE_M, min_speed=CBF_MOVER_MIN_SPEED)
_person_memory_lock = threading.Lock()
_person_memory_logged = (0, 0)

# Lidar-held people (lidar_person_tracker.py): a C3 camera detection that lands on a
# person-sized Livox cluster (/livox/person_candidates, from livox_scan_node) starts a
# track the lidar then keeps -- id, position, velocity -- for up to 3 s after the camera
# last saw the person, through the camera's <1 m blind range and its id changes.
# X3_LIDAR_PERSONS=0 turns the tracker off (shadow: GUI + log only).
# X3_LIDAR_PERSONS_CBF=1 also hands confirmed tracks to PersonMemory/the CBF where the
# camera estimator has no person of its own.  Off until walk-up tested.  The file
# LIDAR_PERSONS_CBF_FILE ('1' or '0') overrides it live, checked once a second, so an
# on/off A/B runs in one session without restarting Nav2 (/tmp: gone after a reboot).
LIDAR_PERSONS_ENABLED = os.environ.get('X3_LIDAR_PERSONS', '1') != '0'
LIDAR_PERSONS_CBF = LIDAR_PERSONS_ENABLED and os.environ.get('X3_LIDAR_PERSONS_CBF', '0') == '1'
# X3_SEEDED_TRACKER=1 feeds the camera-seeded candidates (/livox/person_candidates_seeded)
# into the tracker as well, and associates camera people with tracks along the camera ray
# (lidar_person_tracker.snap_to_ray). Off by default; 2026-11-22 couch/lab runs, PROGRESS.md.
SEEDED_TRACKER = LIDAR_PERSONS_ENABLED and os.environ.get('X3_SEEDED_TRACKER', '0') == '1'
# X3_SIDE_PERSONS=1: YOLO people on the left/right mono side cameras (~5 Hz each, GPU via
# TensorRT; no engine = off) go to livox_scan_node as bearing-only rays
# (/side/<role>/person_rays, side_person_rays.py); the bodies it finds along each ray
# (/livox/person_candidates_side) join the tracker's candidates AND camera anchors
# (ids 'left:<n>' / 'right:<n>'), so a person only a side camera sees can start a track.
# Off by default; not yet tested live (2026-11-22).
SIDE_PERSONS = LIDAR_PERSONS_ENABLED and os.environ.get('X3_SIDE_PERSONS', '0') == '1'
# X3_REAR_PERSONS=1 (needs X3_SIDE_PERSONS and X3_REAR_OAK_ID): the rear OAK's RGB joins the
# same ray path as role 'rear' (anchors 'rear:<n>'), detected on the GPU like the sides;
# its stereo depth is not used yet (the lidar finds the body along the ray).
REAR_PERSONS = SIDE_PERSONS and os.environ.get('X3_REAR_PERSONS', '0') == '1'
# X3_FRONT_RAYS=1 (needs X3_SIDE_PERSONS): front OAK people the depth cannot place (past ~4 m)
# join the same ray path as role 'front' (side_person_rays.FrontRays).  Off by default: tested
# on recordings 2026-12-26, not yet live.
FRONT_RAYS = SIDE_PERSONS and os.environ.get('X3_FRONT_RAYS', '0') == '1'
REAR_DETECT_WH = (1280, 720)   # == config/oak_rear_rgb_intrinsics.json
SIDE_PERSON_HZ = 5.0       # detections per camera per second
SIDE_PERSON_CONF = 0.4     # person box confidence of yolo26n; a pose model (X3_SIDE_MODEL) brings its own
SIDE_FRAME_MAX_AGE_S = 0.3
# Side rows come from the same Livox frame as the candidates, but their callback can run
# after the candidates' one (on the 11-22 desk run ~30% of seeded rows missed a 0.05 s
# gate), so one frame of lag is accepted, as merge_seeded does.
SIDE_ROWS_MAX_AGE_S = 0.15
# role -> (upright image, monotonic capture time), written by the side capture threads.
_side_frames = {}
# X3_TRACK_SEEDS (default on, needs X3_SEEDED_TRACKER): confirmed lidar person tracks join
# the camera seeds on /c3/person_seeds, so livox_scan_node cuts their body out of a cluster
# they have merged into (a person standing against the desks joins one 7-9 m component
# that extract rejects). Offline 2026-11-24: crowd-r3 lidar losses 17 -> 3, desk 3 -> 0,
# walk 11 -> 3, empty runs still 0 tracks. A track still ends 30 s after its last camera
# sighting, which bounds one stuck on furniture.
TRACK_SEEDS = SEEDED_TRACKER and os.environ.get('X3_TRACK_SEEDS', '1') != '0'
TRACK_SEED_DEDUP_M = 0.5   # a track this close to a camera seed adds nothing
LIDAR_PERSONS_CBF_FILE = '/tmp/x3_lidar_persons_cbf'
_lidar_cbf = {'t': -1.0, 'on': LIDAR_PERSONS_CBF, 'fed': 0, 'ticks': 0, 'logged': 0.0}


def _lidar_cbf_on():
    st = _lidar_cbf
    now = time.monotonic()
    if now - st['t'] >= 1.0:
        st['t'] = now
        try:
            with open(LIDAR_PERSONS_CBF_FILE) as f:
                v = f.read().strip()
        except OSError:
            v = None
        on = LIDAR_PERSONS_ENABLED and (v == '1' if v in ('0', '1') else LIDAR_PERSONS_CBF)
        if on != st['on']:
            logger.info("[lidar-persons] CBF feed %s", 'ON' if on else 'off')
            st['on'] = on
    return st['on']
_lidar_persons = LidarPersonTracker.from_env()
_lidar_persons_lock = threading.Lock()
_lidar_persons_logged = {'t': 0.0, 'stats': None, 'rec_t': 0.0, 'rec_path': None, 'rec': None}
# While this file exists (scripts/record_person_lidar.sh writes it) every tracker frame --
# candidates, C3 tracks, results -- is appended as NDJSON to the path it contains, so
# src/tools/perception/lidar_person_replay.py can rerun the tracker exactly.
LIDAR_PERSONS_RECORD_FLAG = '/tmp/x3_lidar_persons_record'

# Social buffer round tracked people (people_buffer.py): the same people the memory keeps are
# marked as disks (with predicted positions for trusted walkers) in both Nav2 costmaps via
# /people/obstacles, and the robot's speed is capped as the nearest person gets close
# (retreats are never capped).  2026-10-22 walk-up: it passed a walker at 0.21 m, 0.15-0.26 m/s.
PEOPLE_COSTMAP_ENABLED = os.environ.get('X3_PEOPLE_COSTMAP', '1') != '0'
PEOPLE_SPEED_CAP_ENABLED = os.environ.get('X3_PEOPLE_SPEED_CAP', '1') != '0'
PEOPLE_CLOUD_PERIOD_S = 0.1
# Confirmed lidar person tracks are drawn in /people/obstacles too (costmaps only; the CBF
# and speed cap still take them only with X3_LIDAR_PERSONS_CBF).  X3_LIDAR_PEOPLE_COSTMAP=0 off.
LIDAR_PEOPLE_COSTMAP = os.environ.get('X3_LIDAR_PEOPLE_COSTMAP', '1') != '0'

# Safety gate on the driver's command input.  The driver listens on /cmd_vel_safe and the
# only publisher there is this server, so EVERYTHING that publishes /cmd_vel -- Nav2's
# velocity smoother and its recovery behaviours (hard-wired to /cmd_vel in nav2_bringup),
# scripts -- reaches the wheels through the CBF (static obstacles, ToF, tracked people and
# the person memory).  Before 2026-10-22 Nav2 drove the base directly: in the demo a
# professor walked at the robot in Nav2 mode and only the lidar costmap reacted.
# X3_CMD_VEL_GATE=0 restores the direct wiring (the launch files read the same variable).
CMD_VEL_GATE = os.environ.get('X3_CMD_VEL_GATE', '1') != '0'
CMD_VEL_OUT_TOPIC = '/cmd_vel_safe' if CMD_VEL_GATE else '/cmd_vel'


def _gate_route(motors_enabled, standalone_test):
    """What the gate does with a message arriving on /cmd_vel: 'zero' (motors disabled),
    'raw' (a standalone bench script that measures the base itself) or 'cbf'."""
    if not motors_enabled:
        return 'zero'
    if standalone_test:
        return 'raw'
    return 'cbf'
# Person tags from YOLO older than this are ignored (tracks read "unknown").
YOLO_TAG_STALE_S = 1.0
_p2p_proc = None           # point-to-point test subprocess handle
_ab_test_proc = None       # A/B comparison test subprocess handle
_ab_test_mode = None       # A/B comparison test mode ("reactive" or "predictive")

detection_enabled = False
depth_enabled = False
# GUI stream profiles.  'low' is the pre-Slate behaviour, sized for congested WiFi.
STREAM_PROFILES = {
    'low':  {'fps': 15, 'quality': 70, 'primary_height': 240, 'rear_size': (480, 300),
             'surroundings_cap': 12000},
    # 'high': the primary (right Arducam, 1280x800) at its native height, not 480
    # (2026-11-23: on the Slate with eno1 UDP offload off there is bandwidth for it).
    'high': {'fps': 30, 'quality': 85, 'primary_height': 800, 'rear_size': (960, 600),
             'surroundings_cap': 24000},
}
stream_profile = args.stream_profile
stereo_enabled = False   # OAK-D left/right mono streaming to the GUI (off by default; bandwidth)
lidar_3d_scan_enabled = False
# Tilt sweep geometry.  +/-45 deg about level covers a 0.8 m tabletop from
# 0.61 m out and a 2.4 m ceiling from 2.2 m out, given the lidar at z=0.191.
# The step sets vertical resolution: 1.0 deg is ~5 cm at 3 m, 0.5 deg ~2.6 cm.
LIDAR_SWEEP_DEG = 45.0
LIDAR_SWEEP_STEP_DEG = 1.0
LIDAR_SWEEP_SETTLE_S = 0.15   # moving-flag startup grace for each 1 deg step
LIDAR_SWEEP_DWELL_S = 0.25    # leaves capture margin after a 156 ms scan window
LIDAR_SWEEP_SPEED_DEG_S = 40.0
LIDAR_SWEEP_ACCELERATION = 40  # deterministic, moderate XL430 profile ramp

# ── Sweep style, switchable from the GUI for A/B testing ────────────────────
# "step"       = step-and-stare (the production path; every ray in a dwell
#                shares one exact transform, so the cloud needs no deskewing)
# "continuous" = drive endpoint-to-endpoint without stopping, deliberately
#                smearing each 156 ms scan across speed*0.156 deg of pitch.
# The point of the toggle is to SEE that smear: at 40 deg/s a scan spans
# 6.25 deg, which at 3 m is ~33 cm of height error per revolution.
lidar_sweep_mode = "step"
lidar_sweep_speed_deg_s = LIDAR_SWEEP_SPEED_DEG_S
LIDAR_SWEEP_SPEED_MIN_DEG_S = 2.0
LIDAR_SWEEP_SPEED_MAX_DEG_S = 90.0
# lidar_3d_processor_node drops every cloud captured while the mount is
# travelling (require_settled). Runtime mode changes affect 3D only;
# failures stop the sweep instead of falsifying measurement state.
_sweep_settled_bypass = False   # Retained in telemetry for compatibility.

# How old /scan-derived obstacles may be before the CBF stops trusting them.
# /scan_raw measures ~6.4 Hz (156 ms), so 0.5 s allows ~3 missed scans.
OBSTACLE_STALE_S = 0.5
# ToF points fed to the CBF.  Only points ABOVE the floor cutoff count (the floor
# lands at z = -0.015..0 m through TF; per-array cutoffs below), judged along
# each zone's LOWEST ray (tof_geometry.zone_low_edge_points: grazing zones read
# the near end of their floor strip and otherwise fake a 6 cm edge), inside the
# same 1.0 m the /scan feed uses.  Dropped after TOF_CBF_STALE_S so a Teensy
# dropout can never freeze a phantom obstacle (F7); scan protection is
# unaffected either way.  Deduplicated on a TOF_CBF_GRID_M grid: coincident
# points are identical SLSQP constraints, so this bounds solver cost without
# pruning any direction (never sector-prune the CBF).
# Per-array floor cutoff.  The lower array (40 deg, 6.6 cm up) only ever sees the
# bottom ~3 cm of anything, so at 0.04 it could flag nothing and objects 3-5 cm
# tall were caught by neither array.  At 0.025 a 3 cm block was still driven
# into (drive test 2026-09-22): its top row reaches 3 cm only within ~10 cm of
# the bumper.  0.015 extends that to ~13 cm (simulated).  Its bare floor is
# clean: over 48,041 lowest-ray points (60 s) the maximum was -0.004 m, 1.9 cm
# below this cutoff -- but rug edges, thresholds and cables >= 1.5 cm within
# ~13 cm of the bumper WILL brake.  Its steep view ends ~0.34 m from centre, so
# it cannot brake on anything further out.  The upper keeps 0.04: its grazing
# rows are the ones that fake floor edges.
TOF_CBF_MIN_Z_M = {'upper': 0.04, 'lower': 0.015}
# Lower array only: a zone is ALSO an obstacle when it reads this much shorter
# than its own bare-floor depth (config/tof_floor_baseline.json, recorded with
# src/tools/calibration/tof_floor_baseline.py).  Catches what the height test cannot: a 3 cm
# block shortened its zones by 16-41 mm, while on bare floor no zone came
# within 6 mm of the baseline over 268 frames (2026-09-22).
TOF_FLOOR_DEFICIT_MM = 12.0
# If the MEDIAN zone is off the baseline by this much, the whole view has
# shifted -- the chassis is tilting over a bump or onto a ramp -- so the deficit
# test sits that frame out and only the height test runs.  Bare floor: +-0.2 mm.
TOF_FLOOR_TILT_MM = 10.0
FLOOR_STATE_PATH = os.path.expanduser('~/.x3_floor.json')
# Strafe odometry scale per floor, measured against FAST-LIO 2026-10-30.  Keep in
# step with STRAFE_SCALE in yahboomcar_nav/launch/x3_bringup.launch.py, which
# applies it at startup; this copy is for the live switch in _auto_floor().
FLOOR_STRAFE_SCALE = {'apartment_wood': 0.98, 'lab_carpet': 1.0}  # new chassis: wood 0.98 measured 2026-11-20 (3 clean 2 m strafes 0.958-0.985); carpet not yet
FLOORS = tuple(FLOOR_STRAFE_SCALE)


def _saved_floor():
    try:
        with open(FLOOR_STATE_PATH) as f:
            fl = json.load(f).get('floor')
        return fl if fl in FLOORS else None
    except (OSError, ValueError):
        return None


# The floor in effect right now.  --floor auto starts on the last one seen and
# _auto_floor() corrects it once the site is recognised.
FLOOR = _saved_floor() if args.floor == 'auto' else args.floor


def _tof_baseline_path(floor):
    return args.tof_baseline or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), '..', 'config',
        f'tof_floor_baseline_{floor}.json' if floor else 'tof_floor_baseline.json')


TOF_FLOOR_BASELINE_PATH = args.tof_baseline or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', 'config',
    f'tof_floor_baseline_{FLOOR}.json' if FLOOR else 'tof_floor_baseline.json')
TOF_CBF_MAX_RANGE_M = 1.0
TOF_CBF_STALE_S = 0.3
TOF_CBF_GRID_M = 0.05
# A zone must pass the above-floor test in this many CONSECUTIVE frames.  The
# upper array throws single-frame ghosts (row-3 depths shorter than any floor
# it can see; likely crosstalk from the unsynchronised lower array): measured
# 2026-09-22 on bare floor, 57 hit runs in 60 s, of lengths 1 x54, 2 x2, 3 x1.
# Costs (N-1) frames of latency, ~133 ms at 15 Hz.
TOF_CBF_PERSIST_FRAMES = 3
# ...and once confirmed, a grid cell is HELD this long after its last sighting.
# The drive test lost the box for single frames as it crossed zone boundaries,
# and each dropout released the brake.  Same horizon as TOF_CBF_STALE_S, so a
# held cell can never outlive the freshness rule.
TOF_CBF_HOLD_S = 0.3
# Speed the base driver adds to ANY nonzero wheel command: Mcnamu_driver_X3
# adds min_pwm = 28 to overcome static friction, at SCALE = 200 PWM per m/s.
# Executed speed is therefore ~|cmd| + 0.14 m/s, and a CBF that shrinks 0.02
# to 0.005 changes nothing on the floor.  Measured 2026-09-22: cmd 0.01-0.02
# drove at ~0.11 m/s, and the robot hit a box the CBF was tracking.  Keep in
# step with the driver's min_pwm / SCALE.
# That is the OPEN-LOOP driver. The bringup runs the closed-loop wheel speed
# controller (x3_bringup.launch.py speed_control: True), which executes the
# command itself, so the default is 0. With 0.14 the CBF's 0.14-0.19 m/s
# bound through the 0.88 m apartment doorway became 0.00-0.05 m/s, a 15 s crawl
# (bag doorway_20261122_020804). Set X3_CMD_DEADBAND_MPS=0.14 with speed_control off.
CMD_DEADBAND_MPS = float(os.environ.get('X3_CMD_DEADBAND_MPS', 0.0))
# That figure does not hold on every floor: on the apartment's wood,
# 2026-10-11, commands of 0.01-0.04 m/s ran at 0.23-0.27 m/s (about
# 0.22 + 1.2 * cmd).  X3_CMD_DEADBAND_MPS overrides it per site.
# Smallest command worth sending. The open-loop driver ignores |v| <= 0.001
# m/s and runs anything above it at the deadband speed, so 0.002 is enough
# there. With the driver's closed-loop wheel speed (speed_control) a command
# is the speed, the deadband is 0, and this is the slowest speed the base
# holds smoothly (0.05 m/s tracked cleanly on 2026-10-11; 0.03 is the floor).
CMD_MIN_MPS = float(os.environ.get('X3_CMD_MIN_MPS', 0.002))
# CBF tuning, overridable per site without a code change (scripts/cbf_tune.sh).
CBF_GAMMA = float(os.environ.get('X3_CBF_GAMMA', 1.0))
CBF_SAFE_DISTANCE_M = float(os.environ.get('X3_CBF_SAFE_DISTANCE_M', 0.30))
# The chassis outline the CBF keeps obstacles clear of: each side's distance
# from the base centre in metres -- front, rear, left, right (body x forward).
# Measured 2026-10-11 by pushing each side against a wall and reading it with
# the lidar (src/tools/calibration/footprint_measure.py): 0.153, 0.124, 0.102, 0.097, rounded up.
# Front and rear are relative to where _scan_cb puts the lidar (LIDAR_X_M),
# so a lidar point and this outline share any error in that figure.
# The nose is the ToF bracket. Two values mean half length, half width.
# 'circle' goes back to CBF_SAFE_DISTANCE_M round the centre, which stalls in
# a 0.76 m doorway unless the robot is within ~6 cm of its middle.
# X3 v2 locked geometry (Design_v2, 2026-11-18): the CAD extent is x +-0.320
# (wheel rims front/rear) and y +-0.293 (wheel outer faces, rounded up to
# 0.30) from the wheel
# centroid; see yahboomcar_description/config/x3_v2_cad_frames.yaml. The wide
# 2026-11-13 frame was '0.41,0.41,0.37,0.37'; the old X3 '0.16,0.13,0.11,0.11'.
# 2026-11-22: sides 0.293 (the measured wheel faces, no longer rounded up to
# 0.30) so the robot fits an 0.88 m doorway (apartment, doorway bag
# ~/bags/doorway/doorway_20261122_015832 on the robot).
_fp = os.environ.get('X3_CBF_FOOTPRINT', '0.32,0.32,0.293,0.293').strip().lower()
CBF_FOOTPRINT = None if _fp == 'circle' else tuple(float(v) for v in _fp.split(','))
# Yaw error of the lidar mount, added to every lidar bearing before it becomes
# a CBF obstacle. Measured 2026-10-11 with src/tools/calibration/lidar_yaw_calib.py: +4.85 deg
# (four 0.9 m legs: 4.36, 5.26, 4.48, 5.32; forward legs read ~0.9 deg less
# than backward ones). The same day a wall held square to the nose read +5.4
# and to the tail +4.8; mapping work had it at 3.8-4.3. Uncorrected, a point
# 0.5 m away sits 4 cm off to the side. The URDF's laser_joint (what SLAM,
# Nav2 and RViz use) still says exactly 180 deg.
LIDAR_YAW_OFFSET_RAD = math.radians(float(os.environ.get('X3_LIDAR_YAW_OFFSET_DEG', 4.85)))
# base_link -> laser_link x for the paths that turn /scan into base coordinates
# WITHOUT TF (_scan_cb's CBF obstacles, site recognition, the initial-pose
# seed). Must equal laser_joint in the URDF the bringup loads
# (tests/test_x3_v2_urdf.py checks it): x3_v2 puts the Livox over the wheel
# centroid (Design_v2 CAD, -0.0025); the old X3 Plus URDF had 0.0435.
LIDAR_X_M = float(os.environ.get('X3_LIDAR_X_M', -0.0025))
# While this file exists the CBF is bypassed for manual driving (calibration
# runs). Remove it to re-arm; nothing else changes.
CBF_OFF_FILE = os.environ.get('X3_CBF_OFF_FILE', '/tmp/x3_cbf_off')
CBF_FLAG_CACHE = os.environ.get('X3_CBF_FLAG_CACHE', '0') == '1'
_cbf_off_cache = (False, float('-inf'))  # (file_exists, last_check_monotonic)


def _cbf_off() -> bool:
    global _cbf_off_cache
    if not CBF_FLAG_CACHE:
        return os.path.exists(CBF_OFF_FILE)
    off, checked_at = _cbf_off_cache
    now = time.monotonic()
    if now - checked_at >= 1.0:
        off = os.path.exists(CBF_OFF_FILE)
        _cbf_off_cache = (off, now)
    return off


# Clearance kept round that outline. 0.05 (was 0.10): at 0.10 the CBF needed
# 0.79 m of clear width, leaving +-4.5 cm of centring in the 0.88 m apartment
# doorway (2026-11-22).
CBF_MARGIN_M = float(os.environ.get('X3_CBF_MARGIN_M', 0.05))
# A walking person reaches the CBF as one point at the torso's depth, with
# legs and feet ahead of it, so it is kept clear by a body radius too, and it
# has its own gamma: the retreat starts at (closing speed / gamma) from the
# margin. Walking test 2026-10-12 with neither (point, gamma 2): a 1 m/s walker
# got 0.05-0.10 m/s of retreat from 0.7 m, and the lidar had their legs 5 cm
# from the outline while the track read 0.55 m.
CBF_PERSON_RADIUS_M = float(os.environ.get('X3_CBF_PERSON_RADIUS_M', 0.25))
CBF_PERSON_GAMMA = float(os.environ.get('X3_CBF_PERSON_GAMMA', 1.0))

# Which websocket asked for the running sweep, so it can be cancelled when
# that client goes away, and a wall-clock backstop for every other way a
# sweep can be orphaned (crashed client, lost disable, forgotten tab).
_sweep_owner = None
_sweep_started_at = 0.0
_sweep_request_id = 0
_sweep_gate_lock = asyncio.Lock()
LIDAR_SWEEP_MAX_S = 600.0

# ── Tilt sampler: the servo's read path, owned by ONE thread ───────────────
# The tilt angle used to be read inside lidar_scan_loop's 0.1 s asyncio cycle,
# which measured 6.4 Hz with a 429 ms worst gap (std 66 ms) -- at 45 deg/s that
# is 20 deg of pitch across one gap, and interpolating linearly through it puts
# ~54 cm of error at 3 m into any deskewed cloud, WORSE than the smear being
# corrected.  A dedicated thread at a fixed period fixes both the rate and the
# regularity, and stamps the sample at the instant it was measured rather than
# whenever the event loop got round to publishing it.
#
# dynamixel_sdk BUSY-WAITS on the read (measured 97% CPU for the whole round
# trip), so the poll rate costs real CPU: at 1 Mbps one read_pos is 1.49 ms, so
# 50 Hz is ~7.5% of a core.  At the old 57600 it was 6.14 ms and ~31%.  Do not
# raise TILT_SAMPLE_HZ without re-checking that arithmetic.
# TILT_SAMPLE_HZ is a TARGET, not what you get.  Measured in-process
# 2026-08-29: 38.4 Hz, period p50 20.0 ms (exactly on target) but p95 86 ms,
# p99 105 ms.  The median proves the thread's scheduling is fine; the tail is
# the read itself stretching from **1.49 ms standalone to 8.0 ms in-process**,
# because dynamixel_sdk's read is a Python-level busy-wait poll competing for
# the GIL with ~16 other working threads (oakd alone is 52% of a core).
#
# `sys.setswitchinterval(0.001)` was TRIED and does NOT help: 38.2 Hz, read
# 8.31 ms, tail actually worse (max 350 ms). Do not retry it.  The only real
# fix is moving this sampler into its own process, which is why the plan has
# that as a separate step -- see notes/ and the memory entry.
TILT_SAMPLE_HZ = 50.0
_servo_lock = threading.Lock()       # every touch of the Dynamixel bus
_tilt_lock = threading.Lock()        # guards _tilt_sample
_tilt_sample = {
    "counts": None,      # raw servo counts, None until the first good read
    "deg": 0.0,          # signed degrees about the calibrated level
    "moving": False,     # the XL430's Moving flag (only polled when needed)
    "t": 0.0,            # time.monotonic() midpoint of the read
    "reads": 0,
    "errors": 0,
}
# read_moving costs a second round trip (1.49 -> 2.87 ms) and only the
# step-and-stare state machine needs it, so lidar_scan_loop turns it on for
# exactly as long as it has an outstanding goal.  In continuous mode the mount
# never stops and the flag is meaningless, so it stays off.
_tilt_need_moving = False
_tilt_gate_moving = False   # what to publish as the /scan gate's "discard" flag


# Wall-clock stamp of the last non-zero MANUAL motion command (set in
# _enqueue_motion).  -inf so a fresh process is never considered "just driven".
_last_teleop_motion_t = float('-inf')
# How long after a teleop command the mount stays locked out.  Joystick input
# arrives at 20-50 Hz, so anything above ~0.2 s makes a continuous drive read as
# continuously moving; 1.5 s also covers the gap between D-pad taps and lets the
# chassis actually come to rest before a station is captured.
TELEOP_TILT_LOCKOUT_S = 1.5


def _sweep_config_payload(note=None):
    """Current sweep style + the derived numbers the GUI shows as a hint."""
    scan_s = 0.156   # one YDLidar revolution at ~6.4 Hz
    smear_deg = lidar_sweep_speed_deg_s * scan_s
    return {
        "type": "sweep_config",
        "mode": lidar_sweep_mode,
        "speed_deg_s": round(lidar_sweep_speed_deg_s, 1),
        "speed_min": LIDAR_SWEEP_SPEED_MIN_DEG_S,
        "speed_max": LIDAR_SWEEP_SPEED_MAX_DEG_S,
        "step_deg": LIDAR_SWEEP_STEP_DEG,
        "dwell_s": LIDAR_SWEEP_DWELL_S,
        # What the mode actually costs, so the GUI can state it rather than
        # making the operator remember it.
        "smear_deg": round(smear_deg, 2) if lidar_sweep_mode == "continuous" else 0.0,
        "smear_cm_at_3m": round(300.0 * math.tan(math.radians(smear_deg)), 1)
                          if lidar_sweep_mode == "continuous" else 0.0,
        "settled_bypass": _sweep_settled_bypass,
        "scanning": lidar_3d_scan_enabled,
        "note": note,
    }


async def _broadcast_sweep_config(note=None):
    payload = json.dumps(_sweep_config_payload(note))
    for ws in list(connected_clients):
        try:
            await ws.send(payload)
        except Exception:
            pass


async def _set_processor_require_settled(value):
    """Turn lidar_3d_processor_node's moving-scan gate on or off at runtime.

    Returns (ok, detail). A failure stops the sweep; measurement state must
    never be falsified to bypass a failed parameter update.

    Done over the CLI rather than an rclpy parameter client on purpose: the
    processor runs in the bringup stack as a separate process (sometimes
    composed), and `ros2 param set` works the same either way.
    """
    cmd = ["ros2", "param", "set", "/lidar_3d_processor_node",
           "require_settled", "true" if value else "false"]
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT)
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=8.0)
        text = (out or b"").decode(errors="replace").strip()
        # `ros2 param set` exits 0 even when it cannot find the node, so the
        # exit code alone is not enough -- it prints "Set parameter successful"
        # only on the real thing.
        if proc.returncode == 0 and "successful" in text.lower():
            return True, text
        return False, text or ("exit %s" % proc.returncode)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.communicate()
        return False, "timed out (is lidar_3d_processor_node running?)"
    except Exception as e:
        return False, str(e)


async def _apply_sweep_gate():
    """Make the processor's moving-scan gate match the current sweep mode.

    Called both when the mode changes and at the start of every sweep -- the
    node can be restarted (or the server can be) independently of this
    process, and an out-of-date gate is invisible until a map comes out empty
    (continuous) or suspiciously clean-looking (step with the gate stuck off).
    Returns (ok, detail).
    """
    global _sweep_settled_bypass, lidar_3d_scan_enabled
    async with _sweep_gate_lock:
        ok, detail = await _set_processor_require_settled(lidar_sweep_mode == "step")
        _sweep_settled_bypass = False
        if not ok:
            lidar_3d_scan_enabled = False
            # Preserve the requested style: a transient DDS failure must not
            # silently turn all subsequent continuous stations into step mode.
            logger.error("Sweep stopped: could not configure processor gate: %s", detail)
            await _set_processor_require_settled(True)
        return ok, detail


def _tilt_nav_conflict():
    """Why a tilt sweep and robot motion must not overlap, or None if they may.

    A tilted scan plane makes lidar_3d_processor_node gate /scan off, so
    slam_toolbox and AMCL stop receiving data while Nav2's costmaps go stale
    and the robot is still free to drive.  Measured on the robot 2026-08-22:
    during a 50 s sweep only 52 of 391 scans reached /scan, all of them from
    the level part of the sweep.

    This is the ONE interlock that is safety-critical, so it is checked in
    both directions -- a sweep refuses to start while the robot is moving, and
    a sweep in progress is aborted the moment motion begins.

    FOUR arms, not three.  The first three cover the autonomous drivers (Nav2,
    auto-drive, frontier exploration); the fourth covers a human on the
    joystick, which for a long time bypassed this check entirely.  Manual
    driving during a sweep is the worst case of the lot: it gates /scan off
    while the robot moves AND it breaks the stationary-station assumption that
    the whole step-and-stare design rests on, so every point inserted during
    the drive is smeared by chassis motion on top of the tilt.
    """
    if nav2_client is not None and nav2_client.is_busy():
        return "Nav2 has an active goal"
    if is_auto_driving:
        return "auto-drive is running"
    if frontier_explorer is not None and frontier_explorer.is_exploring():
        return "frontier exploration is running"
    if marker_patrol is not None and marker_patrol.is_active():
        return "marker patrol is running"
    if time.monotonic() - _last_teleop_motion_t < TELEOP_TILT_LOCKOUT_S:
        return "the robot is being driven manually"
    return None
lidar_enabled = False
is_auto_driving = False
# While Nav2 drives a goal, keep the server's 30 Hz heartbeat off /cmd_vel.  Left on,
# its zeros (and CBF repulsion pulses) interleave with Nav2's commands: measured
# 2026-10-21, about half the messages reaching the driver were ours and the wheels
# covered ~25-50% of the commanded speed.  Nav2's commands reach the driver through
# the CBF gate (_gate_cmd_vel_cb), so nothing protective is lost; the driver's own
# 500 ms watchdog still stops the motors, and the heartbeat resumes on cancel or on
# any manual command.
# X3_NAV_YIELD_HEARTBEAT=0 restores the old behaviour; set_nav_yield toggles it live.
NAV_YIELD_HEARTBEAT = os.environ.get('X3_NAV_YIELD_HEARTBEAT', '1') != '0'
# The server only knows about goals it sent itself.  A goal from RViz (laptop_viz.sh
# nav) or any other /cmd_vel publisher left the heartbeat on and its zeros alternated
# with Nav2's 0.26 m/s at ~40 Hz on /cmd_vel_safe: the robot just jerked (2026-10-30,
# goal-on-r2).  So the heartbeat also yields while /cmd_vel is arriving at the gate.
# Those commands already pass the CBF in the gate; if they stop, it resumes after this.
GATE_YIELD_S = 0.3


def _heartbeat_yields(nav_driving, gate_cmd_age_s, idle):
    """True when the 30 Hz heartbeat must stay off /cmd_vel_safe: Nav2 drives a goal
    the server sent, or something is publishing /cmd_vel through the gate -- and no
    manual command or decaying ramp is in progress (idle)."""
    return NAV_YIELD_HEARTBEAT and idle and (nav_driving or gate_cmd_age_s < GATE_YIELD_S)
last_detections = []
last_detections_t = 0.0   # monotonic stamp of last_detections
last_detections_frame = None  # [w, h] of the frame the bboxes are in
active_model_name = "yolo26n"

# Current motor powers (tank-drive representation for GUI readout)
current_left_power = 0.0
current_right_power = 0.0

motors_enabled = True


# Auto-Explore keep-out discs are hints from one stuck event, not map facts.
KEEPOUT_TTL_S = 90.0


def _motion_inhibited():
    return not motors_enabled or (nav2_client is not None and nav2_client.is_cancelling())


# FPS tracking
_cam_frame_count = 0
_yolo_frame_count = 0
_fps_last_time = time.time()
fps_camera = 0.0
fps_detection = 0.0

# Battery voltage cache (refreshed at 1 Hz, not every frame)
_batt_cache_v    = 12.0
_batt_cache_time = 0.0

connected_clients = set()

# =============================================================================
# MOTION PIPELINE
# =============================================================================
# Watchdog: stop motors if no command received within this many seconds.
# Normal joystick input arrives at 20-50 Hz so 500 ms is unambiguously a drop.
MOTION_WATCHDOG_TIMEOUT = 0.50

# asyncio.Queue for decoupled motion commands — created in main() so it runs
# inside the event loop.  Handlers enqueue (vx, vy, omega) tuples; motion_loop()
# drains the queue at 100 Hz and calls drive.move().
motion_queue = None
_main_loop = None          # the asyncio loop, for _enqueue_motion_threadsafe
servo_stats = {"voltage": "--", "state": "Free"}

# =============================================================================
# INITIALIZATION
# =============================================================================

# =============================================================================
# ROS2 BRIDGE (--ros2 mode)
# Replaces serial lidar + serial motor control with rclpy topic I/O so that
# the YDLidar and Rosmaster serial ports are owned exclusively by the ROS2
# stack (ydlidar_ros2_driver + Mcnamu_driver_X3).
# =============================================================================
class ROS2Bridge:
    """
    Adapter that drives the robot over ROS2 topics and relays sensor data.

      /cmd_vel_safe (geometry_msgs/Twist) ← move(vx, vy, omega)   [/cmd_vel with X3_CMD_VEL_GATE=0]
      /cmd_vel → _gate_cmd_vel_cb → move()   (Nav2, scripts: everything reaches the driver via the CBF)

    Velocity scaling matches Mcnamu_driver_X3.py defaults:
      linear  max = 0.5 m/s  (Rosmaster ±1.0 → ±0.5 m/s)
      angular max = 2.0 rad/s (Rosmaster ±5.0  → GUI scale)
    """
    LINEAR_SCALE  = 1.0   # pass-through: matches MecanumDrive.move() direct-mode behaviour
    ANGULAR_SCALE = 1.0   # Mcnamu_driver_X3 applies no additional scaling

    def __init__(self):
        import rclpy
        from rclpy.node import Node
        from sensor_msgs.msg import Image
        from ros_data_watchdog import DataWatchdog
        # /scan is the Livox path (driver -> livox_scan_node), /odom the EKF path.
        self.data_watchdog = DataWatchdog(['/scan', '/odom'])
        from geometry_msgs.msg import Twist
        from nav_msgs.msg import Odometry, OccupancyGrid
        from std_msgs.msg import Float32
        from sensor_msgs.msg import LaserScan, PointCloud2, PointField
        self._PointCloud2, self._PointField = PointCloud2, PointField

        import sys
        import os
        sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from src.cbf_filter import HolonomicCBFFilter

        from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
        from sensor_msgs.msg import JointState

        rclpy.init(args=None)
        from rclpy.parameter import Parameter
        from tf2_ros import Buffer, TransformListener
        lean_rclpy = os.environ.get('X3_RCLPY_LEAN') == '1'
        node_type = Node
        if lean_rclpy:
            from lean_rclpy import LeanNode
            node_type = LeanNode
        self._node = node_type('x3_ws_bridge',
                               parameter_overrides=[Parameter('use_sim_time', value=SIM_MODE)])
        # Exploration needs the dynamic map->odom transform. OAK floor
        # obstacles also use this buffer for camera/base transforms into odom.
        self._explore_tf = Buffer(node=self._node)
        self._explore_tf_listener = TransformListener(self._explore_tf, self._node)
        self._lock = threading.Lock()
        self._latest_frame = None          # cv2 BGR ndarray from Gazebo RGB camera
        self._latest_depth = None          # cv2 BGR ndarray from Gazebo depth camera
        self._latest_raw_depth = None      # np.ndarray containing raw depth values in meters
        self._pose_m = {"x": 0.0, "y": 0.0, "theta": 0.0}  # metres + radians
        self._twist = {"vx": 0.0, "vy": 0.0, "wz": 0.0}   # body velocity m/s, rad/s
        self._voltage = 12.0               # volts, updated by /voltage subscriber
        self._occupancy_grid: dict | None = None  # latest OccupancyGrid info dict for frontier explorer
        # TWO publishers, on purpose.
        #
        # `joint_pub` -> /lidar_tilt/joint_states is the tilt mount's own topic.
        # lidar_3d_processor_node gates /scan on it and must NOT read the merged
        # /joint_states, where anything publishing `lidar_tilt_joint: 0.0` reads
        # as a fresh, level measurement forever.
        #
        # `full_joint_pub` -> /joint_states feeds robot_state_publisher DIRECTLY,
        # replacing the joint_state_publisher `source_list` relay that used to
        # sit in between.  Measured on the robot 2026-08-29, that relay:
        #   * pinned TF at 10.0 Hz however fast it was fed (10/25/50/100 Hz in
        #     -> 8.9/10.0/10.0/10.0 Hz out), and reached only 15.7-18 Hz even at
        #     `rate:=100`, while burning 28% of a core to do it;
        #   * RE-STAMPED ~34% of what it emitted with its own timer's time
        #     instead of the measurement time (proved by feeding it joint states
        #     stamped 10 s in the past: 66% came out old, 34% came out "now").
        # Both are fatal for per-ray deskew, which interpolates TF between the
        # stamps on either side of a scan.  Publishing here instead makes this
        # process the single authority at its own rate with honest stamps.
        #
        # It carries all four wheel joints at 0.0 as well, exactly as
        # joint_state_publisher did, so removing that node changes nothing for
        # the wheel TF.  (`driver_node` also publishes /joint_states, but under
        # the R2's Ackermann joint names, of which only back_left/back_right
        # exist in the X3 URDF -- robot_state_publisher merges by name and
        # ignores the rest, so there is no fight over lidar_tilt_joint.)
        self.joint_pub = self._node.create_publisher(
            JointState, '/lidar_tilt/joint_states', 10)
        self.full_joint_pub = self._node.create_publisher(
            JointState, '/joint_states', 10)
        # safe_distance MUST stay ABOVE the _scan_cb min-range gate (0.12 m). The CBF
        # only brakes hard as distance -> safe_distance; if safe_distance were below the
        # gate, a real obstacle would be filtered out (mistaken for the chassis) before
        # the brake engaged and the robot would drive straight through it. 0.30 m stops
        # the robot with the wall still visible. Lower toward ~0.15 m for tighter
        # doorways (at the cost of a thinner stop margin). This whole range-gate
        # workaround goes away once the Lidar is raised above the chassis.
        self.cbf = HolonomicCBFFilter(safe_distance=CBF_SAFE_DISTANCE_M, gamma=CBF_GAMMA,
                                      footprint=CBF_FOOTPRINT, margin=CBF_MARGIN_M)
        logger.info("CBF: gamma %.2f, %s, lidar yaw %+.2f deg, deadband %.2f m/s, min %.3f m/s, "
                    "person radius %.2f m gamma %.2f", CBF_GAMMA,
                    "circle %.2f m" % CBF_SAFE_DISTANCE_M if CBF_FOOTPRINT is None else
                    "footprint %s m + %.2f m margin" % (
                        "/".join("%.2f" % v for v in CBF_FOOTPRINT), CBF_MARGIN_M),
                    math.degrees(LIDAR_YAW_OFFSET_RAD), CMD_DEADBAND_MPS, CMD_MIN_MPS,
                    CBF_PERSON_RADIUS_M, CBF_PERSON_GAMMA)
        self._latest_obstacles = []
        # When that list was last REFRESHED.  Without this the CBF cannot
        # tell a live obstacle from one frozen by a /scan dropout.
        self._obstacles_stamp = 0.0
        # ToF obstacles for the CBF: name -> (Nx2 base-frame xy, monotonic).
        self._tof_obstacles = {}
        self._tof_streak = {}   # name -> per-zone consecutive-pass counts
        self._tof_cells = {}    # name -> {grid cell: last monotonic sighting}
        # Static TF only (child -> (parent, R, t)).  A full TransformListener
        # would run every high-rate /tf message through Python on this node.
        self._static_tf = {}
        self._tof_extrinsics = {}
        self._static_chains = {}      # frame -> (R, t) in base_footprint (side cameras)
        # Raised-floor exemption for the lower ToF (src/tof_exempt_zones.py):
        # map<-odom from the last /amcl_pose, so lower-array points can be
        # placed on the map without a full TF listener.
        self._tof_exempt = tof_exempt_zones.load_zones()
        self._map_from_odom = None
        # Nav tab health readouts (counters read by broadcast_loop's slow lane).
        self.scan_count = 0
        self.map_count = 0
        self.map_rx_t = None          # monotonic time of the last /map
        self.amcl = None              # {"t", "sxy", "syaw"} from the last /amcl_pose
        self._slam_map_from_odom = None
        if self._tof_exempt:
            logger.info(f"ToF lower-array exempt zones for maps: {sorted(self._tof_exempt)}")

        # SLAM Toolbox publishes /map as TRANSIENT_LOCAL; match so late-joining still gets the map
        _map_qos = QoSProfile(depth=1,
                              reliability=ReliabilityPolicy.RELIABLE,
                              durability=DurabilityPolicy.TRANSIENT_LOCAL)
        # Nav2 costmap topics use VOLATILE durability
        _costmap_qos = QoSProfile(depth=1,
                                  reliability=ReliabilityPolicy.RELIABLE,
                                  durability=DurabilityPolicy.VOLATILE)

        self._node.create_subscription(Image,          '/camera/image_raw', self._image_cb,  1)
        self._node.create_subscription(Image,          '/camera/depth_image', self._depth_cb, 1)
        self._node.create_subscription(Image,          '/camera/depth/image_raw', self._depth_cb, 1)
        self._velocity_pose_history = PoseHistory()
        self._init_odom_subscriptions(Odometry, lean_rclpy)
        self._node.create_subscription(Float32,        '/voltage',          self._voltage_cb, 10)
        self._node.create_subscription(OccupancyGrid,  '/map',              self._map_cb,    _map_qos)
        from rclpy.qos import qos_profile_sensor_data
        self._node.create_subscription(LaserScan,      '/scan',             self._scan_cb,   qos_profile_sensor_data)
        from tf2_msgs.msg import TFMessage
        self._node.create_subscription(
            TFMessage, '/tf_static', self._tf_static_cb,
            QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self._move_lock = threading.Lock()   # move() runs from the heartbeat AND the gate
        self._people_pub = self._node.create_publisher(PointCloud2, '/people/obstacles', 5)
        # Auto-Explore keep-out discs (map frame), republished at 2 Hz for the
        # mark-only `keepout` costmap source.  Cleared when exploration starts.
        self._nav_cmd = None
        self._safe_cmd = None
        self._keepout = []
        self._keepout_pub = self._node.create_publisher(PointCloud2, '/explore/keepout', 5)
        self._node.create_timer(0.5, self._publish_keepout)
        self._node.create_timer(PEOPLE_CLOUD_PERIOD_S, self._people_cloud_tick)
        if LIDAR_PERSONS_ENABLED:
            self._node.create_subscription(PointCloud2, '/livox/person_candidates',
                                           self._person_candidates_cb, qos_profile_sensor_data)
            # Camera-seeded candidates (shadow mode, 2026-11-22): C3 people go to
            # livox_scan_node as seeds; it cuts a body out along each camera ray and
            # publishes the extra rows on their own topic. They are recorded and
            # counted here, and given to the tracker only with X3_SEEDED_TRACKER=1.
            logger.info("[seeded] camera-seeded candidates %s the lidar person tracker",
                        "FEED" if SEEDED_TRACKER else "do not feed (shadow)")
            self._seed_pub = self._node.create_publisher(PointCloud2, '/c3/person_seeds', 5)
            self._node.create_subscription(PointCloud2, '/livox/person_candidates_seeded',
                                           self._seeded_candidates_cb, qos_profile_sensor_data)
            if SIDE_PERSONS:
                self._side_ray_pubs = {r: self._node.create_publisher(
                    PointCloud2, f'/side/{r}/person_rays', 5)
                    for r in ('left', 'right') + (('rear',) if REAR_PERSONS else ())
                    + (('front',) if FRONT_RAYS else ())}
                self._node.create_subscription(PointCloud2, '/livox/person_candidates_side',
                                               self._side_candidates_cb, qos_profile_sensor_data)
        self._side = {'stamp': None, 'rows': None, 'fields': None}
        self._seeded = {'stamp': None, 'rows': None, 'fields': None,
                        'frames': 0, 'rows_n': 0, 'gap_fill': 0, 'logged': 0.0}
        self._people_last_pub = 0.0
        self._cmd_vel_pub = self._node.create_publisher(Twist, CMD_VEL_OUT_TOPIC, 10)
        # What was ASKED of the CBF (GUI joystick, Nav2 through the gate, heartbeat), so a
        # bag holds the request next to /cmd_vel_safe: src/tools/nav/orca_cbf_compare.py replays it
        # as every controller's u_nom.  GUI commands never appear on /cmd_vel.
        self._cmd_nominal_pub = self._node.create_publisher(Twist, '/cmd_vel_nominal', 10)
        if CMD_VEL_GATE:
            # Best-effort depth 1: a reliable reader stalled 3-4 s after one dropped
            # datagram (the driver's own lesson, 2026-10-22); newest command wins.
            self._node.create_subscription(
                Twist, '/cmd_vel', self._gate_cmd_vel_cb,
                QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
            self._gate_warned = 0.0

        # map<-odom: ToF exempt zones, the Nav tab's localization badge and the
        # map-frame robot marker all need it, so subscribe unconditionally.
        if True:
            from geometry_msgs.msg import PoseWithCovarianceStamped
            self._node.create_subscription(PoseWithCovarianceStamped, '/amcl_pose',
                                           self._amcl_pose_cb, 10)
            # slam_toolbox's map-frame pose. Kept apart from _map_from_odom so the
            # ToF exempt zones (AMCL map only) never use a SLAM frame.
            self._node.create_subscription(PoseWithCovarianceStamped, '/pose',
                                           self._slam_pose_cb, 10)

        # Publishers for pedestrian tracking (EE244 Project)
        from geometry_msgs.msg import PoseArray
        from visualization_msgs.msg import MarkerArray
        from x3_msgs.msg import PedestrianArray
        self._pedestrian_pub = self._node.create_publisher(PoseArray, '/pedestrian_poses', 10)
        self._pedestrian_marker_pub = self._node.create_publisher(MarkerArray, '/pedestrian_markers', 10)
        self._pedestrian_state_pub = self._node.create_publisher(PedestrianArray, '/pedestrian_states', 10)

        # Dual ToF clouds, in the URDF's tof_{upper,lower}_link (x out of the
        # cover glass), so the mount pitch/height live only in the TF tree.
        # RELIABLE, not sensor-data QoS: a reliable publisher matches both
        # reliable and best-effort subscribers, and RViz2's PointCloud2 display
        # defaults to reliable -- with best effort here it silently showed
        # nothing.  At <=64 points (~800 B) reliability costs nothing.
        # /tof/<name>/points is every valid return; /tof/<name>/obstacles is the
        # subset that passes the CBF's above-floor test, for the costmap.
        # Full raw C1 evidence; source/read/receipt/publication clocks stay distinct.
        from std_msgs.msg import String
        self._tof_observation_type = String
        self._tof_observation_pub = self._node.create_publisher(String, '/tof/observations', 100)
        self._tof_pubs = {
            (name, kind): self._node.create_publisher(PointCloud2, f'/tof/{name}/{kind}', 5)
            for name in ('upper', 'lower') for kind in ('points', 'obstacles')}

        # Staleness tracking for odom (Idea 225) and depth (Idea 230)
        self._odom_stamp = 0.0
        self._last_depth_write_time = 0.0

        self._spin_thread = threading.Thread(
            target=rclpy.spin, args=(self._node,), daemon=True)
        self._spin_thread.start()
        logger.info("ROS2Bridge: spinning — subscribed /camera/image_raw /odom /voltage /map /scan, publishing %s",
                    CMD_VEL_OUT_TOPIC)

    def set_base_node_floor(self, floor):
        """Set base_node's strafe scale for `floor` live (it accepts runtime
        parameter changes since 2026-10-30).  Returns True on success."""
        from rcl_interfaces.srv import SetParameters
        from rcl_interfaces.msg import Parameter as _P, ParameterValue, ParameterType
        cli = self._node.create_client(SetParameters, '/base_node/set_parameters')
        try:
            if not cli.wait_for_service(timeout_sec=5.0):
                logger.error("[auto-floor] /base_node/set_parameters not available")
                return False
            req = SetParameters.Request(parameters=[_P(
                name='linear_scale_y',
                value=ParameterValue(type=ParameterType.PARAMETER_DOUBLE,
                                     double_value=FLOOR_STRAFE_SCALE[floor]))])
            fut = cli.call_async(req)       # the spin thread completes it
            t0 = time.monotonic()
            while not fut.done() and time.monotonic() - t0 < 5.0:
                time.sleep(0.05)
            res = fut.result() if fut.done() else None
            ok = bool(res and res.results and res.results[0].successful)
            if ok:
                logger.info("[auto-floor] base_node linear_scale_y = %.3f (%s)",
                            FLOOR_STRAFE_SCALE[floor], floor)
            else:
                logger.error("[auto-floor] base_node refused linear_scale_y: %s",
                             res.results[0].reason if res and res.results else "timeout")
            return ok
        finally:
            self._node.destroy_client(cli)

    def _scan_cb(self, msg):
        self.data_watchdog.beat('/scan')
        self.scan_count += 1
        import math as _math
        obstacles = []
        # LIDAR_YAW_OFFSET_RAD: the mount's measured yaw error, added to every
        # bearing (a rotation commutes with the 180 deg flip below).
        angle = msg.angle_min + LIDAR_YAW_OFFSET_RAD
        for r in msg.ranges:
            if 0.12 < r < 1.0:
                # Transform from laser_link (yaw=180 deg) to base_link
                # x_base = -x_laser + x_offset, y_base = -y_laser
                x_laser = r * _math.cos(angle)
                y_laser = r * _math.sin(angle)
                x = -x_laser + LIDAR_X_M
                y = -y_laser
                obstacles.append((x, y))
            angle += msg.angle_increment
        with self._lock:
            self._latest_obstacles = obstacles
            self._obstacles_stamp = time.monotonic()
            self._latest_scan = msg     # raw scan, for site recognition

    def _image_cb(self, msg):
        """Convert sensor_msgs/Image (RGB_INT8 from Fortress) to cv2 BGR ndarray."""
        import numpy as np, cv2
        global _shared_bgr_array
        arr = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(msg.height, msg.width, 3)
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        if _shared_bgr_array is not None and msg.height == 480 and msg.width == 640:
            np.copyto(_shared_bgr_array, bgr)
            with self._lock:
                self._latest_frame = _shared_bgr_array
        else:
            with self._lock:
                self._latest_frame = bgr

    def get_frame(self):
        """Return latest camera frame as BGR ndarray, or None. Matches AstraCamera API."""
        with self._lock:
            f = self._latest_frame
        return f if f is not None else None

    def _depth_cb(self, msg):
        """Convert depth image to colourised BGR uint8.
        Handles both 32FC1 (meters, Gazebo) and 16UC1/mono16 (millimeters, physical robot)."""
        self._last_depth_write_time = time.monotonic()  # Idea 230: record arrival time for staleness gate
        import numpy as np, cv2
        global _shared_depth_array
        try:
            # Check if image is 16-bit (millimeters) or 32-bit (meters)
            is_16bit = "16" in msg.encoding or "mono16" in msg.encoding
            if is_16bit:
                # 16UC1 / mono16 (millimeters)
                arr = np.frombuffer(bytes(msg.data), dtype=np.uint16).reshape(msg.height, msg.width)
                # Convert millimeters to meters
                arr_meters = arr.astype(np.float32) / 1000.0
            else:
                # 32FC1 (meters)
                arr_meters = np.frombuffer(bytes(msg.data), dtype=np.float32).reshape(msg.height, msg.width)

            # Replace invalid/zero/nan values with a far distance (5.0m)
            # so they do not corrupt the minimum depth (near object) search.
            arr_meters_clean = np.where((arr_meters <= 0.1) | np.isnan(arr_meters), 5.0, arr_meters)
            arr_meters_clean = np.clip(arr_meters_clean, 0.3, 5.0)

            # Dynamic min-max scaling: closest valid point maps to 255 (bright white),
            # furthest maps to 0 (dark).
            min_d = np.min(arr_meters_clean)
            max_d = np.max(arr_meters_clean)
            if max_d > min_d:
                norm = (255.0 * (1.0 - (arr_meters_clean - min_d) / (max_d - min_d))).astype(np.uint8)
            else:
                norm = np.zeros_like(arr_meters_clean, dtype=np.uint8)

            coloured = cv2.applyColorMap(norm, cv2.COLORMAP_BONE)
            if _shared_depth_array is not None and msg.height == 480 and msg.width == 640:
                np.copyto(_shared_depth_array, arr_meters)
                with self._lock:
                    self._latest_depth = coloured
                    self._latest_raw_depth = _shared_depth_array
            else:
                with self._lock:
                    self._latest_depth = coloured
                    self._latest_raw_depth = arr_meters
        except Exception as exc:
            logger.error(f"ROS2Bridge: failed to decode depth frame: {exc}")

    def get_depth_frame(self):
        """Return latest colourised depth frame as BGR ndarray, or None. Matches AstraCamera API."""
        with self._lock:
            f = self._latest_depth
        return f if f is not None else None

    def get_raw_depth_frame(self):
        """Return latest raw depth frame as float32 ndarray (in meters), or None."""
        with self._lock:
            f = self._latest_raw_depth
        return f if f is not None else None

    def get_depth_frame_age(self) -> float:
        """Return seconds since the last depth frame was received. Returns inf if never received.

        Used by VelocityEstimator to gate depth-based inference on frame freshness (Idea 230).
        """
        if self._last_depth_write_time == 0.0:
            return float('inf')
        return time.monotonic() - self._last_depth_write_time

    def _init_odom_subscriptions(self, odom_type, lean):
        self._raw_odom_watch_enabled = lean
        if not lean:
            self._node.create_subscription(odom_type, '/odom', self._odom_cb, 10)
            self._subscribe_raw_odom(odom_type)
            return

        self._odom_type = odom_type
        self._raw_odom_sub = None
        self._fused_odom_stamp = time.monotonic()  # Give the EKF one second at startup.
        self._node.create_subscription(odom_type, '/odom', self._lean_fused_odom_cb, 10)
        if SIM_MODE:
            # The people-cloud timer follows ROS time, which can pause in sim.
            from rclpy.clock import Clock, ClockType
            self._node.create_timer(
                PEOPLE_CLOUD_PERIOD_S, self._check_raw_odom,
                clock=Clock(clock_type=ClockType.STEADY_TIME))

    def _subscribe_raw_odom(self, odom_type):
        return self._node.create_subscription(
            odom_type, '/odom_raw', lambda msg: self._odom_cb(msg, fused=False), 10)

    def _check_raw_odom(self):
        # The timer and /odom callbacks share the executor thread. The lock
        # prevents subscription changes once cleanup starts on the main thread.
        with self._lock:
            if (self._raw_odom_watch_enabled and self._raw_odom_sub is None
                    and time.monotonic() - self._fused_odom_stamp > 1.0):
                self._raw_odom_sub = self._subscribe_raw_odom(self._odom_type)

    def _lean_fused_odom_cb(self, msg):
        self._odom_cb(msg)
        if self._raw_odom_sub is not None:
            with self._lock:
                if self._raw_odom_watch_enabled:
                    self._node.destroy_subscription(self._raw_odom_sub)
                    self._raw_odom_sub = None

    def _odom_cb(self, msg, fused=True):
        """Extract position (metres), yaw (radians), and body twist from nav_msgs/Odometry."""
        self._odom_stamp = time.monotonic()  # Idea 225: record arrival time for staleness guard
        if fused:
            self.data_watchdog.beat('/odom')
        import math
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                         1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        if fused:
            # Convert ROS acquisition time to host monotonic using the node's
            # clock (also respects use_sim_time). No receipt-time substitution.
            ros_now = self._node.get_clock().now().nanoseconds / 1e9
            source_t = msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9
            if source_t > 0 and 0 <= ros_now - source_t <= 0.5:
                capture_t = time.monotonic() - (ros_now - source_t)
                self._velocity_pose_history.add(capture_t, p.x, p.y, yaw)
        # /odom (EKF) and /odom_raw (wheels) are separate frames: on 2026-10-30 they were
        # ~57 deg and ~1 m apart.  Both used to write _pose_m, so get_pose_m() returned
        # the raw pose for ~1 call in 5; a lidar-held person converted with it landed
        # inside the robot and the CBF strafed toward the real one (goal-on-r3).  The
        # pose follows /odom; /odom_raw only stands in while /odom is silent.
        now_m = time.monotonic()
        if fused:
            self._fused_odom_stamp = now_m
        elif now_m - getattr(self, '_fused_odom_stamp', float('-inf')) < 0.5:
            return
        with self._lock:
            self._pose_m = {"x": p.x, "y": p.y, "theta": yaw}
            self._twist = {
                "vx": msg.twist.twist.linear.x,
                "vy": msg.twist.twist.linear.y,
                "wz": msg.twist.twist.angular.z,
            }

    def get_wheel_velocities(self) -> tuple:
        """Decompose body twist into per-wheel linear velocities (m/s) via mecanum kinematics.

        Wheel order: FL, FR, RL, RR.
        L = lx + ly = 0.5305 m for x3_v2 (half-track + half-wheelbase; old X3 0.20).
        GUI telemetry only.
        """
        L = 0.5305
        with self._lock:
            t = dict(self._twist)
        vx, vy, wz = t["vx"], t["vy"], t["wz"]
        fl = vx - vy - L * wz
        fr = vx + vy + L * wz
        rl = vx + vy - L * wz
        rr = vx - vy + L * wz
        return fl, fr, rl, rr

    def get_pose_cm(self) -> dict:
        """Return pose with x/y in cm and theta in radians."""
        with self._lock:
            p = dict(self._pose_m)
        return {"x": p["x"] * 100.0, "y": p["y"] * 100.0, "theta": p["theta"]}

    def _voltage_cb(self, msg):
        v = float(msg.data)
        if v > 0.1:   # ignore empty/zero packets from Rosmaster
            with self._lock:
                self._voltage = v

    def get_battery_voltage(self) -> float:
        with self._lock:
            return self._voltage

    def _map_cb(self, msg):
        """Store the latest OccupancyGrid from SLAM Toolbox (/map topic)."""
        q = msg.info.origin.orientation
        origin_yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                                1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        data = np.array(msg.data, dtype=np.int8)
        data.setflags(write=False)
        geometry = {
            "frame_id": msg.header.frame_id,
            "width": msg.info.width,
            "height": msg.info.height,
            "resolution": msg.info.resolution,
            "origin_x": msg.info.origin.position.x,
            "origin_y": msg.info.origin.position.y,
            "origin_yaw": origin_yaw,
        }
        with self._lock:
            self.map_count += 1
            self.map_rx_t = time.monotonic()
            previous = self._occupancy_grid
            # SLAM can republish an identical map. Refresh its age without
            # invalidating the explorer's clearance and reachability cache.
            if (previous is not None and all(previous[k] == v for k, v in geometry.items())
                    and np.array_equal(previous["data"], data)):
                previous["received_monotonic"] = self.map_rx_t
                return
            self._occupancy_grid = dict(geometry, data=data, sequence=self.map_count,
                                        received_monotonic=self.map_rx_t)

    def get_occupancy_grid(self) -> dict | None:
        """Return the latest occupancy grid info dict, or None if not yet received."""
        with self._lock:
            return dict(self._occupancy_grid) if self._occupancy_grid else None

    def _person_candidates_cb(self, msg):
        """/livox/person_candidates -> the lidar person tracker, seeded by C3."""
        try:
            n_fields = len(msg.fields)
            rows = np.frombuffer(bytes(msg.data), dtype='<f4').reshape(-1, n_fields)
            names = [f.name for f in msg.fields]
            se_i = names.index('se0') if 'se0' in names else -1
            kf_i = names.index('kf0') if 'kf0' in names else -1
            if se_i >= 0 and kf_i >= 0:
                scalar_idx = [i for i, n in enumerate(names)
                              if not (n.startswith('se') and n[2:].isdigit())
                              and not (n.startswith('kf') and n[2:].isdigit())]
                s_names = [names[i] for i in scalar_idx]
                cands = []
                for r in rows:
                    c = dict(zip(s_names, map(float, r[scalar_idx])))
                    c['_kf'] = r[kf_i:kf_i + 5].copy()
                    c['_siam'] = r[se_i:se_i + 64].copy()
                    cands.append(c)
                rec_names, rec_rows = s_names, rows[:, scalar_idx]
            else:
                cands = [dict(zip(names, map(float, r))) for r in rows]
                rec_names, rec_rows = names, rows
            now = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            camera, c3_stats = c3_live.get_tracks() if c3_live is not None else ([], None)
            packet_age = c3_stats.get('packet_age_s', 0.0) if c3_stats else float('inf')
            if SEEDED_TRACKER and self._seeded.get('rows') is not None:
                st = self._seeded
                cands = merge_seeded(cands, st['rows'], st['fields'], st['stamp'], now)
            side = None
            sd = self._side
            if SIDE_PERSONS and sd['rows'] is not None and abs(sd['stamp'] - now) < SIDE_ROWS_MAX_AGE_S:
                cands = merge_seeded(cands, sd['rows'], sd['fields'], sd['stamp'], now)
                f = {n: i for i, n in enumerate(sd['fields'])}
                side = [{'id': f"{CAMERA_ROLES[int(r[f['cam']])]}:{int(r[f['tid']])}",
                         'x': float(r[f['ax']]), 'y': float(r[f['ay']]),
                         'last_seen': sd['stamp'] - float(r[f['age']])} for r in sd['rows']]
            with _lidar_persons_lock:
                origin = None
                if SEEDED_TRACKER:
                    pose = self.get_pose_m()
                    if pose and all(math.isfinite(pose.get(k, float('nan'))) for k in ('x', 'y')):
                        origin = (pose['x'], pose['y'])
                results = _lidar_persons.update(now, cands, camera, packet_age, origin=origin,
                                                side=side)
                stats = dict(_lidar_persons.stats)
            last = _lidar_persons_logged
            self._lidar_persons_record(last, now, rec_names, rec_rows, camera, packet_age, results,
                                       self._seeded, self._side if SIDE_PERSONS else None)
            keys = ('births', 'revived', 'relinked', 'hold_expired', 'lost_lidar', 'resets',
                    'veto_drops', 'lidar_births')
            changed = last['stats'] is None or any(stats[k] != last['stats'][k] for k in keys)
            if changed and time.monotonic() - last['t'] >= 10.0:
                extra = []
                if SIDE_PERSONS:
                    extra.append(f"side births {stats['side_births']}, side confirms {stats['side_confirms']}")
                if stats.get('veto_drops'):
                    extra.append(f"veto drops {stats['veto_drops']}")
                if stats.get('lidar_births'):
                    extra.append(f"lidar births {stats['lidar_births']}")
                logger.info("[lidar-persons] births %d (revived ids %d), camera ids re-linked %d, held %.1f s, "
                            "ended: hold cap %d, lidar lost %d; resets %d%s",
                            stats['births'], stats.get('revived', 0), stats['relinked'], stats['lidar_held_s'],
                            stats['hold_expired'], stats['lost_lidar'], stats['resets'],
                            ('; ' + '; '.join(extra)) if extra else '')
                last['t'], last['stats'] = time.monotonic(), stats
        except Exception as e:
            logger.warning("lidar person tracker failed: %s", e)

    def publish_c3_seeds(self):
        """C3 camera people (odom XY + velocity, predicted to now) -> /c3/person_seeds."""
        if c3_live is None or not hasattr(self, '_seed_pub'):
            return
        camera, c3_stats = c3_live.get_tracks()
        packet_age = c3_stats.get('packet_age_s', 0.0) if c3_stats else float('inf')
        stamp = self._node.get_clock().now().nanoseconds * 1e-9
        anchors = LidarPersonTracker._anchors(camera, stamp, packet_age)
        seeds = [(a['x'], a['y'], a['vx'], a['vy']) for a in anchors]
        if TRACK_SEEDS:
            with _lidar_persons_lock:
                tracks = [(t.x, t.y, t.vx, t.vy, t.at) for t in _lidar_persons.tracks
                          if t.hits >= LIDAR_CONFIRM_HITS]
            for x, y, vx, vy, at in tracks:
                dt = min(0.4, max(0.0, stamp - at))
                x, y = x + vx * dt, y + vy * dt
                if all(math.hypot(x - sx, y - sy) >= TRACK_SEED_DEDUP_M for sx, sy, _, _ in seeds):
                    seeds.append((x, y, vx, vy))
        rows = np.array(seeds, dtype='<f4').reshape(-1, 4)
        msg = self._PointCloud2()
        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(int(stamp * 1e9), 1_000_000_000)
        msg.header.frame_id = 'odom'
        msg.height, msg.width = 1, len(rows)
        msg.fields = [self._PointField(name=n, offset=i * 4, datatype=self._PointField.FLOAT32, count=1)
                      for i, n in enumerate(('x', 'y', 'vx', 'vy'))]
        msg.is_bigendian, msg.is_dense = False, True
        msg.point_step, msg.row_step = 16, 16 * len(rows)
        msg.data = rows.tobytes()
        self._seed_pub.publish(msg)

    def _seeded_candidates_cb(self, msg):
        """Shadow: keep the seeded rows for the recorder and count gap fills."""
        try:
            names = [f.name for f in msg.fields]
            rows = np.frombuffer(bytes(msg.data), dtype='<f4').reshape(-1, len(names))
            st = self._seeded
            st['stamp'] = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            st['rows'], st['fields'] = rows, names
            st['frames'] += 1
            st['rows_n'] += len(rows)
            with _lidar_persons_lock:
                held = [(r['odom_x'], r['odom_y']) for r in _lidar_persons.results]
            for r in rows:
                if all(math.hypot(r[0] - hx, r[1] - hy) > 0.5 for hx, hy in held):
                    st['gap_fill'] += 1
            if time.monotonic() - st['logged'] >= 60.0 and st['frames']:
                logger.info("[seeded-shadow] %d frames, %.2f seeded rows/frame, %d rows "
                            "with no lidar track within 0.5 m", st['frames'],
                            st['rows_n'] / st['frames'], st['gap_fill'])
                st['logged'] = time.monotonic()
        except Exception as e:
            logger.warning("seeded candidates (shadow) failed: %s", e)

    def _side_candidates_cb(self, msg):
        """/livox/person_candidates_side: kept for the next tracker frame (same Livox frame)."""
        try:
            names = [f.name for f in msg.fields]
            rows = np.frombuffer(bytes(msg.data), dtype='<f4').reshape(-1, len(names))
            self._side = {'stamp': msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
                          'rows': rows, 'fields': names}
        except Exception as e:
            logger.warning("side person candidates failed: %s", e)

    def publish_side_rays(self, role, rows, stamp):
        """(K, 9) side_person_rays.RAY_MSG_FIELDS rows -> /side/<role>/person_rays (odom),
        stamped at the image capture time (ROS seconds).  An empty message clears them."""
        from side_person_rays import RAY_MSG_FIELDS
        rows = np.asarray(rows, dtype='<f4').reshape(-1, len(RAY_MSG_FIELDS))
        msg = self._PointCloud2()
        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(int(stamp * 1e9), 1_000_000_000)
        msg.header.frame_id = 'odom'
        msg.height, msg.width = 1, len(rows)
        msg.fields = [self._PointField(name=n, offset=i * 4, datatype=self._PointField.FLOAT32, count=1)
                      for i, n in enumerate(RAY_MSG_FIELDS)]
        msg.is_bigendian, msg.is_dense = False, True
        msg.point_step = 4 * len(RAY_MSG_FIELDS)
        msg.row_step = msg.point_step * len(rows)
        msg.data = rows.tobytes()
        self._side_ray_pubs[role].publish(msg)

    def static_chain(self, frame):
        """(R, t) of `frame` in base_footprint from /tf_static, or None until the whole
        chain has arrived.  Cached per frame."""
        ext = self._static_chains.get(frame)
        if ext is not None:
            return ext
        f, R, t = frame, np.eye(3), np.zeros(3)
        for _ in range(16):
            if f == 'base_footprint':
                self._static_chains[frame] = (R, t)
                return R, t
            link = self._static_tf.get(f)
            if link is None:
                return None
            parent, Rp, tp = link
            R, t = Rp @ R, Rp @ t + tp
            f = parent
        return None

    def pose_at_monotonic(self, t_cap):
        """Robot odom pose {x, y, theta} at a monotonic capture time, or None.  Between
        two /odom samples it interpolates; a capture newer than the last sample (by up to
        0.1 s) takes the current pose."""
        p = self._velocity_pose_history.at(t_cap)
        if p is not None:
            return p
        now = time.monotonic()
        if now - self._odom_stamp < 0.1 and 0.0 <= now - t_cap < 0.1:
            return self.get_pose_m()
        return None

    def ros_time_of(self, t_cap):
        """ROS time (s) of a monotonic instant."""
        return self._node.get_clock().now().nanoseconds * 1e-9 - (time.monotonic() - t_cap)

    @staticmethod
    def _lidar_persons_record(st, now, names, rows, camera, packet_age, results, seeded=None,
                              side=None):
        mono = time.monotonic()
        if mono - st['rec_t'] >= 1.0:
            st['rec_t'] = mono
            try:
                with open(LIDAR_PERSONS_RECORD_FLAG) as f:
                    path = f.read().strip() or None
            except OSError:
                path = None
            if path != st['rec_path']:
                if st['rec'] is not None:
                    st['rec'].close()
                st['rec'], st['rec_path'] = None, path
                if path:
                    st['rec'] = open(path, 'a', buffering=1)
                    logger.info("[lidar-persons] recording tracker frames to %s", path)
        if st['rec'] is not None:
            st['rec'].write(json.dumps({
                'stamp': now, 'packet_age': packet_age if math.isfinite(packet_age) else None,
                'fields': names, 'candidates': np.round(rows, 3).tolist(), 'camera': camera,
                'results': results,
                'seeded': (np.round(seeded['rows'], 3).tolist()
                           if seeded and seeded['rows'] is not None
                           and abs(seeded['stamp'] - now) < 0.05 else None),
                **({'side': np.round(side['rows'], 3).tolist(), 'side_fields': side['fields'],
                    'side_stamp': side['stamp']}
                   if side and side['rows'] is not None
                   and abs(side['stamp'] - now) < SIDE_ROWS_MAX_AGE_S else {})}) + '\n')

    def lidar_person_tracks(self):
        """Lidar-held people with robot-frame fields, plus tracker stats."""
        with _lidar_persons_lock:
            results = list(_lidar_persons.results)
            stats = dict(_lidar_persons.stats)
        if not results or time.monotonic() - self._odom_stamp > 0.5:
            return [], stats
        return lidar_persons_local(results, self.get_pose_m()), stats

    def _amcl_pose_cb(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        c = msg.pose.covariance
        self.amcl = {"t": time.monotonic(),
                     "sxy": math.sqrt(max(c[0], 0.0) + max(c[7], 0.0)),
                     "syaw": math.sqrt(max(c[35], 0.0))}
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        # AMCL stamps its pose at the scan time; the odom pose now is close
        # enough at walking speed (map<-odom drifts slowly).
        with self._lock:
            o = dict(self._pose_m)
        self._map_from_odom = tof_exempt_zones.compose_map_from_odom(
            (p.x, p.y, yaw), (o['x'], o['y'], o['theta']))

    def _tof_exempt_polygons(self):
        """Exempt polygons for the active Nav2 map, or None (SLAM, no AMCL pose, no map)."""
        if not self._tof_exempt or self._map_from_odom is None or nav2_client is None:
            return None
        return self._tof_exempt.get(tof_exempt_zones.map_stem(getattr(nav2_client, '_current_map', None)))

    def get_pose_m(self) -> dict:
        """Return the robot pose in metres: {x, y, theta}."""
        with self._lock:
            return dict(self._pose_m)

    def get_pose_cm(self) -> dict:
        """Return robot pose in centimetres — matches YDLidarDriver interface
        so the broadcast_loop's hasattr(lidar, 'get_pose_cm') check succeeds."""
        with self._lock:
            return {
                "x":     self._pose_m["x"] * 100.0,
                "y":     self._pose_m["y"] * 100.0,
                "theta": self._pose_m["theta"],
            }

    def _tf_static_cb(self, msg):
        for tf in msg.transforms:
            q, t = tf.transform.rotation, tf.transform.translation
            x, y, z, w = q.x, q.y, q.z, q.w
            R = np.array([
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
            child = tf.child_frame_id.lstrip('/')
            self._static_tf[child] = (tf.header.frame_id.lstrip('/'), R,
                                      np.array([t.x, t.y, t.z]))
        self._tof_extrinsics.clear()   # recompute against the new tree
        self._static_chains.clear()

    def _slam_pose_cb(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        with self._lock:
            o = dict(self._pose_m)
        self._slam_map_from_odom = tof_exempt_zones.compose_map_from_odom(
            (p.x, p.y, yaw), (o['x'], o['y'], o['theta']))

    def get_exploration_pose(self, frame_id):
        """Return a recent TF pose in the occupancy grid's Nav2 global frame."""
        from rclpy.time import Time
        from tf2_ros import TransformException

        if frame_id != "map":
            return None
        try:
            tf = self._explore_tf.lookup_transform(frame_id, "base_footprint", Time())
        except TransformException:
            return None
        stamp = Time.from_msg(tf.header.stamp).nanoseconds
        age = (self._node.get_clock().now().nanoseconds - stamp) / 1e9
        # SLAM Toolbox may postdate map->odom by its transform tolerance.
        if stamp <= 0 or not -0.5 <= age <= 1.0:
            return None
        t, q = tf.transform.translation, tf.transform.rotation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                         1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        return (t.x, t.y, yaw) if all(map(math.isfinite, (t.x, t.y, yaw))) else None

    def get_map_pose_cm(self):
        """Robot pose in the MAP frame (cm, rad CCW): odom pose through the last
        map<-odom from /amcl_pose (or slam_toolbox /pose). None until one arrives.
        The GUI used to draw the raw odom pose on the map, so an initial pose or
        AMCL correction never moved the marker."""
        slam_on = _slam_running()
        mfo = self._slam_map_from_odom if slam_on else self._map_from_odom
        if mfo is None:
            return None
        with self._lock:
            o = dict(self._pose_m)
        tx, ty, yaw = mfo
        c, s = math.cos(yaw), math.sin(yaw)
        x = tx + c * o['x'] - s * o['y']
        y = ty + s * o['x'] + c * o['y']
        th = math.atan2(math.sin(o['theta'] + yaw), math.cos(o['theta'] + yaw))
        return {"x": x * 100.0, "y": y * 100.0, "theta": th}

    def static_yaw(self, frame):
        """Yaw of ``frame`` in base_footprint from /tf_static, or None."""
        R = np.eye(3)
        for _ in range(16):
            if frame == 'base_footprint':
                return math.atan2(R[1, 0], R[0, 0])
            link = self._static_tf.get(frame)
            if link is None:
                return None
            parent, Rp, _tp = link
            R = Rp @ R
            frame = parent
        return None

    def _tof_extrinsic(self, name):
        """(R, t) mapping tof_<name>_link points into base_footprint, from the
        URDF via /tf_static, or None until the whole chain has arrived."""
        ext = self._tof_extrinsics.get(name)
        if ext is not None:
            return ext
        frame, R, t = f'tof_{name}_link', np.eye(3), np.zeros(3)
        for _ in range(16):
            if frame == 'base_footprint':
                self._tof_extrinsics[name] = (R, t)
                return R, t
            link = self._static_tf.get(frame)
            if link is None:
                return None
            parent, Rp, tp = link
            R, t = Rp @ R, Rp @ t + tp
            frame = parent
        return None

    def set_tof_obstacles(self, name, points, zones, extra_pass=None):
        """Sensor-frame ToF points -> above-floor CBF obstacles (base xy).

        ``zones`` is each point's zone index, for the per-zone persistence
        test.  ``extra_pass`` (per point) marks points already judged obstacles
        by another test (the lower array's floor deficit).  Returns the keep mask over ``points`` (None until TF has
        arrived) so the same selection can be published for the costmap.
        """
        ext = self._tof_extrinsic(name)
        if ext is None:
            return None
        R, t = ext
        p = np.asarray(points, dtype=np.float64) @ R.T + t
        z_low = (tof_zone_low_edge_points(points) @ R.T + t)[:, 2]
        xy = p[:, :2]
        above = z_low > TOF_CBF_MIN_Z_M[name]
        if extra_pass is not None:
            above |= extra_pass
        passed = above & (np.hypot(xy[:, 0], xy[:, 1]) < TOF_CBF_MAX_RANGE_M)
        if name == 'lower':
            exempt = getattr(self, '_tof_exempt_polygons', None)
            polys = exempt() if exempt else None
            if polys:
                pose = self.get_pose_m()
                passed &= ~tof_exempt_zones.exempt_mask(
                    xy, (pose['x'], pose['y'], pose['theta']), self._map_from_odom, polys)
        streak = self._tof_streak.setdefault(name, np.zeros(64, dtype=np.int32))
        hit = np.zeros(64, dtype=bool)
        hit[zones[passed]] = True
        streak[:] = np.where(hit, streak + 1, 0)   # invalid zones reset too
        keep = passed & (streak[zones] >= TOF_CBF_PERSIST_FRAMES)
        now = time.monotonic()
        held = self._tof_cells.setdefault(name, {})
        for cell in map(tuple, np.round(xy[keep] / TOF_CBF_GRID_M).astype(np.int64).tolist()):
            held[cell] = now
        for cell in [c for c, t in held.items() if now - t > TOF_CBF_HOLD_S]:
            del held[cell]
        xy = np.array(list(held), dtype=np.float64).reshape(-1, 2) * TOF_CBF_GRID_M
        with self._lock:
            self._tof_obstacles[name] = (xy, now)
        return keep

    def _limit_for_deadband(self, vx, vy, obstacles, velocities=None, omega=0.0,
                            radii=None, gammas=None, soft=None):
        """Re-check the CBF output at the speed the base will EXECUTE.

        The driver runs direction d at speed s + CMD_DEADBAND_MPS for a command
        of speed s.  Each CBF constraint is linear in u, n.u >= c (see
        cbf_filter), so along d it bounds the executed speed.

        When standing still satisfies every constraint (static obstacles, all
        outside the safe distance) this returns the command shortened to the
        tightest bound, or zero when even the bare deadband speed would breach
        one.  Never lengthens it, never turns it, so it cannot add motion the
        CBF did not allow.

        When standing still already violates one (inside the safe distance, or
        an obstacle closing) zero is not the safe answer, so the executed speed
        along d with the best worst-case margin is used, and zero only when no
        executable speed beats stopping. Speeds that keep every firm (not
        soft) constraint are preferred to ones that do not: a person's
        constraint never buys speed toward a wall.
        """
        s = math.hypot(vx, vy)
        if s < 1e-6 or not len(obstacles):
            return vx, vy
        dx, dy = vx / s, vy / s
        n, c, keep = self.cbf.constraint_rows((0.0, 0.0), obstacles, velocities, omega,
                                              radii, gammas, with_keep=True)
        if not len(c):
            return vx, vy
        n_dot_d = n[:, 0] * dx + n[:, 1] * dy
        if np.all(c <= 1e-9):
            limiting = n_dot_d < 0
            if not limiting.any():
                return vx, vy
            s_max = float(np.min(c[limiting] / n_dot_d[limiting])) - CMD_DEADBAND_MPS
            if s_max <= 0.0:
                return 0.0, 0.0
            if s_max < min(s, CMD_MIN_MPS):
                # Slower than the base can hold: it would creep in jerks.
                return 0.0, 0.0
            if s_max < s:
                return dx * s_max, dy * s_max
            return vx, vy
        executed = np.linspace(CMD_DEADBAND_MPS, s + CMD_DEADBAND_MPS, 33)
        margin = n_dot_d[:, None] * executed[None, :] - c[:, None]
        worst = np.min(margin, axis=0)
        firm = None if soft is None else ~np.asarray(soft, dtype=bool)[keep]
        if firm is not None and firm.any() and not firm.all():
            firm_ok = np.min(margin[firm], axis=0) >= -1e-6
            if firm_ok.any():
                worst = np.where(firm_ok, worst, -np.inf)
        best = int(np.argmax(worst))
        if worst[best] <= float(np.min(-c)) + 1e-9:
            return 0.0, 0.0
        s_cmd = max(float(executed[best]) - CMD_DEADBAND_MPS, CMD_MIN_MPS)
        return dx * s_cmd, dy * s_cmd

    def _gate_cmd_vel_cb(self, msg):
        """A command arrived on /cmd_vel: filter it and publish it to the driver."""
        self._gate_last_cmd = time.monotonic()      # the heartbeat yields while this is fresh
        # Auto-Explore's stuck detector compares this with the map pose.
        self._nav_cmd = (float(msg.linear.x), float(msg.linear.y), float(msg.angular.z),
                         self._gate_last_cmd)
        try:
            with self._move_lock:
                route = _gate_route(not _motion_inhibited(), _is_standalone_test_running())
                if route == 'zero':
                    self._cmd_vel_pub.publish(type(msg)())
                elif route == 'raw':
                    self._cmd_vel_pub.publish(msg)
                else:
                    self._move_impl(float(msg.linear.x), float(msg.linear.y), float(msg.angular.z))
        except Exception as e:
            # Fail safe: if filtering breaks, stop the base rather than let it drive on.
            try:
                self._cmd_vel_pub.publish(type(msg)())
            except Exception:
                pass
            now = time.monotonic()
            if now - self._gate_warned > 5.0:
                self._gate_warned = now
                logger.warning("cmd_vel gate failed (%s); sent a stop", e)

    def move(self, vx: float, vy: float, omega: float):
        with self._move_lock:
            if not _motion_inhibited():
                self._move_impl(vx, vy, omega)

    def _people_inputs(self):
        """(moving, people) from the velocity estimator (+ lidar tracks when the CBF feed
        is on) through the person memory.  Called per drive command and, while no
        commands arrive, by the people-cloud timer."""
        global velocity_estimation_enabled, velocity_estimator
        moving = []     # ((x, y), (vx, vy)) of tracked movers, base frame
        people = []     # everyone the person memory knows, for the social buffer
        estimates = []
        lidar_cbf = _lidar_cbf_on()
        if (velocity_estimation_enabled and velocity_estimator is not None) or lidar_cbf:
            try:
                estimates = (velocity_estimator.get_estimates()
                             if velocity_estimation_enabled and velocity_estimator is not None else [])
                if lidar_cbf:
                    lidar_tracks, _ = self.lidar_person_tracks()
                    extra = lidar_cbf_estimates(lidar_tracks, estimates, time.time())
                    estimates = estimates + extra
                    st = _lidar_cbf
                    st['ticks'] += 1
                    st['fed'] += len(extra)
                    if time.monotonic() - st['logged'] >= 10.0:
                        if st['fed']:
                            logger.info("[lidar-persons] CBF feed: %d lidar person estimates over %d "
                                        "ticks in %.0f s", st['fed'], st['ticks'],
                                        time.monotonic() - st['logged'] if st['logged'] else 10.0)
                        st['fed'] = st['ticks'] = 0
                        st['logged'] = time.monotonic()
                if PERSON_MEMORY_ENABLED:
                    global _person_memory_logged
                    with _person_memory_lock:
                        moving = _person_memory.update(estimates, time.monotonic())
                        seen = (_person_memory.stats["ghost_started"],
                                _person_memory.stats["relinked"])
                    people = list(_person_memory.people)
                    if seen != _person_memory_logged:
                        logger.info("[person-memory] ghosts started %d (+%d), ids re-linked %d (+%d)",
                                    seen[0], seen[0] - _person_memory_logged[0],
                                    seen[1], seen[1] - _person_memory_logged[1])
                        _person_memory_logged = seen
                else:
                    moving = _cbf_movers(estimates)
            except Exception as e:
                logger.warning(f"Failed to add predictive obstacles: {e}")
        return moving, people, estimates, lidar_cbf

    def _costmap_people(self, people, estimates, lidar_cbf):
        """people + confirmed lidar tracks the camera estimator does not have, for
        /people/obstacles only (not the CBF, not the speed cap).  PersonMemory takes only
        camera estimates unless the lidar CBF feed is on, and the primary camera may face
        sideways, so without this a parked robot drew no people at all (2026-11-26)."""
        if lidar_cbf or not LIDAR_PEOPLE_COSTMAP:
            return people
        try:
            tracks, _ = self.lidar_person_tracks()
            extra = lidar_cbf_estimates(tracks, estimates, time.time())
        except Exception as e:
            logger.warning("lidar people for the costmap failed: %s", e)
            return people
        return merge_lidar_people(people, extra)

    def _send_people_cloud(self, people, now):
        self._people_last_pub = now
        try:
            cloud = people_cloud(people)
            if len(cloud):
                self.publish_people_cloud(cloud)
        except Exception as e:
            logger.warning("people cloud failed: %s", e)

    def _people_cloud_tick(self):
        """Timer: keep /people/obstacles going while no drive command arrives (parked,
        or before Nav2's first command), so the first plan already routes round people.
        Commands publish it themselves; this only fills the gaps."""
        # On hardware the existing 10 Hz tick also checks odometry freshness.
        if self._raw_odom_watch_enabled and not SIM_MODE:
            self._check_raw_odom()
        if not PEOPLE_COSTMAP_ENABLED:
            return
        now = time.monotonic()
        if now - self._people_last_pub < 2 * PEOPLE_CLOUD_PERIOD_S:
            return
        try:
            _, people, estimates, lidar_cbf = self._people_inputs()
            people = self._costmap_people(people, estimates, lidar_cbf)
        except Exception as e:
            logger.warning("people cloud tick failed: %s", e)
            return
        if people:
            self._send_people_cloud(people, now)

    def _move_impl(self, vx: float, vy: float, omega: float):
        omega_req = omega        # the CBF may shrink omega; publish what was asked
        from geometry_msgs.msg import Twist
        global velocity_estimation_enabled, velocity_estimator
        
        with self._lock:
            obstacles = list(self._latest_obstacles)
            obst_age = time.monotonic() - self._obstacles_stamp
            now = time.monotonic()
            for xy, stamp in self._tof_obstacles.values():
                if now - stamp < TOF_CBF_STALE_S:
                    obstacles.extend(map(tuple, xy.tolist()))
            
        moving, people, estimates, lidar_cbf = self._people_inputs()

        # CBF safety filter. Its proactive repulsion INVENTS velocity from a zero
        # command, so it is only ever safe on FRESH obstacles -- and _scan_cb only
        # refreshes them when a /scan message arrives.
        #
        # A 3D tilt sweep gates /scan off for its whole tilted portion BY DESIGN
        # (lidar_3d_processor_node, so slam_toolbox and AMCL never see a pitched
        # scan plane). That freezes _latest_obstacles, and repelling from the
        # frozen set drove the robot forward at 30 Hz until it hit a wall and kept
        # pushing -- a frozen list can never reveal the wall being approached.
        # Reported from the GUI 2026-08-23.
        if lidar_3d_scan_enabled:
            # The mount is sweeping: the robot is supposed to be a stationary
            # scanning station anyway, and every step-and-stare guarantee depends
            # on it not moving. Hold still, rotation included.
            safe_vx, safe_vy, omega = 0.0, 0.0, 0.0
        elif _cbf_off():
            # Operator override for calibration drives (touch the file, rm to
            # re-arm). With caching enabled, either change can take 1 s to apply.
            safe_vx, safe_vy = vx, vy
            if (vx or vy) and not getattr(self, '_warned_cbf_off', False):
                self._warned_cbf_off = True
                logger.warning("CBF OFF by %s: driving UNPROTECTED until it is removed.",
                               CBF_OFF_FILE)
        elif obst_age > OBSTACLE_STALE_S:
            # Blind. Pass the operator's own command through untouched, but never
            # let the CBF ADD motion nobody asked for.
            safe_vx, safe_vy = vx, vy
            if (vx or vy) and not getattr(self, '_warned_stale_obst', False):
                self._warned_stale_obst = True
                logger.warning(
                    "CBF disabled: /scan obstacles are %.1f s stale. Driving "
                    "UNPROTECTED until /scan resumes.", obst_age)
        else:
            self._warned_stale_obst = False
            self._warned_cbf_off = False
            # Robot is at (0,0) in its local frame, matching the obstacle coords.
            velocities = radii = gammas = soft = None
            if moving:
                velocities = [(0.0, 0.0)] * len(obstacles) + [v for _, v in moving]
                radii = [0.0] * len(obstacles) + [CBF_PERSON_RADIUS_M] * len(moving)
                gammas = [self.cbf.gamma] * len(obstacles) + [CBF_PERSON_GAMMA] * len(moving)
                # Lidar and ToF points are firm; a person's row gives way first.
                soft = [False] * len(obstacles) + [True] * len(moving)
                obstacles = obstacles + [p for p, _ in moving]
            # With the rectangular footprint a turn can swing a corner into
            # something, so the yaw rate may come back smaller than asked.
            safe_vx, safe_vy, omega = self.cbf.filter_twist(
                vx, vy, omega, (0.0, 0.0), obstacles, velocities, radii, gammas, soft)
            safe_vx, safe_vy = self._limit_for_deadband(
                safe_vx, safe_vy, obstacles, velocities, omega, radii, gammas, soft)

        if people and PEOPLE_SPEED_CAP_ENABLED:
            safe_vx, safe_vy = people_cap_velocity(safe_vx, safe_vy, [p["pos"] for p in people])
        if PEOPLE_COSTMAP_ENABLED and now - self._people_last_pub >= PEOPLE_CLOUD_PERIOD_S:
            cm_people = self._costmap_people(people, estimates, lidar_cbf)
            if cm_people:
                self._send_people_cloud(cm_people, now)

        # Summary for the GUI's obstacle warning (touch overlay): is the filter
        # cutting the operator's command, and is it blind (stale /scan)?
        asked = math.hypot(vx, vy)
        _log_cbf_cut(asked, math.hypot(safe_vx, safe_vy), abs(omega_req), abs(omega))
        self.cbf_info = {
            'limited': bool(asked > 0.01 and math.hypot(safe_vx - vx, safe_vy - vy) > 0.25 * asked),
            'blind': bool(not lidar_3d_scan_enabled and obst_age > OBSTACLE_STALE_S),
            'hold': bool(lidar_3d_scan_enabled),
        }

        req = Twist()
        req.linear.x, req.linear.y, req.angular.z = float(vx), float(vy), float(omega_req)
        self._cmd_nominal_pub.publish(req)

        msg = Twist()
        msg.linear.x  = float(safe_vx)    * self.LINEAR_SCALE
        msg.linear.y  = float(safe_vy)    * self.LINEAR_SCALE
        self._safe_cmd = (float(safe_vx), float(safe_vy), float(omega), time.monotonic())
        msg.angular.z = float(omega) * self.ANGULAR_SCALE
        self._cmd_vel_pub.publish(msg)

    def publish_tof_observation(self, observation):
        record = dict(observation)
        record['publication_ros_ns'] = self._node.get_clock().now().nanoseconds
        record['publication_ros_clock_type'] = str(self._node.get_clock().clock_type)
        record['pointcloud_stamp_kind'] = 'publication_time_not_acquisition'
        msg = self._tof_observation_type()
        msg.data = json.dumps(record, separators=(',', ':'), allow_nan=False)
        self._tof_observation_pub.publish(msg)

    def publish_people_cloud(self, points):
        """(N,3) float32 base-frame points -> /people/obstacles (marked by both costmaps)."""
        msg = self._PointCloud2()
        msg.header.frame_id = 'base_link'
        msg.header.stamp = self._node.get_clock().now().to_msg()
        msg.height = 1
        msg.width = len(points)
        msg.fields = [self._PointField(name=n, offset=i * 4,
                                       datatype=self._PointField.FLOAT32, count=1)
                      for i, n in enumerate(('x', 'y', 'z'))]
        msg.is_bigendian = False
        msg.point_step = 12
        msg.row_step = 12 * len(points)
        msg.is_dense = True
        msg.data = np.ascontiguousarray(points, dtype='<f4').tobytes()
        self._people_pub.publish(msg)

    def get_nav_cmd(self):
        """(vx, vy, wz, age_s) of the last /cmd_vel reaching the gate, or None."""
        c = self._nav_cmd
        return None if c is None else (c[0], c[1], c[2], time.monotonic() - c[3])

    def get_safe_cmd(self):
        """(vx, vy, wz, age_s) of the last command sent to the driver after the CBF, or None."""
        c = self._safe_cmd
        return None if c is None else (c[0], c[1], c[2], time.monotonic() - c[3])

    def add_keepout(self, x, y, radius):
        """Fill a map-frame disc with 5 cm-spaced points for the costmap."""
        g = np.arange(-radius, radius + 1e-6, 0.05)
        gx, gy = np.meshgrid(g, g)
        m = np.hypot(gx, gy) <= radius + 1e-6
        pts = np.column_stack((gx[m] + x, gy[m] + y, np.full(m.sum(), 0.10)))
        self._keepout.append((x, y, time.monotonic(), pts.astype(np.float32)))

    def drop_keepout_near(self, x, y, dist):
        """Remove discs centred within `dist` of (x, y): a disc must never trap the robot."""
        before = len(self._keepout)
        self._keepout = [k for k in self._keepout if math.hypot(k[0] - x, k[1] - y) > dist]
        return before - len(self._keepout)

    def clear_keepout(self):
        self._keepout = []

    def _publish_keepout(self):
        now = time.monotonic()
        self._keepout = [k for k in self._keepout if now - k[2] < KEEPOUT_TTL_S]
        pts = (np.concatenate([k[3] for k in self._keepout]) if self._keepout
               else np.zeros((0, 3), np.float32))
        msg = self._PointCloud2()
        msg.header.frame_id = 'map'
        msg.header.stamp = self._node.get_clock().now().to_msg()
        msg.height, msg.width = 1, len(pts)
        msg.fields = [self._PointField(name=n, offset=i * 4,
                                       datatype=self._PointField.FLOAT32, count=1)
                      for i, n in enumerate(('x', 'y', 'z'))]
        msg.is_bigendian, msg.is_dense = False, True
        msg.point_step, msg.row_step = 12, 12 * len(pts)
        msg.data = np.ascontiguousarray(pts, dtype='<f4').tobytes()
        self._keepout_pub.publish(msg)

    def publish_tof_cloud(self, name, points, kind='points'):
        """(N,3) float32 sensor-frame points -> /tof/<name>/<kind>.

        N == 0 is published, not skipped: consumers must be able to tell
        "measured nothing" from "publisher died" (the F7 frozen-obstacle trap).
        """
        msg = self._PointCloud2()
        msg.header.frame_id = f'tof_{name}_link'
        msg.header.stamp = self._node.get_clock().now().to_msg()
        msg.height = 1
        msg.width = len(points)
        msg.fields = [self._PointField(name=n, offset=i * 4,
                                       datatype=self._PointField.FLOAT32, count=1)
                      for i, n in enumerate(('x', 'y', 'z'))]
        msg.is_bigendian = False
        msg.point_step = 12
        msg.row_step = 12 * len(points)
        msg.is_dense = True
        msg.data = np.ascontiguousarray(points, dtype='<f4').tobytes()
        self._tof_pubs[(name, kind)].publish(msg)

    def set_surroundings_cap(self, cap, _tries=15):
        """Set livox_scan_node's display_cap (fire-and-forget; logs failures).
        Retries for ~15 s: right after startup the service isn't discovered yet."""
        from rcl_interfaces.srv import SetParameters
        from rcl_interfaces.msg import Parameter, ParameterValue, ParameterType
        if getattr(self, '_display_cap_cli', None) is None:
            self._display_cap_cli = self._node.create_client(
                SetParameters, '/livox_scan_node/set_parameters')
        cli = self._display_cap_cli
        if not cli.service_is_ready():
            if _tries > 0:
                threading.Timer(1.0, self.set_surroundings_cap, args=(cap, _tries - 1)).start()
            else:
                logger.warning("Surroundings cap: livox_scan_node parameter service not available")
            return
        req = SetParameters.Request(parameters=[Parameter(
            name='display_cap',
            value=ParameterValue(type=ParameterType.PARAMETER_INTEGER, integer_value=int(cap)))])
        fut = cli.call_async(req)
        fut.add_done_callback(lambda f: logger.info(
            "Surroundings cap -> %d: %s", cap,
            'ok' if f.result() and f.result().results[0].successful else f'failed {f.exception()}'))

    def stop(self):
        """Publish a zero Twist to the driver, bypassing the CBF.

        This used to be `self.move(0, 0, 0)`, which routed the stop through the
        CBF's proactive repulsion and could therefore produce MOTION -- which is
        why the robot has previously wandered off during battery swaps. A stop
        must never be conditional on obstacle data.
        """
        try:
            from geometry_msgs.msg import Twist
            with self._move_lock:
                self._cmd_vel_pub.publish(Twist())
        except Exception as e:
            logger.warning("stop(): direct zero-Twist publish failed: %s", e)

    def cleanup(self):
        import rclpy
        import time
        try:
            with self._lock:
                self._raw_odom_watch_enabled = False
            logger.info("ROS2Bridge: sending stop command before shutdown...")
            self.stop()
            time.sleep(0.2)  # Allow DDS to flush stop packet
            self._node.destroy_node()
            rclpy.shutdown()
        except Exception:
            pass

    def publish_pedestrians(self, estimates):
        from geometry_msgs.msg import PoseArray, Pose
        from visualization_msgs.msg import MarkerArray, Marker
        from x3_msgs.msg import PedestrianArray, PedestrianState
        import math

        pose_array = PoseArray()
        pose_array.header.stamp.sec = 0
        pose_array.header.stamp.nanosec = 0
        pose_array.header.frame_id = 'base_link'

        marker_array = MarkerArray()

        state_array = PedestrianArray()
        state_array.header = pose_array.header

        for est in estimates:
            if est.get("is_person") is False:
                continue
            x = est.get("x", 0.0)
            y = est.get("y", 0.0)
            z = est.get("z", 1.0)
            vx = est.get("vx", 0.0)
            vy = est.get("vy", 0.0)
            tid = est.get("id", 0)

            # Robot frame (REP-103): x=forward (camera z), y=left (camera -x)
            pose = Pose()
            pose.position.x = float(z)
            pose.position.y = -float(x)
            pose.position.z = 0.0
            
            yaw = math.atan2(vy, vx)
            pose.orientation.z = math.sin(yaw / 2.0)
            pose.orientation.w = math.cos(yaw / 2.0)
            pose_array.poses.append(pose)

            state = PedestrianState()
            state.id = int(tid)
            state.position.x = float(z)
            state.position.y = -float(x)
            state.position.z = 0.0
            state.velocity.x = float(vy) # math.atan2(vy, vx) uses vy for y-component and vx for x-component
            state.velocity.y = float(vx) # Actually atan2(y, x). So if yaw = atan2(vy, vx), then vy is Y, vx is X? Wait.
            # Usually atan2 is atan2(y, x). So vy is y, vx is x.
            # In camera frame, x is right, y is down, z is forward.
            # The pose maps z to x (forward) and -x to y (left).
            # So velocity vx, vy might map similarly, but we will just pass vx, vy as given by the estimator.
            state.velocity.x = float(vx)
            state.velocity.y = float(vy)
            state.velocity.z = 0.0
            state.radius = 0.3
            state_array.pedestrians.append(state)

            # Marker Arrow
            marker = Marker()
            marker.header = pose_array.header
            marker.ns = "pedestrian_velocities"
            marker.id = int(tid)
            marker.type = Marker.ARROW
            marker.action = Marker.ADD
            marker.lifetime.sec = 0
            marker.lifetime.nanosec = 500000000
            marker.pose.position.x = float(z)
            marker.pose.position.y = -float(x)
            marker.pose.position.z = 0.2
            marker.pose.orientation.z = math.sin(yaw / 2.0)
            marker.pose.orientation.w = math.cos(yaw / 2.0)

            speed = math.hypot(vx, vy)
            marker.scale.x = float(max(0.3, speed))
            marker.scale.y = 0.08
            marker.scale.z = 0.08

            marker.color.a = 0.8
            if speed > 0.3:
                marker.color.r = 0.0
                marker.color.g = 1.0
                marker.color.b = 0.0
            else:
                marker.color.r = 1.0
                marker.color.g = 0.5
                marker.color.b = 0.0
            marker_array.markers.append(marker)

            # Text Marker
            text_marker = Marker()
            text_marker.header = pose_array.header
            text_marker.ns = "pedestrian_labels"
            text_marker.id = int(tid) + 1000
            text_marker.type = Marker.TEXT_VIEW_FACING
            text_marker.action = Marker.ADD
            text_marker.lifetime.sec = 0
            text_marker.lifetime.nanosec = 500000000
            text_marker.pose.position.x = float(z)
            text_marker.pose.position.y = -float(x)
            text_marker.pose.position.z = 0.7
            text_marker.scale.z = 0.2
            text_marker.color.a = 1.0
            text_marker.color.r = 1.0
            text_marker.color.g = 1.0
            text_marker.color.b = 1.0
            text_marker.text = f"ID:{tid} {speed:.2f}m/s"
            marker_array.markers.append(text_marker)

            # Trajectory Marker
            if speed > 0.1:
                from geometry_msgs.msg import Point
                traj_marker = Marker()
                traj_marker.header = pose_array.header
                traj_marker.ns = "pedestrian_trajectories"
                traj_marker.id = int(tid) + 2000
                traj_marker.type = Marker.LINE_STRIP
                traj_marker.action = Marker.ADD
                traj_marker.lifetime.sec = 0
                traj_marker.lifetime.nanosec = 500000000
                traj_marker.scale.x = 0.05
                traj_marker.color.a = 0.8
                traj_marker.color.r = 1.0
                traj_marker.color.g = 1.0
                traj_marker.color.b = 0.0
                
                for t in [0.0, 0.4, 0.8, 1.2, 1.6, 2.0]:
                    p = Point()
                    p.x = float(z) + float(vx) * t
                    p.y = -float(x) + float(vy) * t
                    p.z = 0.0
                    traj_marker.points.append(p)
                marker_array.markers.append(traj_marker)

            # Person Volume Marker (Bounding Box)
            vol_marker = Marker()
            vol_marker.header = pose_array.header
            vol_marker.ns = "pedestrian_volumes"
            vol_marker.id = int(tid) + 3000
            vol_marker.type = Marker.CUBE
            vol_marker.action = Marker.ADD
            vol_marker.lifetime.sec = 0
            vol_marker.lifetime.nanosec = 500000000
            vol_marker.pose.position.x = float(z)
            vol_marker.pose.position.y = -float(x)
            vol_marker.pose.position.z = 0.85
            vol_marker.pose.orientation.w = 1.0
            vol_marker.scale.x = 0.5
            vol_marker.scale.y = 0.5
            vol_marker.scale.z = 1.7
            vol_marker.color.a = 0.3
            vol_marker.color.r = 0.0
            vol_marker.color.g = 1.0
            vol_marker.color.b = 1.0
            marker_array.markers.append(vol_marker)

        # Stamp with the newest estimate's depth-capture time (it was 0 before, so a
        # republished cached estimate looked fresh). Estimates without a capture
        # time (Astra/ROS depth sources) keep stamp 0.
        captured = [e['capture_t'] for e in estimates if e.get('capture_t') is not None]
        if captured:
            ns = ros_stamp_ns(self._node.get_clock().now().nanoseconds, time.monotonic(), max(captured))
            if ns is not None:
                pose_array.header.stamp.sec = ns // 1_000_000_000
                pose_array.header.stamp.nanosec = ns % 1_000_000_000
                state_array.header.stamp = pose_array.header.stamp

        self._pedestrian_pub.publish(pose_array)
        self._pedestrian_marker_pub.publish(marker_array)
        self._pedestrian_state_pub.publish(state_array)


def _launch_gazebo():
    """Start Gazebo + X3 robot as a background subprocess.

    Sources ROS2 and the workspace install, then calls x3_gazebo.launch.py.
    Returns the Popen handle so cleanup() can terminate it.
    """
    ws_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    install_setup = os.path.join(ws_root, 'install', 'setup.bash')

    # Kill any orphaned Ignition Fortress processes first
    subprocess.call(['bash', '-c', 'pkill -9 -f "ign gazebo" 2>/dev/null; pkill -9 -f "gz sim" 2>/dev/null || true'])

    # Build the subprocess environment: inherit everything from the current
    # process (which includes DISPLAY, XAUTHORITY, XDG_RUNTIME_DIR, LD_LIBRARY_PATH etc.)
    # then set the variables that must be set for Ignition Fortress + ROS2 to work.
    child_env = os.environ.copy()
    child_env.setdefault('DISPLAY', ':0')
    # GZ_SIM_RESOURCE_PATH tells Ignition Fortress where to find package:// URIs
    # and mesh files from the installed workspace.
    share_dir = os.path.join(ws_root, 'install', 'yahboomcar_description', 'share')
    gz_resource_path = child_env.get('GZ_SIM_RESOURCE_PATH', '')
    child_env['GZ_SIM_RESOURCE_PATH'] = f'{share_dir}:{gz_resource_path}' if gz_resource_path else share_dir
    # IGN_GAZEBO_RESOURCE_PATH is the alias used by some Fortress tools — set both
    child_env['IGN_GAZEBO_RESOURCE_PATH'] = child_env['GZ_SIM_RESOURCE_PATH']
    # OGRE_RTT_MODE was a workaround for Gazebo Classic/Ogre1 on NVIDIA — not needed
    # for Ignition Fortress which uses Ogre2.
    # ROS2 tools must run under system Python 3.10.
    # Miniconda prepends its Python 3.13 to PATH which breaks rclpy C extensions.
    # Strip all conda/miniconda dirs from PATH so /usr/bin/python3 wins.
    clean_path = ':'.join(
        p for p in child_env.get('PATH', '').split(':')
        if 'conda' not in p.lower()
    )
    child_env['PATH'] = clean_path
    # Also unset any conda-injected PYTHONPATH entries that would pull in 3.13
    if 'PYTHONPATH' in child_env:
        child_env['PYTHONPATH'] = ':'.join(
            p for p in child_env['PYTHONPATH'].split(':')
            if 'conda' not in p.lower()
        )
    # OpenCV (cv2) ships its own Qt plugins that are incompatible with Ignition's Qt.
    # When server_x3.py inherits QT_PLUGIN_PATH containing cv2/qt/plugins, the
    # Ignition GUI crashes with "Could not load Qt platform plugin xcb".
    # Strip any cv2 Qt paths so Ignition uses the system Qt plugins only.
    for qt_var in ('QT_PLUGIN_PATH', 'QT_QPA_PLATFORM_PLUGIN_PATH'):
        if qt_var in child_env:
            cleaned = ':'.join(
                p for p in child_env[qt_var].split(':')
                if 'cv2' not in p and 'cv2' not in p.lower()
            )
            if cleaned:
                child_env[qt_var] = cleaned
            else:
                del child_env[qt_var]

    cmd = (
        f'source /opt/ros/humble/setup.bash && '
        f'source {install_setup} && '
        f'ros2 launch yahboomcar_nav x3_gazebo.launch.py'
    )
    log_path = '/tmp/gazebo_launch.log'
    log_file = open(log_path, 'w')
    proc = subprocess.Popen(
        ['bash', '-c', cmd],
        stdout=log_file,
        stderr=log_file,
        preexec_fn=os.setsid,   # process group — lets us kill all children
        env=child_env,
    )
    logger.info(f"Gazebo launched (pid {proc.pid}) — log: {log_path}")
    return proc


def _launch_mediamtx():
    """Launch mediamtx (WebRTC server) for the --webrtc-camera color feed.

    mediamtx spawns the Astra->H.264 ffmpeg encoder on-demand (see mediamtx.yml
    runOnDemand), so nothing touches the camera until the GUI actually watches.
    Returns/stores the Popen handle so cleanup() can stop it.
    """
    global _mediamtx_proc
    poc_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'webrtc_poc')
    binary = os.path.join(poc_dir, 'mediamtx')
    config = os.path.join(poc_dir, 'mediamtx.yml')
    if not os.path.exists(binary):
        logger.error(f"WebRTC: mediamtx binary not found at {binary} — color feed unavailable")
        return
    try:
        # Log to a file rather than /dev/null.  When the colour feed drops, mediamtx's
        # own log is the only place that says whether the encoder died, the publisher
        # hit readTimeout, or the viewer went away — discarding it made the black-screen
        # reports impossible to diagnose after the fact.
        _mtx_log = open('/tmp/mediamtx.log', 'a')
        _mediamtx_proc = subprocess.Popen(
            [binary, config], cwd=poc_dir,
            stdout=_mtx_log, stderr=_mtx_log,
            preexec_fn=os.setsid,
        )
        logger.info(f"WebRTC: mediamtx started (pid {_mediamtx_proc.pid}) — GUI camera on "
                    f":8889/astra (log: /tmp/mediamtx.log)")
    except Exception as e:
        logger.error(f"WebRTC: failed to launch mediamtx: {e}")


def _launch_ros2_stack():
    """Auto-launch the X3 hardware bringup (drivers + EKF, no SLAM) as a subprocess.

    Mirrors _launch_gazebo() — strips conda from PATH, sources ROS2 + workspace,
    then starts x3_bringup.launch.py.  SLAM is started separately via the GUI.
    Returns the Popen handle so cleanup() can SIGTERM the process group.
    """
    ws_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    install_setup = os.path.join(ws_root, 'install', 'setup.bash')

    child_env = os.environ.copy()
    if SIMPLE_DISCOVERY:
        child_env.pop('ROS_DISCOVERY_SERVER', None)
    else:
        child_env['ROS_DISCOVERY_SERVER'] = os.environ.get('ROS_DISCOVERY_SERVER', '127.0.0.1:11811')
    # Strip conda dirs — they inject Python 3.13 which breaks rclpy C extensions
    child_env['PATH'] = ':'.join(
        p for p in child_env.get('PATH', '').split(':')
        if 'conda' not in p.lower()
    )
    if 'PYTHONPATH' in child_env:
        child_env['PYTHONPATH'] = ':'.join(
            p for p in child_env['PYTHONPATH'].split(':')
            if 'conda' not in p.lower()
        )

    cmd = (
        f'source /opt/ros/humble/setup.bash && '
        # livox_ros_driver2 is built in its own workspace (Livox SDK2 build)
        f'{{ [ -f ~/ws_livox/install/setup.bash ] && source ~/ws_livox/install/setup.bash; true; }} && '
        f'source {install_setup} && '
        f'ros2 launch yahboomcar_nav x3_bringup.launch.py'
        + (f' floor:={FLOOR}' if FLOOR else '')
    )
    log_path = '/tmp/ros2_bringup.log'
    log_file = open(log_path, 'w')
    proc = subprocess.Popen(
        ['bash', '-c', cmd],
        stdout=log_file,
        stderr=log_file,
        preexec_fn=os.setsid,
        env=child_env,
    )
    logger.info(f"ROS2 bringup launched (pid {proc.pid}) — log: {log_path}")
    return proc


def _slam_running() -> bool:
    proc = _slam_proc
    return proc is not None and proc.poll() is None


def _launch_slam(use_sim_time: bool = False):
    """Start SLAM Toolbox as a background subprocess.

    Launches only slam_toolbox in simulation and on the physical robot.

    Uses the same clean-environment pattern as _launch_gazebo() to avoid
    conda/miniconda Python version conflicts.
    Returns the Popen handle.
    """
    ws_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    install_setup = os.path.join(ws_root, 'install', 'setup.bash')

    # Both sim and physical use x3_slam_sim.launch.py (slam_toolbox only).
    # In --ros2 mode the hardware stack is already running via _launch_ros2_stack().
    # In --sim mode Gazebo already provides all sensor topics.
    st_arg = 'use_sim_time:=true' if use_sim_time else 'use_sim_time:=false'
    launch_file = f'x3_slam_sim.launch.py {st_arg}'

    child_env = os.environ.copy()
    if SIMPLE_DISCOVERY:
        child_env.pop('ROS_DISCOVERY_SERVER', None)
    else:
        child_env['ROS_DISCOVERY_SERVER'] = os.environ.get('ROS_DISCOVERY_SERVER', '127.0.0.1:11811')
    child_env.setdefault('DISPLAY', ':0')
    # Strip conda dirs so system Python 3.10 is used for ROS2 nodes
    clean_path = ':'.join(
        p for p in child_env.get('PATH', '').split(':')
        if 'conda' not in p.lower()
    )
    child_env['PATH'] = clean_path
    if 'PYTHONPATH' in child_env:
        child_env['PYTHONPATH'] = ':'.join(
            p for p in child_env['PYTHONPATH'].split(':')
            if 'conda' not in p.lower()
        )

    cmd = (
        f'source /opt/ros/humble/setup.bash && '
        f'source {install_setup} && '
        f'exec ros2 launch yahboomcar_nav {launch_file}'
    )
    log_path = '/tmp/slam_launch.log'
    with open(log_path, 'w') as log_file:
        proc = subprocess.Popen(
            ['bash', '-c', cmd],
            stdout=log_file,
            stderr=log_file,
            start_new_session=True,
            env=child_env,
        )
    logger.info(f"SLAM Toolbox launched (pid {proc.pid}, sim={use_sim_time}) — log: {log_path}")
    return proc


def _launch_octomap(use_sim_time: bool = False, frame_id: str = 'odom'):
    """Start octomap_server (3D mapping) as a background subprocess.

    Consumes /pointcloud_raw from lidar_3d_processor_node and publishes
    /octomap_binary, /octomap_binary_throttled (1 Hz, for RViz over WiFi) and
    /projected_map.  Pair it with the GUI's "3D Scan" toggle: the scan tilts the
    mount and produces the cloud, this turns that cloud into a map.

    frame_id defaults to `odom`, NOT `map`.  `map` only exists while AMCL or
    slam_toolbox is actually localized; without map->odom octomap_server's
    message filter drops 100% of clouds while logging only "queue is full",
    never naming the missing frame.  For a stationary sweep odom is exactly
    equivalent and never jumps.

    Same clean-environment pattern as _launch_slam(), and the same
    preexec_fn=os.setsid so the stop handler's os.killpg() reaches the whole
    launch tree rather than just the `ros2 launch` parent.
    Returns the Popen handle.
    """
    ws_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    install_setup = os.path.join(ws_root, 'install', 'setup.bash')

    child_env = os.environ.copy()
    if SIMPLE_DISCOVERY:
        child_env.pop('ROS_DISCOVERY_SERVER', None)
    else:
        child_env['ROS_DISCOVERY_SERVER'] = os.environ.get(
            'ROS_DISCOVERY_SERVER', '127.0.0.1:11811')
    child_env.setdefault('DISPLAY', ':0')
    clean_path = ':'.join(
        p for p in child_env.get('PATH', '').split(':')
        if 'conda' not in p.lower()
    )
    child_env['PATH'] = clean_path
    if 'PYTHONPATH' in child_env:
        child_env['PYTHONPATH'] = ':'.join(
            p for p in child_env['PYTHONPATH'].split(':')
            if 'conda' not in p.lower()
        )

    st_arg = 'use_sim_time:=true' if use_sim_time else 'use_sim_time:=false'
    cmd = (
        f'source /opt/ros/humble/setup.bash && '
        f'source {install_setup} && '
        f'ros2 launch yahboomcar_nav x3_octomap.launch.py '
        f'frame_id:={frame_id} {st_arg}'
    )
    log_path = '/tmp/octomap_launch.log'
    log_file = open(log_path, 'w')
    proc = subprocess.Popen(
        ['bash', '-c', cmd],
        stdout=log_file,
        stderr=log_file,
        preexec_fn=os.setsid,
        env=child_env,
    )
    logger.info(
        f"OctoMap 3D mapping launched (pid {proc.pid}, frame={frame_id}) "
        f"— log: {log_path}")
    return proc


def _save_map(name: str) -> tuple[bool, str]:
    """Save the live slam_toolbox map as .pgm/.yaml plus .posegraph/.data.

    Saves to the yahboomcar_nav maps directory so it immediately appears in
    the GUI map selector. The posegraph is what lets a map be resumed and
    extended, so a save without it counts as a failure. Blocking: call from a
    worker thread, not the event loop.
    Returns (success: bool, message: str).
    """
    ws_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    maps_dir = os.path.join(ws_root, 'src', 'yahboomcar_nav', 'maps')
    os.makedirs(maps_dir, exist_ok=True)
    # The name goes into a shell command, so keep it to a plain file stem.
    name = os.path.basename(name)
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', name):
        return False, "Map name may only use letters, digits, _ . -"
    map_path = os.path.join(maps_dir, name)

    install_setup = os.path.join(ws_root, 'install', 'setup.bash')
    child_env = os.environ.copy()
    if SIMPLE_DISCOVERY:
        child_env.pop('ROS_DISCOVERY_SERVER', None)
    else:
        child_env['ROS_DISCOVERY_SERVER'] = os.environ.get('ROS_DISCOVERY_SERVER', '127.0.0.1:11811')
    clean_path = ':'.join(
        p for p in child_env.get('PATH', '').split(':')
        if 'conda' not in p.lower()
    )
    child_env['PATH'] = clean_path

    calls = (
        ('save_map', 'slam_toolbox/srv/SaveMap',
         f'\'{{"name": {{"data": "{map_path}"}}}}\''),
        ('serialize_map', 'slam_toolbox/srv/SerializePoseGraph',
         f'\'{{"filename": "{map_path}"}}\''),
    )
    for service, srv_type, request in calls:
        cmd = (
            f'source /opt/ros/humble/setup.bash && '
            f'source {install_setup} && '
            f'ros2 service call /slam_toolbox/{service} {srv_type} {request}'
        )
        try:
            result = subprocess.run(
                ['bash', '-c', cmd],
                capture_output=True, text=True, timeout=20, env=child_env,
            )
        except subprocess.TimeoutExpired:
            return False, f"Timed out waiting for slam_toolbox/{service}"
        except Exception as exc:
            return False, str(exc)
        # `ros2 service call` exits 0 even when the service reports failure,
        # so read the response instead of trusting the return code.
        if result.returncode != 0 or 'result=0' not in result.stdout:
            detail = (result.stderr.strip() or result.stdout.strip())[-200:]
            logger.warning(f"Map save: {service} failed: {detail}")
            return False, f"slam_toolbox/{service} failed: {detail or 'no response'}"

    missing = [ext for ext in ('.pgm', '.yaml', '.posegraph', '.data')
               if not os.path.isfile(map_path + ext)
               or os.path.getsize(map_path + ext) == 0]
    if missing:
        return False, f"Save reported success but {', '.join(missing)} missing"
    logger.info(f"Map saved: {map_path}")
    return True, f"Map '{name}' saved"


def _save_octomap(name: str, full: bool = False) -> tuple[bool, str]:
    """Write the live octree to disk as .bt (binary) or .ot (full).

    Until this existed NOTHING in the pipeline ever wrote an octree: octomap
    ran, RViz drew it, and the map died with the process.  src/tools/viewers/octomap_viewer.py
    browses .bt/.ot files that had no way of being produced.

    Two non-obvious things about the ROS 2 saver, neither of which matches the
    ROS 1 documentation everyone quotes:

      * it takes the path as a PARAMETER (`-p octomap_path:=...`), not as
        `-f path` or a positional argument.  Both of those are accepted
        silently and then fail with "Invalid file name or extension:" and an
        empty name.
      * it pulls the tree from the `/octomap_binary` SERVICE, not the topic of
        the same name.  If octomap_server is not running it simply blocks on
        "Waiting for service..." forever, which is why this call is bounded by
        a timeout rather than left to finish.
    """
    if not name.endswith(('.bt', '.ot')):
        name += '.ot' if full else '.bt'
    name = os.path.basename(name)          # no path traversal from the GUI

    ws_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    maps_dir = os.path.join(ws_root, 'src', 'yahboomcar_nav', 'maps')
    os.makedirs(maps_dir, exist_ok=True)
    out_path = os.path.join(maps_dir, name)

    if _octomap_proc is None or _octomap_proc.poll() is not None:
        return False, ("3D mapping is not running -- start it first, or the "
                       "saver blocks forever waiting on /octomap_binary")

    install_setup = os.path.join(ws_root, 'install', 'setup.bash')
    child_env = os.environ.copy()
    if SIMPLE_DISCOVERY:
        child_env.pop('ROS_DISCOVERY_SERVER', None)
    else:
        child_env['ROS_DISCOVERY_SERVER'] = os.environ.get(
            'ROS_DISCOVERY_SERVER', '127.0.0.1:11811')
    child_env['PATH'] = ':'.join(
        p for p in child_env.get('PATH', '').split(':')
        if 'conda' not in p.lower())

    cmd = (
        f'source /opt/ros/humble/setup.bash && '
        f'source {install_setup} && '
        f'ros2 run octomap_server octomap_saver_node --ros-args '
        f'-p octomap_path:={out_path}'
        + (' -p full:=true' if full else '')
    )
    try:
        result = subprocess.run(
            ['bash', '-c', cmd],
            capture_output=True, text=True, timeout=30, env=child_env,
        )
    except subprocess.TimeoutExpired:
        return False, ("Timed out waiting for the /octomap_binary service -- "
                       "is octomap_server actually up?")
    except Exception as exc:
        return False, str(exc)

    # The saver exits 0 even when it refuses the filename, so trust the file.
    if os.path.isfile(out_path) and os.path.getsize(out_path) > 0:
        size_kb = os.path.getsize(out_path) / 1024.0
        logger.info("3D map saved: %s (%.1f kB)", out_path, size_kb)
        return True, "Saved '%s' (%.1f kB)" % (name, size_kb)
    err = (result.stderr or result.stdout).strip().splitlines()
    return False, (err[-1] if err else "octomap_saver wrote no file")


def _list_octomaps() -> list:
    """Every saved octree, newest first, for the GUI's 3D map list."""
    ws_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    maps_dir = os.path.join(ws_root, 'src', 'yahboomcar_nav', 'maps')
    out = []
    try:
        for f in os.listdir(maps_dir):
            if f.endswith(('.bt', '.ot')):
                fp = os.path.join(maps_dir, f)
                out.append({"name": f,
                            "size_kb": round(os.path.getsize(fp) / 1024.0, 1),
                            "mtime": os.path.getmtime(fp)})
    except OSError:
        return []
    return sorted(out, key=lambda m: m["mtime"], reverse=True)


def _encode_mapu(grid: dict) -> bytes | None:
    """Encode an OccupancyGrid dict as a MAPU binary WebSocket frame.

    Frame layout (big-endian):
      4B  tag 'MAPU'
      4B  width  (uint32)
      4B  height (uint32)
      4B  resolution (float32)
      4B  origin_x   (float32)
      4B  origin_y   (float32)
      4B  origin_yaw (float32)
      N×1B pixel data (uint8): unknown=128, free=255, occupied=0
    """
    try:
        data   = grid["data"]          # np.int8 array, row-0 = south (ROS convention)
        w      = grid["width"]
        h      = grid["height"]
        res    = grid["resolution"]
        ox     = grid["origin_x"]
        oy     = grid["origin_y"]
        oyaw   = grid["origin_yaw"]

        # Map OccupancyGrid values → grayscale pixels
        pixels = np.empty(len(data), dtype=np.uint8)
        pixels[data < 0]   = 128   # unknown
        pixels[data == 0]  = 255   # free
        pixels[data > 0]   = 0     # occupied

        # Flip rows: ROS row-0 is at the bottom; canvas row-0 is at the top
        pixels = pixels.reshape(h, w)[::-1, :].reshape(-1)

        header = struct.pack('>4sIIffff', b'MAPU', w, h, res, ox, oy, oyaw)
        return header + pixels.tobytes()
    except Exception as exc:
        logger.warning(f"_encode_mapu failed: {exc}")
        return None


def initialize_hardware():
    global ros_board, ros_bridge, drive, lidar, camera, oak, ina226, teensy_batt, oak_ros_pub, oak_surroundings, model, oled, _gazebo_proc
    global tof_array
    global nav2_client, _ros2_stack_proc, frontier_explorer, marker_patrol
    global velocity_estimator, active_velocity_model_name
    global _shared_bgr_shm, _shared_depth_shm, _shared_bgr_array, _shared_depth_array

    logger.info("="*50)
    logger.info("Initializing Yahboom X3 Hardware")
    logger.info("="*50)

    # Allocate Shared Memory blocks for camera and depth frames (Idea 145)
    try:
        # 640x480 BGR frame = 921600 bytes
        _shared_bgr_shm = shared_memory.SharedMemory(name="x3_bgr_frame", create=True, size=921600)
        _shared_bgr_array = np.ndarray((480, 640, 3), dtype=np.uint8, buffer=_shared_bgr_shm.buf)
        logger.info("Shared Memory: BGR frame buffer allocated")
    except FileExistsError:
        _shared_bgr_shm = shared_memory.SharedMemory(name="x3_bgr_frame", create=False)
        _shared_bgr_array = np.ndarray((480, 640, 3), dtype=np.uint8, buffer=_shared_bgr_shm.buf)
        logger.info("Shared Memory: BGR frame buffer reattached")
    except Exception as e:
        logger.warning(f"Shared Memory: BGR allocation failed: {e}")

    try:
        # 480x640 float32 depth frame = 1228800 bytes
        _shared_depth_shm = shared_memory.SharedMemory(name="x3_depth_frame", create=True, size=1228800)
        _shared_depth_array = np.ndarray((480, 640), dtype=np.float32, buffer=_shared_depth_shm.buf)
        logger.info("Shared Memory: Depth frame buffer allocated")
    except FileExistsError:
        _shared_depth_shm = shared_memory.SharedMemory(name="x3_depth_frame", create=False)
        _shared_depth_array = np.ndarray((480, 640), dtype=np.float32, buffer=_shared_depth_shm.buf)
        logger.info("Shared Memory: Depth frame buffer reattached")
    except Exception as e:
        logger.warning(f"Shared Memory: Depth allocation failed: {e}")

    if SIM_MODE:
        # Simulation mode: create the ROS2Bridge now so topics are ready to receive
        # data as soon as Gazebo starts.  Gazebo itself is launched on-demand when
        # the user clicks "🚀 Gazebo" in the GUI (launch_gazebo WS message).
        bridge = ROS2Bridge()
        ros_bridge = bridge
        drive = bridge
        lidar = bridge
        camera = bridge   # bridge provides get_frame() from /camera/image_raw
        nav2_client = Nav2Client(bridge._node)
        frontier_explorer = FrontierExplorer(nav2_client, bridge)
        marker_patrol = MarkerPatrol(nav2_client)
        logger.info("Nav2Client + FrontierExplorer initialized (sim mode) — click 🚀 Gazebo in GUI to start simulation")
    elif ROS2_MODE:
        # ROS2 bridge mode: subscribe to /odom, /map, /camera, /voltage; publish /cmd_vel.
        # /scan is served directly to the browser via foxglove_bridge (port 8765).
        # Auto-launches x3_bringup.launch.py (hardware drivers: Mcnamu_driver_X3,
        # base_node_X3, IMU filter, EKF, YDLidar) so /cmd_vel drives the real motors.
        # Camera stays as direct USB (AstraCamera) — falls through to init below.
        logger.info("ROS2 mode: launching hardware bringup stack...")
        _ros2_stack_proc = _launch_ros2_stack()
        # Give the hardware drivers a moment to come up before the bridge subscribes
        import time as _time; _time.sleep(3.0)
        logger.info("ROS2 mode: creating bridge — subscribing to hardware topics")
        bridge = ROS2Bridge()
        ros_bridge = bridge
        drive = bridge
        lidar = bridge
        # camera intentionally left unset — falls through to AstraCamera init below
        nav2_client = Nav2Client(bridge._node)
        frontier_explorer = FrontierExplorer(nav2_client, bridge)
        marker_patrol = MarkerPatrol(nav2_client)
        frontier_explorer.drive_fn = _enqueue_motion
        frontier_explorer.get_nav_cmd = bridge.get_nav_cmd
        frontier_explorer.add_keepout = bridge.add_keepout
        frontier_explorer.drop_keepout_near = bridge.drop_keepout_near
        marker_patrol.drive_fn = _enqueue_motion_threadsafe
        marker_patrol.get_pose = lambda: bridge.get_exploration_pose("map")
        marker_patrol.get_drive_cmd = bridge.get_safe_cmd
        marker_patrol.add_keepout = bridge.add_keepout
        logger.info("Nav2Client + FrontierExplorer initialized (ros2 mode)")

        # Opt-in only (--auto-nav2-map). This used to fire unconditionally on a
        # hardcoded RealLab2.yaml "for velocity estimator testing", which meant
        # every session started with someone else's map on /map and with AMCL
        # publishing map->odom. slam_toolbox publishes map->odom as well, so
        # starting SLAM produced two publishers fighting over one transform:
        # RViz could not transform odom-framed octomap data to a `map` fixed
        # frame, its filter queue filled, and the 3D map lagged by seconds.
        if args.floor == 'auto':
            threading.Thread(target=_auto_floor, args=(bridge,),
                             name="auto-floor", daemon=True).start()
        if AUTO_NAV2_MAP == 'auto':
            threading.Thread(target=_auto_site_nav2, args=(bridge, nav2_client),
                             name="auto-site", daemon=True).start()
        elif AUTO_NAV2_MAP:
            if not os.path.isfile(AUTO_NAV2_MAP):
                logger.error("--auto-nav2-map %s does not exist; not launching "
                             "Nav2", AUTO_NAV2_MAP)
            else:
                logger.info("Auto-launching Nav2 with AMCL on %s (requested via "
                            "--auto-nav2-map). Do NOT start SLAM while this "
                            "runs -- both publish map->odom.", AUTO_NAV2_MAP)
                _launch_nav2_seeded(False, AUTO_NAV2_MAP, False)
    else:
        # 1. Motor Controller (Serial) - uses auto-detected SERIAL_PORT
        logger.info(f"Connecting to Rosmaster on {SERIAL_PORT}...")
        ros_board = Rosmaster(sim_mode=False)

        # 2. Mecanum Drive Wrapper
        drive = MecanumDrive(ros_board)
        logger.info("Mecanum Drive initialized")

        # 5. YDLidar
        logger.info(f"Initializing Lidar on {LIDAR_PORT}...")
        lidar = YDLidarDriver(port=LIDAR_PORT, sim_mode=False)

    if not SIM_MODE:
        # On the AGX chassis the INA226 is wired exclusively to the Teensy.
        if os.environ.get("X3_LOCAL_INA226", "1") != "0":
            logger.info("Initializing INA226 Battery Monitor on bus 7...")
            ina226 = INA226BatteryMonitor(i2c_bus=7)
        _init_battery_estimator()
        if args.battery_port.lower() != 'none':
            from teensy_battery import TeensyBatteryMonitor
            teensy_batt = TeensyBatteryMonitor(port=args.battery_port)

    # Dual VL53L5CX 8x8 arrays, read by a Teensy (firmware uploads and I2C
    # happen there) and streamed over USB. Non-blocking: a reader thread
    # retries every 2 s, so a missing Teensy just leaves the panels empty.
    if not SIM_MODE and TOF_ENABLED:
        logger.info(f"Starting Teensy ToF reader on {args.tof_port}")
        tof_array = TeensyToFArrays(port=args.tof_port, on_frame=_publish_tof_cloud,
                                   on_observation=_publish_tof_observation)

    # 3. Camera — direct USB in both direct-hardware and --ros2 modes.
    #    Only --sim uses ROS2Bridge.get_frame() (Gazebo publishes /camera/image_raw).
    #    With --webrtc-camera we DON'T open the Astra here — mediamtx's ffmpeg owns it
    #    and serves it over WebRTC (full framerate); the base64 path stays empty.
    if not SIM_MODE and not WEBRTC_CAMERA:
        logger.info("Initializing Camera...")
        # In ROS2 mode the depth stream is owned by the orbbec_depth service,
        # so direct USB depth stream initialization is disabled to prevent conflicts.
        _enable_direct_depth = not ROS2_MODE
        # 1280x800 is the Arducam OV9281's full sensor; its 640x480 mode is a
        # window that shows only part of the view.
        camera = AstraCamera(width=1280, height=800, sim_mode=False, enable_depth=_enable_direct_depth)
    elif WEBRTC_CAMERA:
        logger.info("Camera: --webrtc-camera set — Astra released for the WebRTC/mediamtx feed")
        _launch_mediamtx()

    # 3b. OAK-D Lite — stereo + on-device metric depth + 6-axis IMU (no color; the
    #     Astra keeps RGB). When present it becomes the depth source for the
    #     broadcast loop and VelocityEstimator, superseding the Astra/orbbec depth.
    #     The driver degrades gracefully (getters return None, worker retries) if
    #     the device is unplugged, so the server still runs without it.
    if not SIM_MODE and OAK_ENABLED:
        try:
            from oakd_driver import OakDCamera
            # Auto-enable on-device YOLO spatial detection if the plain blob exists
            # (extract it from the .superblob once via blobs/extract_superblob.py).
            _blob_dir = Path(__file__).parent / "blobs" / args.oak_model
            _blob = _blob_dir / f"{args.oak_model}.blob"
            _cfg = _blob_dir / "config.json"
            _spatial_blob = str(_blob) if (OAK_SPATIAL and _blob.exists()) else None
            _spatial_cfg = str(_cfg) if (_spatial_blob and _cfg.exists()) else None
            # mono_fps targets high on-device stereo/depth rate for perception; the
            # actual rate is gated by the USB link (needs USB3/SUPER to approach it).
            oak = OakDCamera(mono_fps=80, spatial_blob=_spatial_blob, spatial_config=_spatial_cfg,
                             conf_threshold=0.35, accel_hz=500, gyro_hz=400,
                             record_rgbd=args.c1_recording,
                             subpixel=args.c1_recording and args.c1_subpixel,
                             # x3_v2 has two OAKs; open the FRONT one (B1F4 since
                             # 2026-11-18). X3_OAK_DEVICE_ID="" = first found.
                             device_id=os.environ.get('X3_OAK_DEVICE_ID', '14442C10B1F4D2D600'))
            if args.oak_det_log and _spatial_blob:
                _log_dir = Path(args.oak_det_log)
                _log_dir.mkdir(parents=True, exist_ok=True)
                oak.set_detection_log(
                    _log_dir / f"{args.oak_model}-{time.strftime('%Y%m%d-%H%M%S')}.ndjson",
                    args.oak_model)
            oak.start()
            logger.info("OAK-D Lite: driver started (stereo + depth + IMU"
                        + (f" + spatial detection, {args.oak_model})" if _spatial_blob else ")"))
        except Exception as e:
            logger.error(f"OAK-D Lite: init failed: {e}")
            oak = None

        # Low floor obstacles (power strips, cords, low bars) from front-OAK depth
        # -> /oak/obstacles (odom), a mark-only costmap source. X3_OAK_FLOOR_OBSTACLES=0 disables.
        if oak is not None and ros_bridge is not None and os.environ.get('X3_OAK_FLOOR_OBSTACLES', '1') != '0':
            try:
                from oak_floor_obstacles import OakFloorObstacles
                OakFloorObstacles(oak, ros_bridge).start()
                logger.info("OAK floor obstacles: publishing /oak/obstacles")
            except Exception as e:
                logger.error(f"OAK floor obstacles: init failed: {e}")

        # DepthAI opens the device exclusively, so nothing outside this process can
        # see the OAK streams. --oak-ros-publish republishes them as sensor_msgs so
        # they can be bagged (record_bag.sh) or viewed in RViz/Foxglove.
        if oak is not None and OAK_ROS_PUBLISH and ros_bridge is not None:
            try:
                from oakd_ros_publisher import OakRosPublisher
                oak_ros_pub = OakRosPublisher(ros_bridge._node, oak,
                                              rate_hz=max(OAK_ROS_RATE, 15) if args.c1_recording else OAK_ROS_RATE,
                                              publish_stereo=OAK_ROS_STEREO and not args.c1_recording)
                oak_ros_pub.start()
                try:
                    from oak_surroundings import OakSurroundings
                    oak_surroundings = OakSurroundings(ros_bridge._node, oak)
                    oak_surroundings.start()
                except Exception as exc:
                    logger.warning("Optional OAK surroundings unavailable: %s", exc)
            except Exception as e:
                logger.error(f"OAK-D ROS publisher: init failed: {e}")
                oak_ros_pub = None
        elif OAK_ROS_PUBLISH and ros_bridge is None:
            logger.warning("--oak-ros-publish ignored: no ROS2 bridge in this mode")

    # 4. YOLO Model — prefer TRT engine (.engine), fall back to .pt on CPU
    try:
        from trt_detector import TRTDetector
        _engine_path = YOLO_MODEL.replace(".pt", ".engine")
        if os.path.exists(_engine_path):
            model = TRTDetector(_engine_path, pt_path=YOLO_MODEL,
                                conf_thres=CONFIDENCE_THRESHOLD)
            logger.info(f"YOLO running on: TensorRT GPU ({_engine_path})")
        else:
            logger.info(f"Loading YOLO (CPU): {YOLO_MODEL}")
            model = YOLO(YOLO_MODEL)
        _class_list = [f"{k}:{v}" for k, v in sorted((model.names or {}).items())]
        logger.info(f"YOLO classes ({len(_class_list)}): {', '.join(_class_list) or '(none loaded)'}")
    except Exception as e:
        logger.error(f"YOLO Load Failed: {e}")


    # 7. OLED Display (SSD1306 on I2C bus 1 — Jetson Orin pins 3/5)
    logger.info("Initializing OLED display...")
    oled = OLEDDisplay(i2c_port=7, i2c_address=0x3C, sim_mode=SIM_MODE)
    oled.show(["X3 Robot", "Starting...", ""])

    # 8. Velocity Estimator (EE244 Project)
    try:
        model_name = active_velocity_model_name
        model_path = str(Path(__file__).parent.resolve() / f"{model_name}.torchscript")
        logger.info(f"Initializing VelocityEstimator with model: {model_path}...")
        # Depth source priority: OAK-D Lite (when available) > ROS2 bridge (/camera/depth,
        # ROS2/sim) > direct Astra USB.
        def get_current_depth_source():
            if oak is not None and getattr(oak, "available", False):
                return oak
            if ROS2_MODE or SIM_MODE:
                return ros_bridge
            return camera
        
        # Callback to retrieve EKF pose and twist (Idea 1 & 11)
        def get_robot_pose_and_twist():
            if ros_bridge is not None:
                # Idea 225: reject stale odom — prevents frozen pose from corrupting velocity estimation
                if time.monotonic() - ros_bridge._odom_stamp > 0.5:
                    return None
                pose = ros_bridge.get_pose_m()
                with ros_bridge._lock:
                    twist = dict(ros_bridge._twist)
                return {"pose": pose, "twist": twist}
            return None

        # Callback to retrieve latest visual YOLO detections (Idea 146)
        def get_latest_yolo_detections():
            # None = no live detector. Prefer the OAK's on-device YOLO: it
            # runs whenever the spatial pipeline is up (no GUI toggle), and its
            # boxes are in the same CAM_A-aligned nn_w x nn_h frame as the
            # depth the estimator uses. Host YOLO never runs under
            # --webrtc-camera (no frames reach the camera loop).
            if oak is not None and getattr(oak, "spatial_active", False):
                if oak.get_detection_age() <= YOLO_TAG_STALE_S:
                    return oak.get_spatial_detections()
            # Host YOLO fallback. last_detections is never cleared when YOLO
            # is switched off, so without the age check the estimator would
            # keep tagging tracks against a frozen set of boxes.
            if (not detection_enabled or
                    time.monotonic() - last_detections_t > YOLO_TAG_STALE_S):
                return None
            return list(last_detections)

        velocity_estimator = VelocityEstimator(get_current_depth_source, lidar, robot_pose_fn=get_robot_pose_and_twist, model_path=model_path, detections_fn=get_latest_yolo_detections,
            robot_pose_at_fn=(ros_bridge._velocity_pose_history.at
                              if ros_bridge is not None else None))
        velocity_estimator.start()
        logger.info("VelocityEstimator started successfully")
    except Exception as e:
        logger.error(f"Failed to start VelocityEstimator: {e}")

    # Trajectory GRU shadow mode: logs predictions next to what the CBF uses today.
    global traj_shadow
    if args.traj_shadow and velocity_estimator is not None:
        try:
            from traj_shadow import TrajShadow
            _tdir = Path(args.traj_shadow)
            _tdir.mkdir(parents=True, exist_ok=True)
            _tmodel = args.traj_model or str(Path(__file__).resolve().parent.parent
                                             / 'config' / 'traj_gru_deploy.npz')
            _tlog = _tdir / f"traj-shadow-{time.strftime('%Y%m%d-%H%M%S')}.ndjson"
            traj_shadow = TrajShadow(_tmodel, _tlog)
            logger.info("Trajectory shadow mode: %s (model %s, %s) -> %s", "on", _tmodel,
                        "loaded" if traj_shadow.model_loaded else "MISSING, cv fallback only", _tlog)
        except Exception as e:
            logger.error(f"Trajectory shadow mode failed to start: {e}")

    # X3_PERSON_PATH=cv|ctrv|gru: predicted walking paths for the GUI's Reality view
    # (display only; default off leaves the payload unchanged). See src/person_paths.py.
    global person_paths
    try:
        import person_paths as _pp_mod
        person_paths = _pp_mod.from_env(os.environ.get('X3_PERSON_PATH_MODEL') or str(
            Path(__file__).resolve().parent.parent / 'config' / 'traj_gru_person_paths.npz'), log=logger)
        if person_paths is not None:
            logger.info("Person paths for the GUI: %s", person_paths.mode)
    except Exception as e:
        logger.error(f"Person paths failed to start: {e}")
        person_paths = None

    # Diagnostic C3 tracker: OAK person boxes -> torso depth -> CV Kalman.
    # GUI/telemetry only; nothing here reaches the CBF.
    global c3_live
    if not args.no_c3_live and oak is not None:
        try:
            from c3_live import C3Live
            from oakd_driver import OAK_MOUNT_X

            def _c3_pose():
                if ros_bridge is None or time.monotonic() - ros_bridge._odom_stamp > 0.5:
                    return None
                return ros_bridge.get_pose_m()

            _people_cb = None
            if FRONT_RAYS:
                from side_person_rays import FrontRays
                _front_rays = FrontRays()
                _front_tilt = {'t': -math.inf}

                def _people_cb(t_cap, pose, intr, boxes, placed, depth):
                    if ros_bridge is None or 'front' not in getattr(ros_bridge, '_side_ray_pubs', {}):
                        return
                    rows = _front_rays.rows(boxes, placed, intr, pose, t_cap, ros_bridge.static_chain, depth)
                    if _front_rays.levels and t_cap - _front_tilt['t'] > 60.0:
                        _front_tilt['t'] = t_cap
                        logger.info("[front-rays] camera tilt %+.1f deg against the calibration", _front_rays.tilt_deg())
                    if rows is not None:
                        ros_bridge.publish_side_rays('front', rows, ros_bridge.ros_time_of(t_cap))

                logger.info("[front-rays] front camera people without depth go to the lidar as rays")

            _c3_log = None
            if args.oak_det_log:
                Path(args.oak_det_log).mkdir(parents=True, exist_ok=True)
                _c3_log = Path(args.oak_det_log) / f"c3-{time.strftime('%Y%m%d-%H%M%S')}.ndjson"
            c3_live = C3Live(oak, _c3_pose, OAK_MOUNT_X, log_path=_c3_log,
                             depth_mode=args.c3_depth_mode,
                             clip_box=not args.c3_no_box_clip, people_cb=_people_cb)
            c3_live.start()
            logger.info("C3 live tracker started (diagnostic only)")
        except Exception as e:
            logger.error(f"Failed to start C3 live tracker: {e}")
            c3_live = None

    # A read-only consumer, separate from ROS2Bridge.move and its obstacle lists.
    global foot_diagnostic
    if not args.no_foot_diagnostic and oak is not None:
        try:
            from foot_diagnostic import FootDiagnostic
            from oakd_driver import OAK_MOUNT_X
            ground = json.loads((Path(__file__).resolve().parent.parent /
                                 'config/camera_ground_plane.json').read_text())
            def _foot_pose():
                if ros_bridge is None or time.monotonic() - ros_bridge._odom_stamp > 0.5:
                    return None
                return ros_bridge.get_pose_m()
            foot_diagnostic = FootDiagnostic(oak, _foot_pose,
                (OAK_MOUNT_X, float(ground['camera_height_m']),
                 math.radians(float(ground['camera_pitch_deg']))))
            foot_diagnostic.start()
            logger.info("Foot diagnostic started (telemetry only; no motor output)")
        except Exception as e:
            logger.error(f"Foot diagnostic unavailable: {e}")
            foot_diagnostic = None

    logger.info("="*50)
    logger.info("Initialization Complete")
    logger.info("="*50)

def cleanup():
    global _p2p_proc, _ab_test_proc, _shared_bgr_shm, _shared_depth_shm, _shutting_down
    _shutting_down = True   # stop motion_loop publishing before rclpy is torn down
    logger.info("Cleaning up...")
    if _shared_bgr_shm is not None:
        try:
            _shared_bgr_shm.close()
            _shared_bgr_shm.unlink()
            logger.info("Shared Memory: BGR buffer released")
        except Exception as e:
            logger.warning(f"Error releasing BGR shared memory: {e}")
        _shared_bgr_shm = None

    if _shared_depth_shm is not None:
        try:
            _shared_depth_shm.close()
            _shared_depth_shm.unlink()
            logger.info("Shared Memory: Depth buffer released")
        except Exception as e:
            logger.warning(f"Error releasing Depth shared memory: {e}")
        _shared_depth_shm = None

    if _p2p_proc is not None and _p2p_proc.poll() is None:
        logger.info("Stopping P2P Test subprocess...")
        try:
            _p2p_proc.terminate()
            _p2p_proc.wait(timeout=2.0)
        except Exception:
            try:
                _p2p_proc.kill()
            except Exception:
                pass
        _p2p_proc = None

    if _ab_test_proc is not None and _ab_test_proc.poll() is None:
        logger.info("Stopping A/B Test subprocess...")
        try:
            _ab_test_proc.terminate()
            _ab_test_proc.wait(timeout=2.0)
        except Exception:
            try:
                _ab_test_proc.kill()
            except Exception:
                pass
        _ab_test_proc = None
    if oak_surroundings is not None:
        try:
            oak_surroundings.stop()
        except Exception as exc:
            logger.warning("Failed to stop optional OAK display: %s", exc)
    if oak_ros_pub is not None:
        try:
            oak_ros_pub.stop()
        except Exception as e:
            logger.error(f"Failed to stop OAK-D ROS publisher: {e}")
    if foot_diagnostic is not None:
        foot_diagnostic.stop()
    if oak is not None:
        try:
            logger.info("Stopping OAK-D Lite driver...")
            oak.cleanup()
        except Exception as e:
            logger.error(f"Failed to stop OAK-D driver: {e}")
    if c3_live is not None:
        c3_live.stop()
    if velocity_estimator is not None:
        try:
            logger.info("Stopping VelocityEstimator...")
            velocity_estimator.stop()
        except Exception as e:
            logger.error(f"Failed to stop VelocityEstimator: {e}")
    if nav2_client is not None:
        nav2_client.stop_nav2()
    if (SIM_MODE or ROS2_MODE) and drive is not None:
        drive.cleanup()  # ROS2Bridge.cleanup() shuts down rclpy
    if _gazebo_proc is not None:
        logger.info("Shutting down Gazebo...")
        try:
            os.killpg(os.getpgid(_gazebo_proc.pid), signal.SIGTERM)
        except Exception:
            pass
    if _ros2_stack_proc is not None:
        logger.info("Shutting down ROS2 hardware stack...")
        try:
            _pgid = os.getpgid(_ros2_stack_proc.pid)
            os.killpg(_pgid, signal.SIGTERM)
            # Guarantee it's gone — a lingering Mcnamu_driver_X3 keeps the Rosmaster
            # serial open and a fresh bringup then fights it (robot won't move).
            try:
                _ros2_stack_proc.wait(timeout=5.0)
            except Exception:
                logger.warning("ROS2 stack did not exit on SIGTERM — sending SIGKILL")
                try:
                    os.killpg(_pgid, signal.SIGKILL)
                except Exception:
                    pass
        except Exception:
            pass
    if _mediamtx_proc is not None:
        logger.info("Shutting down mediamtx (WebRTC camera)...")
        try:
            os.killpg(os.getpgid(_mediamtx_proc.pid), signal.SIGTERM)
        except Exception:
            pass
    if _slam_proc is not None:
        logger.info("Shutting down SLAM Toolbox...")
        try:
            os.killpg(os.getpgid(_slam_proc.pid), signal.SIGTERM)
        except Exception:
            pass
    if _octomap_proc is not None:
        logger.info("Shutting down OctoMap 3D SLAM...")
        try:
            os.killpg(os.getpgid(_octomap_proc.pid), signal.SIGTERM)
        except Exception:
            pass
    if ros_board: ros_board.cleanup()
    if camera: camera.cleanup()
    if not (SIM_MODE or ROS2_MODE) and lidar: lidar.cleanup()
    if oled: oled.cleanup()
    if tof_array: tof_array.cleanup()
    if teensy_batt: teensy_batt.cleanup()
    if traj_shadow: traj_shadow.close()


# =============================================================================
# NETWORK INFO HELPERS
# =============================================================================

def _get_ip() -> str:
    """Return the first non-loopback IP address, or 'No IP'."""
    try:
        result = subprocess.run(
            ['hostname', '-I'], capture_output=True, text=True, timeout=2
        )
        ips = result.stdout.strip().split()
        return ips[0] if ips else 'No IP'
    except Exception:
        return 'No IP'


def _get_ssid() -> str:
    """Return the connected WiFi SSID, or 'No WiFi'."""
    try:
        result = subprocess.run(
            ['iwgetid', '--raw'], capture_output=True, text=True, timeout=2
        )
        ssid = result.stdout.strip()
        return ssid if ssid else 'No WiFi'
    except Exception:
        return 'No WiFi'

# =============================================================================
# MOTION: Convert tank-drive (left/right power) to mecanum (vx, vy, omega)
# =============================================================================

def _enqueue_motion(vx: float, vy: float, omega: float, instant: bool = False):
    """Enqueue a motion command; drops the oldest entry when full so stale commands never accumulate."""
    global _last_teleop_motion_t
    # Every manual path funnels through here (joystick, D-pad, tank power) --
    # Nav2, auto-drive and the FSM do NOT.  Stamping non-zero commands here is
    # therefore exactly "a human is driving right now", which is the fourth arm
    # of the tilt interlock (see _tilt_nav_conflict).  Zeros are stops, so they
    # must not count or releasing the joystick would keep the sweep locked out.
    if vx or vy or omega:
        if not motors_enabled:
            return
        _last_teleop_motion_t = time.monotonic()
    if motion_queue is None:
        return
    if motion_queue.full():
        try:
            motion_queue.get_nowait()
        except asyncio.QueueEmpty:
            pass
    try:
        motion_queue.put_nowait((vx, vy, omega, instant))
    except asyncio.QueueFull:
        pass  # race: another coroutine filled it between our drain and put


def _enqueue_motion_threadsafe(vx: float, vy: float, omega: float):
    """_enqueue_motion for callers outside the event loop (asyncio.Queue is not thread-safe)."""
    if _main_loop is not None:
        _main_loop.call_soon_threadsafe(_enqueue_motion, vx, vy, omega)


def _enqueue_tank(left: float, right: float):
    """Convert tank-drive (left/right) to holonomic (vx, omega) and enqueue."""
    vx    = (left + right) / 2.0
    omega = (right - left) / 2.0
    _enqueue_motion(vx, 0.0, omega)

# =============================================================================
# WEBSOCKET HANDLER
# =============================================================================

def _maps_dir() -> str:
    """Absolute path to the yahboomcar_nav maps directory."""
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(here, 'yahboomcar_nav', 'maps')


def _list_maps() -> list:
    """Return list of map YAML filenames available in the maps directory."""
    d = _maps_dir()
    if not os.path.isdir(d):
        return []
    return [f for f in os.listdir(d) if f.endswith('.yaml')]


def _load_map_data(yaml_name: str) -> dict | None:
    """
    Read a ROS map YAML + PGM and return a dict suitable for the GUI:
      {png_b64, meta: {resolution, origin:[x,y], width, height}}
    Returns None on any error.
    """
    import yaml as _yaml
    d = _maps_dir()
    yaml_path = os.path.join(d, yaml_name)
    if not os.path.isfile(yaml_path):
        return None
    try:
        with open(yaml_path) as f:
            meta = yaml.safe_load(f)
        pgm_name = meta.get('image', '')
        if not os.path.isabs(pgm_name):
            pgm_name = os.path.join(d, pgm_name)
        img = cv2.imread(pgm_name, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None
        # Encode as PNG (lossless) for accurate display
        _, buf = cv2.imencode('.png', img)
        png_b64 = base64.b64encode(buf).decode('utf-8')
        origin = meta.get('origin', [0.0, 0.0, 0.0])
        return {
            "png_b64": png_b64,
            "meta": {
                "resolution": float(meta.get('resolution', 0.05)),
                "origin": [float(origin[0]), float(origin[1])],
                "width":  int(img.shape[1]),
                "height": int(img.shape[0]),
            },
        }
    except Exception as exc:
        logger.warning(f"[map] Failed to load {yaml_name}: {exc}")
        return None


def _auto_floor(bridge) -> None:
    """
    --floor auto: recognise the site from the first scans and switch the strafe
    odometry scale (base_node, live) and the ToF floor baseline to its floor.
    Keeps the starting floor when the site is unclear (an unmapped room), so a
    failed match costs nothing.  The floor is saved for the next start.
    """
    global FLOOR, TOF_FLOOR_BASELINE_PATH, _tof_floor_depth
    import numpy as _np
    from map_prior import DEFAULT_SITES, SiteIdentifier, load_sites, scan_to_points
    try:
        with open(DEFAULT_SITES) as f:
            site_floor = json.load(f).get('floors', {})
        ident = SiteIdentifier(load_sites())
    except Exception as exc:
        logger.error("[auto-floor] could not load site maps: %s", exc)
        return
    result = None
    for attempt in range(10):
        time.sleep(2.0)
        with bridge._lock:
            scan = getattr(bridge, '_latest_scan', None)
        if scan is None:
            continue
        pts = scan_to_points(_np.asarray(scan.ranges), scan.angle_min,
                             scan.angle_increment, scan.range_min, 6.0,
                             LIDAR_X_M, 0.0, math.pi + LIDAR_YAW_OFFSET_RAD)
        result = ident.identify(pts)
        if result.accepted:
            break
    floor = site_floor.get(result.site) if result is not None and result.accepted else None
    if floor not in FLOORS:
        logger.warning("[auto-floor] site unclear (%s); staying on floor=%s",
                       result.reason if result else "no scan", FLOOR or "unset")
        return
    logger.info("[auto-floor] site=%s (margin %.2f) -> floor=%s (was %s)",
                result.site, result.margin, floor, FLOOR or "unset")
    try:
        with open(FLOOR_STATE_PATH, 'w') as f:
            json.dump({'floor': floor, 'site': result.site, 'saved_at': time.time()}, f)
    except OSError as exc:
        logger.warning("[auto-floor] could not save %s: %s", FLOOR_STATE_PATH, exc)
    if floor == FLOOR:
        return
    if not bridge.set_base_node_floor(floor):
        return          # odometry scale unchanged: keep everything consistent
    FLOOR = floor
    TOF_FLOOR_BASELINE_PATH = _tof_baseline_path(floor)
    _tof_floor_depth = _load_tof_floor_baseline()


def _auto_site_nav2(bridge, nav2_client) -> None:
    """
    --auto-nav2-map auto: work out which site the robot is in (lab or
    apartment, config/site_maps.json) from the first scans, then launch Nav2 +
    AMCL on that map and seed AMCL with the matched pose.  Runs once; the map
    stays for the session.  Refuses rather than guesses: on an unclear match
    nothing launches and the GUI works as before.
    """
    import numpy as _np
    from map_prior import SiteIdentifier, load_sites, scan_to_points
    try:
        ident = SiteIdentifier(load_sites())
    except Exception as exc:
        logger.error("[auto-site] could not load site maps: %s", exc)
        return
    result = None
    for attempt in range(10):
        time.sleep(2.0)
        with bridge._lock:
            scan = getattr(bridge, '_latest_scan', None)
        if scan is None:
            continue
        # laser_link -> base_link: 180 deg flip plus the measured mount yaw
        pts = scan_to_points(_np.asarray(scan.ranges), scan.angle_min,
                             scan.angle_increment, scan.range_min, 6.0,
                             LIDAR_X_M, 0.0, math.pi + LIDAR_YAW_OFFSET_RAD)
        result = ident.identify(pts)
        logger.info("[auto-site] attempt %d: %s", attempt + 1, result)
        if result.accepted:
            break
    if result is None or not result.accepted:
        logger.warning("[auto-site] no clear site; Nav2 not launched. Pick the "
                       "map in the GUI.")
        return
    logger.info("[auto-site] site=%s -> launching Nav2 + AMCL on %s",
                result.site, result.map_path)
    if not _launch_nav2_stack(nav2_client, False, result.map_path):
        return
    if not result.pose.accepted:
        logger.warning("[auto-site] pose inside %s is ambiguous; set it by hand",
                       result.site)
        return
    # AMCL drops /initialpose published before it subscribes.
    pub = nav2_client._initial_pose_pub
    for _ in range(60):
        if pub.get_subscription_count() > 0:
            break
        time.sleep(1.0)
    time.sleep(2.0)
    p = result.pose
    nav2_client.set_initial_pose(p.x, p.y, p.yaw)


def _resolve_map_path(yaml_name: str) -> str | None:
    """
    Turn a map name from the GUI into an absolute YAML path inside the maps
    directory. Returns None if empty or if the file does not exist.

    Only the basename is honoured, so a crafted name can't escape maps/.
    Nav2's map_server and x3_nav2.launch.py both need a full path — a bare
    filename would be resolved against the launcher's cwd and silently fail.
    """
    if not yaml_name:
        return None
    name = os.path.basename(yaml_name)
    if not name.endswith('.yaml'):
        name += '.yaml'
    path = os.path.join(_maps_dir(), name)
    return path if os.path.isfile(path) else None


_seed_matchers = {}   # map yaml path -> ScanMatcher; building the likelihood field takes ~1 s


def _seed_pose_from_scan(map_path: str | None = None) -> tuple[bool, str]:
    """Seed AMCL from a scan match against the map Nav2 is running on.

    Replaces clicking a pose: the GUI sends theta 0 and the click position, and a
    seed a few tenths of a metre or tens of degrees off leaves AMCL (and MPPI's
    costmap) wrong until the robot has driven.  Refuses on an ambiguous match
    (auto_initial_pose's residual-margin gate) and leaves the pose alone.
    Blocking (~0.5 s): call from a worker thread.  The robot should be still;
    a scan taken while it turns is skewed.
    """
    from auto_initial_pose import LikelihoodField, ScanMatcher
    from auto_initial_pose import scan_to_points as _scan_to_points
    if nav2_client is None or ros_bridge is None:
        return False, "Nav2 requires --ros2 mode"
    if map_path is None:
        with nav2_client._lock:
            name = nav2_client._current_map
        map_path = os.path.join(_maps_dir(), name) if name else None
    if not map_path or not os.path.isfile(map_path):
        return False, "Nav2 is not running on a saved map"
    with ros_bridge._lock:
        scan = getattr(ros_bridge, '_latest_scan', None)
    if scan is None:
        return False, "no /scan yet"
    matcher = _seed_matchers.get(map_path)
    if matcher is None:
        matcher = _seed_matchers[map_path] = ScanMatcher(LikelihoodField.from_yaml(map_path))
    pts = _scan_to_points(np.asarray(scan.ranges), scan.angle_min, scan.angle_increment,
                          scan.range_min, 6.0, LIDAR_X_M, 0.0, math.pi + LIDAR_YAW_OFFSET_RAD)
    result = matcher.locate(pts)
    if not result.accepted:
        return False, f"scan match not confident ({result.reason}); set the pose by hand"
    nav2_client.set_initial_pose(result.x, result.y, result.yaw)
    return True, (f"pose set to ({result.x:.2f}, {result.y:.2f}, "
                  f"{math.degrees(result.yaw):.0f} deg) from the scan, "
                  f"score {result.score:.2f}, margin {result.margin:.1f}")


def _auto_seed_after_launch(map_path: str) -> None:
    """Seed AMCL once Nav2 is up.  Runs on a daemon thread.

    nav2_params_x3.yaml has set_initial_pose: true at (0, 0, 0), applied when AMCL
    activates, so a seed sent before activation is overwritten.  Wait for the
    navigation action server (bt_navigator active, which is after AMCL), then seed
    twice a few seconds apart; the second also covers a first lost to DDS matching.
    """
    client = nav2_client._action_client
    for _ in range(120):
        if client.server_is_ready():
            break
        time.sleep(1.0)
    else:
        logger.warning("[auto-pose] Nav2 never became ready; not seeding")
        return
    pub = nav2_client._initial_pose_pub
    for _ in range(30):
        if pub.get_subscription_count() > 0:
            break
        time.sleep(1.0)
    time.sleep(4.0)
    for attempt in (1, 2):
        ok = False
        for retry in range(3):
            try:
                ok, msg = _seed_pose_from_scan(map_path)
            except Exception as exc:
                ok, msg = False, str(exc)
            logger.info("[auto-pose] seed %d.%d: %s", attempt, retry + 1, msg)
            if ok:
                break
            time.sleep(3.0)
        if not ok:
            logger.warning("[auto-pose] no confident match; set the pose by hand")
            return
        time.sleep(6.0)


_site_identifier = None     # map_prior.SiteIdentifier, built on first use (~1 s per map)
_manual_pose_time = 0.0     # monotonic time of the last pose set by hand in the GUI
MANUAL_POSE_TRUST_S = 300.0  # a hand-set pose counts as localized for this long


def _current_scan_points():
    """Latest /scan as base_link endpoints (laser flip + measured mount yaw)."""
    from auto_initial_pose import scan_to_points as _scan_to_points
    with ros_bridge._lock:
        scan = getattr(ros_bridge, '_latest_scan', None)
    if scan is None:
        return None
    return _scan_to_points(np.asarray(scan.ranges), scan.angle_min, scan.angle_increment,
                           scan.range_min, 6.0, LIDAR_X_M, 0.0, math.pi + LIDAR_YAW_OFFSET_RAD)


def _prepare_test_localization(progress) -> tuple[bool, str]:
    """Get AMCL localized on the right map before a GUI drive test moves.

    Blocking (up to ~2 min while Nav2 starts): run on a worker thread, robot
    still.  ``progress(text)`` reports each step.

    1. Recognise the site (lab / apartment, config/site_maps.json) from the scan.
    2. Make sure Nav2 + AMCL run on that site's map, restarting Nav2 if it is on
       another map.  Refuses while SLAM runs: AMCL and slam_toolbox fight over
       map->odom.
    3. Seed AMCL from a scan match.  If the match is not confident, accept a
       pose set by hand in the last MANUAL_POSE_TRUST_S; otherwise refuse.

    The A/B test used to start immediately on RealLab3 whatever the room, and
    drove on an unconverged AMCL pose (2026-10-26: 0.5 m of drift during an
    in-place turn, ended ~0.65 m off).
    """
    global _site_identifier
    from map_prior import SiteIdentifier, load_sites
    if nav2_client is None or ros_bridge is None or SIM_MODE:
        return False, "localized tests need the real robot in ROS 2 mode"

    progress("recognising the site from the lidar scan...")
    if _site_identifier is None:
        _site_identifier = SiteIdentifier(load_sites())
    site = None
    for _ in range(5):
        pts = _current_scan_points()
        if pts is not None:
            site = _site_identifier.identify(pts)
            logger.info("[test-loc] site: %s", site)
            if site.accepted:
                break
        time.sleep(1.0)
    if site is None or not site.accepted:
        why = site.reason if site is not None else "no /scan"
        return False, f"could not tell which site this is ({why})"
    map_path = site.map_path
    map_name = os.path.basename(map_path)

    status = nav2_client.get_status()
    nav2_up = nav2_client._nav2_proc is not None and nav2_client._nav2_proc.poll() is None
    if _slam_running() or (nav2_up and status.get("map") is None):
        return False, "SLAM is running; stop it first (AMCL cannot run alongside it)"
    if nav2_up and status.get("map") != map_name:
        progress(f"Nav2 is on {status.get('map')}, restarting it on {map_name}...")
        nav2_client.stop_nav2()
        time.sleep(2.0)
        nav2_up = False
    if not nav2_up:
        progress(f"site '{site.site}': starting Nav2 + AMCL on {map_name}...")
        if not _launch_nav2_stack(nav2_client, False, map_path):
            # False also means "already running": a cancelled, re-pressed test can
            # race its own earlier worker here.  Only a dead process is a failure.
            proc = nav2_client._nav2_proc
            if proc is None or proc.poll() is not None:
                return False, "Nav2 failed to start"
        client = nav2_client._action_client
        for _ in range(120):
            if client.server_is_ready():
                break
            time.sleep(1.0)
        else:
            return False, "Nav2 did not become ready within 2 min"
        pub = nav2_client._initial_pose_pub
        for _ in range(30):
            if pub.get_subscription_count() > 0:
                break
            time.sleep(1.0)
        # AMCL applies its configured (0, 0, 0) pose on activation; a seed sent
        # earlier is overwritten (see _auto_seed_after_launch).
        time.sleep(4.0)

    progress(f"matching the scan against {map_name}...")
    msg = ""
    for _ in range(3):
        try:
            ok, msg = _seed_pose_from_scan(map_path)
        except Exception as exc:
            ok, msg = False, str(exc)
        logger.info("[test-loc] seed: %s", msg)
        if ok:
            time.sleep(2.0)     # let AMCL take the seed before anything moves
            return True, f"localized on {map_name}: {msg}"
        time.sleep(2.0)
    if time.monotonic() - _manual_pose_time < MANUAL_POSE_TRUST_S:
        return True, f"localized on {map_name}: using the pose you set by hand"
    return False, (f"site '{site.site}' recognised but the position in {map_name} is "
                   f"ambiguous ({msg}). Set the robot's pose on the Navigation tab, "
                   f"then press the button again.")


def _launch_nav2_stack(client, use_sim_time: bool, map_path: str | None,
                       external_slam: bool = False) -> bool:
    """Keep server-managed localization and standalone SLAM mutually exclusive."""
    with _nav_launch_lock:
        if _slam_stopping or _slam_running() != external_slam:
            return False
        return client.launch_nav2(use_sim_time=use_sim_time, map_path=map_path,
                                  external_slam=external_slam)


def _launch_nav2_seeded(use_sim_time: bool, map_path: str | None, external_slam: bool) -> bool:
    """nav2_client.launch_nav2, then seed AMCL from the scan (saved map, real robot)."""
    ok = _launch_nav2_stack(nav2_client, use_sim_time, map_path, external_slam=external_slam)
    if ok and map_path and not external_slam and not use_sim_time:
        threading.Thread(target=_auto_seed_after_launch, args=(map_path,),
                         name='auto_pose_seed', daemon=True).start()
    return ok


def _start_gui_slam(use_sim_time: bool) -> tuple[bool, str]:
    global _slam_proc
    with _nav_launch_lock:
        if _slam_stopping:
            return False, "SLAM Toolbox is stopping"
        if _slam_running():
            return True, "SLAM already running"
        if nav2_client is not None and nav2_client.get_status()["nav2_running"]:
            return False, "Stop Nav2 before starting SLAM"
        try:
            _slam_proc = _launch_slam(use_sim_time=use_sim_time)
        except OSError as exc:
            logger.exception("SLAM Toolbox launch failed")
            return False, f"SLAM launch failed: {exc}"
        if ros_bridge is not None:
            ros_bridge._slam_map_from_odom = None
        return True, "SLAM Toolbox launching..."


def _launch_gui_nav2(use_sim_time: bool, map_name: str, slam_requested: bool) -> tuple[bool, str]:
    with _nav_launch_lock:
        mapping = _slam_running() or slam_requested
        if mapping:
            ok, message = _start_gui_slam(use_sim_time)
            if not ok:
                return False, message
        map_path = None if mapping else _resolve_map_path(map_name)
        if not _launch_nav2_seeded(use_sim_time, map_path, mapping):
            return False, "Nav2 already running or failed"
        if ros_bridge is not None:
            ros_bridge.amcl = None
            ros_bridge._map_from_odom = None
        return True, "Nav2 launching..."


def _stop_gui_slam() -> None:
    global _slam_proc, _slam_stopping
    with _nav_launch_lock:
        if _slam_stopping or not _slam_running():
            return
        _slam_stopping = True
        proc = _slam_proc
    try:
        if nav2_client is not None and nav2_client.get_status()["external_slam"]:
            nav2_client.stop_nav2()
        try:
            os.killpg(proc.pid, signal.SIGINT)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=5)
        logger.info("SLAM Toolbox stopped")
    except Exception:
        logger.exception("Failed to stop SLAM")
    finally:
        with _nav_launch_lock:
            if proc.poll() is not None:
                _slam_proc = None
            _slam_stopping = False


_test_prep = None   # {'kind': 'ab'|'p2p', 'mode': str|None, 'task': asyncio.Task} while localizing


async def _broadcast_json(msg: dict) -> None:
    payload = json.dumps(msg)
    for ws in list(connected_clients):
        try:
            await ws.send(payload)
        except Exception:
            pass


def _spawn_test_script(kind: str, mode=None, distance=4.0, repeat=False):
    """Start the test script with its output piped into the GUI log console."""
    global _p2p_proc, _ab_test_proc, _ab_test_mode
    child_env = os.environ.copy()
    child_env['PATH'] = ':'.join(
        p for p in child_env.get('PATH', '').split(':') if 'conda' not in p.lower())
    if 'PYTHONPATH' in child_env:
        child_env['PYTHONPATH'] = ':'.join(
            p for p in child_env['PYTHONPATH'].split(':') if 'conda' not in p.lower())
    child_env['PYTHONUNBUFFERED'] = '1'   # lines reach the console as printed
    tools = Path(__file__).parent.resolve() / "tools"
    if kind == 'p2p':
        cmd = [sys.executable, str(tools / "hw_tests" / "point_to_point_test.py")]
    else:
        cmd = [sys.executable, str(tools / "perception" / "ab_comparison_test.py"),
               "--mode", mode, "--distance", str(distance), "--require-map-pose"]
        if repeat:
            cmd.append("--repeat")
    proc = subprocess.Popen(cmd, env=child_env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1, errors='replace')
    if kind == 'p2p':
        _p2p_proc = proc
        pump_process(proc, 'p2p_test', LOG_RING)
    else:
        _ab_test_proc = proc
        _ab_test_mode = mode
        pump_process(proc, f'ab_{mode}', LOG_RING)


def _start_localized_test(kind: str, mode=None, distance=4.0, repeat=False) -> None:
    """Localize on the site's map, then start the test (see _prepare_test_localization)."""
    global _test_prep
    status_type = "p2p_test_status" if kind == 'p2p' else "ab_test_status"
    label = "point-to-point test" if kind == 'p2p' else f"A/B test ({mode}, {distance:.1f} m)"

    async def _run():
        global _test_prep
        loop = asyncio.get_running_loop()

        def progress(text):   # called from the worker thread
            logger.info("[test-loc] %s: %s", label, text)
            asyncio.run_coroutine_threadsafe(_broadcast_json({
                "type": status_type, "status": "localizing", "mode": mode,
                "message": text}), loop)

        try:
            ok, msg = await asyncio.to_thread(_prepare_test_localization, progress)
        except Exception as exc:
            ok, msg = False, f"localization failed: {exc}"
        if _test_prep is None or _test_prep.get('task') is not asyncio.current_task():
            return            # cancelled while the worker thread was still running
        _test_prep = None
        if not ok:
            logger.error("[test-loc] %s not started: %s", label, msg)
            await _broadcast_json({"type": status_type, "status": "failed",
                                   "mode": None, "message": msg})
            return
        logger.info("[test-loc] %s", msg)
        logger.info("Starting %s...", label)
        _spawn_test_script(kind, mode=mode, distance=distance, repeat=repeat)
        await _broadcast_json({"type": status_type, "status": "running", "mode": mode,
                               "message": msg})

    _test_prep = {'kind': kind, 'mode': mode, 'task': None}
    _test_prep['task'] = asyncio.get_running_loop().create_task(_run())


def _cancel_test_prep(kind: str) -> None:
    """Abandon a localization in progress; the robot has not moved yet."""
    global _test_prep
    if _test_prep is not None and _test_prep['kind'] == kind:
        logger.info("[test-loc] cancelled before the test started")
        _test_prep = None    # _run sees this when its worker returns and stops there


def _stop_manual_motion():
    global current_left_power, current_right_power
    current_left_power = current_right_power = 0.0
    if motion_queue is not None:
        while not motion_queue.empty():
            motion_queue.get_nowait()
    _enqueue_motion(0.0, 0.0, 0.0, instant=True)


def _publish_motion_stop():
    if ros_bridge is not None:
        ros_bridge.stop()
    elif ros_board is not None:
        ros_board.set_motor(0, 0, 0, 0)


def _stop_all_motion():
    """Latch the driver off before stopping each source of motion."""
    global motors_enabled, is_auto_driving
    motors_enabled = False
    is_auto_driving = False
    _stop_manual_motion()
    _publish_motion_stop()
    if frontier_explorer is not None:
        frontier_explorer.stop()
    if marker_patrol is not None:
        marker_patrol.abort()
    if nav2_client is not None:
        nav2_client.cancel()
    for kind, proc in (('p2p', _p2p_proc), ('ab', _ab_test_proc)):
        _cancel_test_prep(kind)
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except ProcessLookupError:
                pass


def _resume_motion():
    """Keep the inhibit latched while a cancelled producer can still move."""
    global motors_enabled
    if motors_enabled:
        return True
    if (nav2_client is not None and (nav2_client.is_cancelling() or nav2_client.is_busy())) or any(
            proc is not None and proc.poll() is None for proc in (_p2p_proc, _ab_test_proc)):
        return False
    _stop_manual_motion()
    motors_enabled = True
    return True


def _start_frontier_exploration():
    if not motors_enabled:
        return False, "Enable Movement before starting Auto-Explore"
    if lidar_3d_scan_enabled:
        return False, "Turn off the 3D tilt scan before starting Auto-Explore"
    if frontier_explorer is None:
        return False, "Frontier exploration requires ROS2 or simulation mode"
    if marker_patrol is not None and marker_patrol.is_active():
        return False, "Stop marker patrol before starting Auto-Explore"
    if nav2_client is not None and nav2_client.is_busy():
        return False, "Wait for the current navigation goal before starting Auto-Explore"
    if ros_bridge is not None and hasattr(ros_bridge, 'clear_keepout'):
        ros_bridge.clear_keepout()
    if frontier_explorer.start():
        return True, "Frontier exploration started"
    return False, "Auto-Explore is already running or Nav2 is busy"


# Session furniture memory for the GUI Reality view: {map key: [landmark]}.
_REALITY_LANDMARKS = {}
_LANDMARK_NUM = ("X", "Y", "yaw", "L", "D", "H", "seat", "bottom", "round")


def _clean_landmarks(objs):
    out = []
    for o in objs[:200]:
        if not isinstance(o, dict) or not isinstance(o.get("kind"), str):
            continue
        clean = {"kind": o["kind"][:24]}
        for k in _LANDMARK_NUM:
            v = o.get(k)
            if isinstance(v, (int, float)) and math.isfinite(v) and abs(v) < 1e4:
                clean[k] = float(v)
        if all(k in clean for k in ("X", "Y", "yaw", "L", "D", "H")):
            encoded = o.get("lookalike")
            # v1 has a two-byte header and up to 4000 seven-byte voxel records.
            if isinstance(encoded, str) and len(encoded) <= 37336:
                try:
                    raw = base64.b64decode(encoded, validate=True)
                    if (9 <= len(raw) <= 28002 and raw[0] == 1 and
                            (len(raw) - 2) % 7 == 0 and min(raw[8::7]) >= 2):
                        clean["lookalike"] = encoded
                except ValueError:
                    pass
            out.append(clean)
    return out


async def handle_client(websocket):
    global detection_enabled, depth_enabled, stereo_enabled, lidar_enabled, is_auto_driving
    global current_left_power, current_right_power
    global model, active_model_name
    global _gazebo_proc, nav2_client
    global detection_enabled, depth_enabled, stereo_enabled, lidar_enabled, is_auto_driving
    global velocity_estimator, active_velocity_model_name, velocity_estimation_enabled
    global motors_enabled
    global lidar_sweep_mode, lidar_sweep_speed_deg_s
    global _p2p_proc, _ab_test_proc, _ab_test_mode, _manual_pose_time

    logger.info("Client connected")
    connected_clients.add(websocket)
    if camera:
        camera._has_clients = True  # P7: allow capture loop to store frames

    # Tell the client what mode the server is running in
    _mode = "sim" if SIM_MODE else "ros2"
    await websocket.send(json.dumps({
        "type": "hello",
        "motors_enabled": motors_enabled,
        "mode": _mode,
        "active_velocity_model": active_velocity_model_name,
        "webrtc_camera": WEBRTC_CAMERA,   # GUI shows a WebRTC <video> instead of base64 frames
        "build": _build_info(),
        # No tilt servo -> the 3D Scan / 3D Mapping controls have no input cloud.
        "tilt_available": os.path.exists("/dev/openrb150"),
    }))
    # A fresh tab must not show "step" while the mount is actually running a
    # continuous test sweep started from another tab.
    await websocket.send(json.dumps(_sweep_config_payload()))

    try:
        async for message in websocket:
            try:
                data = json.loads(message)
                msg_type = data.get("type")

                if msg_type == "log_subscribe":
                    # Backlog first, then log_push_loop sends whatever is newer.
                    try:
                        n = int(data.get("backlog", LOG_BACKLOG_LINES))
                    except (TypeError, ValueError):
                        n = LOG_BACKLOG_LINES
                    n = max(0, min(n, LOG_BACKLOG_LINES))
                    lines = LOG_RING.tail(n)
                    _log_subscribers[websocket] = lines[-1]["seq"] if lines else LOG_RING.last_seq
                    await websocket.send(orjson_dumps({
                        "type": "log_lines", "lines": lines, "dropped": 0, "backlog": True,
                    }))
                    continue

                if msg_type == "log_unsubscribe":
                    _log_subscribers.pop(websocket, None)
                    continue

                if msg_type == "diagnostic_clock_ping":
                    # Read-only timing exchange. It never touches motion state.
                    received_ns = time.monotonic_ns()
                    nonce = data.get("nonce")
                    if not isinstance(nonce, str) or len(nonce) > 80:
                        continue
                    await websocket.send(orjson_dumps({
                        "type": "diagnostic_clock_pong", "nonce": nonce,
                        "server_receive_monotonic_ns": received_ns,
                        "server_send_monotonic_ns": time.monotonic_ns(),
                    }))

                elif msg_type == "set_power":
                    if not motors_enabled:
                        continue
                    # Tank-drive sliders / gamepad axes
                    motor = data.get("motor")
                    power = float(data.get("power", 0.0))
                    if motor == "left":
                        current_left_power = power
                    elif motor == "right":
                        current_right_power = power
                    _enqueue_tank(current_left_power, current_right_power)

                elif msg_type == "set_move":
                    if not motors_enabled:
                        continue
                    # Holonomic move: vx, vy, omega (direct)
                    vx    = float(data.get("vx", 0.0))
                    vy    = float(data.get("vy", 0.0))
                    omega = float(data.get("omega", 0.0))
                    # Keep display globals in sync so motor status card updates
                    current_left_power  = max(-1.0, min(1.0, vx - omega))
                    current_right_power = max(-1.0, min(1.0, vx + omega))
                    _enqueue_motion(vx, vy, omega, instant=True)

                elif msg_type == "move":
                    # D-pad direction buttons
                    direction = data.get("direction")
                    _dir_map = {
                        "forward":      ( 0.5,  0.0,  0.0),
                        "backward":     (-0.5,  0.0,  0.0),
                        "left":         ( 0.0,  0.0,  0.5),   # Rotate CCW
                        "right":        ( 0.0,  0.0, -0.5),   # Rotate CW
                        "strafe_left":  ( 0.0, -0.5,  0.0),
                        "strafe_right": ( 0.0,  0.5,  0.0),
                        "stop":         ( 0.0,  0.0,  0.0),
                    }
                    if direction in _dir_map:
                        _enqueue_motion(*_dir_map[direction])

                elif msg_type == "stop":
                    _stop_all_motion()
                    await _broadcast_json({
                        "type": "movement_state", "enabled": False, "success": True,
                    })

                elif msg_type == "stop_manual":
                    _stop_manual_motion()

                elif msg_type == "reality_landmarks_put":
                    # Reality-view furniture landmarks, kept in memory until the
                    # server stops, so a page refresh keeps the room's objects.
                    key, objs = data.get("key"), data.get("objects")
                    if isinstance(key, str) and 0 < len(key) <= 128 and isinstance(objs, list):
                        _REALITY_LANDMARKS[key] = _clean_landmarks(objs)

                elif msg_type == "reality_landmarks_get":
                    key = data.get("key")
                    if isinstance(key, str):
                        await websocket.send(json.dumps({
                            "type": "reality_landmarks", "key": key,
                            "objects": _REALITY_LANDMARKS.get(key, []),
                        }))

                elif msg_type == "shutdown_robot":
                    # Confirmed in the GUI. Stop the wheels first, then ask systemd to
                    # power off (stops every service cleanly, syncs disks). Needs the
                    # NOPASSWD rule in deploy/sudoers/x3-poweroff.
                    logger.warning("Shutdown requested from GUI by %s", websocket.remote_address)
                    _stop_all_motion()
                    try:
                        proc = await asyncio.create_subprocess_exec(
                            "sudo", "-n", "/usr/bin/systemctl", "poweroff",
                            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
                        _out, err = await asyncio.wait_for(proc.communicate(), timeout=10)
                        ok = proc.returncode == 0
                        msg = ("Shutting down. Wait for the fan and LEDs to stop before "
                               "cutting power.") if ok else (
                            "Shutdown refused: " + (err.decode(errors="replace").strip()
                                                    or f"exit {proc.returncode}")
                            + ". Install deploy/sudoers/x3-poweroff on the robot.")
                    except Exception as e:  # noqa: BLE001
                        ok, msg = False, f"Shutdown failed: {e}"
                    (logger.warning if ok else logger.error)(msg)
                    await websocket.send(json.dumps(
                        {"type": "shutdown_result", "success": ok, "msg": msg}))

                elif msg_type == "toggle_detection":
                    detection_enabled = data.get("enabled", False)
                    logger.info(f"Detection: {detection_enabled}")

                elif msg_type == "toggle_motors":
                    if data.get("enabled") is True:
                        ok = _resume_motion()
                    else:
                        _stop_all_motion()
                        ok = True
                    if ok:
                        await _broadcast_json({
                            "type": "movement_state", "enabled": motors_enabled, "success": True,
                        })
                    else:
                        await websocket.send(json.dumps({
                            "type": "movement_state", "enabled": False, "success": False,
                            "message": "Movement is disabled while motion stops. Try again.",
                        }))

                elif msg_type == "launch_gazebo":
                    if SIM_MODE:
                        if _gazebo_proc is None or _gazebo_proc.poll() is not None:
                            _gazebo_proc = _launch_gazebo()
                            await websocket.send(json.dumps(
                                {"type": "launch_gazebo_result", "success": True,
                                 "msg": "Gazebo launching..."}))
                        else:
                            await websocket.send(json.dumps(
                                {"type": "launch_gazebo_result", "success": False,
                                 "msg": "Gazebo is already running"}))
                    else:
                        await websocket.send(json.dumps(
                            {"type": "launch_gazebo_result", "success": False,
                             "msg": "launch_gazebo only available in --sim mode"}))

                elif msg_type == "toggle_lidar":
                    lidar_enabled = data.get("enabled", False)
                    if lidar and not (SIM_MODE or ROS2_MODE):
                        if lidar_enabled:
                            lidar.start()
                        else:
                            lidar.stop()
                    logger.info(f"Lidar: {'enabled' if lidar_enabled else 'disabled'}")

                elif msg_type == "toggle_depth":
                    depth_enabled = data.get("enabled", False)
                    if camera and hasattr(camera, '_depth_stream'):
                        if depth_enabled and camera._depth_stream is None:
                            camera._open_depth()
                        elif not depth_enabled and camera._depth_stream is not None:
                            camera._close_depth()
                    logger.info(f"Depth streaming: {depth_enabled}")

                elif msg_type == "set_stream_profile":
                    global stream_profile
                    if data.get("profile") in STREAM_PROFILES:
                        stream_profile = data["profile"]
                        if ros_bridge is not None:
                            ros_bridge.set_surroundings_cap(STREAM_PROFILES[stream_profile]['surroundings_cap'])
                        logger.info(f"GUI stream profile: {stream_profile}")

                elif msg_type == "toggle_stereo":
                    global stereo_enabled
                    stereo_enabled = data.get("enabled", False)
                    logger.info(f"OAK-D stereo streaming: {stereo_enabled}")

                elif msg_type == "toggle_3d_scan":
                    global lidar_3d_scan_enabled
                    global _sweep_request_id
                    _sweep_request_id += 1
                    request_id = _sweep_request_id
                    want_scan = data.get("enabled", False)
                    conflict = _tilt_nav_conflict() if want_scan else None
                    if want_scan and not conflict:
                        expected_mode = data.get("mode", lidar_sweep_mode)
                        if expected_mode != lidar_sweep_mode:
                            conflict = "requested sweep mode does not match server configuration"
                        else:
                            # Await configuration in this client handler, never in
                            # the encoder publisher, and never after servo motion.
                            ok, detail = await _apply_sweep_gate()
                            conflict = None if ok else "processor gate: " + detail
                            if request_id != _sweep_request_id:
                                conflict = "sweep request superseded while configuring processor"
                            elif expected_mode != lidar_sweep_mode:
                                conflict = "sweep mode changed while configuring processor"
                            elif not conflict:
                                conflict = _tilt_nav_conflict()
                    if conflict:
                        logger.warning(
                            "3D scan REFUSED: %s. Tilting the lidar gates "
                            "/scan off, which would leave Nav2 driving on a "
                            "costmap that has stopped updating.", conflict)
                        await websocket.send(json.dumps({
                            "type": "3d_scan_status",
                            "enabled": False,
                            "refused": True,
                            "reason": conflict,
                        }))
                    else:
                        lidar_3d_scan_enabled = want_scan
                        global _sweep_owner, _sweep_started_at
                        _sweep_owner = websocket if want_scan else None
                        _sweep_started_at = time.monotonic() if want_scan else 0.0
                        logger.info(f"Lidar 3D Scan: {lidar_3d_scan_enabled}")
                        await websocket.send(json.dumps({
                            "type": "3d_scan_status",
                            "enabled": lidar_3d_scan_enabled,
                            "refused": False,
                        }))

                elif msg_type == "set_sweep_config":
                    # Testing knob: swap the 3D sweep between step-and-stare
                    # and a constant-speed nod, and set that speed, so the
                    # mapping degradation can be watched side by side.
                    note = None
                    if "speed_deg_s" in data:
                        try:
                            lidar_sweep_speed_deg_s = min(
                                LIDAR_SWEEP_SPEED_MAX_DEG_S,
                                max(LIDAR_SWEEP_SPEED_MIN_DEG_S,
                                    float(data["speed_deg_s"])))
                        except (TypeError, ValueError):
                            pass
                    if "mode" in data:
                        want_mode = ("continuous"
                                     if data.get("mode") == "continuous"
                                     else "step")
                        if want_mode != lidar_sweep_mode:
                            _sweep_request_id += 1
                            lidar_sweep_mode = want_mode
                            # Continuous means never settled, so the
                            # processor's moving-scan gate has to come off or
                            # the octree stays empty.  Put it back on the way
                            # out -- leaving it off would silently degrade
                            # every later step-and-stare map.
                            ok, detail = await _apply_sweep_gate()
                            if not ok:
                                logger.warning("set_sweep_config failed: %s; "
                                               "sweep stopped; requested mode preserved", detail)
                                note = ("processor param not set (%s)"
                                        % detail)
                    logger.info("3D sweep config: mode=%s speed=%.1f deg/s "
                                "(settled_bypass=%s)",
                                lidar_sweep_mode, lidar_sweep_speed_deg_s,
                                _sweep_settled_bypass)
                    await _broadcast_sweep_config(note)

                elif msg_type == "start_auto_drive":
                    if motors_enabled:
                        is_auto_driving = True
                        logger.info("Auto-drive started")

                elif msg_type == "set_nav_yield":
                    global NAV_YIELD_HEARTBEAT
                    NAV_YIELD_HEARTBEAT = bool(data.get("enabled", False))
                    logger.info("NAV_YIELD_HEARTBEAT = %s", NAV_YIELD_HEARTBEAT)

                elif msg_type == "stop_auto_drive":
                    is_auto_driving = False
                    current_left_power = 0.0
                    current_right_power = 0.0
                    _enqueue_motion(0.0, 0.0, 0.0)
                    if nav2_client:
                        nav2_client.cancel()

                # ── Nav2 messages ──────────────────────────────────────────
                elif msg_type == "launch_nav2":
                    if nav2_client:
                        ok, message = _launch_gui_nav2(
                            data.get("use_sim_time", SIM_MODE), data.get("map") or "",
                            data.get("slam") is True,
                        )
                        await websocket.send(json.dumps({
                            "type": "nav2_launch_result",
                            "success": ok,
                            "msg": message,
                        }))
                    else:
                        await websocket.send(json.dumps({
                            "type": "nav2_launch_result", "success": False,
                            "msg": "Nav2 requires --ros2 or --sim mode",
                        }))

                elif msg_type == "stop_nav2":
                    if nav2_client:
                        if frontier_explorer is not None:
                            frontier_explorer.stop()
                        if marker_patrol is not None:
                            marker_patrol.abort()
                        # Off the event loop: a clean Nav2 shutdown takes seconds
                        # (up to 15 s before the process group is killed).
                        await asyncio.get_running_loop().run_in_executor(
                            None, nav2_client.stop_nav2)

                elif msg_type == "set_nav_goal":
                    if not motors_enabled:
                        await websocket.send(json.dumps({
                            "type": "nav_goal_refused",
                            "reason": "Enable Movement before sending a navigation goal",
                        }))
                    elif lidar_3d_scan_enabled:
                        # The other half of the interlock.  Without this you can
                        # click a goal mid-sweep and Nav2 plans against frozen
                        # costmaps.
                        logger.warning(
                            "set_nav_goal REFUSED: a 3D tilt scan is running. "
                            "Turn 3D Scan off (the mount returns to level) "
                            "before navigating.")
                        await websocket.send(json.dumps({
                            "type": "nav_goal_refused",
                            "reason": "3D tilt scan in progress",
                        }))
                    elif nav2_client:
                        if marker_patrol is not None and marker_patrol.is_active():
                            marker_patrol.abort()
                        goal_id = nav2_client.navigate_to(
                            float(data.get("x", 0.0)),
                            float(data.get("y", 0.0)),
                            float(data.get("theta", 0.0)),
                        )
                        if goal_id is None:
                            await websocket.send(json.dumps({
                                "type": "nav_goal_refused",
                                "reason": "Nav2 is unavailable or a goal is still being cancelled",
                            }))
                    else:
                        logger.warning("set_nav_goal ignored: no Nav2Client")

                elif msg_type == "cancel_nav":
                    if frontier_explorer is not None and frontier_explorer.is_exploring():
                        frontier_explorer.stop()
                    if marker_patrol is not None and marker_patrol.is_active():
                        marker_patrol.stop()
                    elif nav2_client:
                        nav2_client.cancel()

                elif msg_type == "start_patrol":
                    if not motors_enabled:
                        ok, msg_text = False, "Enable Movement before starting patrol"
                    elif lidar_3d_scan_enabled:
                        ok, msg_text = False, "Turn off the 3D tilt scan before starting patrol"
                    elif marker_patrol is None or nav2_client is None:
                        ok, msg_text = False, "Patrol requires ROS2 or simulation mode"
                    elif frontier_explorer is not None and frontier_explorer.is_exploring():
                        ok, msg_text = False, "Stop Auto-Explore before starting patrol"
                    else:
                        ok, msg_text = marker_patrol.start(
                            data.get("markers", []),
                            return_to_first=bool(data.get("return_to_first", False)),
                            mode=str(data.get("mode", "ping_pong")),
                        )
                    await websocket.send(json.dumps({
                        "type": "patrol_result", "success": ok, "msg": msg_text,
                    }))

                elif msg_type == "stop_patrol":
                    if marker_patrol is not None:
                        rtf = data.get("return_to_first")
                        ok, msg_text = marker_patrol.stop(
                            None if rtf is None else bool(rtf)
                        )
                    else:
                        ok, msg_text = False, "Patrol requires ROS2 or simulation mode"
                    await websocket.send(json.dumps({
                        "type": "patrol_result", "success": ok, "msg": msg_text,
                    }))

                elif msg_type == "set_patrol_options":
                    if marker_patrol is not None:
                        if "return_to_first" in data:
                            marker_patrol.set_return_to_first(bool(data["return_to_first"]))
                        if "mode" in data:
                            marker_patrol.set_mode(str(data["mode"]))

                elif msg_type == "auto_initial_pose":
                    if nav2_client:
                        try:
                            ok, msg_text = await asyncio.to_thread(_seed_pose_from_scan)
                        except Exception as exc:
                            ok, msg_text = False, str(exc)
                        logger.info("[auto-pose] on request: %s", msg_text)
                    else:
                        ok, msg_text = False, "Nav2 requires --ros2 mode"
                    await websocket.send(json.dumps({
                        "type": "auto_pose_result", "success": ok, "message": msg_text}))

                elif msg_type == "set_initial_pose":
                    _manual_pose_time = time.monotonic()
                    if nav2_client:
                        nav2_client.set_initial_pose(
                            float(data.get("x", 0.0)),
                            float(data.get("y", 0.0)),
                            float(data.get("theta", 0.0)),
                        )

                # Hot-swap the map AMCL localises against, mid-drive.
                elif msg_type == "set_amcl_map":
                    map_name = data.get("map") or ""
                    map_path = _resolve_map_path(map_name)
                    if nav2_client is None:
                        ok, msg_text = False, "Requires --ros2 or --sim mode"
                    elif map_path is None:
                        ok, msg_text = False, f'Map "{map_name}" not found'
                    else:
                        # Service round-trip: keep it off the event loop.
                        ok, msg_text = await asyncio.get_running_loop().run_in_executor(
                            None, nav2_client.load_map, map_path)
                    await websocket.send(json.dumps({
                        "type": "amcl_map_result",
                        "success": ok,
                        "map": os.path.basename(map_path) if map_path else map_name,
                        "msg": msg_text,
                    }))
                    if ok:
                        # Redraw the nav canvas with the map now in use
                        map_data = _load_map_data(os.path.basename(map_path))
                        if map_data:
                            await websocket.send(json.dumps(
                                {"type": "map_data", **map_data}))

                elif msg_type == "get_maps":
                    maps = _list_maps()
                    await websocket.send(json.dumps(
                        {"type": "map_list", "maps": maps}))

                elif msg_type == "request_map":
                    map_data = _load_map_data(data.get("map", ""))
                    if map_data:
                        await websocket.send(json.dumps(
                            {"type": "map_data", **map_data}))
                    else:
                        await websocket.send(json.dumps(
                            {"type": "map_data", "error": "Map not found"}))

                # ── Frontier exploration messages ───────────────────────────
                elif msg_type in ("start_frontier_explore", "stop_frontier_explore",
                                  "toggle_frontier"):
                    enabling = (msg_type == "start_frontier_explore" or
                                (msg_type == "toggle_frontier" and data.get("enabled") is True))
                    if enabling:
                        ok, message = _start_frontier_exploration()
                    else:
                        if frontier_explorer is not None:
                            frontier_explorer.stop()
                        ok, message = True, "Auto-Explore stop requested"
                    await websocket.send(json.dumps({
                        "type": "frontier_explore_result", "success": ok, "msg": message,
                    }))

                # ── SLAM messages ──────────────────────────────────────────
                elif msg_type == "start_slam":
                    ok, message = _start_gui_slam(SIM_MODE)
                    await websocket.send(json.dumps({
                        "type": "slam_started", "success": ok, "msg": message,
                    }))

                elif msg_type == "stop_slam":
                    if frontier_explorer is not None:
                        frontier_explorer.stop()
                    await asyncio.to_thread(_stop_gui_slam)

                elif msg_type == "start_3d_slam":
                    global _octomap_proc
                    if _octomap_proc is None or _octomap_proc.poll() is not None:
                        _octomap_proc = _launch_octomap(use_sim_time=SIM_MODE)
                        logger.info("OctoMap 3D Mapping launched")
                        await websocket.send(json.dumps({
                            "type": "slam_3d_started",
                            "success": True,
                            "msg": "3D SLAM launching...",
                        }))
                    else:
                        logger.info("3D SLAM already running")
                        await websocket.send(json.dumps({
                            "type": "slam_3d_started",
                            "success": True,
                            "msg": "3D SLAM already running",
                        }))

                elif msg_type == "stop_3d_slam":
                    if _octomap_proc is not None and _octomap_proc.poll() is None:
                        try:
                            os.killpg(os.getpgid(_octomap_proc.pid), signal.SIGTERM)
                            logger.info("OctoMap 3D Mapping stopped")
                        except Exception as exc:
                            logger.warning(f"Failed to stop 3D SLAM: {exc}")
                        _octomap_proc = None

                elif msg_type == "request_live_map":
                    if ros_bridge is not None:
                        grid = ros_bridge.get_occupancy_grid()
                        if grid:
                            frame_bytes = _encode_mapu(grid)
                            if frame_bytes:
                                await websocket.send(frame_bytes)

                elif msg_type == "save_map":
                    map_name = data.get("name", "slam_map").strip() or "slam_map"
                    ok, msg_text = await asyncio.to_thread(_save_map, map_name)
                    await websocket.send(json.dumps({
                        "type": "save_map_result",
                        "success": ok,
                        "message": msg_text,
                        "name": map_name,
                    }))
                    if ok:
                        await websocket.send(json.dumps(
                            {"type": "map_list", "maps": _list_maps()}))

                elif msg_type == "save_3d_map":
                    map_name = (data.get("name") or "octomap").strip() or "octomap"
                    ok, msg_text = await asyncio.to_thread(
                        _save_octomap, map_name, bool(data.get("full", False)))
                    await websocket.send(json.dumps({
                        "type": "save_3d_map_result",
                        "success": ok,
                        "message": msg_text,
                        "name": map_name,
                    }))
                    if ok:
                        await websocket.send(json.dumps(
                            {"type": "octomap_list", "maps": _list_octomaps()}))

                elif msg_type == "list_3d_maps":
                    await websocket.send(json.dumps(
                        {"type": "octomap_list", "maps": _list_octomaps()}))

                elif msg_type == "set_model":
                    model_name = data.get("model")
                    if model_name:
                        new_model_path = find_model_path(model_name)
                        try:
                            if not os.path.exists(new_model_path):
                                logger.warning(f"Model file not found: {new_model_path}")
                            _new_engine = new_model_path.replace(".pt", ".engine")
                            if os.path.exists(_new_engine):
                                from trt_detector import TRTDetector
                                new_model = TRTDetector(_new_engine, pt_path=new_model_path,
                                                        conf_thres=CONFIDENCE_THRESHOLD)
                                logger.info(f"Switched to TRT model: {_new_engine}")
                            else:
                                new_model = YOLO(new_model_path)
                                logger.info(f"Switched to YOLO model: {new_model_path}")
                            model = new_model
                            active_model_name = model_name
                            
                            response = {
                                "type": "model_changed",
                                "model": model_name,
                                "success": True,
                                "path": new_model_path
                            }
                            await websocket.send(json.dumps(response))
                        except Exception as e:
                            logger.error(f"Failed to load new YOLO model {model_name}: {e}")
                            await websocket.send(json.dumps({
                                "type": "model_changed",
                                "model": model_name,
                                "success": False,
                                "error": str(e),
                                "path": new_model_path
                            }))

                elif msg_type == "set_velocity_estimation":
                    enabled = data.get("enabled", False)
                    velocity_estimation_enabled = enabled
                    if velocity_estimator is not None:
                        try:
                            velocity_estimator.estimation_enabled = enabled
                        except Exception as e:
                            logger.warning(f"set_velocity_estimation error: {e}")
                    logger.info(f"Velocity estimation: {'enabled' if enabled else 'disabled'}")

                elif msg_type == "set_person_tagging":
                    # A/B switch for phantom tests: off = every track untagged
                    # (the pre-tagging behaviour). Resets to on at restart.
                    if velocity_estimator is not None:
                        velocity_estimator.person_tagging_enabled = bool(data.get("enabled", True))
                        logger.info("Person tagging: %s",
                                    velocity_estimator.person_tagging_enabled)
                    await websocket.send(json.dumps({
                        "type": "velocity_estimation_status",
                        "enabled": enabled
                    }))

                elif msg_type == "set_velocity_model":
                    model_name = data.get("model")
                    if model_name in ("velocity_mlp", "velocity_mlp_finetuned",
                                      "velocity_mlp_v2", "velocity_mlp_v3"):
                        new_path = str(Path(__file__).parent.resolve() / f"{model_name}.torchscript")
                        if os.path.exists(new_path):
                            logger.info(f"Switching velocity estimator model to {new_path}")
                            try:
                                if velocity_estimator:
                                    velocity_estimator.stop()
                                    velocity_estimator.model_path = new_path
                                    velocity_estimator._load_model()
                                    velocity_estimator.start()
                                active_velocity_model_name = model_name
                                await websocket.send(json.dumps({
                                    "type": "velocity_model_changed",
                                    "model": model_name,
                                    "success": True
                                }))
                            except Exception as e:
                                logger.error(f"Failed to switch velocity model: {e}")
                                await websocket.send(json.dumps({
                                    "type": "velocity_model_changed",
                                    "model": model_name,
                                    "success": False,
                                    "error": str(e)
                                }))
                        else:
                            logger.warning(f"Velocity model file not found: {new_path}")
                            await websocket.send(json.dumps({
                                "type": "velocity_model_changed",
                                "model": model_name,
                                "success": False,
                                "error": "File not found"
                            }))

                elif msg_type == "start_p2p_test":
                    if not motors_enabled:
                        await websocket.send(json.dumps({
                            "type": "p2p_test_status", "status": "failed",
                            "message": "Enable Movement before starting a drive test",
                        }))
                        continue
                    if (_p2p_proc is None or _p2p_proc.poll() is not None) and _test_prep is None:
                        _start_localized_test('p2p')
                    else:
                        await websocket.send(json.dumps({"type": "p2p_test_status",
                                                         "status": "running"}))

                elif msg_type == "cancel_p2p_test":
                    _cancel_test_prep('p2p')
                    if _p2p_proc is not None and _p2p_proc.poll() is None:
                        logger.info("Canceling Point-to-Point Test...")
                        try:
                            _p2p_proc.terminate()
                            _p2p_proc.wait(timeout=2.0)
                        except Exception as exc:
                            logger.warning(f"Failed to terminate P2P subprocess: {exc}")
                            try:
                                _p2p_proc.kill()
                            except Exception:
                                pass
                        _p2p_proc = None
                        _enqueue_motion(0.0, 0.0, 0.0)
                        
                    await websocket.send(json.dumps({
                        "type": "p2p_test_status",
                        "status": "idle"
                    }))

                elif msg_type == "start_ab_test":
                    if not motors_enabled:
                        await websocket.send(json.dumps({
                            "type": "ab_test_status", "status": "failed",
                            "message": "Enable Movement before starting a drive test",
                        }))
                        continue
                    mode = data.get("mode", "reactive")  # "reactive" | "predictive"
                    if mode not in ("reactive", "predictive"):
                        mode = "reactive"
                    try:
                        distance = float(data.get("distance", 4.0))
                    except (TypeError, ValueError):
                        distance = 4.0
                    repeat = bool(data.get("repeat", False))
                    if (_ab_test_proc is None or _ab_test_proc.poll() is not None) and _test_prep is None:
                        _start_localized_test('ab', mode=mode, distance=distance, repeat=repeat)
                    else:
                        await websocket.send(json.dumps({"type": "ab_test_status",
                                                         "status": "running",
                                                         "mode": _ab_test_mode}))

                elif msg_type == "cancel_ab_test":
                    _cancel_test_prep('ab')
                    if _ab_test_proc is not None and _ab_test_proc.poll() is None:
                        logger.info("Canceling A/B comparison test...")
                        try:
                            _ab_test_proc.terminate()
                            _ab_test_proc.wait(timeout=2.0)
                        except Exception as exc:
                            logger.warning(f"Failed to terminate AB test subprocess: {exc}")
                            try:
                                _ab_test_proc.kill()
                            except Exception:
                                pass
                        _ab_test_proc = None
                        _enqueue_motion(0.0, 0.0, 0.0)
                    _ab_test_mode = None
                    await websocket.send(json.dumps({
                        "type": "ab_test_status",
                        "status": "idle",
                        "mode": None,
                    }))

                elif msg_type == "camera_view":
                    if data.get("visible", True):
                        _camera_hidden.discard(websocket)
                    else:
                        _camera_hidden.add(websocket)

                # Silently ignore GUI-only messages (capture, demo, etc.)
                elif msg_type in ("set_classes", "set_labels",
                                  "capture_image", "download_images",
                                  "collect_blur_dataset", "start_golden_collection",
                                  "stop_golden_collection", "start_demo", "stop_demo",
                                  "disconnect"):
                    pass

                else:
                    logger.debug(f"Unhandled message type: {msg_type}")

            except Exception as e:
                logger.error(f"Msg Error: {e}")

    except websockets.exceptions.ConnectionClosed:
        pass
    finally:
        connected_clients.discard(websocket)
        _camera_hidden.discard(websocket)
        _log_subscribers.pop(websocket, None)
        if camera and not connected_clients and not SIDE_PERSONS:
            camera._has_clients = False  # P7: no clients left — skip lock+copy in capture loop
        # Eager stop — don't wait for the watchdog timeout on disconnect
        _enqueue_motion(0.0, 0.0, 0.0)
        # A sweep must not outlive the client that asked for it: while the
        # mount is tilted /scan is gated off, so an orphaned sweep blinds
        # slam_toolbox and AMCL and freezes the CBF's obstacle set.
        # Both names are already declared global earlier in this handler
        # (the toggle_3d_scan branch); re-declaring here is a SyntaxError,
        # because a global statement must precede every use in the scope.
        if _sweep_owner is websocket and lidar_3d_scan_enabled:
            lidar_3d_scan_enabled = False
            logger.warning("3D sweep CANCELLED: the client that started it "
                           "disconnected. Returning the mount to level.")
        if _sweep_owner is websocket:
            _sweep_owner = None
        logger.info("Client disconnected")

# =============================================================================
# MAIN BROADCAST LOOP
# =============================================================================

# --- System metrics -------------------------------------------------------
# Sampled on a background thread, never in the event loop: psutil.cpu_percent
# with an interval blocks, and a blocking call here stalls every client.
_sys_stats = {"cpu_per_core": [], "cpu_total": 0.0, "proc_cpu": 0.0,
              "proc_rss_mb": 0.0, "temp_c": None, "mem_pct": 0.0, "loadavg": 0.0,
              "gpu_pct": None, "gpu_mhz": None, "gpu_max_mhz": None, "gpu_temp_c": None}
_sys_stats_lock = threading.Lock()


_BUILD_INFO = None


def _build_info():
    """Identify which checkout is actually serving, cached after first call.

    The robot and the laptop have drifted repeatedly, and the failure mode is
    silent: an old GUI against a new server looks like a broken feature rather
    than a stale file.  Showing the rev in the header makes that a glance.
    """
    global _BUILD_INFO
    if _BUILD_INFO is not None:
        return _BUILD_INFO
    here = os.path.dirname(os.path.abspath(__file__))
    info = {"rev": "unknown", "dirty": False, "server_mtime": None}
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=here,
                             capture_output=True, text=True, timeout=5)
        if out.returncode == 0:
            info["rev"] = out.stdout.strip()
        st = subprocess.run(["git", "status", "--porcelain"], cwd=here,
                            capture_output=True, text=True, timeout=5)
        info["dirty"] = bool(st.returncode == 0 and st.stdout.strip())
    except Exception:
        pass
    try:
        info["server_mtime"] = int(os.path.getmtime(os.path.abspath(__file__)))
    except Exception:
        pass
    info["host"] = socket.gethostname()
    _BUILD_INFO = info
    return info


_THERMAL_ZONES = None


def _read_thermal_c():
    """Hottest thermal zone in Celsius, or None.

    psutil.sensors_temperatures() returns nothing on this Jetson, so read the
    sysfs zones directly.  Several Orin zones (cv0-cv2) exist but have no
    reading and yield an empty file -- those are skipped rather than treated
    as 0 C, which would make the max look healthy while hiding a real one.
    """
    global _THERMAL_ZONES
    if _THERMAL_ZONES is None:
        try:
            import glob
            _THERMAL_ZONES = sorted(glob.glob(
                "/sys/devices/virtual/thermal/thermal_zone*/temp"))
        except Exception:
            _THERMAL_ZONES = []
    best = None
    for path in _THERMAL_ZONES:
        try:
            with open(path) as fh:
                raw = fh.read().strip()
            if not raw:
                continue
            c = int(raw) / 1000.0
            if 0.0 < c < 150.0 and (best is None or c > best):
                best = c
        except Exception:
            continue
    return round(best, 1) if best is not None else None


# Orin GPU (ga10b). load is per-mille busy over the driver's short window,
# so one read every 2 s is noise; the sampler averages 10 reads instead. Each
# read is a small sysfs file -- no nvidia-smi (absent on Jetson) and no
# tegrastats subprocess.
_GPU_LOAD = "/sys/devices/platform/gpu.0/load"
_GPU_DEVFREQ = "/sys/class/devfreq/17000000.gpu"


def _read_sysfs_int(path):
    try:
        with open(path) as fh:
            return int(fh.read().strip())
    except Exception:
        return None


def _find_gpu_thermal_zone():
    """temp path of the gpu-thermal zone, or None. Zone numbering is not stable."""
    import glob
    for zone in sorted(glob.glob("/sys/devices/virtual/thermal/thermal_zone*")):
        try:
            with open(zone + "/type") as fh:
                if fh.read().strip() == "gpu-thermal":
                    return zone + "/temp"
        except Exception:
            continue
    return None


def _system_snapshot():
    with _sys_stats_lock:
        return dict(_sys_stats)


def _system_sampler(period_s=2.0):
    """1/2 Hz snapshot of CPU, memory and thermals for the GUI diagnostics tile.

    Per-core rather than aggregate on purpose: the interesting failure on this
    machine is one core pinned at 100% while five idle, which an average of
    ~20% hides completely.
    """
    try:
        import psutil
    except Exception as e:
        logger.warning(f"psutil unavailable, system metrics disabled: {e}")
        return

    proc = psutil.Process()
    proc.cpu_percent(None)          # prime; the first call always returns 0.0
    psutil.cpu_percent(percpu=True)

    gpu_ok = os.path.exists(_GPU_LOAD)
    gpu_max = _read_sysfs_int(_GPU_DEVFREQ + "/max_freq")
    gpu_temp_path = _find_gpu_thermal_zone()
    n_sub = 10

    while not _shutting_down:
        try:
            # Sleep the window in slices so the GPU load can be averaged over
            # it; cpu_percent(None) then covers the same window.
            gpu_loads = []
            for _ in range(n_sub):
                time.sleep(period_s / n_sub)
                if gpu_ok:
                    v = _read_sysfs_int(_GPU_LOAD)
                    if v is not None:
                        gpu_loads.append(v)
            per_core = psutil.cpu_percent(interval=None, percpu=True)
            vm = psutil.virtual_memory()
            temp = _read_thermal_c()
            snap = {
                "cpu_per_core": [round(c, 1) for c in per_core],
                "cpu_total": round(sum(per_core) / max(1, len(per_core)), 1),
                # >100% is correct and meaningful here: it means the server is
                # finally using more than one core.
                "proc_cpu": round(proc.cpu_percent(None), 1),
                "proc_rss_mb": round(proc.memory_info().rss / 1048576.0, 1),
                "mem_pct": round(vm.percent, 1),
                "loadavg": round(os.getloadavg()[0], 2),
                "temp_c": temp,
                "gpu_pct": (round(sum(gpu_loads) / len(gpu_loads) / 10.0, 1)
                            if gpu_loads else None),
                "gpu_mhz": None,
                "gpu_max_mhz": round(gpu_max / 1e6) if gpu_max else None,
                "gpu_temp_c": None,
            }
            f = _read_sysfs_int(_GPU_DEVFREQ + "/cur_freq") if gpu_ok else None
            if f:
                snap["gpu_mhz"] = round(f / 1e6)
            t = _read_sysfs_int(gpu_temp_path) if gpu_temp_path else None
            if t:
                snap["gpu_temp_c"] = round(t / 1000.0, 1)
            with _sys_stats_lock:
                _sys_stats.update(snap)
        except Exception as e:
            logger.debug(f"system sampler: {e}")
            time.sleep(period_s)


def _init_battery_estimator():
    """Stand up the coulomb-counted SoC gauge, restoring the persisted charge.

    Coulomb counting has no absolute reference of its own, so a restart that
    re-seeds from the voltage plateau throws the estimate away -- on this pack
    the plateau spans 5 mV across 85-98% SoC, so the reseed can be off by most
    of a charge.  Persisting charge_ah is what makes the gauge survive the
    service restarts this robot does constantly.
    """
    global battery_estimator
    try:
        import battery
    except Exception as e:
        logger.warning(f"battery module unavailable, SoC stays voltage-only: {e}")
        return

    initial = None
    try:
        with open(_batt_state_path) as fh:
            saved = json.load(fh)
        # A stale charge is worse than none: the pack may have been swapped or
        # charged with the robot off, and neither shows up in the integral.
        age_h = (time.time() - float(saved.get("saved_epoch", 0))) / 3600.0
        if 0.0 <= age_h <= 12.0:
            initial = float(saved["charge_ah"])
            logger.info(f"Battery: restored {initial:.2f} Ah ({age_h:.1f} h old)")
        else:
            logger.info(f"Battery: persisted charge is {age_h:.1f} h old, re-seeding")
    except FileNotFoundError:
        pass
    except Exception as e:
        logger.warning(f"Battery: could not restore charge: {e}")

    # No current sensor means no coulomb counting; battery.py wants capacity_ah
    # None in that case so it degrades to an honest OCV lookup rather than
    # integrating a fabricated current.
    has_current = ina226 is not None and ina226.get_current() is not None
    battery_estimator = battery.BatteryEstimator(
        capacity_ah=battery.PACK_CAPACITY_AH if has_current else None,
        initial_charge_ah=initial,
    )
    logger.info(f"Battery estimator ready (coulomb counting: {has_current})")


def _save_battery_state():
    """Persist charge_ah so the next restart does not lose the integral."""
    global _batt_state_last_save
    if battery_estimator is None or battery_estimator.charge_ah is None:
        return
    now = time.time()
    if now - _batt_state_last_save < 60.0:
        return
    _batt_state_last_save = now
    try:
        os.makedirs(os.path.dirname(_batt_state_path), exist_ok=True)
        tmp = _batt_state_path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump({"charge_ah": battery_estimator.charge_ah,
                       "saved_epoch": now}, fh)
        os.replace(tmp, _batt_state_path)   # atomic: a torn file reads as absent
    except Exception as e:
        logger.debug(f"Battery: could not persist charge: {e}")


async def log_push_loop():
    """Send new console lines to clients that have the log console open."""
    while not _shutting_down:
        await asyncio.sleep(LOG_PUSH_INTERVAL_S)
        for ws, cursor in list(_log_subscribers.items()):
            lines, dropped = LOG_RING.since(cursor)
            if not lines and not dropped:
                continue
            if lines:
                _log_subscribers[ws] = lines[-1]["seq"]
            try:
                # Timeout: a send to a browser that has gone away (network down
                # during poweroff) otherwise blocks forever and stalls shutdown.
                await asyncio.wait_for(ws.send(orjson_dumps({"type": "log_lines", "lines": lines,
                                                             "dropped": dropped})), timeout=2.0)
            except Exception:
                # No logger call here: a failing send must not feed the ring
                # it is draining.
                _log_subscribers.pop(ws, None)


# Clients whose GUI reported the camera feed off screen (other tab, browser tab
# hidden). A client that never says anything gets frames, as before.
_camera_hidden = set()
# Skip a client's camera frame while this much is still queued on its socket:
# about 15 frames of 320x240 JPEG. Telemetry is not affected.
CAMERA_BACKLOG_BYTES = 256 * 1024


def _camera_targets():
    targets = []
    for ws in connected_clients:
        if ws in _camera_hidden:
            continue
        transport = getattr(ws, "transport", None)
        if transport is not None and transport.get_write_buffer_size() > CAMERA_BACKLOG_BYTES:
            continue
        targets.append(ws)
    return targets


def _sp():
    return STREAM_PROFILES[stream_profile]




# An XLink crash inside depthai (2026-12-21) left the queue silent with no exception.
REAR_SILENCE_S = 8.0


def _rear_preview(device_id, stop, latest):
    """Open the dedicated rear OAK by serial; drop old frames on a slow link."""
    import depthai as dai
    while not stop.is_set():
        try:
            profile = stream_profile   # reopen when the GUI switches profile
            with dai.Device(dai.DeviceInfo(device_id)) as dev, dai.Pipeline(dev) as pipeline:
                cam = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
                stream = cam.requestOutput(STREAM_PROFILES[profile]['rear_size'],
                                           type=dai.ImgFrame.Type.BGR888p,
                                           fps=STREAM_PROFILES[profile]['fps'])
                queue = stream.createOutputQueue(maxSize=1, blocking=False)
                det_q = None
                if REAR_PERSONS:   # full 16:9 field for rear people (side_person_rays 'rear')
                    det_q = cam.requestOutput(REAR_DETECT_WH, type=dai.ImgFrame.Type.BGR888i,
                                              fps=SIDE_PERSON_HZ * 2).createOutputQueue(maxSize=1, blocking=False)
                pipeline.start()
                last_frame = time.monotonic()
                while not stop.wait(0.02) and stream_profile == profile:
                    packet = queue.tryGet()
                    if packet is not None:
                        latest[0] = packet.getCvFrame()
                        last_frame = time.monotonic()
                    elif time.monotonic() - last_frame > REAR_SILENCE_S:
                        raise RuntimeError(f"no frames for {REAR_SILENCE_S:.0f} s; reopening")
                    if det_q is not None:
                        p = det_q.tryGet()
                        if p is not None:   # depthai timestamps are host CLOCK_MONOTONIC
                            _side_frames['rear'] = (p.getCvFrame(), p.getTimestamp().total_seconds())
        except Exception as exc:
            logger.warning("Rear OAK preview unavailable: %s", exc)
        latest[0] = None
        stop.wait(3)


# Left camera: Innomaker U20CAM-9281M (OV9281 mono, 0c45:636d, serial SN0001),
# added 2026-11-21. Remounted landscape the same day; raw frames are upside down.
# X3_LEFT_CAM overrides the device ("none" disables it).
LEFT_CAM_GLOB = '/dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._USB_2.0_Camera_SN0001-video-index0'
LEFT_CAM_ROTATE = cv2.ROTATE_180   # landscape mount is upside down
# X3_CAM_DECODE_ON_DEMAND=1: grab() every frame, decode + rotate only at X3_CAM_DECODE_HZ
# or while the GUI feed has viewers (cam_decode.py). None = read() + rotate every frame.
_left_decode_gate = cam_decode.gate_from_env()


def _left_rotate(frame):
    return frame if LEFT_CAM_ROTATE is None else cv2.rotate(frame, LEFT_CAM_ROTATE)


def _left_capture(stop, latest):
    """Grab the left camera at 640x400 (full field of view, binned) and keep the latest upright frame."""
    dev = os.environ.get('X3_LEFT_CAM', LEFT_CAM_GLOB)
    if dev.lower() == 'none':
        return
    while not stop.is_set():
        if not os.path.exists(dev):
            stop.wait(3)
            continue
        cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        try:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 400)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            logger.info("Left camera opened: %s (backend %s, %s, %.0f fps, decode %s)", dev,
                        cap.getBackendName(), cam_decode.fourcc_str(cap),
                        cap.get(cv2.CAP_PROP_FPS),
                        'on demand' if _left_decode_gate is not None else 'every frame')
            while not stop.is_set():
                ok, frame, t_cap = cam_decode.next_frame(cap, _left_decode_gate, post=_left_rotate)
                if not ok:
                    logger.warning("Left camera: read failed, reopening")
                    break
                if frame is None:      # grabbed, not decoded (on-demand mode)
                    continue
                latest[0] = frame
                _side_frames['left'] = (frame, t_cap)
        except Exception as exc:
            logger.warning("Left camera unavailable: %s", exc)
        finally:
            cap.release()
        latest[0] = None
        stop.wait(3)


async def oak_camera_feed_loop():
    if SIM_MODE:
        return
    rear_id = os.environ.get('X3_REAR_OAK_ID')
    rear = [None]
    left = [None]
    stop = threading.Event()
    workers = [threading.Thread(target=_left_capture, args=(stop, left), daemon=True)]
    if rear_id:
        workers.append(threading.Thread(target=_rear_preview, args=(rear_id, stop, rear), daemon=True))
    for w in workers:
        w.start()
    previous = {}
    sent_at = {}
    try:
        while not _shutting_down:
            targets = _camera_targets()
            if targets:
                if _left_decode_gate is not None:
                    _left_decode_gate.request()   # viewers: decode left frames at full rate
                front = oak.get_stereo_frames()[0] if oak is not None else None
                now = time.monotonic()
                for role, image in (('front', front), ('rear', rear[0]), ('left', left[0])):
                    if image is None or image is previous.get(role):
                        continue
                    # Send each new frame, at most the profile's fps per role (the
                    # front mono runs at 30 fps; 'low' halves that for slow WiFi).
                    # 0.8x the interval: with 20 ms polling a full-interval gate
                    # skips frames that land just short of it (measured 11.7 fps).
                    if now - sent_at.get(role, 0.0) < 0.8 / _sp()['fps']:
                        continue
                    previous[role] = image
                    sent_at[role] = now
                    ok, jpg = await asyncio.to_thread(cv2.imencode, '.jpg', image,
                                                      [cv2.IMWRITE_JPEG_QUALITY, _sp()['quality']])
                    if ok:
                        header = b'CAM1' + bytes((CAMERA_ROLES.index(role), 0))
                        websockets.broadcast(targets, header + jpg.tobytes())
            # Poll fast; only new frames are encoded, so this costs nothing extra.
            # (Was a fixed 0.12 s sleep, which capped both OAK feeds at ~8 fps;
            # 0.02 s plus the encodes held 'high' to ~20-24 fps of its 30.)
            await asyncio.sleep(0.02 if stream_profile == 'low' else 0.005)
    finally:
        stop.set()
        for w in workers:
            await asyncio.to_thread(w.join, 3)


_ros_data_state = None   # last DataWatchdog.check(); sent in the readout as "ros_data"


async def c3_seed_loop():
    """10 Hz: C3 camera people -> /c3/person_seeds for livox_scan_node (shadow mode)."""
    while not _shutting_down:
        if ros_bridge is not None:
            try:
                ros_bridge.publish_c3_seeds()
            except Exception as e:
                logger.warning("c3 seeds publish failed: %s", e)
        await asyncio.sleep(0.1)


def _load_side_pose_detector(name):
    """The person pose engine src/yolo_models/side/<name>/<name>.engine with its config.json
    (made by tools/perception/seated/to_engine.sh), or None."""
    import json
    folder = os.path.join(os.path.dirname(os.path.dirname(YOLO_MODEL)), 'side', name)
    try:
        with open(os.path.join(folder, 'config.json')) as f:
            cfg = json.load(f)
        from trt_detector import TRTDetector
        det = TRTDetector(os.path.join(folder, f'{name}.engine'), conf_thres=cfg['conf'], iou_thres=cfg['iou'],
                          fast=os.environ.get("X3_TRT_FAST") == "1", pose=True, letterbox=True)
        det.person_conf = float(cfg['conf'])
        logger.info("[side-persons] pose detector %s ready (%dx%d, cutoff %.2f)", name, det.input_w, det.input_h,
                    det.person_conf)
        return det
    except Exception as e:
        logger.error("[side-persons] pose detector %s not usable, going back to yolo26n: %s", name, e)
        return None


def _load_side_detector():
    """A dedicated TensorRT detector for the side cameras, or None: the pose model named in
    X3_SIDE_MODEL, else yolo26n.  Not the GUI's `model`: that one is hot-swapped from the GUI
    and each call rewrites its threshold."""
    name = os.environ.get('X3_SIDE_MODEL', '')
    if name:
        det = _load_side_pose_detector(name)
        if det is not None:
            return det
    engine = YOLO_MODEL.replace('.pt', '.engine')
    if not os.path.exists(engine):
        logger.warning("[side-persons] no TensorRT engine at %s: side-camera people OFF "
                       "(build it on this machine with trtexec, see notes)", engine)
        return None
    try:
        from trt_detector import TRTDetector
        det = TRTDetector(engine, pt_path=YOLO_MODEL, conf_thres=SIDE_PERSON_CONF,
                          fast=os.environ.get("X3_TRT_FAST") == "1")
        logger.info("[side-persons] TensorRT detector ready (%s, fast=%s)", engine, det.fast)
        return det
    except Exception as e:
        logger.error("[side-persons] detector init failed, side-camera people OFF: %s", e)
        return None


def _side_detect(det, img):
    """Person boxes [(x1, y1, x2, y2, conf)] in one side-camera frame (mono -> 3 channels)."""
    if img.ndim == 2 or img.shape[2] == 1:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    names = det.names or {}
    # Custom checkpoints can put "person" at another index.
    options = {}
    if det.fast and isinstance(names, dict) and names.get(0) == 'person':
        if all(c == 0 or name != 'person' for c, name in names.items()):
            options["class_zero_only"] = True
    out = []
    for r in det(img, verbose=False, conf=getattr(det, 'person_conf', SIDE_PERSON_CONF), **options):
        for b in r.boxes:
            c = int(b.cls[0])
            name = names[c] if isinstance(names, (list, tuple)) and c < len(names) else (
                names.get(c) if isinstance(names, dict) else None)
            if name != 'person':
                continue
            x1, y1, x2, y2 = (float(v) for v in b.xyxy[0])
            out.append((x1, y1, x2, y2, float(b.conf[0])))
    return out


class _SideRecorder:
    """While the tracker recorder runs (record_person_lidar.sh), side-camera detections go
    to <run>/side/side_rays.ndjson and every 5th frame per camera to <run>/side/<role>_<t>.jpg,
    so rays can be recomputed offline (the left lens is provisional)."""

    def __init__(self):
        self.dir, self.f, self.n = None, None, {}

    def update(self):
        path = _lidar_persons_logged.get('rec_path')
        d = os.path.join(os.path.dirname(path), 'side') if path else None
        if d != self.dir:
            if self.f is not None:
                self.f.close()
            self.f, self.dir, self.n = None, d, {}
            if d:
                os.makedirs(d, exist_ok=True)
                self.f = open(os.path.join(d, 'side_rays.ndjson'), 'a', buffering=1)
                logger.info("[side-persons] recording side detections to %s", d)
        return self.f is not None

    def write(self, rec, role, img):
        self.f.write(json.dumps(rec) + '\n')
        k = self.n.get(role, 0)
        self.n[role] = k + 1
        return os.path.join(self.dir, f"{role}_{rec['stamp']:.3f}.jpg") if k % 5 == 0 else None


def _start_camera_recorder():
    """Idle until scripts/record_pose_traj.sh writes camera_recorder.FLAG."""
    if SIM_MODE or ros_bridge is None:
        return
    import camera_recorder

    def left():
        if _left_decode_gate is not None:
            _left_decode_gate.request()
        return _side_frames.get('left')

    def right():
        if camera is None:
            return None
        camera._has_clients = True     # otherwise the capture drops its frames
        return camera.get_frame_stamped()

    camera_recorder.CameraRecorder({
        'front': lambda: oak.get_left_stamped() if oak is not None else None,
        'left': left, 'right': right, 'rear': lambda: _side_frames.get('rear'),
    }, ros_bridge.ros_time_of).start()


async def side_person_loop():
    """X3_SIDE_PERSONS: left/right side-camera people -> /side/<role>/person_rays (~5 Hz each)."""
    if not SIDE_PERSONS or SIM_MODE or ros_bridge is None or not hasattr(ros_bridge, '_side_ray_pubs'):
        return
    import side_person_rays as spr
    det = await asyncio.to_thread(_load_side_detector)
    if det is None:
        return
    cams = {}
    for role in ('left', 'right') + (('rear',) if REAR_PERSONS and os.environ.get('X3_REAR_OAK_ID') else ()):
        try:
            cams[role] = spr.load_camera(role)
        except Exception as e:
            logger.warning("[side-persons] %s camera calibration unavailable: %s", role, e)
    if camera is not None:
        camera._has_clients = True     # keep the right (Arducam) capture storing frames
    ids = {r: spr.SideTrackIds() for r in cams}
    due = {r: 0.0 for r in cams}
    last = {}                          # role -> (capture time, pixel sample)
    Ks = {}
    warned = set()
    stats = {r: {'frames': 0, 'boxes': 0, 'rays': 0, 'ms': 0.0} for r in cams}
    logged = time.monotonic()
    recorder = _SideRecorder()
    rec_check = 0.0

    def warn_once(key, msg, *a):
        if key not in warned:
            warned.add(key)
            logger.warning("[side-persons] " + msg, *a)

    logger.info("[side-persons] side-camera people ON for %s", ', '.join(cams) or 'no camera')
    while not _shutting_down:
        now = time.monotonic()
        if now - rec_check >= 1.0:
            rec_check = now
            recording = recorder.update()
        for role, cam in cams.items():
            if now < due[role]:
                continue
            due[role] = now + 1.0 / SIDE_PERSON_HZ
            try:
                if role in ('left', 'rear'):
                    if role == 'left' and _left_decode_gate is not None:
                        _left_decode_gate.request()   # on-demand: decode the next left frame
                    got = _side_frames.get(role)
                elif camera is not None:
                    got = camera.get_frame_stamped()
                else:
                    warn_once('right-none', "right camera not opened (--webrtc-camera or no "
                              "Arducam): right side people OFF")
                    got = None
                if got is None:
                    continue
                img, t_cap = got
                sample = img[::50, ::50]
                prev = last.get(role)
                if (time.monotonic() - t_cap > SIDE_FRAME_MAX_AGE_S
                        or (prev is not None and (prev[0] == t_cap or np.array_equal(prev[1], sample)))):
                    continue
                last[role] = (t_cap, sample.copy())
                ext = spr.camera_in_base(cam, ros_bridge.static_chain)
                if ext is None:
                    warn_once(f'{role}-tf', "%s: no /tf_static chain to base_footprint yet", role)
                    continue
                pose = ros_bridge.pose_at_monotonic(t_cap)
                if pose is None:
                    continue
                t0 = time.perf_counter()
                boxes = await asyncio.to_thread(_side_detect, det, img)
                st = stats[role]
                st['ms'] += (time.perf_counter() - t0) * 1e3
                h, w = img.shape[:2]
                K = Ks.get((role, w, h))
                if K is None:
                    K = Ks[(role, w, h)] = spr.scaled_K(cam['K'], cam['wh'], (w, h))
                tids = ids[role].update([b[:4] for b in boxes], t_cap)
                rows, rays_rec = [], []
                for b, (tid, hits, ready) in zip(boxes, tids):
                    ray = spr.detection_ray(b, (w, h), K, cam['D'], ext[0], ext[1], pose)
                    if ray is not None:
                        rays_rec.append(dict(ray, tid=tid, ready=ready))
                        if ready:
                            rows.append(spr.ray_row(ray) + [tid])
                stamp = ros_bridge.ros_time_of(t_cap)
                ros_bridge.publish_side_rays(role, rows, stamp)
                st['frames'] += 1
                st['boxes'] += len(boxes)
                st['rays'] += len(rows)
                if recording:
                    jpg = recorder.write({
                        'stamp': round(stamp, 4), 'cam': role, 'wh': [w, h],
                        'pose': {k: round(v, 4) for k, v in pose.items()},
                        'ext': [np.round(ext[0], 6).tolist(), np.round(ext[1], 5).tolist()],
                        'boxes': [[round(v, 1) for v in b[:4]] + [round(b[4], 3), tid, hits]
                                  for b, (tid, hits, _) in zip(boxes, tids)],
                        'rays': rays_rec}, role, img)
                    if jpg:
                        await asyncio.to_thread(cv2.imwrite, jpg, img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            except Exception as e:
                warn_once(f'{role}-err-{type(e).__name__}', "%s camera step failed: %s", role, e)
        if time.monotonic() - logged >= 60.0:
            logged = time.monotonic()
            logger.info("[side-persons] last 60 s: %s", ', '.join(
                f"{r} {s['frames']} frames, {s['boxes']} boxes, {s['rays']} rays, "
                f"{s['ms'] / max(s['frames'], 1):.1f} ms/detect" for r, s in stats.items()))
            for s in stats.values():
                s.update(frames=0, boxes=0, rays=0, ms=0.0)
        await asyncio.sleep(0.02)


async def ros_data_watchdog_loop():
    """1 Hz: log the ROS data-plane stall (see ros_data_watchdog.py) on transitions.

    Detection only. Recovery (restart bringup + foxglove_bridge) comes later.
    """
    global _ros_data_state
    was_ok = None
    while not _shutting_down:
        wd = getattr(ros_bridge, 'data_watchdog', None)
        if wd is not None:
            st = wd.check()
            _ros_data_state = st
            if st['ok'] is False and was_ok is not False:
                logger.error("ROS data stall: no %s for %s (ages %s, counts %s); "
                             "manual fix: restart x3_server, then foxglove_bridge",
                             ', '.join(st['stalled']), 'startup' if all(st['counts'][t] == 0 for t in st['stalled'])
                             else f"{st['stalled_for']} s", st['ages'], st['counts'])
            elif st['ok'] and was_ok is False:
                logger.warning("ROS data recovered (ages %s)", st['ages'])
            was_ok = st['ok']
        await asyncio.sleep(1.0)


async def broadcast_loop():
    global _cam_frame_count, _yolo_frame_count, _fps_last_time
    global fps_camera, fps_detection, last_detections, last_detections_t, last_detections_frame
    global depth_enabled, lidar_enabled
    global _batt_cache_v, _batt_cache_time, _batt_cache_a, _batt_cache_w  # P9
    global _batt_cache_a_time
    global _ab_test_mode, stereo_enabled, person_paths

    loop = asyncio.get_event_loop()
    _depth_cycle = 0  # throttle depth to ~10 fps (every other 20fps cycle)
    _loop_i = 0       # drives the ~2 Hz "readout_slow" lane (every 10th cycle)
    _health_prev = None  # (t, scan_count, map_count) for the nav health rates
    previous_readout_timing = None

    while True:
        if _shutting_down:
            break
        if connected_clients:
            now = time.time()

            # 1. Camera frame — blocking capture in thread pool
            frame = await loop.run_in_executor(None, camera.get_frame) if camera else None
            if frame is not None:
                _cam_frame_count += 1

            # Who gets this camera frame: not clients that said the feed is off
            # screen, and not clients whose socket is still draining earlier
            # frames (newest-wins backpressure instead of a growing queue on a
            # congested link). No targets -> no JPEG encode at all.
            cam_targets = _camera_targets()

            # 2. YOLO + JPEG encode — all in executor (P1+P2: off event loop, draw on copy)
            #    P3: return raw bytes — sent as binary WS frame, eliminating base64 entirely
            img_bytes = b""
            if detection_enabled and frame is not None and model:
                def _run_yolo():
                    _names = model.names or {}
                    results = model(frame, verbose=False, conf=CONFIDENCE_THRESHOLD, imgsz=INFERENCE_SIZE)
                    dets = []
                    for r in results:
                        for box in r.boxes:
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            label = _names.get(int(box.cls[0]), str(int(box.cls[0])))
                            conf  = float(box.conf[0])
                            dets.append({"label": label, "bbox": [x1, y1, x2, y2], "conf": conf})
                    # Boxes are NOT drawn into the image: the GUI draws them from
                    # "detections" + "detections_frame" at display resolution, so they
                    # stay sharp instead of being shrunk and JPEG'd with the frame.
                    if not cam_targets:
                        return dets, b""
                    # Downscale visualization to 320x240 before compressing (Idea 106)
                    h = min(_sp()['primary_height'], frame.shape[0])
                    frame_downscaled = cv2.resize(frame, (round(h * frame.shape[1] / frame.shape[0]), h), interpolation=cv2.INTER_AREA)
                    _, buf = cv2.imencode('.jpg', frame_downscaled, [cv2.IMWRITE_JPEG_QUALITY, _sp()['quality']])
                    return dets, bytes(buf)
                last_detections_frame = [int(frame.shape[1]), int(frame.shape[0])]
                last_detections, img_bytes = await loop.run_in_executor(None, _run_yolo)
                last_detections_t = time.monotonic()
                _yolo_frame_count += 1
            elif frame is not None and cam_targets:
                def _encode_frame():
                    # Downscale visualization to 320x240 before compressing (Idea 106)
                    h = min(_sp()['primary_height'], frame.shape[0])
                    frame_downscaled = cv2.resize(frame, (round(h * frame.shape[1] / frame.shape[0]), h), interpolation=cv2.INTER_AREA)
                    _, buf = cv2.imencode('.jpg', frame_downscaled, [cv2.IMWRITE_JPEG_QUALITY, _sp()['quality']])
                    return bytes(buf)
                img_bytes = await loop.run_in_executor(None, _encode_frame)

            # 3. FPS update every second
            elapsed = now - _fps_last_time
            if elapsed >= 1.0:
                fps_camera    = round(_cam_frame_count / elapsed, 1)
                fps_detection = round(_yolo_frame_count / elapsed, 1)
                _cam_frame_count  = 0
                _yolo_frame_count = 0
                _fps_last_time    = now

            # 4. Depth frame — throttled to 10fps; encode also in executor (P1).
            #    Depth source priority: OAK-D Lite > ROS2 bridge (/camera/depth) > Astra USB.
            depth_str = ""
            _depth_cycle += 1
            # Prefer the OAK-D only while its link is live; otherwise fall back so the
            # GUI depth view keeps working if the OAK is unplugged.
            _oak_up = oak is not None and getattr(oak, "available", False)
            depth_source = oak if _oak_up else (ros_bridge if (ROS2_MODE or SIM_MODE) else camera)
            if depth_enabled and (_depth_cycle % 2 == 0):
                if depth_source is not None:
                    def _get_depth():
                        df = depth_source.get_depth_frame()
                        if df is None:
                            return ""
                        # Downscale depth visualization to 320x240 before compressing (Idea 106)
                        df_downscaled = cv2.resize(df, (320, 240), interpolation=cv2.INTER_NEAREST)
                        _, dbuf = cv2.imencode('.jpg', df_downscaled, [cv2.IMWRITE_JPEG_QUALITY, 60])
                        return base64.b64encode(dbuf).decode('utf-8')
                    depth_str = await loop.run_in_executor(None, _get_depth)

            # 4b. OAK-D stereo (left/right mono) — toggled off by default (bandwidth),
            #     throttled to the same 10fps cadence as depth. IMU is cheap and always sent.
            oak_left_str = ""
            oak_right_str = ""
            if stereo_enabled and oak is not None and (_depth_cycle % 2 == 0):
                def _get_stereo():
                    left, right = oak.get_stereo_frames()
                    out = ["", ""]
                    for i, gray in enumerate((left, right)):
                        if gray is None:
                            continue
                        small = cv2.resize(gray, (320, 200), interpolation=cv2.INTER_AREA)
                        _, buf = cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, 60])
                        out[i] = base64.b64encode(buf).decode('utf-8')
                    return out
                oak_left_str, oak_right_str = await loop.run_in_executor(None, _get_stereo)
            oak_imu = oak.get_imu() if oak is not None else None
            # On-device YOLO spatial detections (3D positions), when the OAK NN is running.
            oak_detections = oak.get_spatial_detections() if (oak is not None and getattr(oak, "spatial_active", False)) else []

            # 5. Lidar points — served via Foxglove bridge (/scan topic); not sent here

            # 6. Robot pose — from /odom (ROS2/sim) or zeros if unavailable
            if hasattr(lidar, 'get_pose_cm'):
                pose = lidar.get_pose_cm()
            else:
                pose = {"x": 0.0, "y": 0.0, "theta": 0.0}

            # 7. Encoders + battery
            if drive is not None and (ROS2_MODE or SIM_MODE) and hasattr(drive, 'get_battery_voltage'):
                # Voltage comes from the /voltage topic published by Mcnamu_driver_X3
                # Per-wheel velocities (m/s) derived from /odom twist via mecanum kinematics
                m1_enc, m2_enc, m3_enc, m4_enc = drive.get_wheel_velocities()
                if now - _batt_cache_time >= 1.0:  # Throttle to 1Hz (Idea 67)
                    if ina226 is not None:
                        _batt_cache_v = ina226.get_voltage() or drive.get_battery_voltage()
                    else:
                        _batt_cache_v = drive.get_battery_voltage()
                    _batt_cache_time = now
                batt_v = _batt_cache_v
            elif ros_board:
                m1_enc, m2_enc, m3_enc, m4_enc = ros_board.get_motor_encoder()
                if now - _batt_cache_time >= 1.0:
                    if ina226 is not None:
                        _batt_cache_v = ina226.get_voltage() or ros_board.get_battery_voltage()
                    else:
                        _batt_cache_v = ros_board.get_battery_voltage()
                    _batt_cache_time = now
                batt_v = _batt_cache_v
            else:
                m1_enc = m2_enc = m3_enc = m4_enc = 0
                batt_v = 12.0

            # Pack current: measured across the INA226 shunt when the chip is
            # there.  The old `0.5 + avg_power*6.0` was a guess from motor duty
            # that ignored the Orin, the OAK and the lidar -- i.e. most of the
            # draw -- and it fed a gauge the GUI labelled in amps.
            if ina226 is not None and now - _batt_cache_a_time >= 1.0:
                _batt_cache_a = ina226.get_current()
                _batt_cache_w = ina226.get_power()
                _batt_cache_a_time = now
            batt_a = _batt_cache_a
            batt_w = _batt_cache_w
            # X3 v2: the Teensy monitor measures the pack and keeps its own SoC.
            # While it streams, it wins over the INA226/Rosmaster readings above.
            _tb = teensy_batt.latest() if teensy_batt is not None else None
            if _tb is not None:
                batt_v, batt_a, batt_w = _tb.volts, _tb.amps, _tb.volts * _tb.amps
            batt_measured = batt_a is not None

            if not batt_measured:
                # Fall back to the duty-cycle guess, but flag it so the GUI can
                # show it as an estimate rather than a measurement.
                avg_pwr = (abs(current_left_power) + abs(current_right_power)) / 2.0
                batt_a  = 0.5 + (avg_pwr * 6.0)
                batt_w  = batt_v * batt_a

            batt_minutes = None
            if _tb is not None:
                # battery.BatteryEstimator models the OLD 4S 8.07 Ah pack; skip it.
                batt_pct = _tb.pct
                batt_minutes = teensy_batt.minutes_remaining()
            elif battery_estimator is not None:
                batt_pct = battery_estimator.update(
                    batt_v, batt_a if batt_measured else 0.0)
                batt_minutes = battery_estimator.minutes_remaining
                _save_battery_state()
            elif ina226 is not None:
                batt_pct = ina226.get_percentage(batt_v)
            else:
                batt_pct = max(0.0, min(100.0, (batt_v - 8.1) / (12.6 - 8.1) * 100.0))
            est_current = batt_a
            est_watts   = batt_w

            # Get velocity estimator predictions (EE244 Project)
            velocity_estimates = []
            if velocity_estimator is not None:
                try:
                    velocity_estimates = velocity_estimator.get_estimates()
                    if ROS2_MODE and ros_bridge is not None and velocity_estimates:
                        ros_bridge.publish_pedestrians(velocity_estimates)
                except Exception as e:
                    logger.error(f"Failed to get velocity estimates: {e}")
            if traj_shadow is not None and traj_shadow.enabled and ros_bridge is not None:
                try:
                    traj_shadow.update(velocity_estimates, ros_bridge.get_pose_m(),
                                       odom_age_s=time.monotonic() - ros_bridge._odom_stamp)
                except Exception as e:
                    # never let a logging feature take the telemetry loop down
                    logger.warning(f"Trajectory shadow mode disabled: {e}")
                    traj_shadow.enabled = False

            c3_tracks, c3_stats = c3_live.get_tracks() if c3_live is not None else ([], None)
            lidar_persons, lidar_person_stats = (
                ros_bridge.lidar_person_tracks()
                if LIDAR_PERSONS_ENABLED and ROS2_MODE and ros_bridge is not None else ([], None))
            if person_paths is not None and ros_bridge is not None:
                try:
                    import person_paths as _pp_mod
                    c3_tracks, lidar_persons, velocity_estimates = _pp_mod.annotate_telemetry(
                        person_paths, ros_bridge.get_pose_m(), c3_tracks, lidar_persons,
                        velocity_estimates, c3_active=c3_stats is not None)
                    _pp_now = time.monotonic()
                    if _pp_now - getattr(person_paths, "_logged_at", 0.0) >= 30.0:
                        person_paths._logged_at = _pp_now
                        logger.info("person_paths stats: %s", person_paths.stats)
                        person_paths.stats["ms_max"] = 0.0
                except Exception as e:
                    # display only: never let it take the telemetry loop down
                    logger.warning(f"Person paths disabled: {e}")
                    person_paths = None

            # P3: send camera frame as a binary WebSocket message (raw JPEG, no base64)
            if img_bytes:
                if args.camera_role:
                    img_bytes = b"CAM1" + bytes((CAMERA_ROLES.index(args.camera_role), 1)) + img_bytes
                websockets.broadcast(cam_targets, img_bytes)

            # 7b. Tilt mount — sampled at 50 Hz by _tilt_sampler but, until now,
            #     never sent anywhere.  The GUI had no way to see where the
            #     mount actually was, which is why a mount stuck off-level
            #     could only be diagnosed over SSH.
            with _tilt_lock:
                _ts = dict(_tilt_sample)
            tilt_state = {
                "deg":     round(_ts["deg"], 2),
                "counts":  _ts["counts"],
                "moving":  _ts["moving"],
                "reads":   _ts["reads"],
                "errors":  _ts["errors"],
                # Age of the newest good sample.  A rising age with a static
                # angle is the read_pos desync that has spiked TF by 117deg.
                "age_s":   round(time.monotonic() - _ts["t"], 2) if _ts["t"] else None,
                "scanning": lidar_3d_scan_enabled,
                # True while the sweep is gating /scan away from the CBF.  A
                # frozen obstacle set here is what drove the robot into a wall.
                "scan_gated": _tilt_gate_moving,
            }

            # 8. Fast readout lane (20 Hz): pose, motors, power, detections, depth.
            msg = {
                "type": "readout",
                "depth_image": depth_str,
                "oak_left": oak_left_str,
                "oak_right": oak_right_str,
                "oak_imu": oak_imu,
                "oak_detections": oak_detections,
                "robot_pose": pose,
                "robot_pose_map": (ros_bridge.get_map_pose_cm()
                                   if ros_bridge is not None and hasattr(ros_bridge, "get_map_pose_cm") else None),
                "m1_pos": m1_enc,
                "m2_pos": m2_enc,
                "m3_pos": m3_enc,
                "m4_pos": m4_enc,
                "m1_power": current_left_power,
                "m2_power": current_right_power,
                "m3_power": current_left_power,
                "m4_power": current_right_power,
                "left_power": current_left_power,
                "right_power": current_right_power,
                "detection_enabled": detection_enabled,
                "ros_data": _ros_data_state,
                "stream_profile": stream_profile,
                "is_auto_driving": is_auto_driving,
                "motors_enabled": motors_enabled,
                "cbf": getattr(ros_bridge, 'cbf_info', None) if ros_bridge is not None else None,
                "detections": last_detections,
                "detections_frame": last_detections_frame,
                "velocity_estimates": velocity_estimates,
                "velocity_timing": (dict(velocity_estimator.timing_stats)
                                    if velocity_estimator is not None else {}),
                "c3_tracks": c3_tracks,
                "c3_stats": c3_stats,
                "lidar_persons": lidar_persons,
                "lidar_person_stats": lidar_person_stats,
                "foot_diagnostic": foot_diagnostic.snapshot() if foot_diagnostic is not None else None,
                "battery": {"voltage": batt_v, "amps": est_current, "watts": est_watts},
                "power": {
                    "voltage":     batt_v,
                    "current":     est_current,
                    "power":       est_watts,
                    "battery_pct": batt_pct,
                    # measured=False means current/power are the duty-cycle
                    # guess, not the shunt.  The GUI must not present the two
                    # the same way.
                    "measured":    batt_measured,
                    "minutes_left": batt_minutes,
                },
                "tilt": tilt_state,
                "tof": _tof_state,
            }
            # Durations for encoding/broadcast are reported on the NEXT readout,
            # with their frame_seq, avoiding a second serialization of each frame.
            prepared_ns = time.monotonic_ns()
            msg['telemetry_timing'] = {
                'frame_seq': _loop_i, 'prepare_monotonic_ns': prepared_ns,
                'previous_frame': previous_readout_timing,
            }
            encoded = orjson_dumps(msg)
            encoded_ns = time.monotonic_ns()
            websockets.broadcast(connected_clients, encoded)
            broadcast_ns = time.monotonic_ns()
            previous_readout_timing = dict(frame_seq=_loop_i,
                encode_wall_ms=(encoded_ns-prepared_ns)/1e6,
                broadcast_wall_ms=(broadcast_ns-encoded_ns)/1e6)

            # 9. Slow readout lane (~2 Hz): nav / SLAM / frontier / model / fps / test
            #    status. These are subprocess polls or dict-builds that don't need 20 Hz,
            #    so we compute and broadcast them only every 10th cycle.
            _loop_i += 1
            if _loop_i % 10 == 0:
                nav_status = nav2_client.get_status() if nav2_client else {"state": "UNAVAILABLE"}
                _ab_running = ((_ab_test_proc is not None and _ab_test_proc.poll() is None)
                               or (_test_prep is not None and _test_prep['kind'] == 'ab'))
                nav_health = None
                if ros_bridge is not None and hasattr(ros_bridge, "scan_count"):
                    _now = time.monotonic()
                    _sc, _mc = ros_bridge.scan_count, ros_bridge.map_count
                    if _health_prev is not None and _now > _health_prev[0]:
                        _dt = _now - _health_prev[0]
                        _scan_hz = (_sc - _health_prev[1]) / _dt
                    else:
                        _scan_hz = None
                    _health_prev = (_now, _sc, _mc)
                    _am = ros_bridge.amcl
                    nav_health = {
                        "scan_hz": _scan_hz,
                        "map_updates": _mc,
                        "laser_yaw": ros_bridge.static_yaw("laser_link"),
                        "speed": math.hypot(ros_bridge._twist.get("vx", 0.0), ros_bridge._twist.get("vy", 0.0)),
                        "map_age_s": (_now - ros_bridge.map_rx_t) if ros_bridge.map_rx_t else None,
                        "amcl": ({"age_s": _now - _am["t"], "sxy": _am["sxy"], "syaw": _am["syaw"]}
                                 if _am else None),
                    }
                slow = {
                    "type": "readout_slow",
                    "nav_health": nav_health,
                    "nav_phase": nav_status["state"],
                    "nav": nav_status,
                    "slam_active": _slam_running(),
                    "slam_3d_active": _octomap_proc is not None and _octomap_proc.poll() is None,
                    "frontier": frontier_explorer.status() if frontier_explorer else None,
                    "patrol": marker_patrol.status() if marker_patrol else None,
                    "active_model_name": active_model_name,
                    "active_velocity_model_name": active_velocity_model_name,
                    "p2p_test_running": ((_p2p_proc is not None and _p2p_proc.poll() is None)
                                         or (_test_prep is not None and _test_prep['kind'] == 'p2p')),
                    "ab_test_running": _ab_running,
                    "ab_test_mode": ((_test_prep or {}).get('mode') or _ab_test_mode) if _ab_running else None,
                    "servo_stats": servo_stats if 'servo_stats' in globals() else {"voltage": "--", "state": "Free"},
                    "fps_camera": fps_camera,
                    "fps_detection": fps_detection,
                    # OAK-D stereo/depth capture rate — cheap cached read from the
                    # driver's worker thread (no capture-path impact).
                    "system": _system_snapshot(),
                    "fps_oak_depth": (oak.get_depth_fps()
                                      if (oak is not None and getattr(oak, "available", False))
                                      else 0.0),
                }
                websockets.broadcast(connected_clients, orjson_dumps(slow))

        await asyncio.sleep(0.05)  # 20 FPS cap

def _step_toward(current: float, target: float, accel: float, decel: float) -> float:
    """Advance current toward target by at most accel or decel per step."""
    diff = target - current
    is_decelerating = (target == 0.0) or (abs(target) < abs(current)) or (target * current < 0)
    step = decel if is_decelerating else accel
    if abs(diff) <= step:
        return target
    return current + (step if diff > 0 else -step)


_standalone_test_cache = (False, 0.0)   # (last_result, last_scan_monotonic)
_STANDALONE_TEST_SCAN_INTERVAL = 1.0    # seconds between full /proc scans
_STANDALONE_TESTS = ('ab_comparison_test.py', 'point_to_point_test.py', 'strafe_drift_test.py',
                     'base_speed_test.py', 'footprint_measure.py', 'lidar_yaw_calib.py')
PSUTIL_SCAN_THREAD = os.environ.get('X3_PSUTIL_SCAN_THREAD', '0') == '1'

_standalone_scan_busy = False


def _scan_standalone_tests():
    """Walk /proc for a standalone test driver; runs on a worker thread."""
    global _standalone_test_cache, _standalone_scan_busy
    import psutil
    result = False
    try:
        for proc in psutil.process_iter(['cmdline']):
            cmd = proc.info.get('cmdline')
            if cmd:
                cmd_str = ' '.join(cmd)
                # Standalone drivers that publish /cmd_vel themselves.  The
                # heartbeat below must yield to them or its zero commands (routed
                # through the CBF when motors are enabled) fight every command.
                if any(t in cmd_str for t in _STANDALONE_TESTS):
                    if 'server_x3.py' not in cmd_str:
                        result = True
                        break
    except Exception:
        pass
    _standalone_test_cache = (result, time.monotonic())
    _standalone_scan_busy = False


def _standalone_test_scan_loop():
    """Refresh the process cache on a single daemon thread."""
    while not _shutting_down:
        _scan_standalone_tests()
        time.sleep(_STANDALONE_TEST_SCAN_INTERVAL)


def _is_standalone_test_running() -> bool:
    if PSUTIL_SCAN_THREAD:
        return _standalone_test_cache[0]

    # Scanning every process' cmdline costs 150-200 ms on the Orin (~260 /proc
    # reads). motion_loop calls this at ~30 Hz from the event loop, so the scan
    # runs on a worker thread about once a second and callers get the last
    # result. Doing it inline froze /cmd_vel and /pedestrian_states for ~0.2-0.4 s
    # every second. A test appearing/disappearing within 1 s is harmless.
    global _standalone_scan_busy
    last_result, last_scan = _standalone_test_cache
    if (not _standalone_scan_busy
            and time.monotonic() - last_scan >= _STANDALONE_TEST_SCAN_INTERVAL):
        _standalone_scan_busy = True
        threading.Thread(target=_scan_standalone_tests, name='standalone_scan',
                         daemon=True).start()
    return last_result


async def motion_loop():
    """Dedicated ~30 Hz motion command consumer with velocity ramping (Idea 111).

    Maintains a ramped velocity that smoothly tracks commanded targets.
    - Runs at ~30 Hz (0.033 s sleep) to reduce serial write CPU overhead vs 100 Hz.
    - Continuously publishes cmd_vel as an active keep-alive heartbeat.
    - Safety watchdog: zero targets if input silent for too long.
    """
    global _p2p_proc, _ab_test_proc, motors_enabled
    # Ramp rates per tick at ~30 Hz
    _ACCEL      = 0.5     # m/s  per tick
    _DECEL      = 1.0     # m/s  per tick
    _OACCEL     = 0.8     # rad/s per tick
    _ODECEL     = 1.6     # rad/s per tick

    _target_vx = _target_vy = _target_omega = 0.0
    _ramp_vx   = _ramp_vy   = _ramp_omega   = 0.0

    _last_cmd_time = time.monotonic()
    _watchdog_fired = False

    while True:
        if _shutting_down:
            break
        if motion_queue is None:
            await asyncio.sleep(0.033)
            continue

        # 1. Drain latest command from queue
        cmd = None
        try:
            cmd = motion_queue.get_nowait()
        except asyncio.QueueEmpty:
            pass

        if cmd is not None:
            _target_vx, _target_vy, _target_omega, instant = cmd
            if instant:
                _ramp_vx = _target_vx
                _ramp_vy = _target_vy
                _ramp_omega = _target_omega
            _last_cmd_time = time.monotonic()
            _watchdog_fired = False

        # 2. Watchdog: zero targets if input has been silent too long
        if not is_auto_driving and not _watchdog_fired:
            if time.monotonic() - _last_cmd_time > MOTION_WATCHDOG_TIMEOUT:
                _target_vx = _target_vy = _target_omega = 0.0
                _watchdog_fired = True
                logger.debug("motion_loop: watchdog fired — ramping to stop")

        # 3. Step ramp toward target
        _ramp_vx    = _step_toward(_ramp_vx,    _target_vx,    _ACCEL,  _DECEL)
        _ramp_vy    = _step_toward(_ramp_vy,    _target_vy,    _ACCEL,  _DECEL)
        _ramp_omega = _step_toward(_ramp_omega, _target_omega, _OACCEL, _ODECEL)

        # 4. Continuous active heartbeat to hardware at 30 Hz (only if no test process is running)
        # Idea 111: reduced from 20 Hz (0.05 s) to 30 Hz (0.033 s) — reduces serial write CPU overhead
        # and prevents serial port lock contention without sacrificing control responsiveness.
        test_running = (_p2p_proc is not None and _p2p_proc.poll() is None) or \
                       (_ab_test_proc is not None and _ab_test_proc.poll() is None) or \
                       _is_standalone_test_running()
        # While Nav2 drives a goal it owns /cmd_vel.  Our heartbeat would
        # interleave zeros (and CBF repulsion pulses) with its commands: measured
        # 2026-10-21, ~half the messages reaching the driver were ours and the
        # wheels covered ~25% of the commanded speed.  A manual command, or the
        # ramp still decaying, keeps the heartbeat so teleop and stops are unchanged.
        nav_owns_cmd_vel = _heartbeat_yields(
            nav2_client is not None and nav2_client.is_driving(),
            time.monotonic() - getattr(drive, '_gate_last_cmd', float('-inf')),
            _target_vx == _target_vy == _target_omega == 0.0
            and _ramp_vx == _ramp_vy == _ramp_omega == 0.0)
        if drive and not _shutting_down:
            try:
                if _motion_inhibited():
                    _target_vx = _target_vy = _target_omega = 0.0
                    _ramp_vx = _ramp_vy = _ramp_omega = 0.0
                    _publish_motion_stop()
                elif not test_running and not nav_owns_cmd_vel:
                    drive.move(_ramp_vx, _ramp_vy, _ramp_omega)
            except Exception as e:
                # During shutdown the rclpy context may already be torn down;
                # publishing then raises RCLError. Never let that propagate — an
                # unhandled error here aborts the process before cleanup() can kill
                # the ROS2 bringup stack, orphaning Mcnamu/base_node on the serial.
                if _shutting_down:
                    break
                logger.warning(f"motion_loop: drive.move failed: {e}")

        await asyncio.sleep(0.033)  # ~30 Hz (Idea 111)


async def robot_gamepad_loop():
    """20 Hz: drive from a gamepad receiver plugged into the robot (robot_gamepad.py).

    Commands take the same path as the browser gamepad's set_move, so the CBF, the
    Movement lock and the motion watchdog all still apply.
    """
    global current_left_power, current_right_power
    from robot_gamepad import RobotGamepad, d_mode_receiver_present
    pad = RobotGamepad()
    status, next_status_t = None, 0.0
    while not _shutting_down:
        try:
            actions, cmd = pad.poll()
            if time.monotonic() >= next_status_t:
                # 1 Hz: after a switch to D the receiver takes a moment to reappear.
                next_status_t = time.monotonic() + 1.0
                new_status = ("connected on the robot: hold LB to drive, A stops, START enables"
                              if pad.connected else
                              "the pad's switch is on D; move it to X" if d_mode_receiver_present()
                              else "no gamepad on the robot")
                if new_status != status:
                    status = new_status
                    logger.info("[gamepad] %s", status)
            for action in actions:
                if action == "stop":
                    logger.info("[gamepad] stop")
                    _stop_all_motion()
                    ok = True
                else:
                    ok = _resume_motion()
                    logger.info("[gamepad] enable movement: %s",
                                "ok" if ok else "refused, motion still stopping")
                if ok:
                    await _broadcast_json({
                        "type": "movement_state", "enabled": motors_enabled, "success": True,
                    })
            if cmd is not None and motors_enabled and not is_auto_driving:
                vx, vy, omega = cmd
                current_left_power = max(-1.0, min(1.0, vx - omega))
                current_right_power = max(-1.0, min(1.0, vx + omega))
                _enqueue_motion(vx, vy, omega, instant=True)
        except Exception:   # keep the A button alive
            logger.exception("[gamepad] loop error")
        await asyncio.sleep(0.05)
    pad.close()


def _load_tof_floor_baseline():
    try:
        with open(TOF_FLOOR_BASELINE_PATH) as f:
            rec = json.load(f)
        depth = np.array([np.nan if v is None else v for v in rec['depth_mm']],
                         dtype=np.float64)
        logger.info(f"ToF floor baseline {os.path.basename(TOF_FLOOR_BASELINE_PATH)}: "
                    f"{int(np.isfinite(depth).sum())}/64 lower zones, recorded "
                    f"{rec.get('recorded')}")
        return depth
    except FileNotFoundError:
        logger.warning(f"No ToF floor baseline at {TOF_FLOOR_BASELINE_PATH} (run "
                       f"src/tools/calibration/tof_floor_baseline.py); the lower array falls back to "
                       f"its height test only")
    except Exception as e:
        logger.error(f"ToF floor baseline unreadable: {e}")
    return None


_tof_floor_depth = _load_tof_floor_baseline()


def _tof_floor_deficit(dist, status):
    """Per-zone mask: lower-array zones reading well short of bare floor."""
    if _tof_floor_depth is None:
        return None
    ok = np.isin(status, (5, 9)) & np.isfinite(_tof_floor_depth)
    if not ok.any():
        return None
    deficit = _tof_floor_depth - np.asarray(dist, dtype=np.float64)
    if abs(float(np.median(deficit[ok]))) > TOF_FLOOR_TILT_MM:
        return None                      # whole view shifted: chassis tilt
    return ok & (deficit > TOF_FLOOR_DEFICIT_MM)


def _publish_tof_observation(observation):
    if ros_bridge is not None:
        ros_bridge.publish_tof_observation(observation)


def _publish_tof_cloud(name, seq, dist, status):
    """Reader-thread callback: every Teensy frame -> /tof/<name>/points.

    Runs off the event loop on purpose.  Publishing from tof_loop measured
    6.5 Hz with 0.5 s gaps, because the loop only got scheduled every ~100 ms.
    """
    if ros_bridge is None or tof_array is None:   # first frames can beat the assignment
        return
    pts, zone_mask = frame_to_points(dist, status, resolution=8,
                                     max_range_m=tof_array.max_range_m)
    ros_bridge.publish_tof_cloud(name, pts)
    zones = np.flatnonzero(zone_mask)
    extra = None
    if name == 'lower':
        # Zone indices are the Teensy's order; frame_to_points' reorder is the
        # identity (orientation verified 2026-09-22), so they line up.
        short = _tof_floor_deficit(dist, status)
        if short is not None:
            extra = short[zones]
    keep = ros_bridge.set_tof_obstacles(name, pts, zones, extra)
    if keep is not None:
        ros_bridge.publish_tof_cloud(name, pts[keep], kind='obstacles')


async def tof_loop():
    """Turn the Teensy reader's newest frames into the cached readout dict.

    The serial read lives in TeensyToFArrays' own thread, so this only does
    numpy on 64 zones and never blocks the event loop. Polls at 50 Hz, above
    the 15 Hz sensor rate, and rebuilds a sensor's entry only on a new seq.
    """
    global _tof_state
    if tof_array is None:
        return
    last_seq = {}
    state = {name: None for name in TeensyToFArrays.SENSORS}
    while not _shutting_down:
        try:
            for name in TeensyToFArrays.SENSORS:
                f = tof_array.latest(name)
                if f is None:
                    continue
                seq, dist, status, age = f
                stale = age > 1.0
                if seq == last_seq.get(name) and (state[name] or {}).get('stale') == stale:
                    continue
                last_seq[name] = seq
                keep = tof_valid_mask(dist, status, 8,
                                      max_range_m=tof_array.max_range_m)
                k = np.asarray(keep, dtype=bool).ravel()
                d = np.asarray(dist, dtype=np.int32).ravel()
                state[name] = {
                    "seq": seq,
                    "n": 8,
                    "dist": d.tolist(),
                    "keep": k.tolist(),
                    "status": status.ravel().tolist(),
                    "valid": int(k.sum()),
                    "min": int(d[k].min()) if k.any() else 0,
                    "max": int(d[k].max()) if k.any() else 0,
                    "max_range_mm": int(tof_array.max_range_m * 1000),
                    # Teensy unplugged or sensor dropped out: keep the last
                    # grid but let the GUI say it is frozen.
                    "stale": stale,
                }
            _tof_state = dict(state)
        except Exception as e:
            logger.error(f"tof_loop error: {e}")
            await asyncio.sleep(0.5)
        await asyncio.sleep(0.02)


OLED_GUARD = os.environ.get('X3_OLED_GUARD', '0') == '1'


async def oled_loop():
    """Refresh OLED with WiFi SSID and IP every 5 seconds."""
    while True:
        if _shutting_down:
            break
        try:
            if oled and (not OLED_GUARD or oled.has_device):
                if OLED_GUARD:
                    ssid, ip = await asyncio.to_thread(lambda: (_get_ssid(), _get_ip()))
                else:
                    ssid, ip = _get_ssid(), _get_ip()
                clients = len(connected_clients)
                oled.show([
                    f"WiFi:{ssid[:16]}",
                    f"IP:{ip}",
                    f"WS:{WS_PORT} C:{clients}",
                ])
        except Exception as e:
            logger.warning(f"OLED update error: {e}")
        await asyncio.sleep(5)


async def map_push_loop():
    """Push SLAM OccupancyGrid to all connected clients at ~1 Hz when SLAM is active.

    Sends a MAPU binary frame whenever the grid has been updated since the last push,
    giving real-time map updates regardless of foxglove_bridge QoS configuration.
    """
    _last_grid_id = None
    while True:
        if _shutting_down:
            break
        await asyncio.sleep(1.0)
        if not connected_clients or ros_bridge is None:
            continue
        if not _slam_running():
            continue
        grid = ros_bridge.get_occupancy_grid()
        if grid is None:
            continue
        # Use grid dimensions + data length as a cheap change fingerprint
        grid_id = (grid["width"], grid["height"], len(grid["data"]))
        if grid_id == _last_grid_id:
            continue
        _last_grid_id = grid_id
        frame_bytes = _encode_mapu(grid)
        if frame_bytes:
            websockets.broadcast(connected_clients, frame_bytes)


def _start_http_server():
    """Serve src/web/ over HTTP so Web Workers can load via http:// instead of file://."""
    web_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'web')

    class NoCacheHandler(http.server.SimpleHTTPRequestHandler):
        def end_headers(self):
            self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
            self.send_header("Pragma", "no-cache")
            self.send_header("Expires", "0")
            super().end_headers()

        def log_message(self, fmt, *args):  # noqa: suppress per-request noise
            super().log_message(fmt, *args)

    handler = functools.partial(NoCacheHandler, directory=web_dir)
    httpd = http.server.ThreadingHTTPServer(('0.0.0.0', HTTP_PORT), handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    logger.info(f"GUI available at http://0.0.0.0:{HTTP_PORT}/GUI.html")


def _move_locked(servo, servo_id, counts, profile_v):
    """servo.move under _servo_lock (the sampler is reading on the same bus)."""
    with _servo_lock:
        servo.move(servo_id, counts, profile_v)


def _tilt_target_moving(target, position, hardware_moving, elapsed, continuous, tolerance):
    """Continuous mode does not poll Moving; finish only near the encoder target."""
    if target is None:
        return False
    return elapsed < LIDAR_SWEEP_SETTLE_S or (
        abs(position - target) > tolerance if continuous else hardware_moving)


def _tilt_sampler(servo, servo_id, counts_to_deg, rate_hz=TILT_SAMPLE_HZ):
    """Poll the tilt servo at a fixed period and publish the angle.

    Runs in its own thread so its cadence does not depend on the asyncio loop
    getting round to it.  It is the ONLY reader of the servo; lidar_scan_loop
    consumes the snapshot and issues goal writes under the same _servo_lock.

    Publishes both /lidar_tilt/joint_states (the /scan safety gate's source)
    and /joint_states (robot_state_publisher, replacing the
    joint_state_publisher relay -- see ROS2Bridge.full_joint_pub).
    """
    global _tilt_gate_moving
    from sensor_msgs.msg import JointState
    from rclpy.duration import Duration

    period = 1.0 / max(1.0, rate_hz)
    next_t = time.monotonic()
    warned = False
    # Loop-period histogram.  The whole point of this thread is REGULARITY --
    # a high mean rate with a long tail is still useless to deskew, which
    # interpolates across whatever the worst gap happens to be.  Logging the
    # tail makes GIL stalls visible instead of leaving them as a mystery in
    # somebody's rate measurement later.
    stat_t = time.monotonic()
    periods = []
    last_pub = None
    read_ms_sum = 0.0
    read_n = 0
    # Wheel joints are declared so this message is a drop-in for what
    # joint_state_publisher used to emit; nothing drives them, exactly as
    # before.  lidar_tilt_joint MUST be last so the slices below line up.
    names = ['front_right_joint', 'front_left_joint',
             'back_right_joint', 'back_left_joint', 'lidar_tilt_joint']

    while not _shutting_down:
        next_t += period
        try:
            with _servo_lock:
                # Anchor the measurement to ROS time BEFORE the position read.
                # Stamping at publication includes read_moving, lock contention
                # and scheduling delays, which become false motion in deskew.
                ros_read_start = (ros_bridge._node.get_clock().now()
                                  if ros_bridge is not None else None)
                t0 = time.monotonic()
                pos = servo.read_pos(servo_id)
                t1 = time.monotonic()
                # Only pay for the second round trip when the state machine is
                # actually waiting on it.
                moving = servo.read_moving(servo_id) if _tilt_need_moving else False
            # Midpoint of the round trip, not the moment we finished parsing:
            # at 1.49 ms and 45 deg/s the difference is only 0.03 deg, but it
            # costs nothing and it is the defensible instant.
            t_meas = 0.5 * (t0 + t1)
            read_ms_sum += (t1 - t0)
            read_n += 1
            warned = False
        except Exception as e:
            with _tilt_lock:
                _tilt_sample["errors"] += 1
                errs = _tilt_sample["errors"]
            if not warned:
                warned = True
                logger.warning("tilt sampler: servo read failed (%d total): %s",
                               errs, e)
            # Do NOT publish on failure.  A silent tilt source makes
            # lidar_3d_processor_node LATCH the last known angle, which is the
            # safe behaviour; publishing a stale or zero angle would tell it
            # the mount is level when it may be pitched over.
            time.sleep(max(0.005, next_t - time.monotonic()))
            continue

        deg = counts_to_deg(pos)
        with _tilt_lock:
            _tilt_sample.update(counts=pos, deg=deg, moving=bool(moving),
                                t=t_meas)
            _tilt_sample["reads"] += 1

        if (ros_read_start is not None and ros_bridge is not None
                and hasattr(ros_bridge, 'joint_pub')):
            try:
                stamp = (ros_read_start + Duration(
                    nanoseconds=round((t1 - t0) * 0.5e9))).to_msg()
                tilt_rad = math.radians(deg)
                gate = 1.0 if _tilt_gate_moving else 0.0

                # The mount's own topic: tilt only, so nothing here can ever be
                # mistaken for a level reading of a joint we did not measure.
                m = JointState()
                m.header.stamp = stamp
                m.name = ['lidar_tilt_joint']
                m.position = [tilt_rad]
                m.velocity = [gate]
                ros_bridge.joint_pub.publish(m)

                # The merged topic robot_state_publisher listens to.
                f = JointState()
                f.header.stamp = stamp
                f.name = names
                f.position = [0.0, 0.0, 0.0, 0.0, tilt_rad]
                f.velocity = [0.0, 0.0, 0.0, 0.0, gate]
                ros_bridge.full_joint_pub.publish(f)
            except Exception as e:
                logger.debug("tilt sampler publish failed: %s", e)

        now_p = time.monotonic()
        if last_pub is not None:
            periods.append((now_p - last_pub) * 1e3)
        last_pub = now_p
        if now_p - stat_t >= 60.0 and periods:
            periods.sort()
            n = len(periods)
            logger.info(
                "tilt sampler: %.1f Hz over %.0f s (target %.0f) | period ms "
                "p50 %.1f p95 %.1f p99 %.1f max %.1f | read %.2f ms | "
                "%d errors",
                n / (now_p - stat_t), now_p - stat_t, rate_hz,
                periods[n // 2], periods[int(n * 0.95)], periods[int(n * 0.99)],
                periods[-1], read_ms_sum / max(1, read_n) * 1e3,
                _tilt_sample["errors"])
            stat_t, periods = now_p, []
            read_ms_sum = read_n = 0

        slack = next_t - time.monotonic()
        if slack > 0:
            time.sleep(slack)
        else:
            # Fell behind (a long GIL hold, or the bus stalled).  Re-base rather
            # than trying to catch up, which would burst reads back to back.
            next_t = time.monotonic()

    logger.info("tilt sampler: stopped after %d reads, %d errors",
                _tilt_sample["reads"], _tilt_sample["errors"])


async def lidar_scan_loop():
    """Drive the Dynamixel XL430 tilt mount and publish lidar_tilt_joint.

    Step-and-stare, not a continuous nod.  A continuous sweep moves the mount
    while the lidar is mid-revolution: at 30 deg/s and 8 Hz the scan plane
    pitches 3.75 deg within one revolution, smearing every return by ~20 cm at
    3 m.  Holding still for each step instead means every ray in a dwell shares
    one exact transform, so no deskewing or continuous-time trajectory is
    needed -- and the mount's own encoder, not wheel odometry, supplies the
    geometry.

    Publishes /lidar_tilt/joint_states at 10 Hz with velocity used as a
    "still moving" flag (0 = holding, 1 = travelling) so lidar_3d_processor_node
    can discard the moving part of each step.
    """
    if 'XL430' not in globals():
        return
    # The tilt mount was removed for the Livox (2026-10-29).  A missing port
    # raised SerialException, which killed main() and crash-looped the server.
    if not os.path.exists('/dev/openrb150'):
        logger.info("lidar_scan_loop: /dev/openrb150 absent, tilt sweep disabled")
        return

    try:
        servo = XL430('/dev/openrb150')
    except Exception as e:
        logger.warning("lidar_scan_loop: No Dynamixel servo found on "
                       "/dev/openrb150: %s", e)
        return

    counts_per_deg = COUNTS_PER_DEG
    servo_id = 1
    horiz = 2048
    direction = None
    limits = (0, 4095)
    # The XL430 settles 7-11 counts short of any goal (gearbox backlash,
    # measured 2026-08-28 -- Position I Gain does nothing).  A 3-count level
    # check therefore fired on every single startup and re-homed to the same
    # off-by-10 spot.  Take the band from the calibration file.
    home_tol = 12
    try:
        calib_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'config', 'lidar_tilt_calibration_dynamixel.json')
        with open(calib_path) as f:
            calib = json.load(f)
        horiz = int(calib["horizontal_counts"])
        servo_id = int(calib.get("servo_id", 1))
        home_tol = max(3, int(calib.get("tolerance_counts", home_tol)))
        direction = calib.get("tilt_direction")
        lim = (calib.get("servo_state_at_calibration") or {}).get("position_limit_counts")
        if lim and len(lim) == 2:
            limits = (int(lim[0]), int(lim[1]))
    except Exception as e:
        logger.warning(f"lidar_scan_loop: Could not load calibration: {e}")

    try:
        if servo.ping(servo_id) is None:
            logger.warning("lidar_scan_loop: Dynamixel id %d did not answer on "
                           "/dev/openrb150", servo_id)
            servo.close()
            return
        # Position mode is an EEPROM setting and can only be changed with
        # torque disabled. Reassert it here so the GUI never inherits a mode
        # left behind by a commissioning/test utility.
        if servo.is_loaded(servo_id):
            servo.set_load(servo_id, False)
        servo.set_operating_mode(servo_id, OPERATING_MODE_POSITION)
        # Profile acceleration is persistent RAM state.  Without setting it,
        # sweep feel depends on whichever commissioning tool ran last; that
        # made nominally identical 30 deg/s sweeps alternately sluggish or
        # abrupt.  Reassert a moderate ramp on every server start.
        servo.set_profile_acceleration(servo_id, LIDAR_SWEEP_ACCELERATION)
        limits = tuple(int(v) for v in servo.read_position_limits(servo_id))
    except DynamixelError as e:
        logger.warning("lidar_scan_loop: Dynamixel initialization failed: %s", e)
        servo.close()
        return

    if direction not in (1, -1):
        # The URDF's lidar_tilt_joint is positive nose-DOWN.  Which way the
        # servo counts run has never been watched, so this is a guess: a wrong
        # one MIRRORS the 3D cloud about the horizontal plane.  It does not
        # affect the /scan safety gate, which only looks at |angle|.
        logger.warning("lidar_scan_loop: tilt_direction unverified in the "
                       "calibration file; assuming +1 (more counts = nose "
                       "down). A wrong sign mirrors the 3D map vertically.")
        direction = 1

    def deg_to_counts(deg):
        return int(round(horiz + deg * counts_per_deg * direction))

    def counts_to_deg(counts):
        return (counts - horiz) * direction / counts_per_deg

    # Sweep symmetrically about the CALIBRATED horizontal, then clamp to what
    # the servo can actually reach.  The previous version re-centred on
    # wherever the mount happened to be sitting, which with a level mount near
    # the bottom of its travel silently threw away the entire downward half.
    lo_counts = max(limits[0], deg_to_counts(-LIDAR_SWEEP_DEG))
    hi_counts = min(limits[1], deg_to_counts(LIDAR_SWEEP_DEG))
    if lo_counts > hi_counts:
        lo_counts, hi_counts = hi_counts, lo_counts
    lo_deg, hi_deg = sorted((counts_to_deg(lo_counts), counts_to_deg(hi_counts)))
    step_counts = max(1, int(round(LIDAR_SWEEP_STEP_DEG * counts_per_deg)))
    n_steps = max(1, int((hi_counts - lo_counts) / step_counts) + 1)
    logger.info(
        "lidar_scan_loop: sweep %.1f..%.1f deg (%d..%d counts, level=%d), "
        "%d steps of %.2f deg, ~%.0f s per sweep"
        % (lo_deg, hi_deg, lo_counts, hi_counts, horiz, n_steps,
           step_counts / counts_per_deg,
           n_steps * (LIDAR_SWEEP_SETTLE_S + LIDAR_SWEEP_DWELL_S)))
    if abs(hi_deg - lo_deg) < LIDAR_SWEEP_DEG:
        logger.warning(
            "lidar_scan_loop: the servo's angle limits %s clip the requested "
            "+/-%.0f deg sweep down to %.1f..%.1f deg. Vertical coverage is "
            "asymmetric; re-seat the mount or re-run --calibrate.",
            limits, LIDAR_SWEEP_DEG, lo_deg, hi_deg)

    # Home on startup. x3_dynamixel_tilt_home.service only runs at boot, and the loop
    # below only returns the mount to level if THIS process was the one
    # sweeping, so a restart while tilted leaves it parked off-level forever --
    # and a tilted mount gates /scan off indefinitely, blinding slam_toolbox
    # and AMCL.  Seen live 2026-08-23: restarted mid-sweep, mount sat at
    # 12.9 deg with /scan dark until homed by hand.
    try:
        pos0 = await asyncio.to_thread(servo.read_pos, servo_id)
        if pos0 is not None and abs(pos0 - horiz) > home_tol:
            logger.warning(
                "lidar_scan_loop: mount is at %d counts (%.1f deg off level) at "
                "startup -- homing to %d so /scan is not left gated off.",
                pos0, (pos0 - horiz) / counts_per_deg, horiz)
            await asyncio.to_thread(servo.set_load, servo_id, True)
            await asyncio.to_thread(servo.move, servo_id, horiz,
                                    deg_s_to_profile_velocity(LIDAR_SWEEP_SPEED_DEG_S))
            await asyncio.to_thread(servo.wait_until_settled, servo_id, 5.0)
            pos1 = await asyncio.to_thread(servo.read_pos, servo_id)
            logger.info("lidar_scan_loop: homed, mount now at %s counts", pos1)
    except Exception as e:
        logger.warning("lidar_scan_loop: startup homing failed: %s", e)

    global lidar_3d_scan_enabled
    global servo_stats
    global _tilt_need_moving, _tilt_gate_moving

    # Hand the read path to its own thread from here on.  Everything above ran
    # before the sampler existed, so it could touch the bus freely; below this
    # line every servo access must hold _servo_lock.
    threading.Thread(target=_tilt_sampler, name='tilt_sampler',
                     args=(servo, servo_id, counts_to_deg),
                     daemon=True).start()
    logger.info("lidar_scan_loop: tilt sampler started at %.0f Hz "
                "(publishing /lidar_tilt/joint_states AND /joint_states)",
                TILT_SAMPLE_HZ)

    scanning = False
    active_mode = lidar_sweep_mode
    target_counts = None
    settled_at = 0.0
    target_commanded_at = 0.0
    target_was_moving = False
    step_idx = 0
    sweep_dir = 1          # +1 climbing toward hi_counts, -1 coming back down
    last_vin_check = 0.0

    while True:
        if _shutting_down:
            break

        try:
            # The sampler thread owns the read path now; this loop consumes its
            # snapshot instead of racing it for the bus.
            with _tilt_lock:
                pos = _tilt_sample["counts"]
                hardware_moving = _tilt_sample["moving"]

            now = time.monotonic()
            if now - last_vin_check > 5.0:
                try:
                    def _read_vin():
                        with _servo_lock:
                            return servo.read_vin(servo_id)
                    vin = await asyncio.to_thread(_read_vin)
                    servo_stats["voltage"] = "%.2f V" % vin if vin else "--"
                except Exception:
                    servo_stats["voltage"] = "--"
                last_vin_check = now

            if pos is not None:
                # The XL430's Moving flag asserts a few milliseconds after a
                # goal write. Keep a short grace period so an immediate false
                # reading cannot make us skip straight to the next waypoint.
                moving = _tilt_target_moving(
                    target_counts, pos, hardware_moving,
                    now - target_commanded_at, active_mode == "continuous", home_tol)
                if hardware_moving:
                    target_was_moving = True
                if (target_counts is not None and not moving and
                        (target_was_moving or now - target_commanded_at >=
                         LIDAR_SWEEP_SETTLE_S)):
                    if settled_at < target_commanded_at:
                        settled_at = now
                servo_stats["state"] = "Busy" if moving else "Free"

                # Tell the sampler what to publish and what to spend a second
                # round trip on.  The Moving flag is only consulted by the
                # step-and-stare settle logic, so it is only worth reading
                # while a goal is outstanding in step mode.
                _tilt_need_moving = (target_counts is not None and
                                     active_mode != "continuous")
                # Continuous sweeps never advertise a horizontal parked scan,
                # including at reversals. The 3D deskew gate is independent.
                _tilt_gate_moving = moving or (scanning and active_mode == "continuous")

                # Abort arm of the interlock: a goal can arrive from RViz,
                # the CLI, or navigation_fsm without ever passing through the
                # websocket handler, so the running sweep has to watch for it
                # too and get the scan plane back to level.
                if scanning and _sweep_started_at and (
                        now - _sweep_started_at > LIDAR_SWEEP_MAX_S):
                    logger.warning(
                        "lidar_scan_loop: sweep hit the %.0f s cap — stopping. "
                        "A full pass is ~43 s, so this means the disable was "
                        "lost or the client vanished.", LIDAR_SWEEP_MAX_S)
                    lidar_3d_scan_enabled = False
                if scanning:
                    conflict = _tilt_nav_conflict()
                    if conflict:
                        logger.warning(
                            "lidar_scan_loop: ABORTING sweep -- %s. Returning "
                            "the mount to level so /scan resumes.", conflict)
                        lidar_3d_scan_enabled = False

                if lidar_3d_scan_enabled:
                    if not scanning:
                        # Enable torque and prove the XL430 accepted it before
                        # starting a sweep; reads still work when torque is off,
                        # while goal-position writes produce no movement.
                        try:
                            def _vin_temp():
                                with _servo_lock:
                                    return (servo.read_vin(servo_id),
                                            servo.read_temp(servo_id))
                            vin, temp = await asyncio.to_thread(_vin_temp)
                        except Exception:
                            vin, temp = None, None
                        def _enable_torque():
                            with _servo_lock:
                                servo.set_load(servo_id, True)
                        await asyncio.to_thread(_enable_torque)
                        await asyncio.sleep(0.05)
                        try:
                            def _is_loaded():
                                with _servo_lock:
                                    return servo.is_loaded(servo_id)
                            loaded = await asyncio.to_thread(_is_loaded)
                        except Exception:
                            loaded = None
                        if loaded is False:
                            logger.error(
                                "lidar_scan_loop: servo refuses torque "
                                "(vin=%s V, temp=%s C). Check the Dynamixel "
                                "power supply and hardware-error status. "
                                "Sweep aborted.",
                                "%.2f" % vin if vin else "?", temp)
                            lidar_3d_scan_enabled = False
                            continue
                        if vin is not None and vin < 9.0:
                            logger.warning(
                                "lidar_scan_loop: servo vin=%.2f V is below "
                                "the XL430's 9.0 V rated minimum -- it may "
                                "stall or fault mid-sweep.", vin)
                        logger.info("lidar_scan_loop: sweep starting "
                                    "(vin=%s V, temp=%s C, torque on)",
                                    "%.2f" % vin if vin else "?", temp)
                        scanning = True
                        step_idx = 0
                        sweep_dir = 1
                        target_counts = None
                        active_mode = lidar_sweep_mode
                        logger.info("lidar_scan_loop: style=%s at %.1f deg/s",
                                    active_mode, lidar_sweep_speed_deg_s)
                        # The start handler has already configured the processor
                        # before enabling this sweep. No background mode fallback.
                    if active_mode != lidar_sweep_mode:
                        # Switched mid-sweep from the GUI.  Re-plan from the
                        # next waypoint rather than finishing the old style's
                        # pass, so an A/B comparison starts immediately.
                        active_mode = lidar_sweep_mode
                        target_counts = None
                        step_idx = 0
                        sweep_dir = 1
                        logger.info("lidar_scan_loop: sweep style switched to "
                                    "%s at %.1f deg/s mid-pass",
                                    active_mode, lidar_sweep_speed_deg_s)
                    profile_v = deg_s_to_profile_velocity(lidar_sweep_speed_deg_s)
                    if active_mode == "continuous":
                        # No dwell and no stations: run limit to limit and
                        # turn around on arrival.  Every scan captured in
                        # between straddles speed*0.156 deg of pitch, and the
                        # processor is told (or made) to keep it anyway.
                        if target_counts is None or (not moving and settled_at):
                            target_counts = hi_counts if sweep_dir > 0 else lo_counts
                            await asyncio.to_thread(
                                _move_locked, servo, servo_id, target_counts,
                                profile_v)
                            target_commanded_at = now
                            target_was_moving = False
                            settled_at = 0.0
                            sweep_dir = -sweep_dir
                    elif target_counts is None or (not moving and now >= settled_at + LIDAR_SWEEP_DWELL_S):
                        target_counts = min(hi_counts,
                                            lo_counts + step_idx * step_counts)
                        await asyncio.to_thread(
                            _move_locked, servo, servo_id, target_counts,
                            profile_v)
                        target_commanded_at = now
                        target_was_moving = False
                        settled_at = 0.0
                        # Ping-pong between the limits.  Resetting step_idx to
                        # zero here creates one uninterrupted 90 deg flyback,
                        # defeating the station timing and looking like a
                        # backwards jerk at the end of every pass.
                        step_idx += sweep_dir
                        if step_idx >= n_steps:
                            sweep_dir = -1
                            step_idx = max(0, n_steps - 2)
                        elif step_idx < 0:
                            sweep_dir = 1
                            step_idx = min(n_steps - 1, 1)
                elif scanning:
                    scanning = False
                    target_counts = horiz
                    await asyncio.to_thread(
                        _move_locked, servo, servo_id, horiz,
                        deg_s_to_profile_velocity(LIDAR_SWEEP_SPEED_DEG_S))
                    target_commanded_at = time.monotonic()
                    target_was_moving = False
                    settled_at = 0.0
                    logger.info("lidar_scan_loop: sweep stopped, returning to level")
        except Exception as e:
            logger.debug(f"lidar_scan_loop error: {e}")

        await asyncio.sleep(0.1)

async def main():
    global motion_queue, _main_loop
    _main_loop = asyncio.get_running_loop()
    if PSUTIL_SCAN_THREAD:
        threading.Thread(target=_standalone_test_scan_loop, name='standalone_scan',
                         daemon=True).start()
    _start_http_server()
    initialize_hardware()
    motion_queue = asyncio.Queue(maxsize=2)

    threading.Thread(target=_system_sampler, name='system_sampler',
                     daemon=True).start()
    import loop_stall_probe
    _stall_beat = asyncio.ensure_future(loop_stall_probe.start(threading.get_ident()))
    _data_watch = asyncio.ensure_future(ros_data_watchdog_loop())
    _seed_loop = asyncio.ensure_future(c3_seed_loop()) if LIDAR_PERSONS_ENABLED else None
    _side_loop = asyncio.ensure_future(side_person_loop()) if SIDE_PERSONS else None
    _pad_loop = (asyncio.ensure_future(robot_gamepad_loop())
                 if ROS2_MODE and os.environ.get('X3_GAMEPAD', '1') != '0' else None)
    try:
        _start_camera_recorder()
    except Exception as e:
        logger.error("Camera recorder unavailable: %s", e)

    # Graceful shutdown: on SIGINT/SIGTERM (e.g. `systemctl restart`) set the flag so
    # the async loops exit, gather() returns, and the finally-block cleanup() runs —
    # sending a motor stop and cleanly killing the ROS2 bringup. Without this the loops
    # spin forever and systemd escalates to SIGKILL (no graceful cleanup).
    def _exit_watchdog(grace_s=12.0):
        # During a system poweroff the graceful cleanup never finished (camera thread
        # still logging 86 s after SIGTERM), which held the whole shutdown on
        # x3_server's 90 s stop timeout. Give cleanup a grace period, then log where
        # every thread is stuck and exit hard so the poweroff can continue.
        time.sleep(grace_s)
        logger.error("Cleanup still running %.0f s after SIGTERM; dumping threads and exiting", grace_s)
        try:
            import faulthandler
            faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
            sys.stderr.flush()
        except Exception:  # noqa: BLE001
            pass
        os._exit(0)

    def _on_shutdown_signal():
        global _shutting_down
        if not _shutting_down:
            logger.info("Shutdown signal received — stopping loops for graceful cleanup")
            threading.Thread(target=_exit_watchdog, name="exit-watchdog", daemon=True).start()
        _shutting_down = True
    _loop = asyncio.get_running_loop()
    for _s in (signal.SIGINT, signal.SIGTERM):
        try:
            _loop.add_signal_handler(_s, _on_shutdown_signal)
        except (NotImplementedError, RuntimeError):
            pass  # platform without signal-handler support

    # Disable websockets deflate compression to avoid blocking main thread zlib operations (Idea 117)
    # close_timeout: on exit the server waits for every browser to answer the close
    # handshake. During a poweroff Tailscale is already down, so nobody answers; keep
    # that wait short (the exit watchdog is the backstop).
    async with websockets.serve(handle_client, "0.0.0.0", WS_PORT, compression=None,
                                close_timeout=2):
        logger.info(f"Server started on ws://0.0.0.0:{WS_PORT}")
        loops = {name: asyncio.create_task(coro, name=name) for name, coro in (
            ("broadcast_loop", broadcast_loop()), ("oak_camera_feed_loop", oak_camera_feed_loop()),
            ("motion_loop", motion_loop()), ("oled_loop", oled_loop()), ("map_push_loop", map_push_loop()),
            ("lidar_scan_loop", lidar_scan_loop()), ("tof_loop", tof_loop()), ("log_push_loop", log_push_loop()))}
        pending = set(loops.values())
        while pending:
            done, pending = await asyncio.wait(pending, timeout=1.0)
            for t in done:
                if not t.cancelled() and t.exception() is not None:
                    raise t.exception()
            if _shutting_down and pending:
                break
        if pending:
            # Loops get 3 s after SIGTERM to notice the flag. During a poweroff one of
            # them sat on an await forever (network already down), so log where each
            # straggler is parked, then cancel it.
            _, pending = await asyncio.wait(pending, timeout=3.0)
            for t in pending:
                stack = "".join(f"\n    {fr.f_code.co_filename}:{fr.f_lineno} in {fr.f_code.co_name}"
                                for fr in t.get_stack())
                logger.warning("Loop %s still running 3 s after SIGTERM; cancelling. Parked at:%s",
                               t.get_name(), stack)
                t.cancel()
            if pending:
                await asyncio.wait(pending, timeout=2.0)
        logger.info("Loops stopped; closing client connections")
    logger.info("WebSocket server closed")

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
    finally:
        cleanup()
