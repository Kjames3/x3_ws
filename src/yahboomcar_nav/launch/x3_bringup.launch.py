"""
x3_bringup.launch.py
--------------------
Hardware-only bringup for the Yahboom ROSMASTER X3.
Starts all physical drivers and state estimation WITHOUT SLAM Toolbox.

Starts:
  - robot_state_publisher      (URDF → TF static frames + /robot_description)
  - (joint_state_publisher removed — server_x3.py publishes /joint_states directly)
  - Mcnamu_driver_X3           (cmd_vel → Rosmaster hardware, publishes vel_raw / imu)
  - base_node_X3               (vel_raw → /odom_raw, dead-reckoning odometry)
  - imu_filter_madgwick_node   (imu/data_raw → imu/data)
  - ekf_filter_node            (odom_raw + imu/data → /odom, odom→base_footprint TF)
  - ydlidar_ros2_driver_node   (/scan laser scan)
  - orbbec_depth_node          (/camera/depth/image_raw + /camera/depth/camera_info)

NOTE: orbbec_depth_node opens the Orbbec Astra via OpenNI2 directly.
      Do NOT run this alongside server_x3.py — both cannot hold the device at once.

Verify all sensors after launch:
  ros2 topic hz /scan                    # ~8 Hz
  ros2 topic hz /camera/depth/image_raw  # ~30 Hz
  ros2 topic hz /odom                    # ~50 Hz
"""

import os
from ament_index_python.packages import get_package_share_directory, PackageNotFoundError
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import Command, LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():

    # ── Package directories ───────────────────────────────────────────
    desc_share    = get_package_share_directory('yahboomcar_description')
    bringup_share = get_package_share_directory('yahboomcar_bringup')
    nav_share     = get_package_share_directory('yahboomcar_nav')

    # ── Paths ─────────────────────────────────────────────────────────
    # x3_v2.urdf.xacro = the X-frame chassis (2026-11-13); urdf:=yahboomcar_X3.urdf
    # selects the old X3 Plus model.
    urdf_dir       = os.path.join(desc_share, 'urdf')
    imu_filter_cfg = os.path.join(bringup_share, 'param', 'imu_filter_param.yaml')
    ekf_cfg        = os.path.join(nav_share,     'params', 'ekf_x3.yaml')
    ydlidar_cfg    = os.path.join(nav_share,     'params', 'ydlidar_x3.yaml')
    lidar3d_cfg    = os.path.join(nav_share, 'params', 'lidar_3d_processor.yaml')

    # ── Launch args ───────────────────────────────────────────────────
    urdf_arg = DeclareLaunchArgument(
        name='urdf', default_value='x3_v2.urdf.xacro',
        description='Robot model in yahboomcar_description/urdf')
    gui_arg = DeclareLaunchArgument(
        name='gui', default_value='false', choices=['true', 'false'],
        description='Launch joint_state_publisher_gui instead of headless')

    # ── Robot description ─────────────────────────────────────────────
    robot_description = ParameterValue(
        Command(['xacro ', urdf_dir, '/', LaunchConfiguration('urdf')]), value_type=str)

    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        parameters=[{'robot_description': robot_description}]
    )

    # The headless joint_state_publisher is GONE, deliberately.  server_x3.py's
    # tilt sampler now publishes /joint_states directly (see ROS2Bridge.
    # full_joint_pub), carrying the four wheel joints at 0.0 exactly as this
    # node did plus the real lidar_tilt_joint.
    #
    # The `source_list` relay it replaces was measured on the robot 2026-08-29
    # and is unfixable for this job: it pins TF at 10.0 Hz however fast it is
    # fed (10/25/50/100 Hz in -> 8.9/10.0/10.0/10.0 Hz out), reaches only
    # 15.7-18 Hz even at `rate:=100` while burning 28% of a core, and RE-STAMPS
    # ~34% of what it emits with its own timer's time instead of the
    # measurement time.  Per-ray deskew interpolates TF between the stamps
    # either side of a scan, so both behaviours corrupt it.

    # gui:=true is a URDF-inspection mode ONLY.  joint_state_publisher_gui
    # publishes every joint including lidar_tilt_joint, so it fights
    # server_x3.py's tilt sampler for the real angle -- do not use it while the
    # mount is live.
    joint_state_publisher_gui = Node(
        package='joint_state_publisher_gui',
        executable='joint_state_publisher_gui',
        condition=IfCondition(LaunchConfiguration('gui'))
    )

    # ── Hardware driver ───────────────────────────────────────────────
    # Subscribes /cmd_vel → Rosmaster serial; publishes /vel_raw, /imu/data_raw
    # The Rosmaster and the LX16A lidar-tilt servo board are both CH340s with
    # the same VID:PID, so ttyCH341USB0/1 swap with enumeration order --
    # picking by index can hand the motor driver the servo bus. Prefer the
    # by-chip-revision symlink from deploy/udev/63-rosmaster.rules, else skip the
    # device /dev/lx16a resolves to.
    serial_port = '/dev/ttyCH341USB0'
    if os.path.exists('/dev/rosmaster'):
        serial_port = '/dev/rosmaster'
    else:
        servo = os.path.realpath('/dev/lx16a') if os.path.exists('/dev/lx16a') else None
        for candidate in ('/dev/ttyCH341USB0', '/dev/ttyCH341USB1'):
            if os.path.exists(candidate) and os.path.realpath(candidate) != servo:
                serial_port = candidate
                break

    # The driver takes commands from /cmd_vel_safe, published only by server_x3.py after
    # the CBF (see CMD_VEL_GATE there).  X3_CMD_VEL_GATE=0 puts it back on /cmd_vel.
    driver_cmd_topic = 'cmd_vel' if os.environ.get('X3_CMD_VEL_GATE', '1') == '0' else 'cmd_vel_safe'

    driver_node = Node(
        package='yahboomcar_bringup',
        executable='Mcnamu_driver_X3',
        output='screen',
        remappings=[('cmd_vel', driver_cmd_topic)],
        parameters=[{
            'serial_port': serial_port,
            # half wheelbase + half track, x3_v2 CAD (Design_v2): 0.267 + 0.2636
            'wheel_separation_factor': 0.5305,
            # Hold each wheel at its commanded speed from its encoder
            # (wheel_speed_control.py). False = the old open-loop PWM, which
            # ran at about 0.22 + 2*cmd m/s on wood. The gain_* values below
            # apply to the open-loop path only.
            'speed_control': True,
            # IMU heading hold on pure translation (heading_hold.py). Floor-tested
            # 2026-11-20 on wood, CBF off, 2 m runs: strafe right -2.9 -> +2.4 deg,
            # left +1.2, straight 1.9 (was a few deg left); wheels rebalanced to
            # within 5%. Switch off live with ros2 param set /driver_node heading_hold false
            'heading_hold': True,
            'heading_hold_kp': 2.0,
            'heading_hold_ki': 0.5,
            'heading_hold_max_corr': 0.3,
            # Per-wheel gain: reduces faster motor side to correct drift/circle.
            # Robot drifts right → right is stronger → gain_fr/rr < 1.0.
            # Tune with: ros2 param set /driver_node gain_fr 0.93
            'gain_fl': 1.00,
            'gain_fr': 0.95,
            'gain_rl': 1.00,
            'gain_rr': 0.95,
            # The ICM-42688-P (icm42688_node, 200 Hz on i2c-7) now owns
            # imu/data_raw. Two publishers on one topic interleave silently.
            # This gates ONLY imu/data_raw + imu/mag; the MPU9250 gyro remains
            # the angular-velocity source for vel_raw, because the firmware's
            # own value is wrong (M2/M3 encoder cables swapped).
            'publish_imu': False,
            # Take vel_raw's angular.z from the ICM too, so the MPU9250 leaves
            # the heading loop entirely. Without this the EKF still anchors
            # absolute yaw on the old sensor's bias via odom0.
            'use_external_imu_yaw': True,
        }]
    )

    # ── Velocity-based odometry ───────────────────────────────────────
    # /vel_raw → /odom_raw (dead-reckoning)
    # Strafe odometry scale depends on the FLOOR: mecanum rollers slip
    # differently on carpet and wood.  Measured 2026-10-30 against FAST-LIO
    # (src/tools/lidar/strafe_scale_from_fastlio.py), true/odom at -0.5:
    #   apartment_wood  1.213  (7 passes, 10.1 m, 1.195-1.228, both directions)
    #   lab_carpet      0.955  (4 legs, 1.85 m, from lab_loop_2026-10-29_2)
    # server_x3 --floor selects one; unset keeps the old provisional -0.5.
    # Keep in step with FLOOR_STRAFE_SCALE in server_x3.py (live switching).
    # 2026-11-13 new chassis: vel_raw x/y now come from the remapped encoders
    # in SI with the right sign (the old negative factors corrected the stock
    # firmware's kinematics). 1.0 everywhere until re-measured per floor.
    # Forward scale, 2026-12-23: true/odom over six 3 m legs against lidar scan
    # matching 0.925-0.933, mean 0.929; 0.934 over the 766 m second-floor
    # recording. A tape gave 0.946, limited by lining up the start by eye.
    FORWARD_SCALE = 0.93
    STRAFE_SCALE = {'apartment_wood': 0.98, 'lab_carpet': 1.0, 'unset': 1.0}  # wood measured 2026-11-20
    floor_arg = DeclareLaunchArgument(
        name='floor', default_value='unset', choices=list(STRAFE_SCALE),
        description='Floor surface; selects the strafe odometry scale')

    def make_base_node(context):
        floor = LaunchConfiguration('floor').perform(context)
        print(f'[x3_bringup] floor={floor}: linear_scale_y={STRAFE_SCALE[floor]}')
        return [Node(
            package='yahboomcar_base_node',
            executable='base_node_X3',
            output='screen',
            parameters=[{
                'pub_odom_tf': False,
                'linear_scale_x': FORWARD_SCALE,
                'linear_scale_y': STRAFE_SCALE[floor],
                'angular_scale': 1.0,
            }]
        )]
    base_node = OpaqueFunction(function=make_base_node)

    # ── IMU: ICM-42688-P on i2c-7 @ 0x68 ─────────────────────────────
    # Replaces the MPU9250, which reached ROS at 10 Hz through the Rosmaster's
    # 115200-baud serial bridge. 200 Hz, Jetson-side timestamps, measured gyro
    # bias subtracted from config/icm42688_calibration.json.
    # Which IMU owns imu/data_raw. The rebuilt chassis (2026-11-13) has only
    # the Livox's IMU; imu:=icm once the ICM-42688-P is mounted again.
    imu_arg = DeclareLaunchArgument(
        name='imu', default_value='livox', choices=['livox', 'icm'],
        description='imu/data_raw source: livox (Mid-360S IMU via livox_imu_relay) or icm')
    imu_relay_impl_arg = DeclareLaunchArgument(
        name='imu_relay_impl', default_value='py', choices=['py', 'cpp'],
        description='Implementation of the Livox IMU relay')
    use_icm = IfCondition(PythonExpression(["'", LaunchConfiguration('imu'), "' == 'icm'"]))
    use_livox_imu = IfCondition(PythonExpression(["'", LaunchConfiguration('imu'), "' == 'livox'"]))

    def make_livox_imu_node(context):
        package, executable = {
            'py': ('yahboomcar_bringup', 'livox_imu_relay'),
            'cpp': ('yahboomcar_imu_relay_cpp', 'livox_imu_relay_cpp'),
        }[LaunchConfiguration('imu_relay_impl').perform(context)]
        return [Node(package=package, executable=executable, name='livox_imu_relay', output='screen')]

    livox_imu_node = OpaqueFunction(function=make_livox_imu_node, condition=use_livox_imu)
    icm_imu_node = Node(
        package='yahboomcar_bringup',
        executable='icm42688_node',
        name='icm42688_node',
        output='screen',
        condition=use_icm,
        parameters=[{
            'i2c_bus': 7,          # pins 3/5, shared with the INA226 at 0x40
            'i2c_addr': 0x68,      # AD0 tied to GND
            'topic': 'imu/data_raw',
            'frame_id': 'icm_imu_link',
            'rate': 200.0,
        }],
    )

    # ── IMU filter ────────────────────────────────────────────────────
    # /imu/data_raw → /imu/data  (Madgwick orientation filter)
    imu_filter_node = Node(
        package='imu_filter_madgwick',
        executable='imu_filter_madgwick_node',
        output='screen',
        parameters=[imu_filter_cfg],
        remappings=[('/imu/data_raw', '/imu/data_raw')]
    )

    # ── EKF localisation ─────────────────────────────────────────────
    # /odom_raw + /imu/data → /odom  +  odom→base_footprint TF
    ekf_node = Node(
        package='robot_localization',
        executable='ekf_node',
        name='ekf_filter_node',
        output='screen',
        parameters=[ekf_cfg],
        remappings=[('/odometry/filtered', '/odom')],
    )

    # ── Livox Mid-360S ───────────────────────────────────────────────
    # Replaced the YDLidar 2026-10-29.  The driver lives in ~/ws_livox
    # (server_x3 sources it before launching this file) and publishes
    # /livox/lidar as CustomMsg (per-point time, what FAST-LIO reads) and
    # /livox/imu (accel in g).  livox_scan_node slices it into /scan and
    # /scan_fixed in laser_link, the old lidar frame everything else expects.
    livox_nodes = []
    try:
        livox_share = get_package_share_directory('livox_ros_driver2')
        livox_nodes = [
            Node(
                package='livox_ros_driver2',
                executable='livox_ros_driver2_node',
                name='livox_lidar_publisher',
                output='screen',
                parameters=[{
                    'xfer_format': 1, 'multi_topic': 0, 'data_src': 0,
                    'publish_freq': 10.0, 'output_data_type': 0,
                    'frame_id': 'livox_frame',
                    'user_config_path': os.path.join(livox_share, 'config', 'MID360s_config.json'),
                    'cmdline_input_bd_code': 'livox0000000001',
                }],
            ),
            Node(
                package='yahboomcar_bringup',
                executable='livox_scan_node',
                name='livox_scan_node',
                output='screen',
            ),
        ]
    except PackageNotFoundError:
        print('[x3_bringup] livox_ros_driver2 not found (source ~/ws_livox/install/setup.bash); '
              'NO /scan -- the CBF has only the ToF arrays')

    # ── Orbbec depth camera ───────────────────────────────────────────
    # Publishes /camera/depth/image_raw (16UC1, mm) + /camera/depth/camera_info
    # Required for record_bag.sh and laptop RViz visualization.
    _camera_script = os.path.join(
        os.path.dirname(__file__), '..', 'orbbec_depth_node.py'
    )
    camera_node = ExecuteProcess(
        cmd=['python3', _camera_script],
        output='screen',
        name='orbbec_depth_node',
    )

    return LaunchDescription([
        urdf_arg,
        gui_arg,
        floor_arg,
        robot_state_publisher,
        joint_state_publisher_gui,
        driver_node,
        base_node,
        imu_arg,
        imu_relay_impl_arg,
        icm_imu_node,
        livox_imu_node,
        imu_filter_node,
        ekf_node,
        *livox_nodes,
        # camera_node,
    ])
