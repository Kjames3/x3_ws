#!/usr/bin/env bash
# Run after starting SLAM. Auto-Explore or manual driving remains under GUI control.
# ssh -t jetson@orin 'cd x3_ws && bash scripts/record_lab.sh lab_run_02'
set -eo pipefail
cd "${X3_WS:-$HOME/x3_ws}"
name=${1:-}
seconds=${2:-1200}
if [[ ! "$name" =~ ^[A-Za-z0-9_-]+$ || ! "$seconds" =~ ^[1-9][0-9]*$ ]]; then
    echo "usage: record_lab.sh RUN_NAME [seconds]" >&2
    exit 2
fi
out="$PWD/artifacts/master_lab/$name"
[[ ! -e "$out" ]] || { echo "$out already exists" >&2; exit 1; }
mkdir -p "$(dirname "$out")"
source /opt/ros/humble/setup.bash
source install/setup.bash
source "$HOME/ws_livox/install/setup.bash"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-42}"
if systemctl is-active --quiet fastdds_discovery; then
    export ROS_DISCOVERY_SERVER=127.0.0.1:11811 ROS_SUPER_CLIENT=TRUE
    export FASTDDS_DEFAULT_PROFILES_FILE="$PWD/config/fastdds_tcp_server.xml"
fi
topics=(/livox/lidar /livox/imu /odom /odom_raw /imu/data /scan /tf /tf_static /map /cmd_vel_safe)
active=$(ros2 topic list --no-daemon --spin-time 3)
for topic in "${topics[@]}"; do
    grep -Fxq "$topic" <<< "$active" || { echo "Missing $topic" >&2; exit 1; }
done
echo "Recording to $out for up to $seconds s. Ctrl+C closes the bag."
python3 src/recording_activity.py --duration "$seconds" --output "$out" -- \
    ros2 bag record -o "$out" --max-bag-duration 60 "${topics[@]}"
python3 - "$out" <<'PY'
import pathlib, sys, yaml
meta = yaml.safe_load((pathlib.Path(sys.argv[1])/"metadata.yaml").read_text())["rosbag2_bagfile_information"]
counts = {r["topic_metadata"]["name"]: r["message_count"] for r in meta["topics_with_message_count"]}
print(counts)
for topic in ("/livox/lidar", "/livox/imu", "/odom", "/scan", "/tf", "/tf_static", "/map"):
    if not counts.get(topic):
        raise SystemExit("Missing data for " + topic)
PY
