#!/usr/bin/env bash
# Drive the digital twin with the robot's real Nav2 settings, on this laptop only.
#
#   twin_nav.sh TWIN_DIR MAP_YAML OUT.json PATTERN.npz "x,y,yaw_deg;x,y,yaw_deg" [twin_nav.py options]
#   PARAMS=/path/to/nav2_params.yaml twin_nav.sh ...      (default: omni_direct, what the robot runs)
#
# Nav2 and AMCL run in the x3-navsim image. ROS stays on localhost and on domain 77, so nothing
# here can reach the robot (domain 42).
set -eo pipefail
twin=$(realpath "$1"); map=$(realpath "$2"); out=$(realpath -m "$3"); pattern=$(realpath "$4"); goals=$5; shift 5
here=$(cd "$(dirname "$0")" && pwd); ws=$(cd "$here/../../../.." && pwd)
params=$(realpath "${PARAMS:-$ws/src/yahboomcar_nav/params/nav2_params_x3_omni_direct.yaml}")
export ROS_DOMAIN_ID=${TWIN_DOMAIN:-77} ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
unset ROS_DISCOVERY_SERVER FASTRTPS_DEFAULT_PROFILES_FILE
mkdir -p "$(dirname "$out")"
name=x3twin-$ROS_DOMAIN_ID
docker run -d --rm --name "$name" --network host --ipc host -u "$(id -u):$(id -g)" -e HOME=/tmp -e ROS_LOG_DIR=/tmp/log \
  -e ROS_DOMAIN_ID -e ROS_LOCALHOST_ONLY -e RMW_IMPLEMENTATION \
  -v "$(dirname "$map")":/maps:ro -v "$params":/params.yaml:ro x3-navsim \
  bash -c "source /ws/install/setup.bash; ros2 launch nav2_bringup bringup_launch.py map:=/maps/$(basename "$map") params_file:=/params.yaml use_sim_time:=False use_composition:=False autostart:=True" >/dev/null
docker logs -f "$name" > "${out%.json}.nav2.log" 2>&1 &
trap 'docker stop -t 3 "$name" >/dev/null 2>&1 || true' EXIT
source /opt/ros/humble/setup.bash
python3 "$here/twin_nav.py" --twin "$twin" --pattern "$pattern" --out "$out" "--goals=$goals" "$@"
