#!/usr/bin/env bash
# Push and cable test, on the robot. From the laptop:
#   ssh -t jetson@orin 'cd ~/x3_ws && bash scripts/push_test.sh pull --weight-kg 13.8'
cd "$(dirname "$0")/.." || exit 1
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-42} ROS_DISCOVERY_SERVER=${ROS_DISCOVERY_SERVER-127.0.0.1:11811} ROS_SUPER_CLIENT=${ROS_SUPER_CLIENT-TRUE}
source /opt/ros/humble/setup.bash
[ -f install/setup.bash ] && source install/setup.bash
exec python3 src/tools/hw_tests/push_test.py "$@"
