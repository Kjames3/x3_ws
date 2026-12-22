#!/usr/bin/env bash
# Record the raw data for a 3D twin of a room, ON THE ROBOT, during a mapping drive.
#
#   bash scripts/record_twin.sh <site> [seconds]      # no seconds: until Ctrl+C
#
# From the laptop (-tt, or Ctrl+C never reaches the recorder):
#   ssh -tt jetson@orin 'cd x3_ws && bash scripts/record_twin.sh lab'
#
# A dropped SSH connection does not stop it: run the same command again to get back to it,
# then Ctrl+C as usual (lib_survive_ssh.sh).
#
# Start SLAM first, then this, then drive or Auto-Explore. Save the map as usual.
#
# Writes artifacts/twin-<date>/<site>-rN/:
#   bag/    raw Livox cloud and IMU, odometry, tf, scan, the live map, low obstacles
#   cams/   all four cameras as JPEG with capture times (src/camera_recorder.py).
#           "front" is the OAK LEFT MONO, not its RGB camera.
#   c3/     front depth, one frame per C3 packet (c3_live.read_depth_log)
#   calib/  camera-lidar extrinsics and the front OAK EEPROM calibration
set -euo pipefail
site="${1:-}"; secs="${2:-}"
[[ "$site" =~ ^[A-Za-z0-9_-]+$ ]] && [[ "$secs" =~ ^[0-9]*$ ]] || {
    echo "usage: record_twin.sh <site> [seconds]" >&2; exit 2; }
cd "${X3_WS:-$HOME/x3_ws}"
source scripts/lib_survive_ssh.sh
survive_ssh x3-rec-twin scripts/record_twin.sh "$@"
cam_flag=/tmp/x3_cam_record
c3_flag=/tmp/x3_c3_record
for f in "$cam_flag" "$c3_flag"; do
    [ ! -e "$f" ] || { echo "$f exists: another recording is running (or delete it)" >&2; exit 1; }
done
free=$(df --output=avail -BG . | tail -1 | tr -dc 0-9)
[ "$free" -ge "${TWIN_MIN_FREE_GB:-40}" ] || { echo "only ${free} GB free" >&2; exit 1; }

# The AGX runs ROS through the FastDDS discovery server; match it or nothing is recorded.
if systemctl is-active --quiet fastdds_discovery 2>/dev/null; then
    export ROS_DISCOVERY_SERVER=127.0.0.1:11811 ROS_SUPER_CLIENT=TRUE
    export FASTDDS_DEFAULT_PROFILES_FILE="$PWD/config/fastdds_tcp_server.xml"
else
    unset ROS_DISCOVERY_SERVER FASTDDS_DEFAULT_PROFILES_FILE
fi
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-42}"
set +u
source /opt/ros/humble/setup.bash
source install/setup.bash 2>/dev/null || true
source "$HOME/ws_livox/install/setup.bash" 2>/dev/null || true    # CustomMsg type
set -u

topics=$(ros2 topic list 2>/dev/null || true)
grep -qx /livox/lidar <<<"$topics" || {
    echo "/livox/lidar is not advertised: is x3_server and the Livox driver up?" >&2; exit 1; }

day=$(date +%F); n=1
while [ -e "artifacts/twin-$day/$site-r$n" ]; do n=$((n+1)); done
out="$PWD/artifacts/twin-$day/$site-r$n"
mkdir -p "$out/calib"
cp config/camera_lidar_extrinsics_*.json config/oak_front_eeprom_calib.json "$out/calib/" 2>/dev/null || true
git rev-parse HEAD > "$out/git.txt" 2>/dev/null || true

cleanup() { rm -f "$cam_flag" "$c3_flag"; }
trap cleanup EXIT
trap ':' INT TERM          # the recorder stops on these; the summary below still runs
echo "$out/cams" > "$cam_flag"
echo "$out/c3" > "$c3_flag"

dur=(); [ -z "$secs" ] || dur=(--duration "$secs")
echo "recording into $out  (${secs:-until Ctrl+C}${secs:+ s})"
python3 src/recording_activity.py "${dur[@]}" --output "$out/bag" -- ros2 bag record -o "$out/bag" \
    /livox/lidar /livox/imu /odom /odom_raw /imu/data /scan /tf /tf_static /map \
    /livox/obstacles /oak/obstacles /cmd_vel_safe \
    < /dev/null > "$out/record.log" 2>&1 || true
cleanup
sleep 2                    # the server notices within 1 s and closes its files

python3 - "$out" <<'PY'
import collections, json, pathlib, sys
out = pathlib.Path(sys.argv[1])
bad = []
counts = {}
meta = out / 'bag' / 'metadata.yaml'
if meta.exists():
    import yaml
    info = yaml.safe_load(meta.read_text())['rosbag2_bagfile_information']
    counts = {t['topic_metadata']['name']: t['message_count']
              for t in info['topics_with_message_count']}
    print('bag: %.0f s' % (info['duration']['nanoseconds'] / 1e9))
else:
    bad.append('bag has no metadata.yaml (not closed cleanly)')
for t in ('/livox/lidar', '/livox/imu', '/odom', '/tf', '/map'):
    print('  %-16s %d' % (t, counts.get(t, 0)))
    if not counts.get(t):
        bad.append('no %s messages' % t)
frames = out / 'cams' / 'frames.ndjson'
cams = collections.Counter()
if frames.exists():
    cams.update(json.loads(line)['role'] for line in frames.read_text().splitlines() if line)
for role in ('front', 'left', 'right', 'rear'):
    print('  camera %-9s %d frames' % (role, cams[role]))
    if not cams[role]:
        bad.append('no %s camera frames' % role)
depth = out / 'c3' / 'c3_depth.bin'
size = depth.stat().st_size if depth.exists() else 0
print('  front depth      %.0f MB' % (size / 1e6))
if not size:
    bad.append('no front depth')
print('total %.1f GB in %s' % (sum(f.stat().st_size for f in out.rglob('*') if f.is_file()) / 1e9, out))
for b in bad:
    print('WARNING:', b)
if not bad:
    print('OK: every stream has data')
PY
