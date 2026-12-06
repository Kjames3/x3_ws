#!/usr/bin/env bash
# Whole walk analysis for one recording day, from the repository root:
#   bash src/tools/perception/walk_analysis/run_all.sh artifacts/person-lidar-2026-12-04
# WALK_OUT, WALK_RUNS, WALK_TORSO_POOL: see common.py and lidar_body.py.
set -eo pipefail
export WALK_DATA="${1:?recording folder}"
export WALK_OUT="${WALK_OUT:-$WALK_DATA/analysis}"
# torso pooling over 2 frames was fixed on 12-03 for later recordings only
day=$(basename "$1" | grep -o '[0-9]\{4\}-[0-9]\{2\}-[0-9]\{2\}' || true)
if [[ -n "$day" && "$day" < "2026-12-04" ]]; then pool=1; else pool=2; fi
export WALK_TORSO_POOL="${WALK_TORSO_POOL:-$pool}"
echo "torso pooling: $WALK_TORSO_POOL frame(s)"
here=src/tools/perception/walk_analysis
source /opt/ros/humble/setup.bash
mkdir -p "$WALK_OUT"
run() { echo "== $1"; python3 "$here/$1.py" "${@:2}" > "$WALK_OUT/$1.txt" || echo "   FAILED: $1 (see above)"; }
run full_replay "$WALK_OUT/replay_cache"
run drops "$WALK_OUT/replay_cache"
run walker
run pn_range
run phantoms
run camera_pitch
run pose_extract
run events
run lead
run lidar_body
run lidar_lead
python3 "$here/report.py" || echo "   FAILED: report (see above)"
echo "results in $WALK_OUT"
