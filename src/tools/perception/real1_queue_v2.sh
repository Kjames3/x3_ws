#!/usr/bin/env bash
set -euo pipefail

WORK_DIR="${1:-$HOME/livox_overnight_20261127}"
PY="$HOME/miniconda3/envs/graspnet/bin/python"
cd "$WORK_DIR"

echo "=== V2 Queue started at $(date) on $(hostname) ===" | tee -a queue_v2.log
echo '{"status":"running","current":"run1_v2","started":"'"$(date -Iseconds)"'"}' > status_v2.json

echo "[1/2] Starting Run 1 v2 (PointNet-96 + leak-free TrackletGRU-v2) at $(date)" | tee -a queue_v2.log
"$PY" -u real1_run1_v2.py \
    --data clf_points_55runs.npz \
    --out-dir out_run1_v2 \
    > run1_v2.log 2>&1

echo "[1/2] Finished Run 1 v2 at $(date)" | tee -a queue_v2.log
echo '{"status":"running","current":"run2_bev_v2","run1_v2":"done","updated":"'"$(date -Iseconds)"'"}' > status_v2.json

echo "[2/2] Starting Run 2 v2 (BEV copy-paste ratio + ray-shadow sweep) at $(date)" | tee -a queue_v2.log
"$PY" -u real1_run2_bev_v2.py \
    --data bev_frames_55runs.npz \
    --out-dir out_run2_v2 \
    > run2_v2.log 2>&1

echo "[2/2] Finished Run 2 v2 at $(date)" | tee -a queue_v2.log
echo '{"status":"done","run1_v2":"done","run2_v2":"done","finished":"'"$(date -Iseconds)"'"}' > status_v2.json
touch queue_v2.done
echo "=== V2 Queue COMPLETE at $(date) ===" | tee -a queue_v2.log
