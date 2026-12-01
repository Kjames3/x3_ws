#!/usr/bin/env bash
set -euo pipefail

WORK_DIR="${1:-$HOME/livox_overnight_20261127}"
PY="$HOME/miniconda3/envs/graspnet/bin/python"
cd "$WORK_DIR"

echo "=== Queue started at $(date) on $(hostname) ===" | tee -a queue.log
echo '{"status":"running","current":"run1_pointnet_temporal","started":"'"$(date -Iseconds)"'"}' > status.json

echo "[1/2] Starting Run 1: PointNet + Temporal Tracklet GRU at $(date)" | tee -a queue.log
"$PY" -u real1_run1_pointnet_temporal.py \
    --data clf_points_55runs.npz \
    --out-dir out_run1 \
    > run1.log 2>&1

echo "[1/2] Finished Run 1 at $(date)" | tee -a queue.log
echo '{"status":"running","current":"run2_bev_detector","run1":"done","updated":"'"$(date -Iseconds)"'"}' > status.json

echo "[2/2] Starting Run 2: BEV Multi-Slice Lidar Person Detector at $(date)" | tee -a queue.log
"$PY" -u real1_run2_bev_detector.py \
    --data bev_frames_55runs.npz \
    --out-dir out_run2 \
    > run2.log 2>&1

echo "[2/2] Finished Run 2 at $(date)" | tee -a queue.log
echo '{"status":"done","run1":"done","run2":"done","finished":"'"$(date -Iseconds)"'"}' > status.json
touch queue.done
echo "=== Queue COMPLETE at $(date) ===" | tee -a queue.log
