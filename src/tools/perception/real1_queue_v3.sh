#!/usr/bin/env bash
set -euo pipefail

WORK_DIR="${1:-$HOME/livox_overnight_20261127}"
PY="$HOME/miniconda3/envs/graspnet/bin/python"
cd "$WORK_DIR"

echo "=== V3 REAL-1 Queue started at $(date) on $(hostname) ===" | tee -a queue_v3.log
echo '{"status":"running","current":"run1_v2_fixed","started":"'"$(date -Iseconds)"'"}' > status_v3.json

echo "[1/2] Starting Run 1 v2 (fixed OOF index + EMA/threshold sweep) at $(date)" | tee -a queue_v3.log
"$PY" -u real1_run1_v2.py \
    --data clf_points_55runs.npz \
    --out-dir out_run1_v2 \
    > run1_v2_fixed.log 2>&1

echo "[1/2] Finished Run 1 v2 at $(date)" | tee -a queue_v3.log
echo '{"status":"running","current":"run1_v3_seeded","run1_v2":"done","updated":"'"$(date -Iseconds)"'"}' > status_v3.json

echo "[2/2] Starting Run 1 v3 (Seeded-augmented 3-seed PointNet-96 ensemble) at $(date)" | tee -a queue_v3.log
"$PY" -u real1_run1_v3_seeded.py \
    --data clf_points_55runs.npz \
    --out-dir out_run1_v3 \
    > run1_v3.log 2>&1

echo "[2/2] Finished Run 1 v3 at $(date)" | tee -a queue_v3.log
echo '{"status":"done","run1_v2":"done","run1_v3":"done","finished":"'"$(date -Iseconds)"'"}' > status_v3.json
touch queue_v3.done
echo "=== V3 REAL-1 Queue COMPLETE at $(date) ===" | tee -a queue_v3.log
