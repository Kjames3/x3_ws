#!/usr/bin/env bash
set -euo pipefail

WORK_DIR="${1:-$HOME/livox_overnight_20261127}"
PY="$HOME/miniconda3/envs/graspnet/bin/python"
cd "$WORK_DIR"

echo "=== V4 REAL-1 Queue started at $(date) on $(hostname) ===" | tee -a queue_v4.log
echo '{"status":"running","current":"run4_partnet_gru","started":"'"$(date -Iseconds)"'"}' > status_v4.json

echo "[1/2] Starting Run 4 (PartEdgeNet-96 + Calibrated TrackletGRU-v3) at $(date)" | tee -a queue_v4.log
"$PY" -u real1_run4_partnet_gru.py \
    --data clf_points_55runs.npz \
    --out-dir out_run4 \
    > run4.log 2>&1

echo "[1/2] Finished Run 4 at $(date)" | tee -a queue_v4.log
echo '{"status":"running","current":"run5_assoc_scorer","run4":"done","updated":"'"$(date -Iseconds)"'"}' > status_v4.json

if [ -f real1_run5_assoc_scorer.py ]; then
  echo "[2/2] Starting Run 5 (Learned Pairwise Track Association & Revival Scorer) at $(date)" | tee -a queue_v4.log
  "$PY" -u real1_run5_assoc_scorer.py \
      --data clf_points_55runs.npz \
      --out-dir out_run5 \
      > run5.log 2>&1
  echo "[2/2] Finished Run 5 at $(date)" | tee -a queue_v4.log
fi

echo '{"status":"done","run4":"done","run5":"done","finished":"'"$(date -Iseconds)"'"}' > status_v4.json
touch queue_v4.done
echo "=== V4 REAL-1 Queue COMPLETE at $(date) ===" | tee -a queue_v4.log
