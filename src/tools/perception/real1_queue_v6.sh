#!/usr/bin/env bash
set -euo pipefail

DIR="${1:-$HOME/livox_overnight_20261127}"
PY="$HOME/miniconda3/envs/graspnet/bin/python"
cd "$DIR"

exec > "$DIR/queue_v6.log" 2>&1
echo "=== V6 REAL-1 Queue started at $(date) on $(hostname) ==="
printf '{"status":"running","current":"run6_crowd_hybrid","started":"%s"}\n' "$(date -Iseconds)" > "$DIR/status_v6.json"

echo "[1/1] Starting Run 6 (Crowd-Occlusion Augmented PartEdgeNet + PurePartNet) at $(date)"
"$PY" -u real1_run6_crowd_hybrid.py --data clf_points_55runs.npz --out-dir out_run6 > "$DIR/run6.log" 2>&1
echo "[1/1] Finished Run 6 at $(date)"

printf '{"status":"done","run6":"done","finished":"%s"}\n' "$(date -Iseconds)" > "$DIR/status_v6.json"
echo "=== V6 REAL-1 Queue finished at $(date) ==="
