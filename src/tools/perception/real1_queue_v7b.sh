#!/usr/bin/env bash
set -euo pipefail

DIR="${1:-$HOME/livox_overnight_20261127}"
PY="$HOME/miniconda3/envs/graspnet/bin/python"
cd "$DIR"

exec > "$DIR/queue_v7b.log" 2>&1
echo "=== V7b REAL-1 Queue started at $(date) on $(hostname) ==="
printf '{"status":"running","current":"run7b_clean128","started":"%s"}\n' "$(date -Iseconds)" > "$DIR/status_v7b.json"

"$PY" -u real1_run7b_clean128.py --data clf_points_55runs.npz --out-dir out_run7b > "$DIR/run7b.log" 2>&1

printf '{"status":"done","run7b":"done","finished":"%s"}\n' "$(date -Iseconds)" > "$DIR/status_v7b.json"
echo "=== V7b REAL-1 Queue finished at $(date) ==="
