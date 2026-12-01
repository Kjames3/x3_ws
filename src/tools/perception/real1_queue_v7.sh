#!/usr/bin/env bash
set -euo pipefail

DIR="${1:-$HOME/livox_overnight_20261127}"
PY="$HOME/miniconda3/envs/graspnet/bin/python"
cd "$DIR"

exec > "$DIR/queue_v7.log" 2>&1
echo "=== V7 REAL-1 Queue started at $(date) on $(hostname) ==="
printf '{"status":"running","current":"run7_distill_siam2","started":"%s"}\n' "$(date -Iseconds)" > "$DIR/status_v7.json"

"$PY" -u real1_run7_distill_and_siam2.py --data clf_points_55runs.npz --oof-r6 out_run6/oof_run6.npz --out-dir out_run7 > "$DIR/run7.log" 2>&1

printf '{"status":"done","run7":"done","finished":"%s"}\n' "$(date -Iseconds)" > "$DIR/status_v7.json"
echo "=== V7 REAL-1 Queue finished at $(date) ==="
