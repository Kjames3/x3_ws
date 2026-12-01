#!/usr/bin/env bash
set -euo pipefail

cd /home/kamren/x3_ws
mkdir -p artifacts/overnight-livox-2026-11-28
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "=== Local Overnight Bench started at $(date) ===" | tee artifacts/overnight-livox-2026-11-28/bench_queue.log
python3 -u src/tools/perception/overnight_tracker_bench.py \
    --jobs 20 \
    --out-dir artifacts/overnight-livox-2026-11-28 \
    > artifacts/overnight-livox-2026-11-28/bench.log 2>&1

touch artifacts/overnight-livox-2026-11-28/bench.done
echo "=== Local Overnight Bench COMPLETE at $(date) ===" | tee -a artifacts/overnight-livox-2026-11-28/bench_queue.log
