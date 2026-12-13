#!/usr/bin/env bash
# Run one route of the Isaac Mid-360 test on REAL-1 (headless container, no sudo).
#   scripts/isaac/run_mid360_on_real1.sh smoke|rtx|physx PATTERN.npz [extra args]
set -euo pipefail
route=$1 pattern=$2; shift 2
host=${REAL1:-kinova@10.12.140.145}
here=$(cd "$(dirname "$0")" && pwd)
ssh -o BatchMode=yes "$host" 'mkdir -p x3_isaac_mid360/out x3_isaac_mid360/cache && chmod 777 x3_isaac_mid360/out x3_isaac_mid360/cache'
scp -q "$here/mid360_isaac.py" "$pattern" "$host:x3_isaac_mid360/"
ssh -o BatchMode=yes "$host" "d=\$HOME/x3_isaac_mid360; timeout 2400 docker run --rm --name x3-isaac-mid360 \
  --gpus all -e ACCEPT_EULA=Y -v \$d:/x3:ro -v \$d/out:/x3/out -v \$d/cache:/isaac-sim/.cache \
  --entrypoint /isaac-sim/python.sh nvcr.io/nvidia/isaac-sim:5.1.0 \
  /x3/mid360_isaac.py --route $route --pattern /x3/$(basename "$pattern") --out /x3/out $* > \$d/$route.log 2>&1; echo exit \$?; grep -E 'FRAME|DONE|Error|error|Traceback|assert' \$d/$route.log | head -60"
