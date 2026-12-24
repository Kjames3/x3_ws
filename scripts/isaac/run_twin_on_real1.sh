#!/usr/bin/env bash
# Load a digital twin (src/tools/lidar/twin) in Isaac Sim on REAL-1 and compare it with MuJoCo.
#   scripts/isaac/run_twin_on_real1.sh TWIN_DIR POSES_CSV OUT_DIR
# REAL1=user@host picks another address; the host key is always checked against the campus one.
set -euo pipefail
twin=$1 poses=$2 out=$3
host=${REAL1:-kinova@100.117.141.37}
here=$(cd "$(dirname "$0")" && pwd)
opts=(-o BatchMode=yes -o ConnectTimeout=10 -o HostKeyAlias=10.12.140.145)
mkdir -p "$out"
python3 "$here/twin_compare.py" rays "$twin" "$poses" "$out/rays.npz"
ssh "${opts[@]}" "$host" 'mkdir -p x3_isaac_twin/twin x3_isaac_twin/out x3_isaac_twin/cache && chmod 777 x3_isaac_twin/out x3_isaac_twin/cache'
scp -q -C "${opts[@]}" "$twin"/{wall,floor,ceiling,barrier}.obj "$twin/meta.json" "$host:x3_isaac_twin/twin/"
scp -q "${opts[@]}" "$here/twin_isaac.py" "$out/rays.npz" "$host:x3_isaac_twin/"
ssh "${opts[@]}" "$host" 'd=$HOME/x3_isaac_twin; timeout 1500 docker run --rm --name x3-isaac-twin --gpus all -e ACCEPT_EULA=Y \
  -v $d:/x3:ro -v $d/out:/x3/out -v $d/cache:/isaac-sim/.cache --entrypoint /isaac-sim/python.sh nvcr.io/nvidia/isaac-sim:5.1.0 \
  /x3/twin_isaac.py --twin /x3/twin --check /x3/rays.npz --out /x3/out > $d/run.log 2>&1; echo exit $?; grep -E "SAVED|RAYS|DONE|Traceback|Error" $d/run.log | head -20'
scp -q -C "${opts[@]}" "$host:x3_isaac_twin/out/*" "$out/"
python3 "$here/twin_compare.py" score "$out"
