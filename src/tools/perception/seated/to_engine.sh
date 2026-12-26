#!/usr/bin/env bash
# Turn trained pose weights into a side-camera model: ONNX here, TensorRT engine on the robot.
#   to_engine.sh WEIGHTS.pt NAME CUTOFF [WIDTH HEIGHT]   ->  src/yolo_models/side/NAME/{NAME.onnx,config.json}
# Default input 960x608: the 16:10 side cameras fit without loss, the 16:9 rear camera gets thin grey bars.
# Then on the robot (an engine only works on the machine that built it):
#   /usr/src/tensorrt/bin/trtexec --onnx=NAME.onnx --saveEngine=NAME.engine --fp16
# and start the server with X3_SIDE_MODEL=NAME. Needs .cache/onnx-export.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
W=$(realpath "$1"); N=$2; C=$3; X=${4:-960}; Y=${5:-608}; O=src/yolo_models/side/$N; T=$(mktemp -d)
trap 'rm -r "$T"' EXIT
mkdir -p "$O"; cp "$W" "$T/$N.pt"
.cache/onnx-export/bin/python - "$T" "$N" "$C" "$X" "$Y" "$O" "$W" <<'P'
import hashlib, json, shutil, sys
from ultralytics import YOLO
T, N, C, X, Y, O, W = sys.argv[1:]
X, Y = int(X), int(Y)
YOLO(f'{T}/{N}.pt').export(format='onnx', imgsz=(Y, X), opset=13, simplify=True, dynamic=False, end2end=False, device='cpu')
import onnxruntime as ort
s = ort.InferenceSession(f'{T}/{N}.onnx', providers=['CPUExecutionProvider'])
shape = s.get_outputs()[0].shape
assert shape[1] == 56, shape
shutil.copy(f'{T}/{N}.onnx', f'{O}/{N}.onnx')
json.dump(dict(name=N, input=[X, Y], output=shape, conf=float(C), iou=.5, weights=W.split('x3_ws/')[-1],
               weights_sha256=hashlib.sha256(open(W, 'rb').read()).hexdigest()), open(f'{O}/config.json', 'w'), indent=2)
print('written', O, shape)
P
