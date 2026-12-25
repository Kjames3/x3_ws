#!/usr/bin/env bash
# Turn trained pose weights into OAK blobs (8 and 4 SHAVEs) and check every step.
#   to_blob.sh WEIGHTS.pt NAME      ->  src/blobs/NAME/{NAME.blob,NAME_4shave.blob,config.json,checksums.txt}
# Same recipe as src/blobs/README-4shave.md. Needs .cache/onnx-export and the modelconverter-rvc2 Docker image.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
W=$(realpath "$1"); N=$2; D=$PWD/.cache/blob-$N; B=src/blobs/$N; PY=.cache/onnx-export/bin/python
mkdir -p "$D" "$B"; cp "$W" "$D/$N.pt"
$PY - "$D" "$N" <<'P'
import glob, sys
import cv2, numpy as np, onnxruntime as ort, torch
from ultralytics import YOLO
D, N = sys.argv[1:]
net = YOLO(f'{D}/{N}.pt')
net.export(format='onnx', imgsz=(640, 480), opset=12, simplify=True, dynamic=False, end2end=False, device='cpu')
# Letterboxed test photos, one every so often from each test recording.
F = [p for r in ('2026-12-02/desk-r1', '2026-11-22/side-sit-left-r1', '2026-12-04/pose-passby-p02-r1', '2026-12-02/empty-lab-r1')
     for c in ('rear', 'left', 'right') for p in sorted(glob.glob(f'artifacts/person-lidar-{r}/side/{c}_*.jpg'))[10::60]][:40]
X = []
for p in F:
    im = cv2.imread(p); s = min(640 / im.shape[0], 480 / im.shape[1]); im = cv2.resize(im, None, fx=s, fy=s)
    o = np.full((640, 480, 3), 114, np.uint8); y, x = (640 - im.shape[0]) // 2, (480 - im.shape[1]) // 2
    o[y:y + im.shape[0], x:x + im.shape[1]] = im; X.append(o.transpose(2, 0, 1))
X = np.stack(X).astype(np.float32)
s = ort.InferenceSession(f'{D}/{N}.onnx', providers=['CPUExecutionProvider'])
Y = np.concatenate([s.run(None, {'images': x[None, ::-1].copy() / 255})[0] for x in X])
assert Y.shape[1:] == (56, 6300), Y.shape
np.save(f'{D}/input.npy', X); np.save(f'{D}/reference.npy', Y)
# The ONNX must match what the .pt gives with the plain output (end2end=False).
bad = 0.
for x, y in zip(X, Y):
    r = net.predict(x.transpose(1, 2, 0).astype(np.uint8), imgsz=(640, 480), conf=.05, iou=.5, end2end=False, device='cpu', verbose=False)[0]
    if len(r.boxes): bad = max(bad, abs(float(r.boxes.conf.max()) - float(y[4].max())))
print(f'{len(X)} photos, .pt against ONNX, largest difference in best score {bad:.4f}')
assert bad < .01
P
for s in 8 4; do printf 'MYRIAD_NUMBER_OF_SHAVES %s\nMYRIAD_NUMBER_OF_CMX_SLICES %s\nMYRIAD_THROUGHPUT_STREAMS 1\nMYRIAD_ENABLE_MX_BOOT NO\n' $s $s > "$D/myriad$s.conf"; done
cat > "$D/verify.py" <<'P'
import numpy as np, sys
from openvino.runtime import Core
c = Core(); m = c.compile_model(c.read_model(f'/work/ir/{sys.argv[1]}.xml'), 'CPU')
r = np.load('/work/reference.npy')
y = np.concatenate([m([x[None]])[m.output(0)] for x in np.load('/work/input.npy')])
d = np.abs(y - r); print('converted model against ONNX: mean difference %.4f, person score max %.4f' % (d.mean(), d[:, 4].max()))
assert y.shape == r.shape and d.mean() < .2 and d[:, 4].max() < .03
P
docker run --rm --network none -v "$D:/work" -w /work --entrypoint bash ghcr.io/luxonis/modelconverter-rvc2:latest -ec "
mo --input_model $N.onnx --output output0 --compress_to_fp16 --input 'images[1 3 640 480]{f32}' --mean_values 'images[0.0,0.0,0.0]' \
   --scale_values 'images[255.0,255.0,255.0]' --reverse_input_channels --output_dir ir --model_name $N > mo.log 2>&1 || { tail -20 mo.log; exit 1; }
python3 verify.py $N
compile_tool -d MYRIAD -ip U8 -m ir/$N.xml -o $N.blob -c myriad8.conf
compile_tool -d MYRIAD -ip U8 -m ir/$N.xml -o ${N}_4shave.blob -c myriad4.conf
chown -R $(id -u):$(id -g) /work"
cp "$D/$N.blob" "$D/${N}_4shave.blob" "$B/"
sed "s/yolo26n-pose/$N/g; s#models/onnx/$N-640x480.onnx via.*reverse_input_channels)#${1} via to_blob.sh (OpenVINO 2022.3, mean 0, scale 255, reverse channels)#" src/blobs/yolo26n-pose/config.json > "$B/config.json"
(cd "$D"; sha256sum "$N.pt" "$N.onnx" "$N.blob" "${N}_4shave.blob") | tee "$B/checksums.txt"
python3 - "$B" "$N" <<'P'
import depthai as dai, json, sys
B, N = sys.argv[1:]; json.load(open(f'{B}/config.json'))
for f in (f'{B}/{N}.blob', f'{B}/{N}_4shave.blob', 'src/blobs/yolo26n-pose/yolo26n-pose.blob'):
    b = dai.OpenVINO.Blob(f)
    print(f, 'shaves', b.numShaves, {k: (v.dims, str(v.dataType)) for k, v in {**b.networkInputs, **b.networkOutputs}.items()})
P
